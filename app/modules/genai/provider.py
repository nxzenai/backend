from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator, Protocol

import httpx

from app.core.config.settings import settings
from app.modules.genai.constants import ModelTier, ReasoningLevel
from app.modules.genai.exceptions import LlamaModelNotAvailableError, ProviderConnectionError
from app.modules.genai.metrics import current_request
from time import perf_counter


logger = logging.getLogger(__name__)


def _safe_error_body(body: str) -> str:
    """Keep only bounded error details, without credentials or response metadata."""
    try:
        parsed = json.loads(body)
        error = parsed.get("error") if isinstance(parsed, dict) else None
        if isinstance(error, dict):
            body = json.dumps({key: error[key] for key in ("code", "type", "message") if key in error})
    except (json.JSONDecodeError, TypeError):
        pass
    body = re.sub(r"(?i)\bbearer\s+[^\s\"',}]+", "Bearer [REDACTED]", body)
    body = re.sub(r"(?i)\b(?:sk|or)-[a-z0-9_-]{8,}\b", "[REDACTED]", body)
    body = re.sub(r"(?i)(\b(?:api[_-]?key|access[_-]?token|authorization)\b\s*[:=]\s*[\"']?)[^\s\"',}]+", r"\1[REDACTED]", body)
    return " ".join(body[:2000].split())


@dataclass(frozen=True)
class ProviderConfig:
    tier: ModelTier
    base_url: str | None
    api_key: str | None
    model: str
    context_limit: int
    max_output_tokens: int
    temperature_override: float | None = None
    reasoning_headroom_tokens: int = 0
    reasoning_effort: str | None = None

    @property
    def completion_budget(self) -> int:
        """Visible-answer budget plus reasoning headroom, bounded by the global ceiling."""
        return max(64, min(settings.genai_max_completion_tokens, self.max_output_tokens + self.reasoning_headroom_tokens))

    @property
    def configured(self) -> bool:
        base_url = (self.base_url or "").strip()
        return bool(base_url and self.model.strip() and
                    ("openrouter.ai" not in base_url.casefold() or (self.api_key or "").strip()))


class GenAIProvider(Protocol):
    """Provider-neutral contract; inputs are messages, never native lab objects."""

    def stream(self, config: ProviderConfig, messages: list[dict[str, str]],
               reasoning: ReasoningLevel, cancellation: asyncio.Event) -> AsyncIterator[str]: ...

    async def chat(self, config: ProviderConfig, messages: list[dict[str, str]],
                   reasoning: ReasoningLevel, cancellation: asyncio.Event) -> str: ...

    async def health(self, config: ProviderConfig) -> tuple[bool, str | None]: ...

    def model_metadata(self, config: ProviderConfig) -> dict[str, Any]: ...

    def extract_usage(self, response: dict[str, Any]) -> dict[str, int]: ...


def provider_config(tier: ModelTier) -> ProviderConfig:
    values = {
        ModelTier.FAST: ProviderConfig(
            tier, settings.genai_fast_base_url, settings.genai_fast_api_key,
            settings.genai_fast_model, settings.genai_fast_context_tokens,
            settings.genai_fast_max_output_tokens,
            reasoning_headroom_tokens=settings.genai_fast_reasoning_headroom_tokens,
            reasoning_effort=settings.genai_fast_reasoning_effort,
        ),
        ModelTier.BALANCED: ProviderConfig(
            tier, settings.genai_balanced_base_url, settings.genai_balanced_api_key,
            settings.genai_balanced_model, settings.genai_balanced_context_tokens,
            settings.genai_balanced_max_output_tokens,
            reasoning_headroom_tokens=settings.genai_balanced_reasoning_headroom_tokens,
            reasoning_effort=settings.genai_balanced_reasoning_effort,
        ),
        ModelTier.DEEP: ProviderConfig(
            tier, settings.genai_deep_base_url, settings.genai_deep_api_key,
            settings.genai_deep_model, settings.genai_deep_context_tokens,
            settings.genai_deep_max_output_tokens,
            reasoning_headroom_tokens=settings.genai_deep_reasoning_headroom_tokens,
            reasoning_effort=settings.genai_deep_reasoning_effort,
        ),
    }
    if tier not in values:
        raise ValueError("Auto is a routing choice, not an inference provider.")
    return values[tier]


class ModelRouter:
    _complex_markers = {
        "architecture", "debug", "analyze", "compare", "strategy", "proof",
        "multi-step", "refactor", "security", "design", "evaluate",
    }
    _moderate_markers = {"code", "python", "typescript", "sql", "explain", "plan", "business"}
    # Document-grounded generation tasks that need a larger answer and reasoning budget.
    _document_generation = re.compile(
        r"\b(summar\w*|question\s*papers?|quiz\w*|exam\w*|mcqs?|questions|compar\w*|contrast|outline|report|"
        r"analy[sz]\w*|evaluate|critique|study\s*guide|notes)\b", re.I)

    def route(self, requested: ModelTier, query: str, reasoning: ReasoningLevel,
              grounded: bool = False) -> tuple[ProviderConfig, str]:
        if requested != ModelTier.AUTO:
            config = provider_config(requested)
            if not config.configured:
                raise LlamaModelNotAvailableError(f"The {requested.value.title()} model tier is not configured.")
            return config, f"The user selected the {requested.value.title()} tier."

        normalized = query.casefold()
        word_count = len(query.split())
        if reasoning == ReasoningLevel.DEEP or word_count > 220 or sum(marker in normalized for marker in self._complex_markers) >= 2:
            preferred = ModelTier.DEEP
            reason = "Auto detected a complex, multi-step request."
        elif reasoning == ReasoningLevel.STANDARD and (word_count > 70 or any(marker in normalized for marker in self._moderate_markers)):
            preferred = ModelTier.BALANCED
            reason = "Auto detected a moderate analysis or coding request."
        else:
            preferred = ModelTier.FAST
            reason = "Auto detected a concise request suitable for the Fast tier."
        if grounded and preferred != ModelTier.DEEP:
            # Auto only (explicit tiers returned above): grounded answers carry document passages and citations.
            if self._document_generation.search(query):
                preferred, reason = ModelTier.DEEP, "Auto detected document-grounded generation or analysis."
            elif preferred == ModelTier.FAST:
                preferred, reason = ModelTier.BALANCED, "Auto detected a document-grounded request."
        preferred_config = provider_config(preferred)
        if preferred_config.configured:
            return preferred_config, reason
        fallback_tiers = {
            ModelTier.FAST: [ModelTier.BALANCED, ModelTier.DEEP],
            ModelTier.BALANCED: [ModelTier.FAST, ModelTier.DEEP],
            ModelTier.DEEP: [ModelTier.BALANCED, ModelTier.FAST],
        }[preferred]
        for fallback_tier in fallback_tiers:
            fallback = provider_config(fallback_tier)
            if fallback.configured:
                return fallback, f"{reason} The preferred tier is unavailable, so Auto used {fallback_tier.value.title()}."
        raise LlamaModelNotAvailableError("No GenAI inference tier is configured.")


class OpenAICompatibleProvider:
    @staticmethod
    def model_metadata(config: ProviderConfig) -> dict[str, Any]:
        return {"model_name": config.model, "context_limit": config.context_limit,
                "max_output_tokens": config.max_output_tokens}

    @staticmethod
    def extract_usage(response: dict[str, Any]) -> dict[str, int]:
        usage = response.get("usage")
        if not isinstance(usage, dict):
            return {}
        result = {key: value for key, value in usage.items()
                  if key in {"prompt_tokens", "completion_tokens", "total_tokens"}
                  and type(value) is int and value >= 0}
        details = usage.get("completion_tokens_details")
        reasoning_tokens = details.get("reasoning_tokens") if isinstance(details, dict) else None
        if type(reasoning_tokens) is int and reasoning_tokens >= 0:
            result["reasoning_tokens"] = reasoning_tokens
        return result

    async def chat(self, config: ProviderConfig, messages: list[dict[str, str]],
                   reasoning: ReasoningLevel, cancellation: asyncio.Event) -> str:
        return "".join([part async for part in self.stream(config, messages, reasoning, cancellation)])

    @staticmethod
    def _headers(config: ProviderConfig) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        trace = current_request.get()
        if trace:
            headers["X-Request-ID"] = trace.request_id
        api_key = (config.api_key or "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    @staticmethod
    def _temperature(reasoning: ReasoningLevel) -> float:
        return {ReasoningLevel.QUICK: 0.3, ReasoningLevel.STANDARD: 0.55, ReasoningLevel.DEEP: 0.65}[reasoning]

    async def stream(
        self, config: ProviderConfig, messages: list[dict[str, str]], reasoning: ReasoningLevel,
        cancellation: asyncio.Event,
    ) -> AsyncIterator[str]:
        trace = current_request.get()
        started = perf_counter()
        if trace:
            trace.context_chars = sum(len(message.get("content", "")) for message in messages)
            trace.model_tier, trace.model_name = config.tier.value, config.model
        try:
            async for content in self._stream(config, messages, reasoning, cancellation):
                yield content
        finally:
            if trace:
                trace.model_latency_ms += (perf_counter() - started) * 1000

    async def _stream(
        self, config: ProviderConfig, messages: list[dict[str, str]], reasoning: ReasoningLevel,
        cancellation: asyncio.Event,
    ) -> AsyncIterator[str]:
        if not config.configured:
            raise LlamaModelNotAvailableError(f"The {config.tier.value.title()} model tier is unavailable.")
        url = f"{str(config.base_url).strip().rstrip('/')}/chat/completions"
        deadline = time.monotonic() + settings.genai_inference_timeout_seconds
        budget = config.completion_budget
        effort = config.reasoning_effort
        # Hard cap shared by provider retries and reasoning-budget recovery: at most two upstream attempts
        # per generation operation, all inside one deadline, on the same configured model.
        retries_left = min(1, settings.genai_provider_max_retries)
        length_recovered = False
        attempt = 0
        yielded = False
        while True:
            attempt += 1
            outcome = _Attempt()
            try:
                async for content in self._attempt(config, url, messages, reasoning, cancellation, budget, effort,
                                                   deadline, outcome):
                    yielded = True
                    yield content
            except _RetryableFailure as failure:
                self._log_attempt(config, attempt, budget, outcome, failure.kind)
                wait = failure.retry_after if failure.retry_after is not None else min(
                    settings.genai_retry_after_max_seconds, random.uniform(0, 0.5 * 2 ** (attempt - 1)))
                if (yielded or retries_left <= 0 or attempt >= _MAX_ATTEMPTS or cancellation.is_set()
                        or failure.retry_after is not None and failure.retry_after > settings.genai_retry_after_max_seconds
                        or time.monotonic() + wait + 5 > deadline):
                    raise ProviderConnectionError(failure.user_message) from None
                retries_left -= 1
                await asyncio.sleep(wait)
                continue
            except ProviderConnectionError as exc:
                self._log_attempt(config, attempt, budget, outcome, getattr(exc, "kind", "provider_error"))
                raise
            if cancellation.is_set() or outcome.visible_chars:
                self._log_attempt(config, attempt, budget, outcome, "cancelled" if cancellation.is_set() else "ok")
                return
            # The stream finished without any visible answer text.
            kind = outcome.empty_kind()
            self._log_attempt(config, attempt, budget, outcome, kind)
            if (kind in {"reasoning_budget_exhausted", "token_limit"} and settings.genai_length_recovery
                    and not length_recovered and attempt < _MAX_ATTEMPTS and budget < settings.genai_max_completion_tokens
                    and time.monotonic() + 5 < deadline):
                # Safe: nothing was yielded or persisted for this attempt. One bounded retry with a larger budget
                # and lower reasoning effort (a supported OpenRouter control; ignored by models without it).
                length_recovered = True
                budget = min(settings.genai_max_completion_tokens, budget * 2)
                effort = effort if effort in {"none", "minimal", "low"} else "low"
                continue
            raise _empty_error(kind)

    async def _attempt(self, config, url, messages, reasoning, cancellation, budget, effort, deadline, outcome):
        payload: dict[str, Any] = {
            "model": config.model.strip(), "messages": messages, "stream": True,
            "temperature": config.temperature_override if config.temperature_override is not None else self._temperature(reasoning),
            "max_tokens": budget,
        }
        if effort:
            payload["reasoning"] = {"effort": effort}
        remaining = max(1.0, deadline - time.monotonic())
        timeout = httpx.Timeout(remaining, connect=min(10.0, remaining))
        error_body = ""
        started = time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                headers = self._headers(config)
                async with client.stream("POST", url, headers=headers, json=payload) as response:
                    outcome.status = response.status_code
                    if response.status_code >= 400:
                        async for part in response.aiter_text():
                            error_body += part[:2000 - len(error_body)]
                            if len(error_body) >= 2000:
                                break
                        _raise_for_status(response.status_code, error_body, response.headers.get("retry-after"))
                    async for line in response.aiter_lines():
                        if cancellation.is_set():
                            break
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if not data or data == "[DONE]":
                            continue
                        try:
                            event = json.loads(data)
                        except json.JSONDecodeError:
                            outcome.malformed += 1
                            continue
                        if not isinstance(event, dict):
                            continue
                        trace = current_request.get()
                        if event.get("error"):
                            error = event["error"] if isinstance(event["error"], dict) else {}
                            outcome.stream_error = str(error.get("code") or "error")[:40]
                            if (not outcome.visible_chars and str(error.get("code")) in {"429", "502", "503", "504"}
                                    and not _ACCOUNT_QUOTA.search(str(error.get("message") or ""))):
                                raise _RetryableFailure("stream_error", "The selected inference service is temporarily unavailable.")
                            raise _kinded(ProviderConnectionError("The selected inference service rejected the request."), "stream_error")
                        usage = self.extract_usage(event)
                        if usage:
                            outcome.usage = usage
                            if trace:
                                trace.token_usage.update(usage)
                        try:
                            choice = (event.get("choices") or [{}])[0]
                        except (IndexError, TypeError):
                            continue
                        if not isinstance(choice, dict):
                            continue
                        outcome.finish_reason = choice.get("finish_reason") or outcome.finish_reason
                        outcome.native_finish_reason = choice.get("native_finish_reason") or outcome.native_finish_reason
                        delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
                        if delta.get("reasoning") or delta.get("reasoning_details") or delta.get("reasoning_content"):
                            outcome.reasoning_seen = True  # reasoning text is never yielded or logged
                        content = delta.get("content")
                        if isinstance(content, str) and content:
                            outcome.visible_chars += len(content)
                            yield content
        except (_RetryableFailure, ProviderConnectionError, LlamaModelNotAvailableError):
            raise
        except httpx.TimeoutException as exc:
            outcome.exception = type(exc).__name__
            if isinstance(exc, httpx.ConnectTimeout) and not outcome.visible_chars:
                raise _RetryableFailure("connect_timeout", "The selected inference service is unavailable or timed out.") from None
            raise _kinded(ProviderConnectionError("The selected inference service timed out."), "timeout") from exc
        except httpx.ConnectError as exc:
            outcome.exception = type(exc).__name__
            raise _RetryableFailure("connect_error", "The selected inference service is unavailable or timed out.") from None
        except (httpx.HTTPError, TimeoutError, ValueError) as exc:
            # Includes malformed header values (e.g. a non-ASCII or whitespace-damaged key); previously unlogged.
            outcome.exception = type(exc).__name__
            raise _kinded(ProviderConnectionError("The selected inference service is unavailable or timed out."), "transport_error") from exc
        finally:
            outcome.latency_ms = round((time.monotonic() - started) * 1000)
            outcome.error_body = _safe_error_body(error_body) if error_body else ""

    @staticmethod
    def _log_attempt(config: ProviderConfig, attempt: int, budget: int, outcome: "_Attempt", result: str) -> None:
        trace = current_request.get()
        log = logger.info if result in {"ok", "cancelled"} else logger.warning
        log("GenAI inference request_id=%s tier=%s model=%s attempt=%d max_tokens=%d status=%s finish=%s native_finish=%s "
            "completion_tokens=%s reasoning_tokens=%s reasoning_seen=%s visible_chars=%d malformed=%d latency_ms=%s "
            "result=%s exception=%s body=%s",
            trace.request_id if trace else None, config.tier.value, config.model.strip(), attempt, budget, outcome.status,
            outcome.finish_reason, outcome.native_finish_reason, outcome.usage.get("completion_tokens"),
            outcome.usage.get("reasoning_tokens"), outcome.reasoning_seen, outcome.visible_chars, outcome.malformed,
            outcome.latency_ms, result, outcome.exception, outcome.error_body)

    async def health(self, config: ProviderConfig) -> tuple[bool, str | None]:
        if not config.configured:
            return False, "Not configured"
        try:
            timeout = httpx.Timeout(4.0, connect=2.0)
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.get(f"{str(config.base_url).strip().rstrip('/')}/models", headers=self._headers(config))
                response.raise_for_status()
            return True, None
        except (httpx.HTTPError, ValueError):
            return False, "Configured endpoint is currently unreachable"


@dataclass
class _Attempt:
    status: int | None = None
    finish_reason: str | None = None
    native_finish_reason: str | None = None
    reasoning_seen: bool = False
    visible_chars: int = 0
    malformed: int = 0
    stream_error: str | None = None
    exception: str | None = None
    latency_ms: int | None = None
    error_body: str = ""
    usage: dict = None  # type: ignore[assignment]

    def __post_init__(self):
        self.usage = {}

    def empty_kind(self) -> str:
        if self.finish_reason == "length":
            return "reasoning_budget_exhausted" if self.reasoning_seen or self.usage.get("reasoning_tokens") else "token_limit"
        if self.reasoning_seen or self.usage.get("reasoning_tokens"):
            return "reasoning_only"
        if self.malformed:
            return "malformed_response"
        return "empty_response"


class _RetryableFailure(Exception):
    def __init__(self, kind: str, user_message: str, retry_after: float | None = None):
        super().__init__(kind)
        self.kind, self.user_message, self.retry_after = kind, user_message, retry_after


_EMPTY_MESSAGES = {
    "reasoning_budget_exhausted": "The model used its whole response budget on internal reasoning and returned no answer text.",
    "token_limit": "The model reached its response length limit before returning answer text.",
    "reasoning_only": "The model returned internal reasoning but no answer text.",
    "malformed_response": "The selected inference service returned a malformed response.",
    "empty_response": "The selected inference service returned no response text.",
}


def _kinded(exc: ProviderConnectionError, kind: str) -> ProviderConnectionError:
    exc.kind = kind  # type: ignore[attr-defined]
    return exc


def _empty_error(kind: str) -> ProviderConnectionError:
    return _kinded(ProviderConnectionError(_EMPTY_MESSAGES.get(kind, _EMPTY_MESSAGES["empty_response"])), kind)


def _retry_after_seconds(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            from email.utils import parsedate_to_datetime
            from datetime import datetime, timezone
            return max(0.0, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError):
            return None


_MAX_ATTEMPTS = 2
_ACCOUNT_QUOTA = re.compile(r"free-models-per-day|daily\s+limit|per[- ]day", re.I)


def _raise_for_status(status: int, body: str, retry_after: str | None) -> None:
    safe = _safe_error_body(body)
    if status == 429:
        if _ACCOUNT_QUOTA.search(safe):
            raise _kinded(ProviderConnectionError(
                "The daily free AI request limit for this account has been reached. Please try again later."), "account_quota")
        raise _RetryableFailure("provider_rate_limited", "The AI provider is rate limiting requests. Please try again shortly.",
                                _retry_after_seconds(retry_after))
    if status in {408, 500, 502, 503, 504}:
        raise _RetryableFailure(f"http_{status}", "The selected inference service is unavailable or timed out.",
                                _retry_after_seconds(retry_after))
    messages = {
        401: ("auth", "The AI service rejected its configured credentials."),
        402: ("billing", "The AI service account cannot serve requests right now (billing restriction)."),
        403: ("forbidden", "The AI service refused this request."),
        404: ("model_unavailable", "The configured AI model is unavailable or excluded by the provider's routing or privacy settings."),
    }
    kind, message = messages.get(status, ("http_error", "The selected inference service is unavailable or timed out."))
    raise _kinded(ProviderConnectionError(message), kind)
