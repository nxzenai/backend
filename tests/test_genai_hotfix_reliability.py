"""Hotfix reliability tests: token budgets, reasoning-only streams, bounded retries, error classes,
grounded Auto routing and sanitized logs. Synthetic data and mocked HTTP only; no network, no database."""
import ast
import asyncio
import inspect
import json
import logging
import re
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from app.core.config.settings import settings
from app.modules.genai.constants import ModelTier, ReasoningLevel
from app.modules.genai.exceptions import ProviderConnectionError
from app.modules.genai import provider as provider_module
from app.modules.genai.provider import ModelRouter, OpenAICompatibleProvider, provider_config

KEY = "sk-or-v1-SYNTHETIC-NOT-A-REAL-KEY"
PROMPT = "SYNTHETIC-PROMPT-TEXT about a fictional pump manual"
REASONING_TEXT = "SYNTHETIC-HIDDEN-REASONING"
_REAL_ASYNC_CLIENT = httpx.AsyncClient


@pytest.fixture
def tiers(monkeypatch):
    for tier in ("fast", "balanced", "deep"):
        for key, value in {"base_url": "https://openrouter.example/api/v1", "api_key": KEY,
                           "model": f"vendor/{tier}-model:free", "context_tokens": 32768,
                           "max_output_tokens": 1024}.items():
            monkeypatch.setattr(settings, f"genai_{tier}_{key}", value)
        monkeypatch.setattr(settings, f"genai_{tier}_reasoning_headroom_tokens", 0)
        monkeypatch.setattr(settings, f"genai_{tier}_reasoning_effort", None)
    monkeypatch.setattr(settings, "genai_max_completion_tokens", 16384)
    monkeypatch.setattr(settings, "genai_length_recovery", True)
    monkeypatch.setattr(settings, "genai_provider_max_retries", 1)
    monkeypatch.setattr(settings, "genai_retry_after_max_seconds", 8.0)
    monkeypatch.setattr(settings, "genai_inference_timeout_seconds", 120)
    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)
    monkeypatch.setattr(provider_module.asyncio, "sleep", fake_sleep)
    return sleeps


class Mock:
    """Serves one scripted response per request and records every request payload."""

    def __init__(self, monkeypatch, *responses):
        self.responses, self.payloads, self.headers = list(responses), [], []
        monkeypatch.setattr("app.modules.genai.provider.httpx.AsyncClient",
                            lambda **kwargs: _REAL_ASYNC_CLIENT(transport=httpx.MockTransport(self.handle), **kwargs))

    def handle(self, request):
        self.payloads.append(json.loads(request.content))
        self.headers.append(dict(request.headers))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def sse(*events):
    return httpx.Response(200, text="".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n")


def reasoning_chunk():
    return {"choices": [{"delta": {"reasoning": REASONING_TEXT, "reasoning_details": [{"text": REASONING_TEXT}]}}]}


def length_finish(reasoning_tokens=1024):
    return {"choices": [{"delta": {}, "finish_reason": "length", "native_finish_reason": "max_tokens"}],
            "usage": {"prompt_tokens": 900, "completion_tokens": reasoning_tokens,
                      "completion_tokens_details": {"reasoning_tokens": reasoning_tokens}}}


def text(content, finish=None):
    return {"choices": [{"delta": {"content": content}, "finish_reason": finish}]}


async def collect(tier=ModelTier.FAST, config=None):
    provider = OpenAICompatibleProvider()
    config = config or provider_config(tier)
    return [part async for part in provider.stream(config, [{"role": "user", "content": PROMPT}],
                                                   ReasoningLevel.QUICK, asyncio.Event())]


# --- A/B: token budgets and reasoning compatibility -------------------------------------------------

@pytest.mark.asyncio
async def test_default_payload_is_unchanged_without_headroom_or_effort(tiers, monkeypatch):
    mock = Mock(monkeypatch, sse(text("ok", "stop")))
    assert await collect() == ["ok"]
    payload = mock.payloads[0]
    assert payload["max_tokens"] == 1024 and "reasoning" not in payload
    assert payload["model"] == "vendor/fast-model:free"


@pytest.mark.asyncio
async def test_headroom_and_effort_are_sent_and_capped(tiers, monkeypatch):
    monkeypatch.setattr(settings, "genai_fast_reasoning_headroom_tokens", 3072)
    monkeypatch.setattr(settings, "genai_fast_reasoning_effort", "low")
    mock = Mock(monkeypatch, sse(text("ok", "stop")))
    await collect()
    assert mock.payloads[0]["max_tokens"] == 4096
    assert mock.payloads[0]["reasoning"] == {"effort": "low"}
    monkeypatch.setattr(settings, "genai_max_completion_tokens", 2048)
    assert provider_config(ModelTier.FAST).completion_budget == 2048


def test_learning_and_prompt_lab_caps_keep_reasoning_headroom(tiers, monkeypatch):
    monkeypatch.setattr(settings, "genai_balanced_reasoning_headroom_tokens", 2048)
    config = provider_config(ModelTier.BALANCED)
    learning = replace(config, max_output_tokens=min(800, config.max_output_tokens))
    assert learning.max_output_tokens == 800 and learning.completion_budget == 2848
    # Context budgeting still subtracts only the visible-answer cap, so chat context does not shrink.
    assert config.context_limit - config.max_output_tokens == 32768 - 1024


@pytest.mark.asyncio
async def test_answer_after_reasoning_returns_only_visible_text(tiers, monkeypatch):
    mock = Mock(monkeypatch, sse(reasoning_chunk(), text("Topic one. "), text("Topic two.", "stop")))
    assert "".join(await collect()) == "Topic one. Topic two."
    assert len(mock.payloads) == 1


# --- D: empty-response classification and bounded recovery -----------------------------------------

@pytest.mark.asyncio
async def test_reasoning_budget_exhaustion_recovers_once_without_duplicates(tiers, monkeypatch):
    mock = Mock(monkeypatch, sse(reasoning_chunk(), length_finish()), sse(text("Five topics.", "stop")))
    assert await collect() == ["Five topics."]
    assert [p["max_tokens"] for p in mock.payloads] == [1024, 2048]
    assert "reasoning" not in mock.payloads[0] and mock.payloads[1]["reasoning"] == {"effort": "low"}
    assert mock.payloads[0]["messages"] == mock.payloads[1]["messages"]


@pytest.mark.asyncio
async def test_repeated_exhaustion_fails_clearly_after_one_recovery(tiers, monkeypatch):
    mock = Mock(monkeypatch, sse(reasoning_chunk(), length_finish()), sse(reasoning_chunk(), length_finish(2048)))
    with pytest.raises(ProviderConnectionError, match="whole response budget on internal reasoning"):
        await collect()
    assert len(mock.payloads) == 2


@pytest.mark.asyncio
async def test_recovery_can_be_disabled(tiers, monkeypatch):
    monkeypatch.setattr(settings, "genai_length_recovery", False)
    mock = Mock(monkeypatch, sse(reasoning_chunk(), length_finish()))
    with pytest.raises(ProviderConnectionError, match="internal reasoning"):
        await collect()
    assert len(mock.payloads) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("events,message", [
    ([reasoning_chunk(), {"choices": [{"delta": {}, "finish_reason": "stop"}]}], "internal reasoning but no answer text"),
    ([{"choices": [{"delta": {}, "finish_reason": "length"}]}], "response length limit"),
    ([], "returned no response text"),
])
async def test_empty_kinds_are_distinguished(tiers, monkeypatch, events, message):
    responses = [sse(*events)] * (2 if "length limit" in message else 1)
    mock = Mock(monkeypatch, *responses)
    with pytest.raises(ProviderConnectionError, match=message):
        await collect()
    assert len(mock.payloads) == len(responses)


@pytest.mark.asyncio
async def test_malformed_stream_is_classified(tiers, monkeypatch):
    Mock(monkeypatch, httpx.Response(200, text="data: {not json\n\ndata: [DONE]\n\n"))
    with pytest.raises(ProviderConnectionError, match="malformed"):
        await collect()


# --- E: HTTP failure handling --------------------------------------------------------------------

@pytest.mark.asyncio
async def test_provider_429_honours_retry_after_once(tiers, monkeypatch):
    sleeps = tiers
    mock = Mock(monkeypatch, httpx.Response(429, headers={"Retry-After": "3"}, text='{"error":{"message":"Provider returned error"}}'),
                sse(text("ok", "stop")))
    assert await collect() == ["ok"]
    assert sleeps == [3.0] and len(mock.payloads) == 2


@pytest.mark.asyncio
async def test_429_with_long_retry_after_is_not_waited(tiers, monkeypatch):
    mock = Mock(monkeypatch, httpx.Response(429, headers={"Retry-After": "60"}, text="busy"))
    with pytest.raises(ProviderConnectionError, match="rate limiting"):
        await collect()
    assert len(mock.payloads) == 1 and tiers == []


@pytest.mark.asyncio
async def test_account_daily_quota_is_not_retried(tiers, monkeypatch):
    body = '{"error":{"message":"Rate limit exceeded: free-models-per-day. Add credits to unlock more."}}'
    mock = Mock(monkeypatch, httpx.Response(429, headers={"Retry-After": "1"}, text=body))
    with pytest.raises(ProviderConnectionError, match="daily free AI request limit"):
        await collect()
    assert len(mock.payloads) == 1 and tiers == []


@pytest.mark.asyncio
@pytest.mark.parametrize("status,message", [
    (401, "rejected its configured credentials"), (402, "billing restriction"),
    (403, "refused this request"), (404, "unavailable or excluded"),
])
async def test_auth_billing_and_missing_model_are_not_retried(tiers, monkeypatch, status, message):
    mock = Mock(monkeypatch, httpx.Response(status, text='{"error":{"message":"synthetic"}}'))
    with pytest.raises(ProviderConnectionError, match=message):
        await collect()
    assert len(mock.payloads) == 1


@pytest.mark.asyncio
async def test_5xx_is_retried_at_most_once(tiers, monkeypatch):
    mock = Mock(monkeypatch, httpx.Response(503, text="x"), httpx.Response(503, text="x"), sse(text("never")))
    with pytest.raises(ProviderConnectionError, match="unavailable"):
        await collect()
    assert len(mock.payloads) == 2


@pytest.mark.asyncio
async def test_retries_can_be_disabled(tiers, monkeypatch):
    monkeypatch.setattr(settings, "genai_provider_max_retries", 0)
    mock = Mock(monkeypatch, httpx.Response(503, text="x"))
    with pytest.raises(ProviderConnectionError):
        await collect()
    assert len(mock.payloads) == 1


@pytest.mark.asyncio
async def test_connect_timeout_retries_but_read_timeout_does_not(tiers, monkeypatch):
    mock = Mock(monkeypatch, httpx.ConnectTimeout("synthetic"), sse(text("ok", "stop")))
    assert await collect() == ["ok"] and len(mock.payloads) == 2
    mock = Mock(monkeypatch, httpx.ReadTimeout("synthetic"))
    with pytest.raises(ProviderConnectionError, match="timed out"):
        await collect()
    assert len(mock.payloads) == 1


@pytest.mark.asyncio
async def test_no_retry_after_text_was_streamed(tiers, monkeypatch):
    mock = Mock(monkeypatch, sse(text("partial "), {"error": {"code": 502, "message": "upstream"}}), sse(text("dup")))
    provider = OpenAICompatibleProvider()
    received = []
    with pytest.raises(ProviderConnectionError):
        async for part in provider.stream(provider_config(ModelTier.FAST), [], ReasoningLevel.QUICK, asyncio.Event()):
            received.append(part)
    assert received == ["partial "] and len(mock.payloads) == 1


@pytest.mark.asyncio
async def test_retry_stays_within_total_deadline(tiers, monkeypatch):
    monkeypatch.setattr(settings, "genai_inference_timeout_seconds", 5)
    mock = Mock(monkeypatch, httpx.Response(503, headers={"Retry-After": "2"}, text="x"), sse(text("ok")))
    with pytest.raises(ProviderConnectionError):
        await collect()
    assert len(mock.payloads) == 1


# --- F/zero-cost: only the configured model is ever requested ------------------------------------

@pytest.mark.asyncio
async def test_retries_and_recovery_never_switch_model(tiers, monkeypatch):
    for first in (httpx.Response(503, text="x"), sse(reasoning_chunk(), length_finish())):
        mock = Mock(monkeypatch, first, sse(text("ok")))
        assert await collect(ModelTier.BALANCED) == ["ok"]
        assert [p["model"] for p in mock.payloads] == ["vendor/balanced-model:free"] * 2


# --- G: sanitized diagnostics ---------------------------------------------------------------------

@pytest.mark.asyncio
async def test_attempt_logs_are_sanitized_and_diagnostic(tiers, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="app.modules.genai.provider")
    Mock(monkeypatch, sse(reasoning_chunk(), length_finish()), sse(text("visible answer", "stop")))
    await collect()
    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert "result=reasoning_budget_exhausted" in logged and "result=ok" in logged
    assert "finish=length" in logged and "reasoning_tokens=1024" in logged and "max_tokens=2048" in logged
    for secret in (KEY, PROMPT, REASONING_TEXT, "visible answer", "Bearer"):
        assert secret not in logged


@pytest.mark.asyncio
async def test_error_body_with_key_is_not_logged(tiers, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="app.modules.genai.provider")
    Mock(monkeypatch, httpx.Response(401, text=f'{{"error":{{"message":"bad key {KEY}"}}}}'))
    with pytest.raises(ProviderConnectionError):
        await collect()
    assert KEY not in "\n".join(record.getMessage() for record in caplog.records)


def test_usage_extraction_includes_reasoning_tokens_only_when_valid():
    extract = OpenAICompatibleProvider.extract_usage
    assert extract(length_finish(700))["reasoning_tokens"] == 700
    assert "reasoning_tokens" not in extract({"usage": {"completion_tokens_details": {"reasoning_tokens": "x"}}})


@pytest.mark.asyncio
async def test_api_key_whitespace_is_stripped_from_header(tiers, monkeypatch):
    monkeypatch.setattr(settings, "genai_fast_api_key", f"  {KEY}\n")
    mock = Mock(monkeypatch, sse(text("ok")))
    await collect()
    assert mock.headers[0]["authorization"] == f"Bearer {KEY}"


# --- C: Auto routing for document tasks -----------------------------------------------------------

def test_auto_promotes_grounded_requests_and_keeps_explicit_tiers(tiers):
    router = ModelRouter()
    brief = "List five main topics covered in the uploaded document. Keep the answer brief."
    assert router.route(ModelTier.AUTO, brief, ReasoningLevel.QUICK)[0].tier == ModelTier.FAST  # unchanged when ungrounded
    assert router.route(ModelTier.AUTO, brief, ReasoningLevel.QUICK, grounded=True)[0].tier == ModelTier.BALANCED
    paper = "Generate a question paper from the document"
    assert router.route(ModelTier.AUTO, paper, ReasoningLevel.QUICK, grounded=True)[0].tier == ModelTier.DEEP
    for tier in (ModelTier.FAST, ModelTier.BALANCED, ModelTier.DEEP):
        assert router.route(tier, paper, ReasoningLevel.QUICK, grounded=True)[0].tier == tier


def test_documents_only_and_file_grounded_paths_pass_grounded_flag():
    source = (Path(__file__).parents[1] / "app/modules/genai/service.py").read_text(encoding="utf-8")
    calls = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr == "route"
             and "router" in ast.unparse(node.func.value)]
    grounded = [ast.unparse(kw.value) for call in calls for kw in call.keywords if kw.arg == "grounded"]
    assert "True" in grounded and "bool(file_grounded_chat)" in grounded


# --- Final review: shared attempt cap and configuration bounds ------------------------------------

@pytest.mark.asyncio
async def test_provider_retry_and_length_recovery_share_two_attempt_cap(tiers, monkeypatch):
    mock = Mock(monkeypatch, httpx.Response(503, text="x"), sse(reasoning_chunk(), length_finish()), sse(text("third")))
    with pytest.raises(ProviderConnectionError, match="internal reasoning"):
        await collect()
    assert len(mock.payloads) == 2


@pytest.mark.asyncio
async def test_length_recovery_then_transient_error_is_not_retried(tiers, monkeypatch):
    mock = Mock(monkeypatch, sse(reasoning_chunk(), length_finish()), httpx.Response(503, text="x"), sse(text("third")))
    with pytest.raises(ProviderConnectionError, match="unavailable"):
        await collect()
    assert len(mock.payloads) == 2


@pytest.mark.asyncio
async def test_mid_stream_account_quota_is_not_retried(tiers, monkeypatch):
    frame = {"error": {"code": 429, "message": "Rate limit exceeded: free-models-per-day"}}
    mock = Mock(monkeypatch, sse(frame), sse(text("never")))
    with pytest.raises(ProviderConnectionError):
        await collect()
    assert len(mock.payloads) == 1


def test_configuration_bounds():
    from pydantic import ValidationError
    model = type(settings)
    fields = model.model_fields

    def bounds(name):
        meta = fields[name].metadata
        return ({getattr(m, "ge", None) for m in meta} - {None}, {getattr(m, "le", None) for m in meta} - {None})
    assert bounds("genai_provider_max_retries") == ({0}, {1})
    assert bounds("genai_fast_reasoning_headroom_tokens") == ({0}, {32768})
    assert bounds("genai_max_completion_tokens") == ({256}, {131072})
    pattern = re.compile(next(m.pattern for m in fields["genai_fast_reasoning_effort"].metadata if hasattr(m, "pattern")))
    assert pattern.match("") and pattern.match("low") and not pattern.match("xhigh") and not pattern.match("LOW ")


@pytest.mark.asyncio
async def test_empty_effort_sends_no_reasoning_parameter(tiers, monkeypatch):
    monkeypatch.setattr(settings, "genai_fast_reasoning_effort", "")
    mock = Mock(monkeypatch, sse(text("ok")))
    await collect()
    assert "reasoning" not in mock.payloads[0]
