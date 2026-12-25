"""Request-body limits for multipart uploads, enforced while the body is received.

FastAPI parses multipart bodies (spooling them to disk) before route dependencies such as authentication
run, so route-level size checks only apply after the whole upload has been received. This ASGI middleware
rejects oversized or anonymous multipart requests to the AI Studio API before or while the body streams in.
"""
from __future__ import annotations

import json
from typing import Callable

from app.core.config.settings import settings

FRAMING_OVERHEAD = 1024 * 1024  # multipart boundaries and form fields
EDA_MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # mirrors app.modules.eda.constants.MAX_UPLOAD_SIZE


def _limits() -> list[tuple[str, int]]:
    notebook = max(settings.notebook_file_max_bytes, settings.notebook_import_max_bytes)
    return [
        ("/api/v1/automl", settings.ai_training_max_upload_bytes),
        ("/api/v1/autonlp", settings.ai_training_max_upload_bytes),
        ("/api/v1/autodl", settings.ai_training_max_archive_bytes),  # also /api/v1/autodl_v2 / autodl-v2
        ("/api/v1/eda", EDA_MAX_UPLOAD_BYTES),
        ("/api/v1/genai", settings.genai_max_attachment_bytes),
        ("/api/v1/notebooks", notebook),
    ]


def body_limit_for(path: str) -> int:
    for prefix, limit in _limits():
        if path == prefix or path.startswith(prefix):
            return limit + FRAMING_OVERHEAD
    # Unknown upload routes: the largest limit any feature allows, so no legitimate upload is blocked.
    return max(limit for _, limit in _limits()) + FRAMING_OVERHEAD


def _json(status: int, message: str, code: str) -> tuple[dict, bytes]:
    body = json.dumps({"success": False, "message": message, "error_code": code, "details": None}).encode()
    start = {"type": "http.response.start", "status": status,
             "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
                         (b"connection", b"close")]}
    return start, body


class UploadLimitMiddleware:
    def __init__(self, app: Callable):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or scope.get("method") not in {"POST", "PUT", "PATCH"}:
            return await self.app(scope, receive, send)
        headers = {k.lower(): v for k, v in scope.get("headers") or []}
        if not headers.get(b"content-type", b"").lower().startswith(b"multipart/"):
            return await self.app(scope, receive, send)
        path = scope.get("path", "")
        if path.startswith("/api/v1/") and not headers.get(b"authorization", b"").lower().startswith(b"bearer "):
            return await self._reject(send, 401, "Authentication required.", "AUTHENTICATION_REQUIRED")
        limit = body_limit_for(path)
        declared = headers.get(b"content-length")
        if declared is not None:
            try:
                if int(declared) > limit:
                    return await self._reject(send, 413, "Upload exceeds the size limit.", "UPLOAD_TOO_LARGE")
            except ValueError:
                return await self._reject(send, 400, "Invalid Content-Length.", "INVALID_CONTENT_LENGTH")
        received = 0
        exceeded = False
        replaced = False

        async def limited_receive():
            nonlocal received, exceeded
            if exceeded:
                return {"type": "http.disconnect"}
            message = await receive()
            if message.get("type") == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    # Stop ingesting: end the body here so parsing fails fast; the error response the
                    # application produces is replaced by a 413 below. Nothing more is read from the client.
                    exceeded = True
                    return {"type": "http.request", "body": b"", "more_body": False}
            return message

        async def limiting_send(message):
            nonlocal replaced
            if exceeded:
                if message.get("type") == "http.response.start" and not replaced:
                    replaced = True
                    await self._reject(send, 413, "Upload exceeds the size limit.", "UPLOAD_TOO_LARGE")
                return  # drop the application's own error response
            await send(message)

        await self.app(scope, limited_receive, limiting_send)

    @staticmethod
    async def _reject(send, status: int, message: str, code: str):
        start, body = _json(status, message, code)
        await send(start)
        await send({"type": "http.response.body", "body": body})
