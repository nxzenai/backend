"""Upload limits are enforced while the body is received, before route code or authentication run."""
import io
import os
import zipfile

os.environ["DEBUG"] = "false"

import pandas as pd
import pytest
from fastapi import FastAPI, File, UploadFile
from fastapi.testclient import TestClient

from app.core import request_limits
from app.core.config.settings import settings
from app.core.request_limits import UploadLimitMiddleware, body_limit_for
from app.modules.automl.router import check_xlsx_bounds

BEARER = {"Authorization": "Bearer synthetic"}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(settings, "ai_training_max_upload_bytes", 4096)
    monkeypatch.setattr(request_limits, "FRAMING_OVERHEAD", 512)
    calls = []
    app = FastAPI()

    @app.post("/api/v1/automl/inspect")
    async def inspect(file: UploadFile = File(...)):
        calls.append(len(await file.read()))
        return {"ok": True}

    @app.post("/api/industrial/upload")
    async def industrial(file: UploadFile = File(...)):
        calls.append("industrial")
        return {"ok": True}

    @app.post("/api/v1/automl/json")
    async def json_route(payload: dict):
        calls.append("json")
        return {"ok": True}

    app.add_middleware(UploadLimitMiddleware)
    return TestClient(app), calls


def upload(size):
    return {"file": ("synthetic.csv", io.BytesIO(b"a,b\n" + b"1" * size), "text/csv")}


def test_small_authenticated_upload_passes(client):
    http, calls = client
    response = http.post("/api/v1/automl/inspect", files=upload(100), headers=BEARER)
    assert response.status_code == 200 and calls == [104]


def test_anonymous_multipart_is_rejected_before_body_is_read(client):
    http, calls = client
    response = http.post("/api/v1/automl/inspect", files=upload(100))
    assert response.status_code == 401 and response.json()["error_code"] == "AUTHENTICATION_REQUIRED"
    assert calls == []


def test_declared_oversize_is_rejected_before_body_is_read(client):
    http, calls = client
    response = http.post("/api/v1/automl/inspect", files=upload(100_000), headers=BEARER)
    assert response.status_code == 413 and response.json()["error_code"] == "UPLOAD_TOO_LARGE"
    assert calls == []


def test_streamed_oversize_without_content_length_is_cut_off(client):
    http, calls = client
    boundary = "synthetic-boundary"
    head = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"s.csv\"\r\n"
            "Content-Type: text/csv\r\n\r\n").encode()

    def body():
        yield head
        for _ in range(64):
            yield b"1" * 1024
        yield f"\r\n--{boundary}--\r\n".encode()
    response = http.post("/api/v1/automl/inspect", content=body(), headers={
        **BEARER, "Content-Type": f"multipart/form-data; boundary={boundary}"})
    assert response.status_code == 413 and calls == []


def test_non_api_v1_and_json_requests_are_untouched(client):
    http, calls = client
    assert http.post("/api/industrial/upload", files=upload(100)).status_code == 200
    assert http.post("/api/v1/automl/json", json={"a": 1}).status_code == 200
    assert calls == ["industrial", "json"]


def test_route_limits_follow_feature_settings(monkeypatch):
    monkeypatch.setattr(settings, "ai_training_max_upload_bytes", 50)
    monkeypatch.setattr(settings, "ai_training_max_archive_bytes", 200)
    monkeypatch.setattr(settings, "genai_max_attachment_bytes", 10)
    monkeypatch.setattr(settings, "notebook_file_max_bytes", 25)
    monkeypatch.setattr(settings, "notebook_import_max_bytes", 5)
    overhead = request_limits.FRAMING_OVERHEAD
    assert body_limit_for("/api/v1/automl/train") == 50 + overhead
    assert body_limit_for("/api/v1/autodl-v2/train") == 200 + overhead
    assert body_limit_for("/api/v1/genai/attachments") == 10 + overhead
    assert body_limit_for("/api/v1/notebooks/x/files") == 25 + overhead
    assert body_limit_for("/api/v1/eda/upload") == request_limits.EDA_MAX_UPLOAD_BYTES + overhead
    assert body_limit_for("/api/v1/unknown") == max(200, request_limits.EDA_MAX_UPLOAD_BYTES) + overhead


def test_production_app_installs_the_middleware():
    from main import app
    assert any(m.cls is UploadLimitMiddleware for m in app.user_middleware)


def test_xlsx_bounds_accept_real_workbook_and_reject_bombs():
    valid = io.BytesIO()
    pd.DataFrame({"a": [1, 2], "b": [3, 4]}).to_excel(valid, index=False)
    valid.seek(0)
    check_xlsx_bounds(valid)  # no exception

    bomb = io.BytesIO()
    with zipfile.ZipFile(bomb, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("xl/worksheets/sheet1.xml", b"0" * (4 * 1024 * 1024))
    bomb.seek(0)
    with pytest.raises(ValueError, match="ratio"):
        check_xlsx_bounds(bomb)

    many = io.BytesIO()
    with zipfile.ZipFile(many, "w") as archive:
        for i in range(2001):
            archive.writestr(f"part{i}.xml", b"x")
    many.seek(0)
    with pytest.raises(ValueError, match="too many"):
        check_xlsx_bounds(many)

    with pytest.raises(ValueError, match="not a valid"):
        check_xlsx_bounds(io.BytesIO(b"not a zip"))


def _multipart_operations():
    from main import app
    for path, operations in app.openapi()["paths"].items():
        for method, operation in operations.items():
            content = (operation.get("requestBody") or {}).get("content", {})
            if any(kind.startswith("multipart/") for kind in content):
                yield method.upper(), path, operation


def test_every_api_v1_multipart_route_already_requires_authentication():
    """The middleware's anonymous-multipart 401 must never block a route that is public by design."""
    operations = [op for op in _multipart_operations() if op[1].startswith("/api/v1/")]
    assert operations, "expected the AI Studio upload routes to be present"
    public = [f"{method} {path}" for method, path, operation in operations if not operation.get("security")]
    assert public == []


def test_middleware_limit_is_never_below_a_route_limit():
    """Legitimate uploads at a feature's own limit must reach the route."""
    feature_limits = {
        "/api/v1/automl": settings.ai_training_max_upload_bytes,
        "/api/v1/autonlp": settings.ai_training_max_upload_bytes,
        "/api/v1/autodl": settings.ai_training_max_archive_bytes,
        "/api/v1/eda": request_limits.EDA_MAX_UPLOAD_BYTES,
        "/api/v1/genai": settings.genai_max_attachment_bytes,
        "/api/v1/notebooks": max(settings.notebook_file_max_bytes, settings.notebook_import_max_bytes),
        "/api/v1/ai-models": settings.ai_training_max_upload_bytes,
        "/api/industrial": 5_000_000,  # largest Industrial Suite upload (QualityVision image)
    }
    for _, path, _ in _multipart_operations():
        for prefix, limit in feature_limits.items():
            if path.startswith(prefix):
                assert body_limit_for(path) >= limit + request_limits.FRAMING_OVERHEAD, path
    assert body_limit_for("/api/industrial/qualityvision/inspect") >= 5_000_000


def test_eda_limit_mirrors_the_eda_module():
    from app.modules.eda import constants
    assert request_limits.EDA_MAX_UPLOAD_BYTES == constants.MAX_UPLOAD_SIZE
