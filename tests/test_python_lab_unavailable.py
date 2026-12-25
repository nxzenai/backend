"""Python Lab reports unavailable execution quickly and keeps HOST_EXECUTION_DISABLED enforced."""
import os
from types import SimpleNamespace

os.environ["DEBUG"] = "false"

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.config.settings import settings
from app.core.exceptions.handlers import register_exception_handlers
from app.modules.auth.dependencies import get_current_user
from app.modules.auth.models import UserModel
from app.modules.execution import service as service_module
from app.modules.execution.dependencies import get_execution_service
from app.modules.execution.kernel_manager import KernelManager
from app.modules.execution.router import router as execution_router
from app.modules.execution.service import ExecutionService

USER = UserModel(id="user-a", email="a@example.com", username="a", full_name="A", hashed_password="synthetic")


class Repository:
    async def get_notebook(self, notebook_id, user):
        return SimpleNamespace(id=notebook_id, owner_id=user.id)

    async def get_cell(self, notebook_id, cell_id, user):
        return SimpleNamespace(id=cell_id, cell_type="code", source="print('synthetic')")

    async def mark_execution_state(self, *args, **kwargs):
        pytest.fail("execution must not start")


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "notebook_workspace_root", str(tmp_path))
    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(execution_router, prefix="/api/v1")
    app.dependency_overrides[get_current_user] = lambda: USER
    app.dependency_overrides[get_execution_service] = lambda: ExecutionService(Repository(), KernelManager())
    return TestClient(app, raise_server_exceptions=False)


def test_production_runtime_info_is_immediate_and_imports_nothing(client, monkeypatch):
    monkeypatch.setattr(settings, "environment", "production")
    monkeypatch.setattr(service_module, "detect_runtime_environment",
                        lambda: pytest.fail("heavy package detection must not run"))
    response = client.get("/api/v1/notebooks/nb-1/runtime/info")
    assert response.status_code == 200
    body = response.json()
    assert body["execution_available"] is False
    assert body["unavailable_reason"] == "HOST_EXECUTION_DISABLED"
    assert "temporarily unavailable" in body["unavailable_message"] and body["packages"] == []


def test_development_runtime_info_still_reports_packages(client, monkeypatch):
    monkeypatch.setattr(settings, "environment", "development")
    monkeypatch.setattr(service_module, "detect_runtime_environment", lambda: {
        "python_version": "3.11.0", "packages": [], "gpu_available": False, "gpu_details": None})
    body = client.get("/api/v1/notebooks/nb-1/runtime/info").json()
    assert body["execution_available"] is True and body["unavailable_reason"] is None


def test_production_execute_still_returns_host_execution_disabled(client, monkeypatch):
    monkeypatch.setattr(settings, "environment", "production")
    response = client.post("/api/v1/notebooks/nb-1/cells/cell-1/execute")
    assert response.status_code == 503
    assert response.json()["error_code"] == "HOST_EXECUTION_DISABLED"


def test_gate_helper_matches_kernel_manager_gate(monkeypatch):
    for value, expected in (("production", False), ("PRODUCTION", False), ("development", True)):
        monkeypatch.setattr(settings, "environment", value)
        assert service_module.host_execution_available() is expected
