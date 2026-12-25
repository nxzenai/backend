"""Security hotfix: removed debug endpoints, JWT validation, role boundaries, health and execution gates.
Mocked database only; no network, no production credentials."""
import os
from datetime import timedelta

os.environ["DEBUG"] = "false"

import pytest
from bson import ObjectId
from fastapi import FastAPI
from fastapi.testclient import TestClient
from jose import jwt

from app.core.config.settings import settings
from app.core.database import get_database
from app.core.exceptions.handlers import register_exception_handlers
from app.core.security.jwt import create_access_token
from app.modules.system.api import router as system_module
from app.modules.users.router import router as users_router

USER_ID, ADMIN_ID = str(ObjectId()), str(ObjectId())


def doc(user_id, role):
    return {"_id": ObjectId(user_id), "email": f"{role}@example.com", "username": role, "full_name": role,
            "hashed_password": "synthetic-hash", "role": role, "is_active": True, "is_verified": True,
            "account_status": "active"}


class Collection:
    def __init__(self, docs=()):
        self.docs = {d["_id"]: d for d in docs}

    async def find_one(self, query, *args, **kwargs):
        found = self.docs.get(query.get("_id"))
        return dict(found) if found else None

    def __getattr__(self, name):  # any other collection call is unexpected in these tests
        raise AssertionError(f"unexpected collection call {name}")


class Database:
    def __init__(self):
        self.users = Collection([doc(USER_ID, "user"), doc(ADMIN_ID, "super_admin")])

    def __getattr__(self, name):
        return Collection()

    def __getitem__(self, name):
        return getattr(self, name)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(settings, "secret_key", "synthetic-test-signing-key-not-production-0123456789")
    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(system_module.router, prefix="/api/v1")
    app.include_router(users_router, prefix="/api/v1")
    app.dependency_overrides[get_database] = lambda: Database()
    return TestClient(app, raise_server_exceptions=False)


def bearer(sub, **extra):
    return {"Authorization": f"Bearer {create_access_token({'sub': sub, **extra})}"}


# 1-2: removed endpoints -----------------------------------------------------------------------------

@pytest.mark.parametrize("path", ["/api/v1/system/token", "/api/v1/system/test-error"])
def test_removed_debug_endpoints_return_404(client, path):
    assert client.get(path).status_code == 404


def test_removed_endpoints_are_absent_from_production_app():
    from main import app as production_app
    plain = TestClient(production_app, raise_server_exceptions=False)  # no context manager: lifespan never runs
    for path in ("/api/v1/system/token", "/api/v1/system/test-error", "/system/token", "/system/test-error"):
        assert plain.get(path).status_code == 404, path
    assert plain.get("/health").status_code == 200
    assert plain.get("/api/v1/system/health/database").status_code != 404  # still routed
    assert plain.post("/api/v1/auth/login", json={}).status_code != 404  # login route still present (no DB in tests)
    assert not hasattr(system_module, "generate_test_token") and not hasattr(system_module, "test_error")


# 3-6: JWT validation ---------------------------------------------------------------------------------

def test_valid_token_authenticates(client):
    response = client.get("/api/v1/system/protected", headers=bearer(USER_ID))
    assert response.status_code == 200 and response.json()["authenticated"] is True


@pytest.mark.parametrize("sub", ["admin", "not-an-object-id", "", str(ObjectId())])
def test_invalid_or_unknown_subjects_are_rejected_safely(client, sub):
    response = client.get("/api/v1/system/protected", headers=bearer(sub, role="super_admin"))
    assert response.status_code in {401, 404}
    assert "synthetic-hash" not in response.text


def test_missing_wrong_key_expired_and_none_alg_tokens_are_rejected(client):
    assert client.get("/api/v1/system/protected").status_code == 401
    forged = jwt.encode({"sub": ADMIN_ID, "role": "super_admin"}, "attacker-guess", algorithm="HS256")
    expired = create_access_token({"sub": USER_ID}, expires_delta=timedelta(seconds=-5))
    unsigned = jwt.encode({"sub": ADMIN_ID}, "", algorithm="HS256").rsplit(".", 1)[0] + "."
    for token in (forged, expired, unsigned, "garbage"):
        response = client.get("/api/v1/system/protected", headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == 401, token


# 6-7: role boundaries come from the database, not the token -------------------------------------------

def test_role_claim_in_token_does_not_grant_admin(client):
    response = client.get("/api/v1/user-management/roles", headers=bearer(USER_ID, role="super_admin"))
    assert response.status_code == 403


def test_unauthenticated_admin_route_is_rejected(client):
    assert client.get("/api/v1/user-management/roles").status_code == 401


# 8: health --------------------------------------------------------------------------------------------

def test_database_health_still_available(client, monkeypatch):
    class Admin:
        async def command(self, name):
            assert name == "ping"
            return {"ok": 1}

    class Client:
        admin = Admin()
    monkeypatch.setattr(system_module.MongoDB, "client", Client())
    response = client.get("/api/v1/system/health/database")
    assert response.status_code == 200 and response.json()["data"] == {"database": "healthy"}


# 10: production execution gates ------------------------------------------------------------------------

def test_production_disables_host_python_execution(monkeypatch):
    import asyncio
    from app.modules.execution.kernel_manager import KernelManager
    from app.modules.learning.grading import python_grading_capability
    monkeypatch.setattr(settings, "environment", "production")
    assert python_grading_capability()["grading_available"] is False
    with pytest.raises(Exception) as caught:
        asyncio.run(KernelManager().start_kernel("synthetic-notebook"))
    assert type(caught.value).__name__ == "HostExecutionDisabled"
