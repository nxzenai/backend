"""Follow-up containment: registration privileges, AutoML inspect/preview authentication and limits,
removal of the server-path training route. Mocked database and services only."""
import asyncio
import io
import os

os.environ["DEBUG"] = "false"

import pytest
from bson import ObjectId
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pymongo.errors import DuplicateKeyError

from app.core.config.settings import settings
from app.core.database import get_database
from app.core.exceptions.custom import AIStudioException
from app.core.exceptions.handlers import register_exception_handlers
from app.core.security.jwt import create_access_token, decode_access_token
from app.core.security.password import hash_password
from app.modules.auth import service as auth_service_module
from app.modules.auth.access_control import ensure_account_active
from app.modules.auth.models import UserModel
from app.modules.auth.schemas import LoginRequest, RegisterRequest
from app.modules.auth.service import AuthService
from app.modules.automl import router as automl_router_module
from app.modules.automl.router import get_automl_service  # the dependency the routes actually use

SIGNING = "synthetic-test-signing-key-not-production-0123456789"


# --- C1: self-registration never grants privileges ------------------------------------------------

class Repo:
    def __init__(self, existing=None, race=False):
        self.existing, self.race, self.created = existing, race, []

    async def get_by_email(self, email):
        return self.existing if self.existing and self.existing.email == email else None

    async def create_user(self, user):
        if self.race:
            raise DuplicateKeyError("duplicate")
        user.id = str(ObjectId())
        self.created.append(user)
        return user

    async def update_last_login(self, user_id):
        return False


@pytest.fixture
def auth(monkeypatch):
    monkeypatch.setattr(settings, "secret_key", SIGNING)
    sent = []
    monkeypatch.setattr(auth_service_module, "send_access_request_admin", lambda *args: sent.append(args))

    async def no_audit(*args, **kwargs):
        return None
    monkeypatch.setattr(auth_service_module, "log_event", no_audit)

    def make(repo):
        service = AuthService.__new__(AuthService)
        service.repository = repo
        return service
    return make, sent


def register(service, email, **extra):
    request = RegisterRequest(email=email, username="synthetic", full_name="Synthetic User", password="Synthetic-pass-1", **extra)
    return asyncio.run(service.register(request))


@pytest.mark.parametrize("email", ["admin@nxzenai.com", "founder@nxzenai.com", "ADMIN@NXZENAI.COM", "student@example.edu"])
def test_registration_is_always_a_pending_regular_user(auth, email):
    make, sent = auth
    repo = Repo()
    user = register(make(repo), email)
    assert (user.role, user.account_status, user.is_active, user.is_verified) == ("user", "pending_approval", False, False)
    assert len(sent) == 1  # administrators are notified of every access request


def test_role_fields_in_registration_payload_are_ignored(auth):
    make, _ = auth
    user = register(make(Repo()), "someone@example.com", role="super_admin", account_status="active", is_active=True)
    assert user.role == "user" and user.account_status == "pending_approval" and user.is_active is False


def test_pending_registration_cannot_sign_in(auth):
    make, _ = auth
    user = register(make(Repo()), "admin@nxzenai.com")
    with pytest.raises(AIStudioException) as caught:
        ensure_account_active(user)
    assert caught.value.status_code == 403


@pytest.mark.parametrize("race", [False, True])
def test_duplicate_registration_is_rejected_and_existing_account_untouched(auth, race):
    make, _ = auth
    existing = UserModel(id=str(ObjectId()), email="admin@nxzenai.com", username="admin", full_name="Admin",
                         hashed_password="unchanged", role="super_admin", account_status="active", is_active=True)
    repo = Repo(existing=None if race else existing, race=race)
    with pytest.raises(AIStudioException) as caught:
        register(make(repo), "admin@nxzenai.com")
    assert caught.value.status_code == 409 and repo.created == []
    assert existing.role == "super_admin" and existing.hashed_password == "unchanged"


def test_existing_super_admin_still_signs_in_with_database_role(auth):
    make, _ = auth
    admin = UserModel(id=str(ObjectId()), email="admin@nxzenai.com", username="admin", full_name="Admin",
                      hashed_password=hash_password("Synthetic-pass-1"), role="super_admin",
                      account_status="active", is_active=True, is_verified=True)
    token = asyncio.run(make(Repo(existing=admin)).login(LoginRequest(email=admin.email, password="Synthetic-pass-1")))
    claims = decode_access_token(token.access_token)
    assert claims["sub"] == admin.id and claims["role"] == "super_admin"


# --- H1 / H2: AutoML inspect, preview and removed server-path training ----------------------------

class AutoMLStub:
    def dataset_information(self, dataframe):
        return {"rows": len(dataframe), "columns": list(dataframe.columns)}

    def preview_dataset(self, dataframe, rows):
        return dataframe.head(rows)


def user_doc(user_id, **fields):
    return {"_id": ObjectId(user_id), "email": "u@example.com", "username": "u", "full_name": "U",
            "hashed_password": "synthetic", "role": "user", "is_active": True, "is_verified": True,
            "account_status": "active", **fields}


class Users:
    def __init__(self, docs):
        self.docs = {d["_id"]: d for d in docs}

    async def find_one(self, query, *args, **kwargs):
        found = self.docs.get(query.get("_id"))
        return dict(found) if found else None


class Database:
    def __init__(self, docs):
        self.users = Users(docs)

    def __getattr__(self, name):
        return Users([])

    def __getitem__(self, name):
        return getattr(self, name)


ALLOWED, DENIED = str(ObjectId()), str(ObjectId())


@pytest.fixture
def automl(monkeypatch):
    monkeypatch.setattr(settings, "secret_key", SIGNING)
    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(automl_router_module.router, prefix="/api/v1")
    database = Database([user_doc(ALLOWED), user_doc(DENIED, denied_modules=["automl"])])
    app.dependency_overrides[get_database] = lambda: database
    app.dependency_overrides[get_automl_service] = lambda: AutoMLStub()
    return TestClient(app, raise_server_exceptions=False)


def csv(size=None):
    body = b"a,b\n1,2\n3,4\n"
    if size:
        body += b"5,6\n" * (size // 4)
    return {"file": ("synthetic.csv", io.BytesIO(body), "text/csv")}


def auth_header(user_id):
    return {"Authorization": f"Bearer {create_access_token({'sub': user_id})}"}


@pytest.mark.parametrize("path", ["/api/v1/automl/inspect", "/api/v1/automl/preview"])
def test_inspect_and_preview_require_authentication(automl, path):
    response = automl.post(path, files=csv())
    assert response.status_code == 401


@pytest.mark.parametrize("path", ["/api/v1/automl/inspect", "/api/v1/automl/preview"])
def test_inspect_and_preview_require_automl_module(automl, path):
    response = automl.post(path, files=csv(), headers=auth_header(DENIED))
    assert response.status_code == 403


def test_authorized_inspect_and_preview_still_work(automl):
    inspect = automl.post("/api/v1/automl/inspect", files=csv(), headers=auth_header(ALLOWED))
    assert inspect.status_code == 200 and inspect.json()["rows"] == 2
    preview = automl.post("/api/v1/automl/preview", files=csv(), data={"rows": "1"}, headers=auth_header(ALLOWED))
    assert preview.status_code == 200
    too_many = automl.post("/api/v1/automl/preview", files=csv(), data={"rows": "101"}, headers=auth_header(ALLOWED))
    assert too_many.status_code == 400


@pytest.mark.parametrize("path", ["/api/v1/automl/inspect", "/api/v1/automl/preview"])
def test_oversized_uploads_are_rejected_before_parsing(automl, monkeypatch, path):
    monkeypatch.setattr(settings, "ai_training_max_upload_bytes", 64)
    parsed = []
    original = automl_router_module.dataframe_from_upload

    async def spy(upload):
        parsed.append(1)
        return await original(upload)
    monkeypatch.setattr(automl_router_module, "dataframe_from_upload", spy)
    response = automl.post(path, files=csv(size=4096), headers=auth_header(ALLOWED))
    assert response.status_code == 413 and parsed == []


def test_server_path_training_route_is_removed(automl):
    response = automl.post("/api/v1/automl/train/file", params={"filepath": "/etc/hosts"}, headers=auth_header(ALLOWED))
    assert response.status_code in {404, 405}
    assert not hasattr(automl_router_module, "train_from_file")
    assert not hasattr(automl_router_module, "file_dataset_identity")
    paths = {route.path for route in automl_router_module.router.routes}
    assert "/automl/train" in paths or "/train" in paths  # upload training route preserved


@pytest.mark.parametrize("path,data", [
    ("/api/v1/automl/train", {"target_column": "b"}),
    ("/api/v1/automl/predict", {"model_filename": "synthetic.pkl"}),
])
def test_training_and_prediction_uploads_are_bounded(automl, monkeypatch, path, data):
    monkeypatch.setattr(settings, "ai_training_max_upload_bytes", 64)
    parsed = []

    async def spy(upload):
        parsed.append(1)
        raise AssertionError("must not parse an oversized upload")
    monkeypatch.setattr(automl_router_module, "dataframe_from_upload", spy)
    response = automl.post(path, files=csv(size=4096), data=data, headers=auth_header(ALLOWED))
    assert response.status_code == 413 and parsed == []


def test_protected_endpoint_never_returns_password_hash(monkeypatch):
    from app.modules.system.api import router as system_module
    monkeypatch.setattr(settings, "secret_key", SIGNING)
    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(system_module.router, prefix="/api/v1")
    app.dependency_overrides[get_database] = lambda: Database([user_doc(ALLOWED)])
    response = TestClient(app).get("/api/v1/system/protected", headers=auth_header(ALLOWED))
    assert response.status_code == 200
    assert set(response.json()["user"]) == {"id", "email", "role"} and "hashed_password" not in response.text
