"""Model ownership is verified from metadata BEFORE any AutoML artifact is deserialised. Mocked store."""
import os

os.environ["DEBUG"] = "false"

import pytest

from app.modules.automl import mongo_metadata
from app.modules.automl.exceptions import ModelArtifactError, ModelNotFoundError
from app.modules.automl.service import AutoMLService


@pytest.fixture
def service(tmp_path, monkeypatch):
    svc = AutoMLService()
    svc.model_directory = tmp_path
    (tmp_path / "victim-model.pkl").write_bytes(b"synthetic-not-a-real-pickle")
    loads = []
    monkeypatch.setattr(svc.trainer, "load_model", lambda path: loads.append(path.name) or object())
    return svc, loads


def test_non_owner_never_triggers_deserialisation(service, monkeypatch):
    svc, loads = service
    monkeypatch.setattr(mongo_metadata, "owns_model", lambda owner, name: False)
    with pytest.raises(ModelNotFoundError):
        svc.load_owned_artifact("victim-model.pkl", "attacker-id")
    assert loads == []


@pytest.mark.parametrize("owner", ["", None])
def test_missing_owner_never_triggers_deserialisation(service, monkeypatch, owner):
    svc, loads = service
    monkeypatch.setattr(mongo_metadata, "owns_model", lambda o, n: pytest.fail("store must not be queried"))
    with pytest.raises(ModelNotFoundError):
        svc.load_owned_artifact("victim-model.pkl", owner)
    assert loads == []


@pytest.mark.parametrize("name", ["../victim-model.pkl", "/etc/passwd", "model.joblib"])
def test_invalid_filenames_rejected_before_lookup_and_load(service, monkeypatch, name):
    svc, loads = service
    monkeypatch.setattr(mongo_metadata, "owns_model", lambda o, n: pytest.fail("store must not be queried"))
    with pytest.raises(ValueError):
        svc.load_owned_artifact(name, "owner-id")
    assert loads == []


def test_owner_loads_and_embedded_owner_is_still_checked(service, monkeypatch):
    svc, loads = service
    monkeypatch.setattr(mongo_metadata, "owns_model", lambda owner, name: owner == "owner-id")
    with pytest.raises(ModelArtifactError):  # synthetic object is not a ModelArtifact; proves load ran after the check
        svc.load_owned_artifact("victim-model.pkl", "owner-id")
    assert loads == ["victim-model.pkl"]


def test_owns_model_queries_exact_owner_and_filename(monkeypatch):
    seen = {}

    class Collection:
        def find_one(self, query, projection=None):
            seen.update(query)
            return {"_id": 1}

    class Db:
        automl_models = Collection()
    monkeypatch.setattr(mongo_metadata, "get_sync_database", lambda: Db())
    assert mongo_metadata.owns_model("owner-id", "m.pkl") is True
    assert seen == {"owner_id": "owner-id", "filename": "m.pkl"}
    assert mongo_metadata.owns_model("", "m.pkl") is False
