from datetime import UTC, datetime

from app.core.database.mongodb import get_sync_database


def save_model(owner_id, filename, artifact):
    if not owner_id:
        raise ValueError("AutoML model metadata requires an owner")
    now = datetime.now(UTC)
    get_sync_database().automl_models.update_one(
        {"owner_id": owner_id, "filename": filename},
        {"$set": {"model_name": str(artifact.model_name), "task": str(artifact.task),
                  "updated_at": now},
         "$setOnInsert": {"owner_id": owner_id, "filename": filename, "created_at": now}},
        upsert=True)


def list_models(owner_id):
    if not owner_id:
        raise ValueError("AutoML model metadata requires an owner")
    return [row["filename"] for row in get_sync_database().automl_models.find(
        {"owner_id": owner_id}, {"filename": 1}).sort("created_at", -1)]


def owns_model(owner_id, filename) -> bool:
    """True only when the ownership record exists; checked before any artifact is deserialised."""
    if not owner_id or not filename:
        return False
    return get_sync_database().automl_models.find_one(
        {"owner_id": str(owner_id), "filename": str(filename)}) is not None


def delete_model(owner_id, filename):
    get_sync_database().automl_models.delete_one({"owner_id": owner_id, "filename": filename})
