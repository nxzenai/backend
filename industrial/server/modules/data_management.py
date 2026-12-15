"""Super Admin Data Management: register test runs, preview and reset their operational data.

Scope is decided by attribution, never by guessing (see shared.storage.test_runs): a reset deletes
the documents stamped with the selected ``test_run_id`` (or with any test run, for "all test
data") in the selected products' operational collections. Deleting those documents also removes
their duplicate/idempotency state (SHA-256 fingerprints, ingestion batches, idempotency and
correlation keys, unique identifiers), because that state lives in documents the run created.

Never touched: platform collections (users, grants, organizations, invitations, sessions, audit),
counters, indexes, collections, and each product's audit, security events and local identity.

All routes require the Industrial role super_admin; writes also need the CSRF token and a trusted
origin. A reset is one MongoDB transaction (all products in scope, their transaction locks and
the audit entry), so it applies completely or not at all; it is refused when the scope contains
writes whose ownership cannot be established. Running the same reset twice deletes 0 records.
"""
from __future__ import annotations

import json
import re
import time
import uuid

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from pymongo.errors import DuplicateKeyError

import portal
from industrial.server.core.security import trusted_origin
from shared.storage import Store, get_database, test_runs

router = APIRouter(tags=["data-management"])

PRODUCTS = [
    ("docflow", "DocFlow"), ("copilot", "Industrial Copilot"), ("inventory", "InventoryIQ"),
    ("quality", "QualityVision"), ("maintenance", "Predictive Maintenance"), ("energy", "Energy Intelligence"),
]
KEYS = [k for k, _ in PRODUCTS]
CONFIRM_ALL = "RESET ALL TEST DATA"
CORRELATION = re.compile(r"^[A-Za-z0-9._:-]{8,80}$")
_platform = Store("industrial")


def _admin(req: Request, write: bool = False) -> dict:
    s = portal._require(req, ("super_admin",))
    if write:
        portal._csrf(req, s)
        if not trusted_origin(req, req.app.state.settings.cors_origins):
            raise HTTPException(403, "Invalid request origin")
    return s


def _keys(product: str | None) -> list[str]:
    if product in (None, "", "all"):
        return list(KEYS)
    if product not in KEYS:
        raise HTTPException(422, "Unknown product")
    return [product]


def _run(value: str | None) -> str | None:
    if value in (None, ""):
        return None
    if not test_runs.RUN_ID.match(value):
        raise HTTPException(422, "Invalid test run id (A-Z, 0-9, '.', '_', '-'; 3-80 characters)")
    return value


def _query(run: str | None) -> dict:
    return {test_runs.FIELD: run} if run else {test_runs.FIELD: {"$exists": True}}


def _blockers(db, run: str | None, keys: list[str], session=None) -> tuple[int, list[dict]]:
    query = {"product": {"$in": keys}, **({"run": run} if run else {})}
    total = db[test_runs.TOUCHES].count_documents(query, session=session)
    sample = list(db[test_runs.TOUCHES].find(query, {"_id": 0}, session=session).limit(20)) if total else []
    return total, sample


def _plan(db, run: str | None, keys: list[str]) -> dict:
    query = _query(run)
    collections = {}
    for name in test_runs.operational_collections(db, keys):
        count = db[name].count_documents(query)
        if count:
            collections[name] = count
    products = {k: {"label": label, "records": sum(n for c, n in collections.items() if c.startswith(k + "_")),
                    "collections": {c: n for c, n in collections.items() if c.startswith(k + "_")}}
                for k, label in PRODUCTS if k in keys}
    blocked, sample = _blockers(db, run, keys)
    return {
        "test_run_id": run, "scope": "all test data" if run is None else "test run", "products": products,
        "total": sum(collections.values()), "blocked": blocked, "blockers": sample,
        "confirmation": f"DELETE {run}" if run else CONFIRM_ALL,
        "protected": ["users, roles, product grants, organizations, invitations, sessions (industrial_*)",
                      "NxZenAI identities (ai_studio_db)", "audit and security-event history",
                      "product local identities", "counters, indexes and collections"],
    }


def _audit(actor: str, event: str, detail: dict, session=None) -> None:
    _platform.insert("audit", {"actor": actor, "event": event, "target": json.dumps(detail, sort_keys=True)[:4000],
                               "created": int(time.time())}, session=session)


def _owned(db, run: str, session=None) -> int:
    return sum(db[name].count_documents({test_runs.FIELD: run}, session=session)
               for name in test_runs.operational_collections(db, KEYS))


def _status(meta: dict, total: int, blocked: int) -> str:
    """Display status. Stored status is only open|archived, so a reset run stays usable for re-import."""
    if not meta:
        return "unregistered"
    if meta.get("status") == "archived":
        return "archived"
    if blocked:
        return "blocked"
    if meta.get("reset_count") and not total:
        return "reset"
    return "open"


@router.get("/admin/data-management/test-runs")
def list_runs(req: Request, include_archived: bool = False):
    _admin(req)
    db = get_database()
    counts: dict[str, dict[str, int]] = {}
    for name in test_runs.operational_collections(db, KEYS):
        product = name.split("_", 1)[0]
        for row in db[name].aggregate([{"$match": {test_runs.FIELD: {"$exists": True}}},
                                       {"$group": {"_id": f"${test_runs.FIELD}", "n": {"$sum": 1}}}]):
            per = counts.setdefault(row["_id"], {k: 0 for k in KEYS})
            per[product] += row["n"]
    registered = {r["_id"]: r for r in db[test_runs.RUNS].find({})}
    runs, archived = [], 0
    for run_id in sorted(set(registered) | set(counts)):
        meta = registered.get(run_id, {})
        per = counts.get(run_id, {k: 0 for k in KEYS})
        total = sum(per.values())
        blocked, _ = _blockers(db, run_id, KEYS)
        status = _status(meta, total, blocked)
        if status == "archived" and not total:  # an archived run that somehow owns records is never hidden
            archived += 1
            if not include_archived:
                continue
        runs.append({"test_run_id": run_id, "description": meta.get("description", ""), "status": status,
                     "created": meta.get("created"), "created_by": meta.get("created_by"), "last_reset_at": meta.get("last_reset_at"),
                     "reset_count": meta.get("reset_count", 0), "archived_at": meta.get("archived_at"),
                     "records": per, "total": total, "blocked": blocked,
                     "archivable": status not in ("archived", "unregistered") and total == 0})
    return {"products": [{"key": k, "label": label} for k, label in PRODUCTS], "runs": runs, "archived": archived}


class RunInput(BaseModel):
    test_run_id: str = Field(min_length=3, max_length=80)
    description: str = Field(default="", max_length=300)


@router.post("/admin/data-management/test-runs")
def create_run(data: RunInput, req: Request):
    s = _admin(req, write=True)
    run = _run(data.test_run_id)
    db = get_database()
    try:
        db[test_runs.RUNS].insert_one({"_id": run, "description": data.description.strip(), "status": "open",
                                       "created": int(time.time()), "created_by": s["email"],
                                       "organization": s["organization_id"], "reset_count": 0})
    except DuplicateKeyError:
        raise HTTPException(409, "Test run already exists")
    test_runs.invalidate_cache()
    _audit(s["email"], "test_run.created", {"test_run_id": run, "organization": s["organization_id"]})
    return {"test_run_id": run, "status": "open"}


@router.get("/admin/data-management/preview")
def preview(req: Request, test_run_id: str | None = None, product: str | None = None):
    """What a reset would delete. Read-only."""
    _admin(req)
    return _plan(get_database(), _run(test_run_id), _keys(product))


class ResetInput(BaseModel):
    test_run_id: str | None = None
    product: str | None = "all"
    confirmation: str = Field(min_length=1, max_length=120)
    correlation_id: str | None = None


@router.post("/admin/data-management/reset")
def reset(data: ResetInput, req: Request):
    s = _admin(req, write=True)
    run, keys = _run(data.test_run_id), _keys(data.product)
    expected = f"DELETE {run}" if run else CONFIRM_ALL
    if data.confirmation != expected:
        raise HTTPException(422, f"Type exactly: {expected}")
    correlation = data.correlation_id or f"reset-{uuid.uuid4()}"
    if not CORRELATION.match(correlation):
        raise HTTPException(422, "Invalid correlation id")
    detail = {"test_run_id": run or "ALL", "products": keys, "organization": s["organization_id"],
              "correlation_id": correlation}
    db = get_database()
    blocked, sample = _blockers(db, run, keys)
    if blocked:
        _audit(s["email"], "data_reset.refused", {**detail, "result": "refused", "blocked_writes": blocked})
        return JSONResponse({"detail": "Reset refused: the scope contains writes whose ownership cannot be established "
                                       "(records not owned by the test run were modified, or test-run records were modified "
                                       "outside it). Nothing was deleted.", "blocked": blocked, "blockers": sample,
                             "correlation_id": correlation}, status_code=409)
    query = _query(run)
    names = test_runs.operational_collections(db, keys)

    def work(session):
        for key in keys:  # serialize with the products' own transactions
            db["counters"].update_one({"_id": f"{key}:transaction_lock"}, {"$inc": {"seq": 1}}, upsert=True, session=session)
        if _blockers(db, run, keys, session)[0]:
            raise RuntimeError("ownership changed during reset")
        deleted = {}
        for name in names:
            count = db[name].delete_many(query, session=session).deleted_count
            if count:
                deleted[name] = count
        if run:
            db[test_runs.RUNS].update_one({"_id": run}, {"$set": {"last_reset_at": int(time.time()), "last_reset_by": s["email"]},
                                                         "$inc": {"reset_count": 1}}, session=session)
        _audit(s["email"], "data_reset.succeeded", {**detail, "result": "success", "deleted": deleted,
                                                     "total": sum(deleted.values())}, session)
        return deleted

    try:
        with db.client.start_session() as session:
            deleted = session.with_transaction(work)
    except Exception as exc:
        _audit(s["email"], "data_reset.failed", {**detail, "result": "failure", "error": type(exc).__name__})
        raise HTTPException(500, "Reset failed and was rolled back; no records were deleted")
    return {"status": "reset", "test_run_id": run, "products": keys, "correlation_id": correlation,
            "deleted": deleted, "total": sum(deleted.values())}


class ArchiveInput(BaseModel):
    test_run_id: str = Field(min_length=3, max_length=80)
    correlation_id: str | None = None


@router.post("/admin/data-management/archive")
def archive(data: ArchiveInput, req: Request):
    """Mark a registered run archived. Only its registry entry changes; nothing is deleted.
    Allowed only while the run owns 0 operational records (a run that was reset qualifies unless the
    data was imported again). Archived runs are refused by the product gateway, so they stay empty."""
    s = _admin(req, write=True)
    run = _run(data.test_run_id)
    correlation = data.correlation_id or f"archive-{uuid.uuid4()}"
    if not CORRELATION.match(correlation):
        raise HTTPException(422, "Invalid correlation id")
    db = get_database()
    meta = db[test_runs.RUNS].find_one({"_id": run})
    if not meta:
        raise HTTPException(404, "Test run is not registered")
    if meta.get("status") == "archived":
        return {"status": "archived", "test_run_id": run, "correlation_id": correlation, "changed": False}

    def work(session):
        for key in KEYS:  # serialize with in-flight product transactions, as reset does
            db["counters"].update_one({"_id": f"{key}:transaction_lock"}, {"$inc": {"seq": 1}}, upsert=True, session=session)
        owned = _owned(db, run, session)
        if owned:
            return owned
        now = int(time.time())
        db[test_runs.RUNS].update_one({"_id": run}, {"$set": {"status": "archived", "archived_at": now, "archived_by": s["email"],
                                                              "previous_status": meta.get("status", "open")}}, session=session)
        _audit(s["email"], "test_run.archived", {"test_run_id": run, "organization": s["organization_id"],
                                                 "correlation_id": correlation, "archived_at": now, "result": "success"}, session)
        return 0

    with db.client.start_session() as session:
        owned = session.with_transaction(work)
    if owned:
        _audit(s["email"], "test_run.archive_refused", {"test_run_id": run, "organization": s["organization_id"],
                                                        "correlation_id": correlation, "owned_records": owned, "result": "refused"})
        return JSONResponse({"detail": f"Archive refused: the run still owns {owned} record(s). Reset it first.",
                             "owned": owned, "correlation_id": correlation}, status_code=409)
    test_runs.invalidate_cache()
    return {"status": "archived", "test_run_id": run, "correlation_id": correlation, "changed": True}
