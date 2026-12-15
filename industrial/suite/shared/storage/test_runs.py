"""Test-run attribution for Industrial Suite operational data (Super Admin Data Reset).

A Super Admin registers a test run (industrial_test_runs). Requests that carry the header
``X-NxZenAI-Test-Run: <id>`` are dispatched by the gateway inside ``active(<id>)``; every document
a product inserts into one of its operational collections during that request is stamped with
``test_run_id``. Reset later deletes exactly those documents and nothing else.

Ownership is recorded, never guessed:

* inside a run, a write that modifies or deletes documents the run does not own, or an upsert
  that cannot be attributed, is recorded in ``industrial_test_run_touches`` (kind
  ``foreign_write`` / ``untrackable_write``);
* outside any run, a write that modifies or deletes documents owned by a run is recorded too
  (kind ``untagged_write``), because it may have created untagged child records.

A reset whose scope has such records is refused (see industrial.server.admin.data_management).

Protected collections are never wrapped, tagged or reset: platform collections (``industrial_*``),
``counters`` and each product's ``audit``, ``security_events``, ``local_users`` and
``local_sessions``. With no test run registered the wrapper is not used at all, so normal
operation is unchanged.
"""
from __future__ import annotations

import contextvars
import re
import threading
import time
from typing import Any

from pymongo.collection import Collection
from pymongo.operations import DeleteMany, DeleteOne, InsertOne, ReplaceOne, UpdateMany, UpdateOne

FIELD = "test_run_id"
HEADER = "x-nxzenai-test-run"
RUNS = "industrial_test_runs"
TOUCHES = "industrial_test_run_touches"
PRODUCT_PREFIXES = {
    "docflow": "docflow", "copilot": "copilot", "inventory": "inventory",
    "quality": "quality", "maintenance": "maintenance", "energy": "energy",
}
PROTECTED_TABLES = {"audit", "security_events", "local_users", "local_sessions"}
RUN_ID = re.compile(r"^[A-Z0-9][A-Z0-9._-]{2,79}$")

_current: contextvars.ContextVar[str | None] = contextvars.ContextVar("nxzenai_test_run", default=None)
_runs_cache = {"at": 0.0, "any": False}
_cache_lock = threading.Lock()


def current() -> str | None:
    return _current.get()


class active:
    """Context manager: attribute writes in this context to ``run_id``."""

    def __init__(self, run_id: str | None):
        self.run_id = run_id

    def __enter__(self):
        self._token = _current.set(self.run_id)
        return self

    def __exit__(self, *exc):
        _current.reset(self._token)
        return False


def is_operational(prefix: str, table: str) -> bool:
    return prefix in PRODUCT_PREFIXES and table not in PROTECTED_TABLES


def operational_collections(db, prefixes) -> list[str]:
    names = []
    for name in sorted(db.list_collection_names()):
        prefix, _, table = name.partition("_")
        if prefix in prefixes and table and is_operational(prefix, table):
            names.append(name)
    return names


def invalidate_cache() -> None:
    with _cache_lock:
        _runs_cache["at"] = 0.0


def _any_runs(db) -> bool:
    with _cache_lock:
        if time.monotonic() - _runs_cache["at"] < 10:
            return _runs_cache["any"]
    found = db[RUNS].find_one({}, {"_id": 1}) is not None
    with _cache_lock:
        _runs_cache.update(at=time.monotonic(), any=found)
    return found


def wrap(prefix: str, table: str, collection: Collection):
    """The collection to hand to product code: tracked when test runs exist, raw otherwise."""
    if not is_operational(prefix, table):
        return collection
    if _current.get() is None and not _any_runs(collection.database):
        return collection
    return TrackedCollection(prefix, collection)


class TrackedCollection:
    """A pymongo Collection that attributes inserts to the active test run and records writes
    that cross test-run ownership. Every other attribute is the underlying collection's."""

    def __init__(self, prefix: str, collection: Collection):
        self._prefix = prefix
        self._col = collection

    def __getattr__(self, name):
        return getattr(self._col, name)

    # -- attribution -----------------------------------------------------------------
    def _tag(self, document: dict) -> dict:
        run = _current.get()
        if run is None or not isinstance(document, dict):
            return document
        existing = document.get(FIELD)
        if existing is not None and existing != run:
            raise ValueError("Document already belongs to another test run")
        return {**document, FIELD: run}

    def _tag_upsert(self, update, session) -> Any:
        run = _current.get()
        if run is None:
            return update
        if isinstance(update, dict) and update and all(k.startswith("$") for k in update):
            on_insert = dict(update.get("$setOnInsert") or {})
            on_insert[FIELD] = run
            return {**update, "$setOnInsert": on_insert}
        if isinstance(update, dict):  # replacement document
            return self._tag(dict(update))
        self._touch(run, "untrackable_write", 1, None, session)
        return update

    # -- ownership checks ----------------------------------------------------------------
    def _touch(self, run: str, kind: str, count: int, query, session) -> None:
        record = {"run": run, "product": self._prefix, "collection": self._col.name, "kind": kind,
                  "count": int(count), "filter": repr(query)[:300], "created": int(time.time())}
        self._col.database[TOUCHES].insert_one(record, session=session)

    def _check(self, query, session) -> None:
        if not isinstance(query, dict):
            return
        run = _current.get()
        if run is not None:
            foreign = self._col.count_documents({"$and": [query, {FIELD: {"$ne": run}}]}, session=session)
            if foreign:
                self._touch(run, "foreign_write", foreign, query, session)
        else:
            for owner in self._col.distinct(FIELD, {"$and": [query, {FIELD: {"$exists": True}}]}, session=session):
                count = self._col.count_documents({"$and": [query, {FIELD: owner}]}, session=session)
                self._touch(owner, "untagged_write", count, query, session)

    # -- writes ------------------------------------------------------------------------------
    def insert_one(self, document, *args, **kwargs):
        return self._col.insert_one(self._tag(document), *args, **kwargs)

    def insert_many(self, documents, *args, **kwargs):
        return self._col.insert_many([self._tag(d) for d in documents], *args, **kwargs)

    def update_one(self, filter, update, upsert=False, *args, session=None, **kwargs):
        self._check(filter, session)
        if upsert:
            update = self._tag_upsert(update, session)
        return self._col.update_one(filter, update, upsert, *args, session=session, **kwargs)

    def update_many(self, filter, update, upsert=False, *args, session=None, **kwargs):
        self._check(filter, session)
        if upsert:
            update = self._tag_upsert(update, session)
        return self._col.update_many(filter, update, upsert, *args, session=session, **kwargs)

    def replace_one(self, filter, replacement, upsert=False, *args, session=None, **kwargs):
        self._check(filter, session)
        if _current.get() is not None:
            replacement = self._tag(dict(replacement))
        return self._col.replace_one(filter, replacement, upsert, *args, session=session, **kwargs)

    def delete_one(self, filter, *args, session=None, **kwargs):
        self._check(filter, session)
        return self._col.delete_one(filter, *args, session=session, **kwargs)

    def delete_many(self, filter, *args, session=None, **kwargs):
        self._check(filter, session)
        return self._col.delete_many(filter, *args, session=session, **kwargs)

    def find_one_and_update(self, filter, update, *args, session=None, upsert=False, **kwargs):
        self._check(filter, session)
        if upsert:
            update = self._tag_upsert(update, session)
        return self._col.find_one_and_update(filter, update, *args, session=session, upsert=upsert, **kwargs)

    def find_one_and_replace(self, filter, replacement, *args, session=None, **kwargs):
        self._check(filter, session)
        if _current.get() is not None:
            replacement = self._tag(dict(replacement))
        return self._col.find_one_and_replace(filter, replacement, *args, session=session, **kwargs)

    def find_one_and_delete(self, filter, *args, session=None, **kwargs):
        self._check(filter, session)
        return self._col.find_one_and_delete(filter, *args, session=session, **kwargs)

    def bulk_write(self, requests, *args, session=None, **kwargs):
        for op in requests:
            if isinstance(op, InsertOne):
                op._doc = self._tag(op._doc)
            elif isinstance(op, (UpdateOne, UpdateMany, ReplaceOne)):
                self._check(op._filter, session)
                if op._upsert:
                    op._doc = self._tag_upsert(op._doc, session)
            elif isinstance(op, (DeleteOne, DeleteMany)):
                self._check(op._filter, session)
            else:
                run = _current.get()
                if run is not None:
                    self._touch(run, "untrackable_write", 1, type(op).__name__, session)
        return self._col.bulk_write(requests, *args, session=session, **kwargs)
