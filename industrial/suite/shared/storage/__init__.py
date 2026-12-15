"""MongoDB persistence for the Industrial Suite.

All suite data lives in one database, INDUSTRIAL_DB (default "industrial_suite"), on the
cluster named by MONGODB_URI. The connection string is read from the environment, or from
the dotenv file named by NXZENAI_MONGODB_ENV_FILE (for example the existing NxZenAI backend
.env), so the secret is never copied into this repository.

Conventions, chosen so the application code above this layer keeps the shapes it had with
SQLite:

* One collection per former SQLite table, prefixed per product (industrial_* for the
  platform, docflow_*, copilot_*, inventory_*, quality_*, maintenance_*, energy_*).
* Integer primary keys are kept as the application-level `id` and also used as `_id`;
  text primary keys (tokens, organization ids) are used as `_id`. Documents are returned
  without `_id`, as plain dicts keyed like SQLite rows.
* New integer ids come from the `counters` collection (one sequence per collection,
  `_id` = collection name), seeded from the highest existing id.
* SQLite UNIQUE constraints are MongoDB unique indexes.
* BEGIN IMMEDIATE blocks are MongoDB transactions that first write the product's lock
  document (`counters` `_id` = "<prefix>:transaction_lock"). SQLite allowed one writer per
  database file; MongoDB transactions are snapshot-isolated and only conflict when they
  write the same document. Writing one shared lock document first makes concurrent
  transactions of the same product conflict and retry, so they run one after another and
  every check-then-write (negative stock, maker-checker, append-only readings) keeps the
  guarantee it had under SQLite.
* Timestamps keep their SQLite representation (text "YYYY-MM-DD HH:MM:SS" in UTC, or
  integer epoch seconds where the table used integers).
"""
from __future__ import annotations

import datetime
import os
import re
import threading
from pathlib import Path
from typing import Any, Callable, Iterable

from fastapi import HTTPException
from pymongo import ASCENDING, DESCENDING, MongoClient, ReturnDocument
from pymongo.client_session import ClientSession
from pymongo.collection import Collection
from pymongo.database import Database
from pymongo.errors import DuplicateKeyError  # re-exported for callers
from pymongo.read_concern import ReadConcern
from pymongo.write_concern import WriteConcern

__all__ = [
    "ASCENDING", "DESCENDING", "DuplicateKeyError", "StorageUnavailable", "Store",
    "database_name", "get_database", "mongodb_uri", "now_text", "register_indexes", "set_client",
]

DATABASE_ENV = "INDUSTRIAL_DB"
DEFAULT_DATABASE = "industrial_suite"
COUNTERS = "counters"
# The suite may only ever write to its own database (or a disposable test database).
_ALLOWED_DATABASE = re.compile(r"^industrial_suite(_(test|demo)_[a-z0-9_]{1,40})?$")

_client_override = None
_default_client = None
_default_uri = None
_index_builders: dict[str, Callable[[Database], None]] = {}
_indexes_built: set[tuple[int, str, str]] = set()
_locks_ready: set[tuple[int, str, str]] = set()
_lock = threading.RLock()


class StorageUnavailable(HTTPException):
    def __init__(self) -> None:
        super().__init__(503, "Industrial Suite storage is not available yet; retry shortly")


def _read_dotenv_value(path: Path, key: str) -> str | None:
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        line = line.strip()
        if line.startswith("export "):
            line = line[7:].lstrip()
        if line.startswith(key + "="):
            return line.split("=", 1)[1].strip().strip('"').strip("'") or None
    return None


def mongodb_uri() -> str | None:
    """MONGODB_URI from the environment, else from NXZENAI_MONGODB_ENV_FILE. Never logged."""
    uri = os.environ.get("MONGODB_URI", "").strip()
    if uri:
        return uri
    env_file = os.environ.get("NXZENAI_MONGODB_ENV_FILE", "").strip()
    return _read_dotenv_value(Path(env_file).expanduser(), "MONGODB_URI") if env_file else None


def database_name() -> str:
    name = os.environ.get(DATABASE_ENV, "").strip() or DEFAULT_DATABASE
    if not _ALLOWED_DATABASE.match(name):
        raise RuntimeError(
            f"{DATABASE_ENV}={name!r} is not allowed: the Industrial Suite writes only to "
            f"'{DEFAULT_DATABASE}' (or a disposable 'industrial_suite_test_*' / 'industrial_suite_demo_*' database)")
    return name


def _new_client(uri: str) -> MongoClient:
    options: dict[str, Any] = {
        "appname": "nxzenai-industrial-suite",
        "serverSelectionTimeoutMS": int(os.environ.get("NXZENAI_MONGODB_TIMEOUT_MS", "15000")),
        "w": "majority",
        "journal": True,
        "readPreference": "primary",
        "tz_aware": False,
    }
    lowered = uri.lower()
    if lowered.startswith("mongodb+srv://") or "tls=true" in lowered or "ssl=true" in lowered:
        # Python.org builds on macOS ship without a CA bundle; verify against certifi's.
        import certifi
        options["tlsCAFile"] = certifi.where()
    return MongoClient(uri, **options)


def set_client(client) -> None:
    """Use a specific PyMongo client (migration CLI and tests). None restores the default."""
    global _client_override
    with _lock:
        _client_override = client
        _indexes_built.clear()
        _locks_ready.clear()


def _client() -> MongoClient:
    global _default_client, _default_uri
    if _client_override is not None:
        return _client_override
    with _lock:
        uri = mongodb_uri()
        if not uri:
            raise StorageUnavailable()
        if _default_client is None or uri != _default_uri:
            if _default_client is not None:
                _default_client.close()
            _default_client, _default_uri = _new_client(uri), uri
        return _default_client


def close_client() -> None:
    global _default_client
    with _lock:
        if _default_client is not None:
            _default_client.close()
        _default_client = None
        _indexes_built.clear()
        _locks_ready.clear()


def register_indexes(name: str, builder: Callable[[Database], None]) -> None:
    """Register setup (indexes, counters, first-run data) that runs once per database on first use."""
    _index_builders[name] = builder


def get_database() -> Database:
    client = _client()
    name = database_name()
    db = client[name]
    key = id(client)
    pending = [b for b in _index_builders if (key, name, b) not in _indexes_built]
    if pending:
        with _lock:
            for builder in pending:
                if (key, name, builder) in _indexes_built:
                    continue
                # Mark first: builders may use the store (and so this function) themselves.
                _indexes_built.add((key, name, builder))
                try:
                    _index_builders[builder](db)
                except Exception:
                    _indexes_built.discard((key, name, builder))
                    raise
    return db


def ping() -> bool:
    try:
        _client().admin.command("ping")
        return True
    except Exception:
        return False


def now_text() -> str:
    """SQLite CURRENT_TIMESTAMP format (UTC)."""
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class Store:
    """Thin repository helper bound to one collection prefix (one former SQLite file)."""

    def __init__(self, prefix: str):
        self.prefix = prefix

    # -- collections -------------------------------------------------------
    @property
    def db(self) -> Database:
        return get_database()

    def col(self, table: str) -> Collection:
        # Operational collections are attributed to the active Super Admin test run (Data Reset);
        # see shared.storage.test_runs. Protected collections and runless operation are unchanged.
        from shared.storage import test_runs

        return test_runs.wrap(self.prefix, table, self.db[f"{self.prefix}_{table}"])

    # -- ids -----------------------------------------------------------------
    def next_id(self, table: str, session: ClientSession | None = None) -> int:
        counter = self.db[COUNTERS].find_one_and_update(
            {"_id": f"{self.prefix}_{table}"},
            {"$inc": {"seq": 1}},
            upsert=True,
            return_document=ReturnDocument.AFTER,
            session=session,
        )
        return int(counter["seq"])

    def seed_counter(self, table: str) -> None:
        """Make the sequence continue after the highest existing id."""
        top = self.col(table).find_one({}, {"id": 1}, sort=[("id", DESCENDING)])
        if top and isinstance(top.get("id"), int):
            self.db[COUNTERS].update_one(
                {"_id": f"{self.prefix}_{table}"}, {"$max": {"seq": top["id"]}}, upsert=True,
            )

    # -- reads -----------------------------------------------------------------
    def one(self, table: str, query: dict, projection: dict | None = None,
            sort: list | None = None, session: ClientSession | None = None) -> dict | None:
        projection = {**(projection or {}), "_id": 0} if projection else {"_id": 0}
        return self.col(table).find_one(query, projection, sort=sort, session=session)

    def all(self, table: str, query: dict | None = None, projection: dict | None = None,
            sort: list | None = None, limit: int = 0, session: ClientSession | None = None) -> list[dict]:
        projection = {**(projection or {}), "_id": 0} if projection else {"_id": 0}
        cursor = self.col(table).find(query or {}, projection, sort=sort, session=session)
        if limit:
            cursor = cursor.limit(limit)
        return list(cursor)

    def count(self, table: str, query: dict | None = None, session: ClientSession | None = None) -> int:
        return self.col(table).count_documents(query or {}, session=session)

    def exists(self, table: str, query: dict, session: ClientSession | None = None) -> bool:
        return self.col(table).find_one(query, {"_id": 1}, session=session) is not None

    # -- writes ----------------------------------------------------------------
    def insert(self, table: str, values: dict, session: ClientSession | None = None, key: Any = None) -> int | None:
        """Insert one row. Integer-id tables get the next id (returned, like lastrowid)."""
        new_id = None
        if key is not None:
            document = {"_id": key, **values}
        elif "id" not in values:
            new_id = self.next_id(table, session)
            # id first, like the INTEGER PRIMARY KEY column of a SELECT * row
            document = {"_id": new_id, "id": new_id, **values}
        else:
            new_id = values["id"]
            document = {"_id": new_id, **values}
        self.col(table).insert_one(document, session=session)
        return new_id

    def reserve_ids(self, table: str, count: int, session: ClientSession | None = None) -> int:
        """Reserve `count` consecutive ids; returns the first."""
        counter = self.db[COUNTERS].find_one_and_update(
            {"_id": f"{self.prefix}_{table}"},
            {"$inc": {"seq": count}},
            upsert=True,
            return_document=ReturnDocument.AFTER,
            session=session,
        )
        return int(counter["seq"]) - count + 1

    def insert_many(self, table: str, rows: list[dict], session: ClientSession | None = None) -> list[int]:
        """Insert integer-id rows in one round trip (executemany); returns their ids."""
        if not rows:
            return []
        first = self.reserve_ids(table, len(rows), session)
        ids = list(range(first, first + len(rows)))
        self.col(table).insert_many(
            [{"_id": i, "id": i, **row} for i, row in zip(ids, rows)], ordered=True, session=session,
        )
        return ids

    def update(self, table: str, query: dict, values: dict, session: ClientSession | None = None,
               many: bool = False) -> int:
        op = self.col(table).update_many if many else self.col(table).update_one
        return op(query, {"$set": values}, session=session).matched_count  # like SQLite rowcount

    def delete(self, table: str, query: dict, session: ClientSession | None = None) -> int:
        return self.col(table).delete_many(query, session=session).deleted_count

    # -- transactions ------------------------------------------------------------
    def transaction(self, work: Callable[[ClientSession], Any]) -> Any:
        """Run work(session) atomically and serialized per product (BEGIN IMMEDIATE ... COMMIT).

        `work` may be re-run when MongoDB reports a transient conflict, so it must not
        change state outside the session (it only returns its results).
        """
        db = self.db
        lock_id = f"{self.prefix}:transaction_lock"
        marker = (id(db.client), db.name, lock_id)
        if marker not in _locks_ready:
            # Create the lock document outside any transaction (idempotent).
            db[COUNTERS].update_one({"_id": lock_id}, {"$setOnInsert": {"seq": 0}}, upsert=True)
            _locks_ready.add(marker)

        def serialized(session: ClientSession) -> Any:
            db[COUNTERS].update_one({"_id": lock_id}, {"$inc": {"seq": 1}}, upsert=True, session=session)
            return work(session)

        with db.client.start_session() as session:
            return session.with_transaction(
                serialized,
                read_concern=ReadConcern("snapshot"),
                write_concern=WriteConcern("majority"),
            )


def unique(collection: Collection, keys: Iterable[str] | str, **extra) -> None:
    fields = [keys] if isinstance(keys, str) else list(keys)
    collection.create_index([(k, ASCENDING) for k in fields], unique=True, **extra)


def index(collection: Collection, keys: Iterable[tuple[str, int]] | str, **extra) -> None:
    spec = [(keys, ASCENDING)] if isinstance(keys, str) else list(keys)
    collection.create_index(spec, **extra)
