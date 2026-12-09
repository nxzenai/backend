"""Copy the Industrial Suite's SQLite data into MongoDB, and verify the copy.

    cd backend
    venv/bin/python -m industrial_suite.migrate_sqlite_to_mongodb --dry-run
    venv/bin/python -m industrial_suite.migrate_sqlite_to_mongodb
    venv/bin/python -m industrial_suite.migrate_sqlite_to_mongodb --verify

Source: the seven SQLite files in --source (default: INDUSTRIAL_SUITE_DATA_DIR,
i.e. backend/storage/industrial_suite), opened read-only. They are never
modified or deleted.

Target: the database INDUSTRIAL_SUITE_MONGODB_DATABASE (default
"industrial_suite") on MONGODB_URI (the backend's setting), or --mongodb-uri.

Each SQLite table becomes the collection <prefix>_<table>; each row becomes one
document with every column kept under its own name and value (integer ids,
timestamps, password hashes and file bytes unchanged). The row's primary key is
the document _id (composite keys become a sub-document), so re-running never
duplicates anything.

Safety and idempotency:
* A collection that already holds exactly the source rows is left alone.
* If the target has documents that differ from the source, or documents the
  source does not have (for example, writes made in MongoDB mode after an
  earlier migration), the run stops before writing anything unless --force is
  given. --force overwrites the documents that come from SQLite (by _id) and
  never deletes the others.

After copying, the id counters are set past the highest SQLite id (and
AUTOINCREMENT high-water mark), the suite's unique indexes are built, and the
copy is verified: row count == document count and every document equal to its row.
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from pathlib import Path

from pymongo import MongoClient, ReplaceOne

from industrial_suite import storage

# SQLite file -> collection prefix used by the MongoDB stores.
SOURCES = {
    "platform.db": "industrial",
    "docflow.db": "docflow",
    "copilot.db": "copilot",
    "inventory.db": "inventory",
    "qualityvision.db": "quality",
    "maintenance.db": "maintenance",
    "energy.db": "energy",
}
BATCH = 500


def default_source() -> Path:
    from industrial_suite.host import data_dir
    return data_dir()


def redact(uri: str) -> str:
    if "@" not in uri:
        return uri
    scheme, rest = uri.split("://", 1) if "://" in uri else ("", uri)
    return f"{scheme}://***@{rest.split('@', 1)[1]}"


def connect(uri: str | None) -> MongoClient:
    if not uri:
        from app.core.config.settings import settings
        uri = settings.mongodb_uri
        guard_database_name(settings)
    options = {"serverSelectionTimeoutMS": 8000}
    if uri.startswith("mongodb+srv://") or "tls=true" in uri.lower() or "ssl=true" in uri.lower():
        import certifi
        options["tlsCAFile"] = certifi.where()
    client = MongoClient(uri, **options)
    client.admin.command("ping")
    print(f"Connected to {redact(uri)}")
    return client


def guard_database_name(settings) -> None:
    others = {settings.database_name, settings.marketing_database_name, settings.audit_database_name}
    if storage.database_name() in others:
        sys.exit(f"Refusing: {storage.DATABASE_ENV}={storage.database_name()!r} is also an NxZenAI database "
                 "(STUDIO_DB/LEADS_DB/AUDIT_DB); the suite needs its own database.")


def read_table(db: sqlite3.Connection, table: str):
    columns = db.execute(f'PRAGMA table_info("{table}")').fetchall()
    names = [c[1] for c in columns]
    pk = [c[1] for c in sorted((c for c in columns if c[5]), key=lambda c: c[5])]
    rows = db.execute(f'SELECT * FROM "{table}" ORDER BY rowid').fetchall()
    return names, pk, rows


def to_document(names, pk, row) -> dict:
    values = dict(zip(names, row))
    if len(pk) == 1:
        key = values[pk[0]]
    elif pk:
        key = {k: values[k] for k in pk}
    else:
        raise ValueError("table without a primary key")
    return {"_id": key, **values}


def comparable(document: dict | None) -> dict | None:
    if document is None:
        return None
    return {k: (bytes(v) if isinstance(v, (bytes, bytearray, memoryview)) else v) for k, v in document.items()}


def key_of(value):
    """Hashable form of an _id (composite keys are dicts)."""
    return tuple(sorted(value.items())) if isinstance(value, dict) else value


def load_sources(source: Path):
    """[(prefix, table, collection, documents, autoincrement_seq)] for every table."""
    plan = []
    missing = [name for name in SOURCES if not (source / name).exists()]
    if missing:
        sys.exit(f"Missing SQLite files in {source}: {', '.join(missing)}")
    for file_name, prefix in SOURCES.items():
        db = sqlite3.connect(f"file:{source / file_name}?mode=ro", uri=True)
        try:
            tables = [r[0] for r in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
            sequences = {}
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='sqlite_sequence'").fetchone():
                sequences = dict(db.execute("SELECT name, seq FROM sqlite_sequence").fetchall())
            for table in tables:
                names, pk, rows = read_table(db, table)
                documents = [to_document(names, pk, row) for row in rows]
                plan.append((file_name, prefix, table, f"{prefix}_{table}", documents, sequences.get(table)))
        finally:
            db.close()
    return plan


def compare(database, plan):
    """Per collection: (rows, documents, missing, different, extra)."""
    results = []
    for file_name, prefix, table, collection, documents, _ in plan:
        existing = {key_of(d["_id"]): comparable(d) for d in database[collection].find({})}
        missing = different = 0
        source_keys = set()
        for document in documents:
            key = key_of(document["_id"])
            source_keys.add(key)
            found = existing.get(key)
            if found is None:
                missing += 1
            elif found != comparable(document):
                different += 1
        extra = len(set(existing) - source_keys)
        results.append((file_name, collection, len(documents), len(existing), missing, different, extra))
    return results


def print_comparison(results) -> bool:
    print(f"\n{'source':<18}{'collection':<44}{'rows':>7}{'docs':>7}{'missing':>9}{'differ':>8}{'extra':>7}")
    exact = True
    for file_name, collection, rows, docs, missing, different, extra in results:
        flag = "" if (missing, different, extra) == (0, 0, 0) and rows == docs else "  <--"
        exact = exact and not flag
        print(f"{file_name:<18}{collection:<44}{rows:>7}{docs:>7}{missing:>9}{different:>8}{extra:>7}{flag}")
    total_rows = sum(r[2] for r in results)
    total_docs = sum(r[3] for r in results)
    print(f"{'TOTAL':<62}{total_rows:>7}{total_docs:>7}")
    return exact


def write(database, plan) -> None:
    for _, prefix, table, collection, documents, _ in plan:
        for start in range(0, len(documents), BATCH):
            chunk = documents[start:start + BATCH]
            database[collection].bulk_write([ReplaceOne({"_id": d["_id"]}, d, upsert=True) for d in chunk], ordered=True)


def seed_counters(database, plan) -> None:
    for _, prefix, table, collection, documents, sequence in plan:
        ids = [d["id"] for d in documents if isinstance(d.get("id"), int)]
        top = max(ids + ([sequence] if isinstance(sequence, int) else []), default=None)
        if top is not None:
            database[storage.COUNTERS].update_one({"_id": collection}, {"$max": {"seq": top}}, upsert=True)


def build_indexes(client) -> None:
    """Import the suite (MongoDB mode) and run every registered index builder."""
    os.environ.setdefault("INDUSTRIAL_SUITE_STORAGE", "mongodb")
    storage.set_client(client)
    from industrial_suite.host import build_portal, storage_mode
    if storage_mode() != "mongodb":
        sys.exit("INDUSTRIAL_SUITE_STORAGE must be mongodb to build the MongoDB indexes")
    build_portal()
    storage.get_database()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", type=Path, help="folder with the seven SQLite files (default: INDUSTRIAL_SUITE_DATA_DIR)")
    parser.add_argument("--mongodb-uri", help="target deployment (default: the backend's MONGODB_URI)")
    parser.add_argument("--dry-run", action="store_true", help="read and compare only; write nothing")
    parser.add_argument("--verify", action="store_true", help="only compare SQLite rows with MongoDB documents")
    parser.add_argument("--force", action="store_true", help="overwrite target documents that differ from SQLite")
    args = parser.parse_args(argv)

    source = (args.source or default_source()).resolve()
    print(f"Source: {source} (read-only)")
    print(f"Target database: {storage.database_name()}")
    plan = load_sources(source)
    print(f"Read {len(plan)} tables, {sum(len(p[4]) for p in plan)} rows from {len(SOURCES)} SQLite files")

    client = connect(args.mongodb_uri)
    database = client[storage.database_name()]

    before = compare(database, plan)
    if args.verify:
        exact = print_comparison(before)
        print("\nVERIFIED: every SQLite row has an identical MongoDB document." if exact else
              "\nNOT VERIFIED: see the rows marked <--.")
        return 0 if exact else 1

    conflicts = [(r[1], r[5], r[6]) for r in before if r[5] or r[6]]
    pending = sum(r[4] + r[5] for r in before)
    print_comparison(before)
    if conflicts and not args.force:
        print("\nTarget already holds documents that differ from, or are not in, the SQLite source:")
        for collection, different, extra in conflicts:
            print(f"  {collection}: {different} different, {extra} not in SQLite")
        print("Nothing was written. Re-run with --force to overwrite the SQLite-sourced documents "
              "(documents not in SQLite are kept).")
        return 2
    if args.dry_run:
        print(f"\nDry run: {pending} documents would be written; nothing was written.")
        return 0

    if pending:
        write(database, plan)
        print(f"\nWrote {pending} documents.")
    else:
        print("\nAlready migrated: no documents needed writing.")
    seed_counters(database, plan)
    build_indexes(client)
    print("Counters seeded and indexes built.")

    after = compare(database, plan)
    exact = print_comparison(after)
    if not all(r[4] == r[5] == 0 for r in after):
        print("\nNOT VERIFIED after migration: see the rows marked <--.")
        return 1
    print("\nVERIFIED: every SQLite row has an identical MongoDB document."
          + ("" if exact else " (Some collections also hold documents not in SQLite; they were kept.)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
