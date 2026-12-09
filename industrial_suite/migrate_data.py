"""Copy Industrial Suite data from a standalone suite folder into the backend.

    python -m industrial_suite.migrate_data --source /path/to/NxZenAI_Industrial_Suite [--force]

Copies platform.db and the six product databases into INDUSTRIAL_SUITE_DATA_DIR
(default: backend/storage/industrial_suite) using SQLite's online backup API.
The source databases are opened read-only and are never modified. Stop the old
standalone suite first so no writes happen after the copy.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

from .host import PRODUCTS, data_dir

FILES = [("platform.db", "platform.db")] + [(f"{folder}/{db}", db) for folder, db in PRODUCTS.values()]


def copy_database(source: Path, target: Path) -> None:
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.unlink(missing_ok=True)
    src = sqlite3.connect(f"{source.resolve().as_uri()}?mode=ro", uri=True)
    dst = sqlite3.connect(tmp)
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()
    tmp.replace(target)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, type=Path, help="standalone Industrial Suite folder")
    parser.add_argument("--force", action="store_true", help="overwrite databases already in the data directory")
    args = parser.parse_args(argv)

    target_dir = data_dir()
    missing = [rel for rel, _ in FILES if not (args.source / rel).is_file()]
    if missing:
        print("Source is missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    existing = [name for _, name in FILES if (target_dir / name).exists()]
    if existing and not args.force:
        print(f"{target_dir} already has: {', '.join(existing)}. Re-run with --force to replace them.", file=sys.stderr)
        return 1
    for rel, name in FILES:
        copy_database(args.source / rel, target_dir / name)
        print(f"copied {rel} -> {target_dir / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
