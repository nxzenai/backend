"""Safe organization-dedicated state, secrets, backup and restore helpers.

This module intentionally does not implement shared-database tenancy.  Every
organization receives a separate directory containing separate SQLite files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
import stat
from datetime import datetime, timezone
from pathlib import Path

ORG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,62}$")
PRODUCTS = (
    "docflow",
    "industrial-copilot",
    "inventoryiq",
    "qualityvision",
    "predictive-maintenance",
    "energy-intelligence",
)


def validate_org(value: str) -> str:
    if not ORG_RE.fullmatch(value or ""):
        raise ValueError("Organization must be a lowercase DNS-style identifier")
    return value


def organization_state(root: str | Path, organization: str, create: bool = False) -> Path:
    root = Path(root).expanduser()
    if not root.is_absolute():
        raise ValueError("Pilot state root must be an absolute path")
    organization = validate_org(organization)
    path = root / organization
    if create:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        path.mkdir(mode=0o700, exist_ok=True)
        os.chmod(root, 0o700)
        os.chmod(path, 0o700)
        for product in PRODUCTS:
            product_path = path / product
            product_path.mkdir(mode=0o700, exist_ok=True)
            os.chmod(product_path, 0o700)
    return path


def database_paths(root: str | Path, organization: str) -> dict[str, Path]:
    state = organization_state(root, organization)
    result = {product: state / product / "application.db" for product in PRODUCTS}
    result["platform"] = state / "platform.db"
    return result


def load_secrets(path: str | Path) -> dict[str, str]:
    path = Path(path)
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & 0o077:
        raise ValueError("Secrets file must not be readable or writable by group/other")
    data = json.loads(path.read_text(encoding="utf-8"))
    required = ("gateway_signing_key", "integration_key")
    for key in required:
        if not isinstance(data.get(key), str) or len(data[key].encode()) < 32:
            raise ValueError(f"{key} must contain at least 32 bytes")
    return {key: data[key] for key in required}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def backup(root: str | Path, organization: str, destination: str | Path) -> Path:
    state = organization_state(root, organization)
    destination = Path(destination).expanduser().resolve()
    if destination.exists():
        raise FileExistsError("Backup destination already exists")
    destination.mkdir(mode=0o700, parents=True)
    files = []
    for name, source in database_paths(root, organization).items():
        if not source.exists():
            continue
        target = destination / f"{name}.db"
        with sqlite3.connect(source) as source_db, sqlite3.connect(target) as target_db:
            source_db.backup(target_db)
            if target_db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise RuntimeError(f"Integrity check failed for {name}")
        files.append({"name": name, "file": target.name, "sha256": sha256(target)})
    if not files:
        raise FileNotFoundError(f"No product databases found in {state}")
    manifest = {
        "format": "nxzenai-coordinated-backup/v1",
        "organization": validate_org(organization),
        "created": datetime.now(timezone.utc).isoformat(),
        "files": files,
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return destination


def restore(backup_directory: str | Path, target_root: str | Path) -> Path:
    backup_directory = Path(backup_directory).resolve()
    manifest = json.loads((backup_directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != "nxzenai-coordinated-backup/v1":
        raise ValueError("Unsupported backup manifest")
    organization = validate_org(manifest["organization"])
    target_root = Path(target_root).expanduser()
    target_state = target_root / organization
    if target_state.exists():
        raise FileExistsError("Restore target organization already exists; restore is new-target only")
    organization_state(target_root, organization, create=True)
    paths = database_paths(target_root, organization)
    try:
        for item in manifest["files"]:
            source = backup_directory / item["file"]
            if sha256(source) != item["sha256"]:
                raise ValueError(f"Backup checksum mismatch: {item['name']}")
            target = paths[item["name"]]
            shutil.copy2(source, target)
            with sqlite3.connect(target) as restored:
                if restored.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                    raise RuntimeError(f"Restored integrity check failed: {item['name']}")
        return target_state
    except Exception:
        shutil.rmtree(target_state, ignore_errors=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="NxZenAI organization-dedicated pilot state administration")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("validate")
    check.add_argument("--state-root", required=True)
    check.add_argument("--organization", required=True)
    check.add_argument("--secrets")
    create_backup = sub.add_parser("backup")
    create_backup.add_argument("--state-root", required=True)
    create_backup.add_argument("--organization", required=True)
    create_backup.add_argument("--destination", required=True)
    create_restore = sub.add_parser("restore")
    create_restore.add_argument("--backup", required=True)
    create_restore.add_argument("--target-root", required=True)
    args = parser.parse_args()
    if args.command == "validate":
        state = organization_state(args.state_root, args.organization, create=True)
        if args.secrets:
            load_secrets(args.secrets)
        print(json.dumps({"status": "valid", "organization": args.organization, "state": str(state)}))
    elif args.command == "backup":
        print(backup(args.state_root, args.organization, args.destination))
    else:
        print(restore(args.backup, args.target_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
