"""Industrial Suite configuration inside the main NxZenAI backend.

Adapted from the standalone reference (NxZenAI_Industrial_Suite/backend/app/core/config.py) for
in-process use. Differences from the standalone version, all deliberate:

* No dotenv loading into ``os.environ``. The main backend reads its .env through pydantic, and
  secrets such as MONGODB_URI must never be copied into the process environment: child processes
  (notebook kernels, Python Lab) inherit it.
* MongoDB is not configured from the environment. The main backend hands over a PyMongo client
  built from its own MONGODB_URI (same cluster) and the database name INDUSTRIAL_DB
  (default ``industrial_suite``; the storage layer refuses any other name, including ai_studio_db).
* No pilot-state mode and no per-product SQLite paths: the active products persist to MongoDB.

Like the standalone backend, the validated product code reads a few process-wide values at
request time (gateway mode, signing key, integration key, service organization), so they are
established here exactly once.
"""
from __future__ import annotations

import os
import secrets
import sys
from dataclasses import dataclass, field
from pathlib import Path

INDUSTRIAL_ROOT = Path(__file__).resolve().parents[2]
SUITE_ROOT = INDUSTRIAL_ROOT / "suite"

# Process-wide values the product code reads; never inherited by user-code child processes
# (see app/modules/execution: they are removed from child environments).
CHILD_PROCESS_EXCLUDED_ENV = ("NXZENAI_GATEWAY_SIGNING_KEY", "NXZENAI_INTEGRATION_KEY")


def _ensure_suite_on_path() -> None:
    """Make the validated packages (platform_security, portal, shared) importable."""
    root = str(SUITE_ROOT)
    if root not in sys.path:
        sys.path.append(root)


@dataclass(frozen=True)
class Settings:
    environment: str
    cors_origins: tuple[str, ...]
    pilot_state_dir: Path | None = None
    product_env: dict[str, dict[str, str]] = field(default_factory=dict)


def load_settings(*, environment: str, cors_origins: list[str] | tuple[str, ...], database_name: str) -> Settings:
    _ensure_suite_on_path()
    origins = tuple(o.strip().rstrip("/") for o in cors_origins if o.strip())
    if any(o == "*" for o in origins):
        raise RuntimeError("CORS origins must be explicit; '*' is not permitted with credentialed sessions")
    os.environ["INDUSTRIAL_DB"] = database_name  # not a secret; validated by shared.storage
    from shared.storage import database_name as validated_database_name

    validated_database_name()  # raises unless industrial_suite (or a disposable test database)
    # Same process-wide values start_all.sh / the standalone backend established.
    os.environ["NXZENAI_GATEWAY_MODE"] = "1"
    os.environ.setdefault("NXZENAI_SERVICE_ORG", "nxzenai")
    if environment.lower() == "production":
        os.environ["NXZENAI_SECURE_COOKIE"] = "1"
    if len(os.environ.get("NXZENAI_GATEWAY_SIGNING_KEY", "")) < 32:
        os.environ["NXZENAI_GATEWAY_SIGNING_KEY"] = secrets.token_urlsafe(48)
    if len(os.environ.get("NXZENAI_INTEGRATION_KEY", "")) < 32:
        os.environ["NXZENAI_INTEGRATION_KEY"] = secrets.token_urlsafe(32)
    return Settings(environment=environment, cors_origins=origins)
