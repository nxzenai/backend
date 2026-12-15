"""Disposable MongoDB databases for tests (the SQLite tests used temporary files).

Tests never use MONGODB_URI from the environment: they require NXZENAI_TEST_MONGODB_URI,
which must point to a local mongod (test_all.sh starts one in a temporary directory), and
each call selects a fresh, randomly named industrial_suite_test_* database.
"""
from __future__ import annotations

import os
import secrets
from urllib.parse import urlsplit

TEST_URI_ENV = "NXZENAI_TEST_MONGODB_URI"
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def test_mongodb_uri() -> str:
    uri = os.environ.get(TEST_URI_ENV, "").strip()
    if not uri:
        raise RuntimeError(f"Tests need {TEST_URI_ENV}: a disposable local mongod replica set (see test_all.sh)")
    hosts = urlsplit(uri).netloc.rsplit("@", 1)[-1].split(",")
    if not uri.startswith("mongodb://") or any(h.rsplit(":", 1)[0].strip("[]") not in _LOCAL_HOSTS for h in hosts):
        raise RuntimeError(f"{TEST_URI_ENV} must point to a local mongod; tests never use a shared cluster")
    return uri


def disposable_database(setenv=None) -> str:
    """Point MONGODB_URI/INDUSTRIAL_DB at a new empty test database; returns its name."""
    setenv = setenv or os.environ.__setitem__
    uri = test_mongodb_uri()
    name = "industrial_suite_test_" + secrets.token_hex(6)
    setenv("MONGODB_URI", uri)
    setenv("INDUSTRIAL_DB", name)
    # A disposable database starts empty by design; a developer's backend/.env must not make the
    # backend refuse it (environment values always win over backend/.env).
    setenv("NXZENAI_REQUIRE_EXISTING_DATABASES", "0")
    os.environ.pop("NXZENAI_MONGODB_ENV_FILE", None)
    return name
