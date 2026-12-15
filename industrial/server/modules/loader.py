"""Load a validated legacy product application into this process without changing it.

Each product was written to run as ``cd <folder> && uvicorn app:app`` in its own process, so it
assumes (a) a top-level ``security`` module from its own folder and (b) per-process values of
APP_DB, APP_CREDENTIAL_FILE and NXZENAI_SERVICE_AUDIENCE, all read at import time. This loader
recreates exactly that import-time context for one product at a time and gives each product a
unique module name, so six products coexist with no shared module state.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

from industrial.server.core.config import SUITE_ROOT
from industrial.server.modules.registry import ProductSpec

_IMPORT_TIME_ENV = ("APP_DB", "APP_CREDENTIAL_FILE", "NXZENAI_SERVICE_AUDIENCE")


@contextmanager
def _product_import_context(spec: ProductSpec, env: dict[str, str]):
    folder = str(SUITE_ROOT / spec.folder)
    saved_env = {k: os.environ.get(k) for k in _IMPORT_TIME_ENV}
    saved_security = sys.modules.pop("security", None)
    for key in _IMPORT_TIME_ENV:
        os.environ.pop(key, None)  # never inherit another product's (or the shell's) database path
    os.environ["NXZENAI_SERVICE_AUDIENCE"] = spec.audience
    os.environ.update(env)
    sys.path.insert(0, folder)
    try:
        yield
    finally:
        if folder in sys.path:
            sys.path.remove(folder)
        product_security = sys.modules.pop("security", None)
        if product_security is not None:
            sys.modules[f"nxz_legacy_{spec.package}_security"] = product_security
        if saved_security is not None:
            sys.modules["security"] = saved_security
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def database_path(spec: ProductSpec, env: dict[str, str]) -> Path:
    """Where the product will open its database (mirrors each app.py default)."""
    if env.get("APP_DB"):
        return Path(env["APP_DB"])
    defaults = {"docflow": "docflow.db", "industrial-copilot": "copilot.db", "inventoryiq": "inventory.db",
                "qualityvision": "qualityvision.db", "predictive-maintenance": "maintenance.db",
                "energy-intelligence": "energy.db"}
    return SUITE_ROOT / spec.folder / defaults[spec.folder]


def load_product(spec: ProductSpec, env: dict[str, str] | None = None) -> ModuleType:
    name = f"nxz_legacy_{spec.package}"
    if name in sys.modules:
        return sys.modules[name]
    source = SUITE_ROOT / spec.folder / "app.py"
    module_spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(module_spec)
    with _product_import_context(spec, env or {}):
        sys.modules[name] = module
        try:
            module_spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(name, None)
            raise
    return module
