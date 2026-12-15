"""In-process host for the six product applications.

The gateway used to reach each product over loopback HTTP (8101-8107). Here every product's
ASGI application is called directly through ``httpx.ASGITransport``: same requests, same
headers, same signed identity, no ports. ``raise_app_exceptions=False`` keeps HTTP semantics:
an unhandled product error becomes a 500 response, exactly as uvicorn returned it before.
"""
from __future__ import annotations

import logging
import os
from types import ModuleType
from urllib.parse import urlsplit

import httpx

from industrial.server.modules import integration
from industrial.server.modules.loader import load_product
from industrial.server.modules.registry import BY_INTERNAL_HOST, PRODUCTS, ProductSpec

log = logging.getLogger("nxzenai.industrial.host")

_modules: dict[str, ModuleType] = {}
_clients: dict[str, httpx.AsyncClient] = {}


def _transport(app) -> httpx.ASGITransport:
    return httpx.ASGITransport(app=app, raise_app_exceptions=False)


# The collection each product cannot work without; empty means "not migrated".
_REQUIRED_COLLECTION = {
    "docflow": "docflow_documents", "copilot": "copilot_batches", "inventory": "inventory_skus",
    "quality": "quality_inspections", "maintenance": "maintenance_equipment", "energy": "energy_meters",
}


def _check_database(spec: ProductSpec, env: dict[str, str]) -> None:
    """MongoDB counterpart of "this SQLite file would be created empty"."""
    from shared.storage import get_database

    name = _REQUIRED_COLLECTION[spec.key]
    db = get_database()
    if db[name].estimated_document_count() > 0:
        return
    message = f"{spec.key}: collection {db.name}.{name} is empty (run scripts/migrate_sqlite_to_mongodb.py)"
    if os.environ.get("NXZENAI_REQUIRE_EXISTING_DATABASES") == "1":
        raise RuntimeError(message + " (NXZENAI_REQUIRE_EXISTING_DATABASES=1)")
    log.warning(message)


def load(settings) -> None:
    for spec in PRODUCTS:
        if spec.key in _modules:
            continue
        env = settings.product_env.get(spec.folder, {})
        _check_database(spec, env)
        _modules[spec.key] = load_product(spec, env)
    # InventoryIQ's two source integrations (DocFlow receipts, Copilot production) now resolve
    # in-process instead of over loopback ports. Contract, headers and payloads are unchanged.
    integration.install(_modules["inventory"])


def start(settings) -> None:
    load(settings)
    for spec in PRODUCTS:
        if spec.key not in _clients:
            _clients[spec.key] = httpx.AsyncClient(transport=_transport(_modules[spec.key].app),
                                                   base_url=f"http://{spec.internal_host}", timeout=30,
                                                   follow_redirects=False)


async def stop() -> None:
    for key in list(_clients):
        await _clients.pop(key).aclose()


def module(key: str) -> ModuleType:
    return _modules[key]


def client(key: str) -> httpx.AsyncClient:
    return _clients[key]


def new_client(key: str) -> httpx.AsyncClient:
    """A client bound to the caller's event loop (used off the main loop)."""
    spec = next(p for p in PRODUCTS if p.key == key)
    return httpx.AsyncClient(transport=_transport(_modules[key].app), base_url=f"http://{spec.internal_host}", timeout=30)


def resolve_internal(url: str) -> tuple[str, str] | None:
    """Map ``http://<folder>.internal/<path>`` to (product key, path); anything else is external."""
    parts = urlsplit(url)
    spec = BY_INTERNAL_HOST.get(parts.hostname or "")
    if spec is None or spec.key not in _modules:
        return None
    return spec.key, parts.path + (f"?{parts.query}" if parts.query else "")


async def health(key: str) -> bool:
    try:
        return (await client(key).get("/api/health")).status_code == 200
    except (httpx.HTTPError, KeyError):
        return False
