"""In-process transport for InventoryIQ's cross-product source integrations.

InventoryIQ's ``source_get`` performs ``httpx.get(NXZENAI_DOCFLOW_URL + path)`` and
``httpx.get(NXZENAI_COPILOT_URL + path)`` against the versioned ``/api/integration/v1``
contracts, authenticated by ``X-NxZenAI-Integration-Key`` and carrying ``X-Correlation-ID``.

This adapter replaces only the *transport*: the InventoryIQ module's ``httpx`` name is bound to
an object that behaves like the httpx module, except that ``get`` to an ``http://<folder>.internal``
URL is dispatched to that product's ASGI app in this process. Headers, payloads, status codes,
fingerprints, idempotency keys, correlation IDs and the inbox/reconciliation tables are untouched.
Any other URL (an explicitly configured external service) still uses real HTTP.
"""
from __future__ import annotations

import asyncio
import logging
import os
from concurrent.futures import ThreadPoolExecutor

import anyio.from_thread
import httpx

log = logging.getLogger("nxzenai.industrial.integration")

DEFAULT_SOURCES = {"NXZENAI_DOCFLOW_URL": "http://docflow.internal",
                   "NXZENAI_COPILOT_URL": "http://industrial-copilot.internal"}
LEGACY_PORTS = (":8101", ":8102")


def configure_sources() -> None:
    for name, default in DEFAULT_SOURCES.items():
        value = os.environ.get(name, "")
        if not value:
            os.environ[name] = default
        elif any(port in value for port in LEGACY_PORTS):
            log.warning("%s=%s points at a legacy per-product port; unset it to use the in-process module", name, value)


class InProcessHttpx:
    """Drop-in for the ``httpx`` module inside InventoryIQ."""

    def __getattr__(self, name):
        return getattr(httpx, name)

    def get(self, url, *, headers=None, timeout=None, **kwargs):
        from industrial.server.modules import host

        target = host.resolve_internal(str(url))
        if target is None:
            return httpx.get(url, headers=headers, timeout=timeout, **kwargs)
        key, path = target

        async def on_main_loop():
            return await host.client(key).get(path, headers=headers)

        try:
            # Sync FastAPI handlers run in AnyIO worker threads: hand the call to the main loop.
            return anyio.from_thread.run(on_main_loop)
        except RuntimeError as exc:
            if "worker thread" not in str(exc) and "event loop" not in str(exc):
                raise

        async def on_private_loop():
            async with host.new_client(key) as client:
                return await client.get(path, headers=headers)

        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, on_private_loop()).result()


def install(inventory_module) -> None:
    configure_sources()
    if not isinstance(getattr(inventory_module, "httpx", None), InProcessHttpx):
        inventory_module.httpx = InProcessHttpx()
