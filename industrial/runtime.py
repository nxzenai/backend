"""Lifecycle of the integrated Industrial Suite inside the main NxZenAI backend process.

The main backend must keep starting and serving NxZenAI even when the Industrial Suite cannot load
(for example MongoDB is briefly unreachable), so loading happens in the background with retries
and the Industrial API answers 503 until it is ready.
"""
from __future__ import annotations

import asyncio
import logging
import threading

log = logging.getLogger("nxzenai.industrial")

_ready = threading.Event()
_settings = None
_client = None


def ready() -> bool:
    return _ready.is_set()


def configure(*, environment: str, cors_origins, database_name: str):
    """Process-wide Industrial configuration; returns the sub-application's settings."""
    global _settings
    from industrial.server.core.config import load_settings

    _settings = load_settings(environment=environment, cors_origins=cors_origins, database_name=database_name)
    return _settings


def _load(mongodb_uri: str, app) -> None:
    """Blocking: connect PyMongo to the same cluster, then load the six product applications."""
    global _client
    import shared.storage as storage
    from platform_security import PlatformStore
    from industrial.server.modules import host

    if _client is None:
        _client = storage._new_client(mongodb_uri)
        storage.set_client(_client)
    _client.admin.command("ping")
    if app.state.store is None:
        app.state.store = PlatformStore()
    host.start(_settings)
    _ready.set()


async def start(mongodb_uri: str, app) -> None:
    """Load in the background with retries; never raises into the main backend's lifespan."""
    delay = 5
    while not _ready.is_set():
        try:
            await asyncio.to_thread(_load, mongodb_uri, app)
            log.info("Industrial Suite loaded")
            return
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("Industrial Suite failed to load; retrying in %s seconds", delay)
            await asyncio.sleep(delay)
            delay = min(delay * 2, 60)


async def stop() -> None:
    global _client
    from industrial.server.modules import host

    _ready.clear()
    await host.stop()
    if _client is not None:
        import shared.storage as storage

        storage.set_client(None)
        _client.close()
        _client = None
