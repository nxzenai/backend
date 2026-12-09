"""Run the Industrial Suite inside the NxZenAI backend process.

The suite was built as one gateway (portal.py) in front of six product
FastAPI apps, each a separate uvicorn process on its own port, talking over
HTTP. Here they all run in this process instead:

* portal.py is mounted at /industrial-suite. It sees exactly the paths it saw
  when it was served at "/" (see _StripMountPrefix), so its routes, redirects
  and error handling behave as before.
* The six product apps are never mounted on the public app. The portal reaches
  them through httpx's in-process ASGI transport, using internal host names
  that never resolve on the network. The products still require the portal's
  signed identity assertion, exactly as before.
* InventoryIQ's synchronous calls to DocFlow and Copilot use the same
  in-process transport (see _InProcessSyncTransport).

Storage (INDUSTRIAL_SUITE_STORAGE):

* "mongodb" (default): all suite data lives in the MongoDB database named by
  INDUSTRIAL_SUITE_MONGODB_DATABASE (default "industrial_suite") on the
  backend's own MongoDB connection (MONGODB_URI). See industrial_suite.storage.
* "sqlite": rollback only. Runs the frozen pre-MongoDB code in legacy_sqlite/
  against the SQLite files in INDUSTRIAL_SUITE_DATA_DIR (default
  backend/storage/industrial_suite). There are no dual writes: data written in
  one mode is not visible in the other.
"""
from __future__ import annotations

import importlib.util
import os
import secrets
import sys
import types
from pathlib import Path

import anyio.from_thread
import httpx

SUITE_ROOT = Path(__file__).resolve().parent
BACKEND_ROOT = SUITE_ROOT.parent
LEGACY_SQLITE_ROOT = SUITE_ROOT / "legacy_sqlite"
MOUNT_PATH = "/industrial-suite"
STORAGE_ENV = "INDUSTRIAL_SUITE_STORAGE"

# portal.py product id -> (source folder, SQLite file name). The folder name is
# also the product's gateway audience, so it must stay unchanged.
PRODUCTS = {
    "docflow": ("docflow", "docflow.db"),
    "copilot": ("industrial-copilot", "copilot.db"),
    "inventory": ("inventoryiq", "inventory.db"),
    "quality": ("qualityvision", "qualityvision.db"),
    "maintenance": ("predictive-maintenance", "maintenance.db"),
    "energy": ("energy-intelligence", "energy.db"),
}
# portal.py reads NXZENAI_<NAME>_INTERNAL_URL for each product.
INTERNAL_URL_ENV = {
    "docflow": "NXZENAI_DOCFLOW_INTERNAL_URL",
    "copilot": "NXZENAI_COPILOT_INTERNAL_URL",
    "inventory": "NXZENAI_INVENTORY_INTERNAL_URL",
    "quality": "NXZENAI_QUALITY_INTERNAL_URL",
    "maintenance": "NXZENAI_MAINTENANCE_INTERNAL_URL",
    "energy": "NXZENAI_ENERGY_INTERNAL_URL",
}


def _internal_origin(product: str) -> str:
    # ".invalid" is reserved (RFC 2606): it can never resolve on a network, so a
    # request that escaped the in-process transport would fail rather than leak.
    return f"http://{product}.industrial-suite.invalid"


def storage_mode() -> str:
    mode = (os.environ.get(STORAGE_ENV) or "mongodb").strip().lower()
    if mode not in ("mongodb", "sqlite"):
        raise RuntimeError(f"{STORAGE_ENV} must be 'mongodb' or 'sqlite', not {mode!r}")
    return mode


def code_root() -> Path:
    """Where the suite's code is imported from for the configured storage mode."""
    return LEGACY_SQLITE_ROOT if storage_mode() == "sqlite" else SUITE_ROOT


def data_dir() -> Path:
    configured = os.environ.get("INDUSTRIAL_SUITE_DATA_DIR")
    path = Path(configured) if configured else BACKEND_ROOT / "storage" / "industrial_suite"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _configure_environment() -> None:
    """Process-wide settings start_all.sh used to export for the suite processes."""
    os.environ["NXZENAI_GATEWAY_MODE"] = "1"
    os.environ.setdefault("NXZENAI_SERVICE_ORG", "nxzenai")
    # Signing and verification both happen in this process, so a per-process
    # random key is sufficient unless one is configured explicitly.
    if len(os.environ.get("NXZENAI_GATEWAY_SIGNING_KEY", "")) < 32:
        os.environ["NXZENAI_GATEWAY_SIGNING_KEY"] = secrets.token_urlsafe(48)
    if not os.environ.get("NXZENAI_INTEGRATION_KEY"):
        os.environ["NXZENAI_INTEGRATION_KEY"] = secrets.token_urlsafe(32)
    for product, env_name in INTERNAL_URL_ENV.items():
        os.environ[env_name] = _internal_origin(product)
    # InventoryIQ's integrations with DocFlow and Copilot.
    os.environ["NXZENAI_DOCFLOW_URL"] = _internal_origin("docflow")
    os.environ["NXZENAI_COPILOT_URL"] = _internal_origin("copilot")


def _import_product(product: str, folder: str, db_name: str, data: Path, root: Path, sqlite: bool) -> types.ModuleType:
    """Import <folder>/app.py under a unique module name.

    Every product is a module called `app` (which would clash with the
    backend's own `app` package), and three of them import a sibling module
    called `security`, so each import gets a clean `security` and its own
    folder first on sys.path. APP_DB (SQLite mode only) and APP_CREDENTIAL_FILE
    are read at import time, so they are set only for the duration of the import.
    """
    product_dir = root / folder
    saved_env = {key: os.environ.get(key) for key in ("APP_DB", "APP_CREDENTIAL_FILE")}
    saved_security = sys.modules.pop("security", None)
    if sqlite:
        os.environ["APP_DB"] = str(data / db_name)
    else:
        os.environ.pop("APP_DB", None)
    os.environ["APP_CREDENTIAL_FILE"] = str(data / f"{folder}.local_admin_credentials")
    sys.path.insert(0, str(product_dir))
    try:
        spec = importlib.util.spec_from_file_location(f"industrial_suite_{product}", product_dir / "app.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(product_dir))
        sys.modules.pop("security", None)
        if saved_security is not None:
            sys.modules["security"] = saved_security
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


class _InProcessSyncTransport(httpx.BaseTransport):
    """Synchronous httpx transport that runs an ASGI app on the event loop.

    InventoryIQ calls DocFlow and Copilot with a blocking httpx.get() from
    synchronous endpoints, which Starlette runs in a worker thread; the call is
    handed back to the event loop and the worker thread waits for the result.
    """

    def __init__(self, apps: dict[str, object]):
        self._client = httpx.AsyncClient(mounts={
            origin: httpx.ASGITransport(app=app, raise_app_exceptions=False) for origin, app in apps.items()
        })

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        async def send() -> httpx.Response:
            response = await self._client.send(
                httpx.Request(request.method, request.url, headers=request.headers, content=request.read()),
            )
            await response.aread()
            return response

        try:
            upstream = anyio.from_thread.run(send)
        except RuntimeError as exc:  # not called from a worker thread
            raise httpx.ConnectError("In-process integration must run in a worker thread", request=request) from exc
        return httpx.Response(upstream.status_code, headers=upstream.headers, content=upstream.content, request=request)


def _route_inventory_integrations(inventory: types.ModuleType, apps: dict[str, object]) -> None:
    """Point InventoryIQ's source_get (httpx.get / httpx.RequestError) in-process."""
    client = httpx.Client(transport=_InProcessSyncTransport(apps))
    inventory.httpx = types.SimpleNamespace(get=client.get, RequestError=httpx.RequestError)


class _StripMountPrefix:
    """Present the mounted portal with the paths it had when served at "/".

    portal.py builds redirects and error responses from request.url.path (for
    example its /api/ JSON-vs-HTML decision), so it must not see the mount
    prefix. The frontend proxy maps the root-relative URLs it emits back under
    /industrial-suite for the browser.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            root = scope.get("root_path", "")
            path = scope["path"]
            if root and path.startswith(root):
                path = path[len(root):]
            raw = scope.get("raw_path")
            if raw is not None and root and raw.startswith(root.encode()):
                raw = raw[len(root.encode()):] or b"/"
            scope = {**scope, "path": path or "/", "raw_path": raw, "root_path": ""}
        await self.app(scope, receive, send)


def build_portal() -> object:
    data = data_dir()
    sqlite = storage_mode() == "sqlite"
    root = code_root()
    _configure_environment()

    # portal.py and the products import `shared` and `platform_security` from here.
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    modules = {product: _import_product(product, folder, db, data, root, sqlite) for product, (folder, db) in PRODUCTS.items()}
    apps = {_internal_origin(product): module.app for product, module in modules.items()}
    _route_inventory_integrations(modules["inventory"], {
        _internal_origin("docflow"): modules["docflow"].app,
        _internal_origin("copilot"): modules["copilot"].app,
    })

    spec = importlib.util.spec_from_file_location("industrial_suite_portal", root / "portal.py")
    portal = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = portal
    spec.loader.exec_module(portal)

    # What portal.py's lifespan would have created (a mounted app's lifespan
    # does not run), with the product calls routed in-process.
    portal.app.state.store = portal.PlatformStore(data / "platform.db") if sqlite else portal.PlatformStore()
    portal.app.state.http = httpx.AsyncClient(
        timeout=30,
        follow_redirects=False,
        mounts={origin: httpx.ASGITransport(app=app, raise_app_exceptions=False) for origin, app in apps.items()},
    )
    return portal.app


def mount_industrial_suite(app) -> None:
    """Register the Industrial Suite on the NxZenAI FastAPI app at /industrial-suite."""
    app.mount(MOUNT_PATH, _StripMountPrefix(build_portal()), name="industrial-suite")
