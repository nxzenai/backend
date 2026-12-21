"""Industrial Suite API as a sub-application of the main NxZenAI backend (mounted at /api/industrial).

Adapted from the standalone reference (NxZenAI_Industrial_Suite/backend/app/main.py). The routers,
the gateway dispatch and the in-process product host are the reference code; only the wiring
differs:

* routes are declared relative to the mount point (/api/industrial is added by the mount);
* identity comes from NxZenAI (industrial.server.auth.nxzenai), and the standalone password
  registration and bootstrap endpoints answer 410; invitations are accepted through
  industrial.server.auth.invitations, which creates or links the NxZenAI identity;
* the product host is started by the main backend's lifespan (industrial.start), because mounted
  applications do not run their own lifespan.

Being a separate ASGI application keeps the Industrial API responses byte-for-byte the same as the
standalone backend: the main backend's exception handlers (which reshape errors into APIResponse)
do not apply here, so the Industrial UI still receives ``{"detail": ...}``.
"""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from industrial.server.core.config import Settings
from industrial.server.core.security import SecurityHeadersMiddleware


class _ReadyMiddleware(BaseHTTPMiddleware):
    """503 until the product host has loaded (the main backend starts even if MongoDB is slow)."""

    async def dispatch(self, request, call_next):
        from industrial import runtime

        if not runtime.ready():
            return JSONResponse({"detail": "Industrial Suite is starting; retry shortly"}, status_code=503)
        return await call_next(request)


def build_app(settings: Settings) -> FastAPI:
    from industrial.server.auth import invitations, nxzenai
    from industrial.server.auth.router import admin_router, auth_router, platform_router
    from industrial.server.modules import data_management
    from industrial.server.modules.docflow.router import router as docflow_router
    from industrial.server.modules.energy_intelligence.router import router as energy_router
    from industrial.server.modules.industrial_copilot.router import router as copilot_router
    from industrial.server.modules.inventoryiq.router import router as inventory_router
    from industrial.server.modules.predictive_maintenance.router import router as maintenance_router
    from industrial.server.modules.qualityvision.router import router as quality_router

    app = FastAPI(title="NxZenAI Industrial Suite API", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.store = None
    app.state.settings = settings
    # Innermost first: identity re-check, then readiness, security headers, CORS headers.
    app.add_middleware(nxzenai.NxZenAIAccountMiddleware)
    app.add_middleware(_ReadyMiddleware)
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
        allow_headers=["Content-Type", "X-CSRF-Token", "X-Correlation-ID", "Accept", "Authorization", "X-NxZenAI-Test-Run"],
        expose_headers=["Content-Disposition", "X-Correlation-ID"],
        max_age=600,
    )

    @app.get("/health")
    def health():
        return {"status": "healthy", "service": "nxzenai-industrial-suite"}

    app.include_router(nxzenai.router)  # first: overrides the standalone password flows
    app.include_router(invitations.router)  # invitation onboarding (creates/links the NxZenAI identity)
    app.include_router(auth_router, prefix="/auth")
    app.include_router(admin_router, prefix="/admin")
    app.include_router(data_management.router)  # Super Admin test-data reset
    app.include_router(platform_router)
    app.include_router(docflow_router, prefix="/docflow")
    app.include_router(copilot_router, prefix="/copilot")
    app.include_router(inventory_router, prefix="/inventory")
    app.include_router(quality_router, prefix="/quality")
    app.include_router(maintenance_router, prefix="/maintenance")
    app.include_router(energy_router, prefix="/energy")
    return app
