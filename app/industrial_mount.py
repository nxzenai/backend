"""Mounts the NxZenAI Industrial Suite (/api/industrial/*) on a main backend application.

Shared by both entrypoints (``main:app``, used by start.sh/Procfile, and ``app.main:app``) so the
Industrial API is available whichever one is served. The Industrial API is a separate ASGI
sub-application, so it keeps its own error format, security headers and CSRF/session rules.
Identity comes from NxZenAI (industrial/server/auth/nxzenai.py). app.lifespan starts its runtime
when ``app.state.industrial_app`` is set.
"""
from fastapi import FastAPI

from app.core.config.settings import settings


def mount_industrial_suite(app: FastAPI) -> None:
    from industrial import runtime as industrial_runtime
    from industrial.server.main import build_app as build_industrial_app

    if settings.industrial_database_name in {
        settings.database_name,
        settings.marketing_database_name,
        settings.audit_database_name,
    }:
        raise ValueError("INDUSTRIAL_DB must be separate from STUDIO_DB, LEADS_DB and AUDIT_DB.")

    industrial_app = build_industrial_app(
        industrial_runtime.configure(
            environment=settings.environment,
            cors_origins=settings.cors_origins,
            database_name=settings.industrial_database_name,
        )
    )
    app.state.industrial_app = industrial_app
    app.mount("/api/industrial", industrial_app)
