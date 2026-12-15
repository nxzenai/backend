"""maintenance module: thin router over the validated legacy implementation (see app.modules.gateway)."""
from industrial.server.modules.gateway import build_router

router = build_router("maintenance")
