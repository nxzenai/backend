from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1 import api_router
from app.core.config.settings import settings
from app.core.exceptions.handlers import register_exception_handlers
from app.lifespan import lifespan
from app.core.audit import AuditMiddleware
from app.core.request_limits import UploadLimitMiddleware
from app.industrial_mount import mount_industrial_suite
from routers.leads import router as lead_router

app = FastAPI(
    title="NXZENAI API",
    version="1.0.0",
    lifespan=lifespan,
)

# Multipart size/anonymous limits enforced while the body streams in (inside CORS so errors stay readable).
app.add_middleware(UploadLimitMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global exception handlers for the AI Studio modules (auth, crm, datasets, etc.)
app.add_middleware(AuditMiddleware)
register_exception_handlers(app)

# ---------------------------------------------------------
# Routers
# ---------------------------------------------------------

# Legacy public marketing site API (lead capture form on nxzenai.com)
app.include_router(lead_router)

# AI Studio API consumed by the dashboard/studio frontend (/api/v1/...)
app.include_router(api_router)

# NxZenAI Industrial Suite (/api/industrial/*), started by app.lifespan
mount_industrial_suite(app)


@app.get("/")
async def root():
    return {
        "message": "NXZENAI Backend Running"
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy"
    }
