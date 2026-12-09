from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1 import api_router
from app.core.config.settings import settings
from app.core.exceptions.handlers import register_exception_handlers
from app.lifespan import lifespan
from app.core.audit import AuditMiddleware
from routers.leads import router as lead_router
from industrial_suite import mount_industrial_suite

app = FastAPI(
    title="NXZENAI API",
    version="1.0.0",
    lifespan=lifespan,
)

# Both frontends are served by the merged deployment. Keep the local development
# ports as well as the production domain enabled for compatibility.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://www.nxzenai.com",
        #"http://localhost:3000",
        #"http://127.0.0.1:3000",
        #"http://localhost:3001"
    ],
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

# Industrial Suite: gateway + six tools, in this process, under /industrial-suite.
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
