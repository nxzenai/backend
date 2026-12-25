from fastapi import Depends

from app.modules.auth.dependencies import get_current_user
from fastapi import APIRouter

from app.core.database.mongodb import MongoDB
from app.shared.responses import APIResponse
router = APIRouter(prefix="/system", tags=["System"])


@router.get(
    "/health/database",
    response_model=APIResponse,
)
async def database_health():

    await MongoDB.client.admin.command("ping")

    return APIResponse(
        success=True,
        message="Database connection is healthy.",
        data={
            "database": "healthy"
        },
    )
@router.get("/protected")
async def protected_route(
    current_user=Depends(get_current_user),
):

    return {
        "authenticated": True,
        "user": current_user,
    }
