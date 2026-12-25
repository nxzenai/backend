from bson.errors import InvalidId
from fastapi import Depends, Request
from fastapi.security import (
    HTTPAuthorizationCredentials,
    HTTPBearer,
)
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.core.database import get_database
from app.core.exceptions.custom import AIStudioException
from app.core.security.jwt import decode_access_token
from app.modules.auth.models import UserModel
from app.modules.auth.repository import AuthRepository
from app.modules.auth.service import AuthService
from app.core.audit import actor
from app.modules.auth.access_control import authorize_user

# --------------------------------------------------
# HTTP Bearer Security
# --------------------------------------------------

security = HTTPBearer(auto_error=False)


# --------------------------------------------------
# Auth Service Dependency
# --------------------------------------------------


def get_auth_service(
    db: AsyncIOMotorDatabase = Depends(get_database),
) -> AuthService:
    return AuthService(db)


# --------------------------------------------------
# Current Authenticated User
# --------------------------------------------------


async def get_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
    db: AsyncIOMotorDatabase = Depends(get_database),
) -> UserModel:
    """
    Returns the currently authenticated user.
    """

    if credentials is None:
        raise AIStudioException(
            message="Authentication required.",
            status_code=401,
            error_code="AUTHENTICATION_REQUIRED",
        )

    token = credentials.credentials

    payload = decode_access_token(token)

    if payload is None:
        raise AIStudioException(
            message="Invalid or expired token.",
            status_code=401,
            error_code="INVALID_TOKEN",
        )

    user_id = payload.get("sub")

    if not user_id:
        raise AIStudioException(
            message="Invalid token.",
            status_code=401,
            error_code="INVALID_TOKEN",
        )

    repository = AuthRepository(db)

    try:
        user = await repository.get_by_id(str(user_id))
    except (InvalidId, TypeError):
        # A subject that is not a user ObjectId can never identify an account.
        raise AIStudioException(
            message="Invalid token.",
            status_code=401,
            error_code="INVALID_TOKEN",
        ) from None

    if user is None:
        raise AIStudioException(
            message="User not found.",
            status_code=404,
            error_code="USER_NOT_FOUND",
        )

    actor.set((user.id, user.role))
    return await authorize_user(user, db, request.url.path)
