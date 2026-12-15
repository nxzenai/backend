"""NxZenAI identity adapter: NxZenAI is the identity authority for the integrated Industrial Suite.

    NxZenAI authenticated user (Bearer JWT, users in ai_studio_db)
            |  POST /api/industrial/auth/nxzenai-session
            v
    Industrial auth adapter  -- maps the NxZenAI account to the Industrial platform user with the
            |                   same (normalized) email; no passwords are read, copied or created
            v
    Industrial permissions   -- the existing Industrial role, product grants, organization scope,
                                CSRF and session rules (platform_security / portal), unchanged

Rules:
* The NxZenAI account must pass NxZenAI's own checks (active status, access window, organization
  validity) and hold the NxZenAI module ``industrial_suite`` (Super Admin always does; other users
  need an explicit grant, and organization module ceilings apply).
* The Industrial platform must already hold an active user with that email. Nothing is created
  on the fly: an unmapped account gets 403.
* The Industrial session is the existing platform session (same cookie and CSRF token); it never
  outlives the NxZenAI token that created it, and every request re-checks the NxZenAI account,
  so suspending a NxZenAI user or revoking ``industrial_suite`` removes Industrial access at once.
* Self-registration and bootstrap of the standalone platform are disabled here. Password sign-in
  with existing Industrial credentials (/industrial-suite/login, after an Industrial-only sign-out)
  is allowed; its session is subject to the same per-request NxZenAI account check.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import anyio.to_thread
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

import portal

SESSION_MAX_SECONDS = 28800  # the platform's own session lifetime
INDUSTRIAL_PATH = "/api/industrial"  # maps to the NxZenAI module "industrial_suite"
SSO_EVENT = "login.nxzenai_sso"
DISABLED_DETAIL = "Sign in to NxZenAI; Industrial Suite uses your NxZenAI account"

router = APIRouter(tags=["nxzenai-identity"])


@dataclass(frozen=True)
class NxZenAIUser:
    id: str
    email: str
    role: str
    organization_id: str | None


class IdentityError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


async def _authorize(user) -> NxZenAIUser:
    """NxZenAI's own account and module checks (app.modules.auth.access_control), unchanged."""
    from app.core.exceptions.custom import AIStudioException
    from app.modules.auth.access_control import authorize_user
    from app.core.database import get_database

    try:
        user = await authorize_user(user, get_database(), INDUSTRIAL_PATH)
    except AIStudioException as exc:
        raise IdentityError(exc.status_code, exc.message) from exc
    return NxZenAIUser(id=str(user.id), email=str(user.email), role=user.role, organization_id=user.organization_id)


async def user_from_bearer(request: Request) -> tuple[NxZenAIUser, int]:
    """(NxZenAI user, token expiry) from the request's Authorization: Bearer token."""
    from app.core.database import get_database
    from app.core.security.jwt import decode_access_token
    from app.modules.auth.repository import AuthRepository

    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise IdentityError(401, "NxZenAI sign-in required")
    payload = decode_access_token(token.strip())
    if not payload or not payload.get("sub"):
        raise IdentityError(401, "Invalid or expired NxZenAI session")
    try:
        user = await AuthRepository(get_database()).get_by_id(str(payload["sub"]))
    except Exception as exc:  # malformed id or database unavailable
        raise IdentityError(401, "Invalid or expired NxZenAI session") from exc
    if user is None:
        raise IdentityError(401, "Invalid or expired NxZenAI session")
    return await _authorize(user), int(payload.get("exp") or 0)


async def user_from_email(email: str) -> NxZenAIUser:
    """The NxZenAI account behind an Industrial session (re-checked on every request)."""
    from app.core.database import get_database
    from app.modules.auth.repository import AuthRepository

    user = await AuthRepository(get_database()).get_by_email(email)
    if user is None:
        raise IdentityError(401, "No NxZenAI account for this Industrial session")
    return await _authorize(user)


def _store(request: Request):
    return request.app.state.store


@router.post("/auth/nxzenai-session")
async def nxzenai_session(request: Request):
    """Exchange a valid NxZenAI sign-in for the Industrial platform session (no second login)."""
    try:
        nx, expires = await user_from_bearer(request)
    except IdentityError as exc:
        raise HTTPException(exc.status, exc.detail)
    store = _store(request)
    industrial = await anyio.to_thread.run_sync(store.user_by_email, nx.email)
    if not industrial:
        raise HTTPException(403, "Your NxZenAI account is not enabled in Industrial Suite. Ask an Industrial Suite administrator for access.")
    previous = request.cookies.get(portal.COOKIE, "")
    if previous:
        await anyio.to_thread.run_sync(store.revoke, previous)
    lifetime = SESSION_MAX_SECONDS if not expires else min(SESSION_MAX_SECONDS, expires - int(time.time()))
    if lifetime < 30:
        raise HTTPException(401, "Your NxZenAI session has expired; sign in again")
    try:
        token, csrf = await anyio.to_thread.run_sync(store.create_session, industrial["id"], lifetime)
    except PermissionError:
        raise HTTPException(403, "Your Industrial Suite account is unavailable")
    await anyio.to_thread.run_sync(
        store.audit, industrial["email"], SSO_EVENT,
        f"nxzenai_user={nx.id}; nxzenai_role={nx.role}; org={industrial['organization_id']}")
    response = JSONResponse({"email": industrial["email"], "role": industrial["role"],
                             "organization": industrial["organization_id"], "products": industrial["products"]})
    portal._set_session(response, token, csrf)
    return response


NOT_PROVISIONED_DETAIL = (
    "Industrial Suite account is not provisioned for NxZenAI sign-in. "
    "Ask an administrator to enable your NxZenAI account for Industrial Suite."
)


@router.post("/auth/login")
async def password_login(data: portal.LoginInput, request: Request):
    """Password sign-in with existing Industrial credentials (portal.local_login), fail-closed.

    Every Industrial session must belong to an eligible NxZenAI account (NxZenAIAccountMiddleware
    revokes it otherwise). That is checked here before a session is issued, so an account without
    one is refused with 403 instead of receiving a session that is revoked on its next request,
    which would send the browser into the NxZenAI exchange as whoever is signed in to NxZenAI.
    The session is created for the authenticated Industrial user itself; its stored role is used.
    """
    store = _store(request)
    client_key = request.client.host if request.client else "local"
    try:
        user = await anyio.to_thread.run_sync(store.authenticate, data.email, data.password, client_key)
    except (ValueError, PermissionError):
        raise HTTPException(401, "Invalid email or password")
    except RuntimeError as exc:
        raise HTTPException(429, str(exc))
    if not user:
        raise HTTPException(401, "Invalid email or password")
    # A different person has signed in on this browser: the previous Industrial session ends
    # whether or not this sign-in is accepted.
    previous = request.cookies.get(portal.COOKIE, "")
    if previous:
        await anyio.to_thread.run_sync(store.revoke, previous)
    try:
        await user_from_email(user["email"])
    except IdentityError as exc:
        await anyio.to_thread.run_sync(store.audit, user["email"], "login.refused_not_provisioned", exc.detail)
        refused = JSONResponse({"detail": NOT_PROVISIONED_DETAIL}, status_code=403)
        refused.delete_cookie(portal.COOKIE, path="/")
        refused.delete_cookie(portal.CSRF_COOKIE, path="/")
        return refused
    try:
        token, csrf = await anyio.to_thread.run_sync(store.create_session, user["id"])
    except PermissionError:
        raise HTTPException(403, "Your Industrial Suite account is unavailable")
    response = JSONResponse({"email": user["email"], "role": user["role"]})
    portal._set_session(response, token, csrf)
    return response


@router.post("/auth/register")
@router.post("/auth/bootstrap")
def password_flows_disabled():
    """Self-registration and bootstrap of the standalone platform stay disabled in NxZenAI."""
    return JSONResponse({"detail": DISABLED_DETAIL}, status_code=410)


class NxZenAIAccountMiddleware(BaseHTTPMiddleware):
    """Every request on an Industrial session re-checks the owning NxZenAI account.

    A session whose NxZenAI account is missing, inactive, outside its access window, in an inactive
    organization, or without the ``industrial_suite`` module is revoked and answered with 401, so
    the browser returns to the NxZenAI sign-in hop instead of keeping stale access.
    """

    async def dispatch(self, request, call_next):
        token = request.cookies.get(portal.COOKIE, "")
        if token and not request.url.path.endswith("/auth/nxzenai-session"):
            store = _store(request)
            session = await anyio.to_thread.run_sync(store.session, token)
            if session:
                try:
                    await user_from_email(session["email"])
                except IdentityError as exc:
                    await anyio.to_thread.run_sync(store.revoke, token)
                    await anyio.to_thread.run_sync(store.audit, session["email"], "session.revoked_by_nxzenai", exc.detail)
                    response = JSONResponse({"detail": "Sign-in required"}, status_code=401)
                    response.delete_cookie(portal.COOKIE, path="/")
                    response.delete_cookie(portal.CSRF_COOKIE, path="/")
                    return response
        return await call_next(request)
