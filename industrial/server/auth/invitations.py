"""Integrated invitation onboarding: an Industrial invitation creates or links the NxZenAI identity.

    /industrial-suite/invite/accept?token=...   (frontend page; never goes through the SSO hop)
            |  POST /api/industrial/auth/invitations/preview   what the invitation grants
            |  POST /api/industrial/auth/invitations/accept    onboarding, then the Industrial session
            v
    NxZenAI identity     -- new email: an account is created with exactly the invited email, the
                            least-privileged role (trainee), no organization and the module
                            industrial_suite; existing email: the person must be signed in to NxZenAI
                            as that exact account (Bearer token), and only industrial_suite is added
    Industrial identity  -- the invitation's organization, role and product grants, applied in one
                            transaction that also consumes the invitation

Rules kept from the standalone platform (platform_security.register_invited): the token is matched by
its SHA-256 hash, and must be unused, unrevoked and unexpired; the email is compared in constant time;
Super Admin is never granted by invitation; the invitation is marked used inside the same transaction
that writes the Industrial user, so it is consumed only when onboarding succeeds. The NxZenAI change
is made first and undone if the Industrial transaction fails, so a failure never leaves a
half-consumed invitation or an orphaned NxZenAI account.

Nothing here infers an organization or a permission from the email domain. Passwords and invitation
tokens are never logged or audited.
"""
from __future__ import annotations

import hmac
import json
import re
import time

import anyio.to_thread
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import platform_security as ps
import portal
from industrial.server.auth import nxzenai
from industrial.server.core.security import trusted_origin

router = APIRouter(tags=["invitations"])

TOKEN_FORMAT = re.compile(r"[A-Za-z0-9_-]{20,256}")
NXZENAI_ROLE = "trainee"  # least-privileged NxZenAI role (dashboard only); see app.modules.auth.constants
MODULE = "industrial_suite"
INVITABLE_ROLES = frozenset(r for r in ps.ROLES if r != "super_admin")
NXZENAI_PASSWORD_MAX = 200  # NxZenAI's own limit (app.modules.users.schemas.UserCreate)

INVALID = "This invitation link is not valid. Check that you copied the whole link."
STATE_DETAIL = {
    "revoked": "This invitation was revoked by an administrator.",
    "used": "This invitation has already been accepted.",
    "expired": "This invitation has expired. Ask your administrator for a new one.",
}
SIGN_IN_REQUIRED = "An NxZenAI account already exists for this email. Sign in as that account to accept the invitation."
MISMATCH = "This invitation is for another account."


class TokenInput(BaseModel):
    token: str = Field(min_length=1, max_length=512)


class AcceptInput(TokenInput):
    password: str | None = Field(default=None, max_length=512)
    full_name: str | None = Field(default=None, max_length=120)


class Refused(Exception):
    def __init__(self, status: int, detail: str, reason: str, code: str = "invalid"):
        super().__init__(detail)
        self.status, self.detail, self.reason, self.code = status, detail, reason, code
        self.audited = False


def _response(exc: Refused) -> JSONResponse:
    return JSONResponse({"detail": exc.detail, "code": exc.code}, status_code=exc.status)


def _store(request: Request):
    return request.app.state.store


# --- Invitation (Industrial store) ------------------------------------------------------------

def _validated(store, token: str) -> tuple[dict, list[str], dict]:
    """The pending invitation for this token, its product grants and its organization, or Refused."""
    if not TOKEN_FORMAT.fullmatch(token):
        raise Refused(404, INVALID, "malformed")
    inv = store.s.one("invitations", {"token_hash": ps._hash(token)})
    if not inv:
        raise Refused(404, INVALID, "unknown")
    for state in ("revoked", "used"):
        if inv.get(state):
            raise Refused(410, STATE_DETAIL[state], f"{state}; invitation={inv['id']}", state)
    if int(inv["expires"]) <= int(time.time()):
        raise Refused(410, STATE_DETAIL["expired"], f"expired; invitation={inv['id']}", "expired")
    if inv.get("role") not in INVITABLE_ROLES:
        raise Refused(403, "This invitation grants a role that cannot be assigned by invitation.",
                      f"role_not_invitable; invitation={inv['id']}")
    try:
        products = sorted(set(json.loads(inv["products"])))
    except (TypeError, ValueError):
        products = []
    if not products or any(p not in ps.PRODUCTS for p in products):
        raise Refused(403, "This invitation has invalid product grants.", f"invalid_products; invitation={inv['id']}")
    org = store.s.one("organizations", {"_id": inv["organization_id"], "status": "active"})
    if not org:
        raise Refused(403, "The organization for this invitation is not active.", f"organization_inactive; invitation={inv['id']}")
    return inv, products, org


async def _check(store, token: str) -> tuple[dict, list[str], dict]:
    try:
        return await anyio.to_thread.run_sync(_validated, store, token)
    except Refused as exc:
        await anyio.to_thread.run_sync(store.audit, "anonymous", "invitation.refused", exc.reason)
        exc.audited = True
        raise


def _onboard(store, token: str, email: str, nxzenai_id: str) -> tuple[dict, int, str]:
    """Create or activate the Industrial user from the invitation and consume it, atomically."""
    now = int(time.time())

    def work(session):
        inv = store.s.one("invitations", {"token_hash": ps._hash(token), "used": 0, "revoked": 0,
                                          "expires": {"$gt": now}}, session=session)
        if not inv or not hmac.compare_digest(inv["email"], email):
            raise Refused(409, "This invitation is no longer valid.", "consumed_concurrently", "used")
        if inv["role"] not in INVITABLE_ROLES:
            raise Refused(403, "This invitation grants a role that cannot be assigned by invitation.",
                          f"role_not_invitable; invitation={inv['id']}")
        products = sorted(set(json.loads(inv["products"])))
        existing = store.s.one("users", {"email": email}, session=session)
        if existing:
            if existing["role"] == "super_admin":
                raise Refused(409, "This Industrial Suite account cannot be changed by invitation.",
                              f"existing_super_admin; invitation={inv['id']}")
            if existing["organization_id"] != inv["organization_id"]:
                raise Refused(409, "Your Industrial Suite account belongs to another organization. Ask an administrator to move it.",
                              f"existing_other_organization; invitation={inv['id']}")
            uid = existing["id"]
            # auth_epoch +1 invalidates every earlier Industrial session of this user.
            store.s.col("users").update_one({"id": uid}, {"$set": {"role": inv["role"], "status": "active"},
                                                          "$inc": {"auth_epoch": 1}}, session=session)
            store.s.delete("product_grants", {"user_id": uid}, session=session)
            event = "industrial_user.activated"
        else:
            uid = store.s.insert("users", {
                "external_sub": f"nxzenai:{nxzenai_id}", "email": email, "organization_id": inv["organization_id"],
                "role": inv["role"], "status": "active", "created": now, "auth_source": "nxzenai", "auth_epoch": 0,
            }, session=session)
            event = "industrial_user.created"
        for product in products:
            store.s.insert("product_grants", {"user_id": uid, "product": product}, session=session,
                           key={"user_id": uid, "product": product})
        if not store.s.update("invitations", {"id": inv["id"], "used": 0, "revoked": 0},
                              {"used": 1, "accepted": now}, session=session):
            raise Refused(409, "This invitation is no longer valid.", "consumed_concurrently", "used")
        store.s.update("sessions", {"user_id": uid}, {"revoked": 1}, session=session, many=True)
        return inv, uid, event

    return store.transaction(work)


# --- NxZenAI identity --------------------------------------------------------------------------

async def _nxzenai_by_email(db, email: str):
    """The NxZenAI account with this exact email, compared case-insensitively (legacy rows)."""
    from app.modules.auth.models import UserModel

    document = await db.users.find_one({"email": {"$regex": f"^{re.escape(email)}$", "$options": "i"}})
    if not document:
        return None
    document["id"] = str(document.pop("_id"))
    return UserModel(**document)


async def _nxzenai_from_bearer(request: Request):
    """(NxZenAI account, token expiry) for the request's Bearer token; None without one."""
    from app.core.database import get_database
    from app.core.security.jwt import decode_access_token
    from app.modules.auth.repository import AuthRepository

    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return None
    payload = decode_access_token(token.strip())
    if not payload or not payload.get("sub"):
        raise Refused(401, "Your NxZenAI session has expired. Sign in again.", "nxzenai_token_invalid", "signed_out")
    try:
        user = await AuthRepository(get_database()).get_by_id(str(payload["sub"]))
    except Exception:
        user = None
    if user is None:
        raise Refused(401, "Your NxZenAI session has expired. Sign in again.", "nxzenai_token_invalid", "signed_out")
    return user, int(payload.get("exp") or 0)


def _same_email(a: str, b: str) -> bool:
    try:
        return hmac.compare_digest(ps.normalize_email(a), ps.normalize_email(b))
    except ValueError:
        return False


async def _ensure_module(db, user) -> bool:
    """Make sure the account holds industrial_suite; True when this call added it.

    Only ``industrial_suite`` is added to ``allowed_modules``; nothing else on the account changes.
    An explicit denial or an organization ceiling set by a NxZenAI administrator is respected.
    """
    from bson import ObjectId

    from app.core.exceptions.custom import AIStudioException
    from app.modules.auth.access_control import authorize_user, effective_modules, ensure_account_active

    try:
        ensure_account_active(user)
        if MODULE in await effective_modules(user, db):
            return False
    except AIStudioException as exc:
        raise Refused(403, exc.message, f"nxzenai_account_unavailable; nxzenai_user={user.id}", "account_unavailable")
    if MODULE in user.denied_modules:
        raise Refused(403, "Industrial Suite access was removed from your NxZenAI account by an administrator.",
                      f"module_denied; nxzenai_user={user.id}", "account_unavailable")
    await db.users.update_one({"_id": ObjectId(user.id)}, {"$addToSet": {"allowed_modules": MODULE}})
    user.allowed_modules = [*user.allowed_modules, MODULE]
    try:
        await authorize_user(user, db, nxzenai.INDUSTRIAL_PATH)
    except AIStudioException as exc:
        await db.users.update_one({"_id": ObjectId(user.id)}, {"$pull": {"allowed_modules": MODULE}})
        raise Refused(403, exc.message, f"module_not_grantable; nxzenai_user={user.id}", "account_unavailable")
    return True


def _new_password(password: str | None) -> str:
    """NxZenAI's limits plus the Industrial platform's strength rules (the stricter of the two)."""
    if not password:
        raise Refused(422, "Choose a password for your new account.", "password_missing", "password")
    if len(password) > NXZENAI_PASSWORD_MAX:
        raise Refused(422, f"Password must contain 14 to {NXZENAI_PASSWORD_MAX} characters", "password_policy", "password")
    try:
        ps.validate_password(password)
    except ValueError as exc:
        raise Refused(422, str(exc), "password_policy", "password")
    return password


async def _create_nxzenai(db, email: str, password: str, full_name: str | None):
    from pymongo.errors import DuplicateKeyError

    from app.core.security.password import hash_password
    from app.modules.auth.models import UserModel
    from app.modules.auth.repository import AuthRepository

    local = email.split("@", 1)[0]
    name = (full_name or "").strip() or local
    user = UserModel(
        email=email, username=local, full_name=name, hashed_password=hash_password(password),
        role=NXZENAI_ROLE, organization_id=None, allowed_modules=[MODULE],
        account_status="active", is_active=True, is_verified=True,
    )
    try:
        return await AuthRepository(db).create_user(user)
    except DuplicateKeyError:
        raise Refused(409, SIGN_IN_REQUIRED, "nxzenai_account_exists", "sign_in_required")


async def _nxzenai_audit(action: str, user_id: str, organization: str, metadata: dict) -> None:
    from app.core.audit import log_event

    await log_event("admin_audit_logs", action, "user_management", owner_id=user_id, metadata={
        "source": "industrial_invitation", "industrial_organization": organization, **metadata})


# --- Endpoints -----------------------------------------------------------------------------------

@router.post("/auth/invitations/preview")
async def preview(data: TokenInput, request: Request):
    """What the invitation grants, for the acceptance page. Holding the token is the authorization."""
    from app.core.database import get_database

    store = _store(request)
    try:
        inv, products, org = await _check(store, data.token)
    except Refused as exc:
        return _response(exc)
    return {
        "email": inv["email"],
        "organization": {"id": org["id"], "name": org.get("name") or org["id"]},
        "role": inv["role"],
        "products": [{"id": p, "name": portal.PRODUCT_CONFIG[p][0]} for p in products],
        "expires_at": int(inv["expires"]),
        "nxzenai_account": await _nxzenai_by_email(get_database(), inv["email"]) is not None,
    }


@router.post("/auth/invitations/accept")
async def accept(data: AcceptInput, request: Request):
    """Onboard the invited person and open their Industrial session.

    * Bearer token present: it must belong to the invited email (otherwise 409 account_mismatch and
      nothing changes); the existing account is linked.
    * No Bearer token: allowed only when no NxZenAI account has the invited email (otherwise 409
      sign_in_required); a new account is created with the password supplied here.
    """
    from app.core.database import get_database
    from app.core.security.jwt import create_access_token, decode_access_token
    from app.modules.auth.repository import AuthRepository

    store, db = _store(request), get_database()
    if not trusted_origin(request, request.app.state.settings.cors_origins):
        # A browser on another site must not be able to sign a visitor in through an invitation.
        return JSONResponse({"detail": "Untrusted origin", "code": "invalid"}, status_code=403)
    created = None
    granted = False
    try:
        inv, products, org = await _check(store, data.token)
        email = inv["email"]
        signed_in = await _nxzenai_from_bearer(request)
        if signed_in:
            nx_user, expires = signed_in
            if not _same_email(str(nx_user.email), email):
                raise Refused(409, MISMATCH, f"account_mismatch; invitation={inv['id']}; nxzenai_user={nx_user.id}",
                              "account_mismatch")
            issued = None
        else:
            if await _nxzenai_by_email(db, email) is not None:
                raise Refused(409, SIGN_IN_REQUIRED, f"sign_in_required; invitation={inv['id']}", "sign_in_required")
            password = _new_password(data.password)
            nx_user = created = await _create_nxzenai(db, email, password, data.full_name)
            issued = create_access_token({"sub": nx_user.id, "email": nx_user.email, "role": nx_user.role})
            expires = int((decode_access_token(issued) or {}).get("exp") or 0)
        granted = created is None and await _ensure_module(db, nx_user)
        try:
            inv, uid, event = await anyio.to_thread.run_sync(_onboard, store, data.token, email, str(nx_user.id))
        except Refused:
            raise
        except Exception as exc:  # database failure: the NxZenAI side is undone below
            raise Refused(503, "The invitation could not be completed. Please try again.", "onboarding_failed",
                          "unavailable") from exc
    except Refused as exc:
        from bson import ObjectId

        if created is not None:
            await db.users.delete_one({"_id": ObjectId(created.id)})
        elif granted:
            await db.users.update_one({"_id": ObjectId(nx_user.id)}, {"$pull": {"allowed_modules": MODULE}})
        if not exc.audited:
            await anyio.to_thread.run_sync(store.audit, "anonymous", "invitation.refused", exc.reason)
        return _response(exc)

    org_id = inv["organization_id"]
    target = f"invitation={inv['id']}; org={org_id}; role={inv['role']}; products={','.join(products)}; nxzenai_user={nx_user.id}"
    if created is not None:
        await anyio.to_thread.run_sync(store.audit, email, "nxzenai_identity.created", f"nxzenai_user={nx_user.id}; nxzenai_role={NXZENAI_ROLE}")
        await _nxzenai_audit("user_created_by_invitation", str(nx_user.id), org_id,
                             {"role": NXZENAI_ROLE, "modules": [MODULE]})
    if created is not None or granted:
        await anyio.to_thread.run_sync(store.audit, email, "nxzenai_module.granted", f"nxzenai_user={nx_user.id}; module={MODULE}")
        if granted:
            await _nxzenai_audit("module_granted_by_invitation", str(nx_user.id), org_id, {"module": MODULE})
    await anyio.to_thread.run_sync(store.audit, email, event, target)
    await anyio.to_thread.run_sync(store.audit, email, "invitation.accepted", target)

    previous = request.cookies.get(portal.COOKIE, "")
    if previous:
        await anyio.to_thread.run_sync(store.revoke, previous)
    lifetime = nxzenai.SESSION_MAX_SECONDS if not expires else min(nxzenai.SESSION_MAX_SECONDS, expires - int(time.time()))
    body = {"email": email, "role": inv["role"], "organization": org_id, "products": products,
            "redirect": "/industrial-suite/"}
    if issued:
        body["access_token"] = issued
        body["is_first_login"] = await AuthRepository(db).update_last_login(str(nx_user.id))
    if lifetime < 30:  # onboarding is complete; the browser needs a fresh NxZenAI sign-in
        body["redirect"] = "/login"
        return JSONResponse(body)
    token, csrf = await anyio.to_thread.run_sync(store.create_session, uid, lifetime)
    await anyio.to_thread.run_sync(store.audit, email, nxzenai.SSO_EVENT, f"invitation={inv['id']}; nxzenai_user={nx_user.id}")
    response = JSONResponse(body)
    portal._set_session(response, token, csrf)
    return response
