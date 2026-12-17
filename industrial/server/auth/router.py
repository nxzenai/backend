"""Single authentication authority for the unified backend.

The handlers below are thin wrappers around the validated gateway handlers in ``portal.py``
(which in turn use ``platform_security.PlatformStore`` and ``platform.db``). Nothing about
sessions, cookies, CSRF, rate limiting, invitations, bootstrap, roles, product grants,
organization scope or audit is re-implemented here; only the URL namespace changes:

    /api/auth/login        -> /api/industrial/auth/login
    /api/auth/register     -> /api/industrial/auth/register
    /api/auth/bootstrap    -> /api/industrial/auth/bootstrap
    /auth/logout           -> /api/industrial/auth/logout
    /api/auth/me           -> /api/industrial/auth/me
    /auth/google|callback  -> /api/industrial/auth/google|callback   (still 410: OAuth retired)
    /api/admin/*           -> /api/industrial/admin/*
    /api/products          -> /api/industrial/products               (+ in-process availability)
"""
from __future__ import annotations

import asyncio

from fastapi import APIRouter, Request

import portal
from industrial.server.modules import host
from industrial.server.modules.registry import BY_KEY

auth_router = APIRouter(tags=["auth"])
admin_router = APIRouter(tags=["admin"])
platform_router = APIRouter(tags=["platform"])


@auth_router.post("/login")
def login(data: portal.LoginInput, req: Request):
    return portal.local_login(data, req)


@auth_router.post("/register")
def register(data: portal.RegistrationInput, req: Request):
    return portal.local_register(data, req)


@auth_router.post("/bootstrap")
def bootstrap(data: portal.BootstrapInput, req: Request):
    return portal.bootstrap(data, req)


@auth_router.post("/logout")
def logout(req: Request):
    return portal.logout(req)


@auth_router.get("/me")
def me(req: Request):
    return portal.me(req)


@auth_router.api_route("/google", methods=["GET", "POST"])
@auth_router.api_route("/callback", methods=["GET", "POST"])
def oauth_retired():
    return portal.oauth_retired()


@admin_router.post("/invitations")
def invite(data: portal.InvitationInput, req: Request):
    """portal.invite, with the link pointing at the integrated acceptance page.

    The standalone page (/register?invite=) is not served in NxZenAI; the Team Access page prefixes
    this path with the site origin and /industrial-suite, so the link follows the host it was issued on.
    """
    result = portal.invite(data, req)
    _, _, token = result["registration_url"].partition("invite=")
    result["registration_url"] = "/invite/accept?token=" + token
    return result


@admin_router.post("/invitations/{invitation_id}/revoke")
def revoke_invitation(invitation_id: int, req: Request):
    return portal.revoke_invitation(invitation_id, req)


@admin_router.post("/organizations")
def create_organization(data: portal.OrganizationInput, req: Request):
    return portal.create_organization(data, req)


@admin_router.put("/users/{user_id}/access")
def update_user_access(user_id: int, data: portal.UserAccessInput, req: Request):
    return portal.update_user_access(user_id, data, req)


@admin_router.post("/users/{user_id}/revoke-sessions")
def revoke_user_sessions(user_id: int, req: Request):
    return portal.revoke_user_sessions(user_id, req)


@admin_router.get("/overview")
def overview(req: Request):
    return portal.overview(req)


@platform_router.get("/products")
async def products(req: Request):
    """Same body as the gateway's /api/products, plus the dashboard's availability check."""
    s = portal._require(req)
    keys = [p for p in s["products"] if p in BY_KEY]
    available = await asyncio.gather(*(host.health(p) for p in keys))
    return {
        "products": [
            {"id": p, "name": portal.PRODUCT_CONFIG[p][0], "url": f"/{p}/", "description": portal.PRODUCT_CONFIG[p][1],
             "mark": portal.PRODUCT_MARK[p], "available": ok, "api": BY_KEY[p].api_prefix}
            for p, ok in zip(keys, available)
        ],
        "authentication": "Central local email and password",
    }
