"""Authenticated dispatch from ``/api/industrial/<product>/<rest>`` to the product's ``/api/<rest>``.

A port of ``portal.proxy`` (the validated gateway) with the loopback HTTP hop replaced by the
in-process host. The authorization path is the gateway's own code, imported, not copied:

* session lookup            -> portal._require        (401 when signed out)
* product grant             -> session["products"]     (403)
* role/action authorization -> portal._can_proxy       (403, same path strings: "api/<rest>")
* request origin            -> configured frontend origins + this backend's own origin (403)
* product identity          -> portal.issue(portal._principal(s), portal.AUDIENCE[key])

Product responses pass through unchanged except for the same header filtering the gateway applied.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

import portal
from shared.storage import test_runs
from industrial.server.core.security import trusted_origin
from industrial.server.modules import host
from industrial.server.modules.registry import BY_KEY

METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"]
_DROP_RESPONSE = {"set-cookie", "content-security-policy", "x-frame-options", "content-type"}


def _test_run(req: Request) -> str | None:
    """The registered, open test run named by X-NxZenAI-Test-Run (Super Admin Data Reset), if any."""
    from shared.storage import get_database

    value = req.headers.get(test_runs.HEADER, "").strip()
    if not value:
        return None
    if not test_runs.RUN_ID.match(value):
        raise HTTPException(422, "Invalid test run id")
    if not get_database()[test_runs.RUNS].find_one({"_id": value, "status": "open"}, {"_id": 1}):
        raise HTTPException(409, "Test run is not registered; a Super Admin must create it in Data Management")
    return value


async def dispatch(key: str, rest: str, req: Request) -> Response:
    spec = BY_KEY[key]
    s = portal._require(req)
    if key not in s["products"]:
        raise HTTPException(403, "This product is not assigned to your account")
    path = "api/" + rest
    if not portal._can_proxy(s, key, path, req.method):
        raise HTTPException(403, "The assigned role does not permit this product action")
    if req.method not in ("GET", "HEAD", "OPTIONS") and not trusted_origin(req, req.app.state.settings.cors_origins):
        raise HTTPException(403, "Invalid request origin")
    run = _test_run(req)
    headers = {k: v for k, v in req.headers.items() if k.lower() not in portal.HOP and k.lower() != test_runs.HEADER}
    headers[portal.HEADER] = portal.issue(portal._principal(s), portal.AUDIENCE[key])
    headers["x-forwarded-prefix"] = spec.api_prefix
    target = "/" + path + ("?" + req.url.query if req.url.query else "")
    try:
        # Writes made while serving a request of a registered test run are attributed to it.
        with test_runs.active(run):
            r = await host.client(key).request(req.method, target, headers=headers, content=await req.body())
    except Exception:
        raise HTTPException(502, "Product service is unavailable")
    out = {k: v for k, v in r.headers.items() if k.lower() not in portal.HOP and k.lower() not in _DROP_RESPONSE}
    location = r.headers.get("location")
    if location:
        out["location"] = spec.api_prefix + location[4:] if location.startswith("/api/") else location
    return Response(r.content, status_code=r.status_code, headers=out, media_type=r.headers.get("content-type"))


def build_router(key: str) -> APIRouter:
    router = APIRouter(tags=[key])

    @router.api_route("/{rest:path}", methods=METHODS, include_in_schema=False)
    async def product_api(rest: str, req: Request):
        return await dispatch(key, rest, req)

    return router

