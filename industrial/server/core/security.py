"""HTTP security posture carried over unchanged from the legacy gateway (portal.py)."""
from starlette.middleware.base import BaseHTTPMiddleware

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self'; connect-src 'self'; frame-ancestors 'none'",
    "Cache-Control": "no-store",
}


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        response = await call_next(request)
        response.headers.update(SECURITY_HEADERS)
        return response


def trusted_origin(request, cors_origins) -> bool:
    """Gateway origin rule, widened from the gateway's own origin to the configured frontend origins.

    Like portal.proxy, a missing Origin header is accepted (non-browser clients) and a present one
    must match exactly.
    """
    origin = request.headers.get("origin", "")
    if not origin:
        return True
    own = f"{request.url.scheme}://{request.headers.get('host', '')}"
    return origin.rstrip("/") in {*cors_origins, own.rstrip("/")}
