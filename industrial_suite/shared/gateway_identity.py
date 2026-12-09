"""Signed, short-lived identity assertions shared by the local gateway and services."""
import base64
import hashlib
import hmac
import json
import os
import time

HEADER = "x-nxzenai-principal"
ISSUER = "nxzenai-local-gateway"


class AssertionError(ValueError):
    pass


def _b64e(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _b64d(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def signing_key() -> bytes:
    key = os.environ.get("NXZENAI_GATEWAY_SIGNING_KEY", "").encode()
    if len(key) < 32:
        raise RuntimeError("NXZENAI_GATEWAY_SIGNING_KEY must contain at least 32 bytes")
    return key


def issue(principal: dict, audience: str, lifetime: int = 60, now: int | None = None) -> str:
    now = int(time.time() if now is None else now)
    claims = {
        "iss": ISSUER,
        "aud": audience,
        "iat": now,
        "exp": now + min(max(lifetime, 1), 120),
        "sub": principal["sub"],
        "email": principal["email"],
        "org": principal["org"],
        "role": principal["role"],
        "legacy_role": principal["legacy_role"],
        "permissions": sorted(set(principal.get("permissions", ()))),
        "sid": principal["sid"],
    }
    head = _b64e(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode())
    body = _b64e(json.dumps(claims, separators=(",", ":"), sort_keys=True).encode())
    signed = f"{head}.{body}".encode()
    return f"{head}.{body}.{_b64e(hmac.new(signing_key(), signed, hashlib.sha256).digest())}"


def verify(token: str, audience: str, now: int | None = None) -> dict:
    try:
        head, body, signature = token.split(".")
        header = json.loads(_b64d(head))
        claims = json.loads(_b64d(body))
    except Exception as exc:
        raise AssertionError("Malformed gateway identity assertion") from exc
    if header != {"alg": "HS256", "typ": "JWT"}:
        raise AssertionError("Unsupported gateway assertion algorithm")
    expected = hmac.new(signing_key(), f"{head}.{body}".encode(), hashlib.sha256).digest()
    if not hmac.compare_digest(expected, _b64d(signature)):
        raise AssertionError("Invalid gateway assertion signature")
    now = int(time.time() if now is None else now)
    if claims.get("iss") != ISSUER or claims.get("aud") != audience:
        raise AssertionError("Invalid gateway assertion issuer or audience")
    if not isinstance(claims.get("iat"), int) or claims["iat"] > now + 30:
        raise AssertionError("Invalid gateway assertion issue time")
    if not isinstance(claims.get("exp"), int) or claims["exp"] <= now or claims["exp"] - claims["iat"] > 120:
        raise AssertionError("Expired gateway identity assertion")
    for required in ("sub", "email", "org", "role", "legacy_role", "sid"):
        if not isinstance(claims.get(required), str) or not claims[required]:
            raise AssertionError(f"Missing gateway identity claim: {required}")
    if not isinstance(claims.get("permissions"), list):
        raise AssertionError("Invalid gateway permissions claim")
    return claims


def gateway_mode() -> bool:
    return os.environ.get("NXZENAI_GATEWAY_MODE") == "1"


def authenticate_request(request, audience: str) -> dict:
    token = request.headers.get(HEADER, "")
    claims = verify(token, audience)
    service_org = os.environ.get("NXZENAI_SERVICE_ORG", "")
    if service_org and not hmac.compare_digest(claims["org"], service_org):
        raise AssertionError("Gateway identity belongs to another organization")
    return claims
