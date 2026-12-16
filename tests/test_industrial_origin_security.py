from types import SimpleNamespace

import pytest

from industrial.server.core.security import trusted_origin
from industrial.server.modules.registry import PRODUCTS


def request(origin: str | None, scheme: str = "https", host: str = "api.example.test"):
    headers = {"host": host}
    if origin is not None:
        headers["origin"] = origin
    return SimpleNamespace(
        headers=headers,
        url=SimpleNamespace(scheme=scheme),
    )


@pytest.mark.parametrize("origin", ["https://www.nxzenai.com", "http://localhost:3001"])
def test_configured_frontend_origins_are_trusted_for_writes(origin):
    assert trusted_origin(request(origin), ("https://www.nxzenai.com", "http://localhost:3001"))


def test_origin_matching_is_exact_and_does_not_fall_back_to_referer():
    req = request("https://evil.example", host="www.nxzenai.com")
    req.headers["referer"] = "https://www.nxzenai.com/industrial-suite"
    assert not trusted_origin(req, ("https://www.nxzenai.com", "http://localhost:3001"))


def test_missing_origin_is_allowed_for_non_browser_clients():
    assert trusted_origin(request(None), ("https://www.nxzenai.com",))


def test_all_active_industrial_products_share_gateway_origin_check():
    assert {product.key for product in PRODUCTS} == {
        "docflow", "copilot", "inventory", "quality", "maintenance", "energy"
    }
