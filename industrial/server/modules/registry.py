"""The six active Industrial Suite modules.

``key`` is the gateway product id (used for grants, permissions and API prefixes), ``folder`` is
the validated legacy implementation, ``audience`` is the signed-identity audience the product
verifies (identical to the gateway's AUDIENCE map). Knowledge Assistant and Training Hub are
intentionally absent: they stay disabled and are never loaded.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class ProductSpec:
    key: str
    folder: str
    package: str
    api_prefix: str

    @property
    def audience(self) -> str:
        return self.folder

    @property
    def internal_host(self) -> str:
        return f"{self.folder}.internal"


PRODUCTS = (
    ProductSpec("docflow", "docflow", "docflow", "/api/industrial/docflow"),
    ProductSpec("copilot", "industrial-copilot", "industrial_copilot", "/api/industrial/copilot"),
    ProductSpec("inventory", "inventoryiq", "inventoryiq", "/api/industrial/inventory"),
    ProductSpec("quality", "qualityvision", "qualityvision", "/api/industrial/quality"),
    ProductSpec("maintenance", "predictive-maintenance", "predictive_maintenance", "/api/industrial/maintenance"),
    ProductSpec("energy", "energy-intelligence", "energy_intelligence", "/api/industrial/energy"),
)
BY_KEY = {p.key: p for p in PRODUCTS}
BY_INTERNAL_HOST = {p.internal_host: p for p in PRODUCTS}
ACTIVE_FOLDERS = tuple(p.folder for p in PRODUCTS)
DISABLED_FOLDERS = ("knowledge-assistant", "training-hub")
