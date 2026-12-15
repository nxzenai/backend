"""Per-product standalone authentication and security-event persistence.

Former tables in every product database: local_users (username PK),
local_sessions (token_hash PK) and security_events (autoincrement id), now the
<prefix>_local_users, <prefix>_local_sessions and <prefix>_security_events
collections. Used by shared/auth.py and the products' security.py modules.
"""
from __future__ import annotations

from . import DESCENDING, Store, index, now_text, register_indexes, unique


class LocalAuthStore:
    def __init__(self, store: Store):
        self.s = store

        def build(db):
            unique(db[f"{store.prefix}_security_events"], "id")
            index(db[f"{store.prefix}_local_sessions"], "expires")
            store.seed_counter("security_events")

        register_indexes(f"{store.prefix}:local_auth", build)

    def has_users(self) -> bool:
        return self.s.exists("local_users", {})

    def add_user(self, username: str, salt: str, password_hash: str, role: str) -> None:
        """Raises DuplicateKeyError if the username exists."""
        self.s.insert("local_users", {"username": username, "salt": salt, "password_hash": password_hash, "role": role}, key=username)

    def user(self, username: str) -> dict | None:
        return self.s.one("local_users", {"_id": username})

    def users(self) -> list[dict]:
        return self.s.all("local_users", {}, {"username": 1, "role": 1}, sort=[("username", 1)])

    def add_session(self, token_hash: str, username: str, expires: int) -> None:
        self.s.insert("local_sessions", {"token_hash": token_hash, "username": username, "expires": expires}, key=token_hash)

    def delete_session(self, token_hash: str) -> None:
        self.s.delete("local_sessions", {"_id": token_hash})

    def identity(self, token_hash: str, now: int) -> dict | None:
        session = self.s.one("local_sessions", {"_id": token_hash, "expires": {"$gt": now}})
        if not session:
            return None
        user = self.user(session["username"])
        return {"username": user["username"], "role": user["role"]} if user else None

    def record(self, actor: str, event: str) -> None:
        self.s.insert("security_events", {"actor": actor, "event": event, "created": now_text()})

    def events(self, limit: int = 100) -> list[dict]:
        return self.s.all("security_events", {}, sort=[("id", DESCENDING)], limit=limit)
