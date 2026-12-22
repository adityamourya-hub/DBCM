"""API-key authentication. Only SHA-256 digests of keys are stored or configured."""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass

from dbcm.service.config import ApiKeyEntry
from dbcm.service.plans import PLANS, Plan


@dataclass(frozen=True)
class Tenant:
    tenant_id: str
    plan: Plan


class KeyRing:
    def __init__(self, entries: list[ApiKeyEntry]) -> None:
        for e in entries:
            if e.plan not in PLANS:
                raise ValueError(f"Unknown plan '{e.plan}' for tenant {e.tenant_id}")
        self._entries = list(entries)

    def authenticate(self, api_key: str | None) -> Tenant | None:
        if not api_key:
            return None
        digest = hashlib.sha256(api_key.encode()).hexdigest()
        match: ApiKeyEntry | None = None
        for e in self._entries:  # constant-time compare against every entry
            if hmac.compare_digest(digest, e.sha256):
                match = e
        return Tenant(match.tenant_id, PLANS[match.plan]) if match else None


def extract_key(x_api_key: str | None, authorization: str | None) -> str | None:
    if x_api_key:
        return x_api_key.strip()
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return None
