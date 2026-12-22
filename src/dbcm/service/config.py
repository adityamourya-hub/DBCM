"""Twelve-factor configuration from environment variables."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path


def _bool(v: str | None, default: bool) -> bool:
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class ApiKeyEntry:
    sha256: str
    tenant_id: str
    plan: str


@dataclass
class Settings:
    database_url: str = "sqlite:///./dbcm.db"
    api_keys: list[ApiKeyEntry] = field(default_factory=list)
    inline_workers: int = 0              # >0: run worker threads inside the API process (dev only)
    worker_poll_seconds: float = 1.0
    heartbeat_timeout_seconds: float = 300.0
    max_attempts: int = 3
    log_level: str = "INFO"
    log_json: bool = True
    environment: str = "dev"
    max_request_bytes: int = 5_000_000
    cors_origins: list[str] = field(default_factory=list)

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> Settings:
        e = dict(os.environ if env is None else env)
        keys: list[ApiKeyEntry] = []
        raw = e.get("DBCM_API_KEYS_JSON")
        path = e.get("DBCM_API_KEYS_FILE")
        if path and Path(path).exists():
            raw = Path(path).read_text()
        if raw:
            keys = [ApiKeyEntry(**k) for k in json.loads(raw)]
        return cls(
            database_url=e.get("DBCM_DATABASE_URL", cls.database_url),
            api_keys=keys,
            inline_workers=int(e.get("DBCM_INLINE_WORKERS", "0")),
            worker_poll_seconds=float(e.get("DBCM_WORKER_POLL_SECONDS", "1.0")),
            heartbeat_timeout_seconds=float(e.get("DBCM_HEARTBEAT_TIMEOUT_SECONDS", "300")),
            max_attempts=int(e.get("DBCM_MAX_ATTEMPTS", "3")),
            log_level=e.get("DBCM_LOG_LEVEL", "INFO"),
            log_json=_bool(e.get("DBCM_LOG_JSON"), True),
            environment=e.get("DBCM_ENVIRONMENT", "dev"),
            max_request_bytes=int(e.get("DBCM_MAX_REQUEST_BYTES", "5000000")),
            cors_origins=[o for o in e.get("DBCM_CORS_ORIGINS", "").split(",") if o],
        )
