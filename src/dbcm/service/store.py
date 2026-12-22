"""Durable job store and work queue on SQLAlchemy Core (SQLite for dev, PostgreSQL for prod).

Job lifecycle::

    queued ──claim──▶ running ──▶ succeeded | failed | cancelled
       │                 │
       └──cancel──▶ cancelled    └── stale heartbeat ──▶ queued (attempts < max) | failed

Claiming is atomic: ``FOR UPDATE SKIP LOCKED`` on PostgreSQL (many workers, no contention),
and a conditional ``UPDATE … WHERE status='queued'`` under SQLite's write lock.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    create_engine,
    func,
    select,
    text,
    update,
)
from sqlalchemy.engine import Engine, RowMapping

from dbcm.pipeline.spec import JobSpec

metadata = MetaData()

jobs = Table(
    "jobs", metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", String(128), nullable=False, index=True),
    Column("name", String(120), nullable=False),
    Column("status", String(16), nullable=False),
    Column("priority", Integer, nullable=False, default=0),
    Column("spec_json", Text, nullable=False),
    Column("spec_hash", String(64), nullable=False),
    Column("physics", String(32), nullable=False),
    Column("cells", Integer, nullable=False, default=0),
    Column("result_json", Text, nullable=True),
    Column("error", Text, nullable=True),
    Column("progress", Float, nullable=False, default=0.0),
    Column("progress_message", String(256), nullable=True),
    Column("created_at", DateTime, nullable=False),
    Column("started_at", DateTime, nullable=True),
    Column("finished_at", DateTime, nullable=True),
    Column("heartbeat_at", DateTime, nullable=True),
    Column("worker_id", String(128), nullable=True),
    Column("attempts", Integer, nullable=False, default=0),
    Column("cancel_requested", Boolean, nullable=False, default=False),
    Column("compute_seconds", Float, nullable=False, default=0.0),
    Column("idempotency_key", String(128), nullable=True),
    UniqueConstraint("tenant_id", "idempotency_key", name="uq_jobs_tenant_idempotency"),
    Index("ix_jobs_queue", "status", "priority", "created_at"),
)

usage = Table(
    "usage_records", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("tenant_id", String(128), nullable=False, index=True),
    Column("job_id", String(36), nullable=False),
    Column("compute_seconds", Float, nullable=False),
    Column("cells", Integer, nullable=False),
    Column("candidates", Integer, nullable=False),
    Column("recorded_at", DateTime, nullable=False),
)

ACTIVE = ("queued", "running")
TERMINAL = ("succeeded", "failed", "cancelled")


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _iso(d: datetime | None) -> str | None:
    return None if d is None else d.replace(microsecond=0).isoformat() + "Z"


@dataclass
class JobRecord:
    id: str
    tenant_id: str
    name: str
    status: str
    priority: int
    spec_json: str
    spec_hash: str
    physics: str
    cells: int
    result_json: str | None
    error: str | None
    progress: float
    progress_message: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    heartbeat_at: datetime | None
    worker_id: str | None
    attempts: int
    cancel_requested: bool
    compute_seconds: float
    idempotency_key: str | None

    @classmethod
    def from_row(cls, r: RowMapping) -> JobRecord:
        return cls(**{k: r[k] for k in cls.__dataclass_fields__})

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id, "name": self.name, "status": self.status, "physics": self.physics,
            "cells": self.cells, "progress": round(self.progress, 4), "progress_message": self.progress_message,
            "created_at": _iso(self.created_at), "started_at": _iso(self.started_at),
            "finished_at": _iso(self.finished_at), "attempts": self.attempts,
            "cancel_requested": self.cancel_requested, "compute_seconds": round(self.compute_seconds, 3),
            "spec_hash": self.spec_hash, "error": self.error,
        }


class JobStore:
    def __init__(self, url: str, create: bool = True) -> None:
        kwargs: dict[str, Any] = {"future": True, "pool_pre_ping": True}
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False, "timeout": 30}
        self.engine: Engine = create_engine(url, **kwargs)
        self.dialect = self.engine.dialect.name
        if create:
            metadata.create_all(self.engine)

    # ------------------------------------------------------------------ health
    def ping(self) -> bool:
        with self.engine.connect() as c:
            c.execute(text("SELECT 1"))
        return True

    # ------------------------------------------------------------------ writes
    def create_job(self, tenant_id: str, spec: JobSpec, priority: int = 0,
                   idempotency_key: str | None = None) -> tuple[JobRecord, bool]:
        """Insert a queued job. Returns (record, created). Idempotent per (tenant, key)."""
        if idempotency_key:
            existing = self._by_idempotency(tenant_id, idempotency_key)
            if existing is not None:
                return existing, False
        job_id = str(uuid.uuid4())
        row = {
            "id": job_id, "tenant_id": tenant_id, "name": spec.name, "status": "queued", "priority": priority,
            "spec_json": spec.canonical_json(), "spec_hash": spec.spec_hash(), "physics": spec.physics.type,
            "cells": spec.cells, "progress": 0.0, "created_at": utcnow(), "attempts": 0,
            "cancel_requested": False, "compute_seconds": 0.0, "idempotency_key": idempotency_key,
        }
        try:
            with self.engine.begin() as c:
                c.execute(jobs.insert().values(**row))
        except Exception:
            if idempotency_key:  # lost a race on the unique constraint
                existing = self._by_idempotency(tenant_id, idempotency_key)
                if existing is not None:
                    return existing, False
            raise
        rec = self.get_job(job_id)
        assert rec is not None
        return rec, True

    def _by_idempotency(self, tenant_id: str, key: str) -> JobRecord | None:
        with self.engine.connect() as c:
            r = c.execute(select(jobs).where(jobs.c.tenant_id == tenant_id, jobs.c.idempotency_key == key)
                          ).mappings().first()
        return JobRecord.from_row(r) if r else None

    def claim_next(self, worker_id: str) -> JobRecord | None:
        now = utcnow()
        values = {"status": "running", "worker_id": worker_id, "started_at": now, "heartbeat_at": now,
                  "attempts": jobs.c.attempts + 1, "progress_message": "claimed"}
        order = (jobs.c.priority.desc(), jobs.c.created_at)
        if self.dialect == "postgresql":
            sub = (select(jobs.c.id).where(jobs.c.status == "queued").order_by(*order).limit(1)
                   .with_for_update(skip_locked=True).scalar_subquery())
            with self.engine.begin() as c:
                r = c.execute(update(jobs).where(jobs.c.id == sub).values(**values).returning(*jobs.c)
                              ).mappings().first()
            return JobRecord.from_row(r) if r else None
        for _ in range(5):
            with self.engine.begin() as c:
                row = c.execute(select(jobs.c.id).where(jobs.c.status == "queued").order_by(*order).limit(1)).first()
                if row is None:
                    return None
                res = c.execute(update(jobs).where(jobs.c.id == row[0], jobs.c.status == "queued").values(**values))
                if res.rowcount == 1:
                    claimed = row[0]
                    break
        else:
            return None
        return self.get_job(claimed)

    def heartbeat(self, job_id: str, worker_id: str, progress: float, message: str) -> bool:
        """Record progress; returns True if cancellation has been requested."""
        with self.engine.begin() as c:
            c.execute(update(jobs).where(jobs.c.id == job_id, jobs.c.worker_id == worker_id,
                                         jobs.c.status == "running")
                      .values(progress=float(progress), progress_message=message[:256], heartbeat_at=utcnow()))
            r = c.execute(select(jobs.c.cancel_requested).where(jobs.c.id == job_id)).first()
        return bool(r and r[0])

    def _finish(self, job_id: str, worker_id: str, status: str, compute_seconds: float, **values: Any) -> bool:
        with self.engine.begin() as c:
            res = c.execute(update(jobs).where(jobs.c.id == job_id, jobs.c.worker_id == worker_id,
                                               jobs.c.status == "running")
                            .values(status=status, finished_at=utcnow(), compute_seconds=float(compute_seconds),
                                    **values))
            if res.rowcount != 1:
                return False
            r = c.execute(select(jobs.c.tenant_id, jobs.c.cells, jobs.c.spec_json).where(jobs.c.id == job_id)).first()
            assert r is not None
            n_cand = int(json.loads(r[2]).get("generation", {}).get("n_candidates", 1))
            c.execute(usage.insert().values(tenant_id=r[0], job_id=job_id, compute_seconds=float(compute_seconds),
                                            cells=int(r[1]), candidates=n_cand, recorded_at=utcnow()))
        return True

    def complete(self, job_id: str, worker_id: str, result: dict[str, Any], compute_seconds: float) -> bool:
        return self._finish(job_id, worker_id, "succeeded", compute_seconds, result_json=json.dumps(result),
                            progress=1.0, progress_message="done")

    def fail(self, job_id: str, worker_id: str, error: str, compute_seconds: float) -> bool:
        return self._finish(job_id, worker_id, "failed", compute_seconds, error=error[:4000],
                            progress_message="failed")

    def mark_cancelled(self, job_id: str, worker_id: str, compute_seconds: float) -> bool:
        return self._finish(job_id, worker_id, "cancelled", compute_seconds, progress_message="cancelled")

    def request_cancel(self, job_id: str, tenant_id: str) -> JobRecord | None:
        with self.engine.begin() as c:
            c.execute(update(jobs).where(jobs.c.id == job_id, jobs.c.tenant_id == tenant_id,
                                         jobs.c.status == "queued")
                      .values(status="cancelled", finished_at=utcnow(), progress_message="cancelled before start"))
            c.execute(update(jobs).where(jobs.c.id == job_id, jobs.c.tenant_id == tenant_id,
                                         jobs.c.status == "running").values(cancel_requested=True))
        return self.get_job(job_id, tenant_id)

    def requeue_stale(self, timeout_seconds: float, max_attempts: int) -> int:
        """Recover jobs whose worker stopped heart-beating (crash, OOM-kill, node loss)."""
        cutoff = utcnow() - timedelta(seconds=timeout_seconds)
        stale = (jobs.c.status == "running") & (jobs.c.heartbeat_at < cutoff)
        with self.engine.begin() as c:
            failed = c.execute(update(jobs).where(stale & (jobs.c.attempts >= max_attempts))
                               .values(status="failed", finished_at=utcnow(),
                                       error="worker heartbeat lost; max attempts exceeded")).rowcount
            requeued = c.execute(update(jobs).where(stale & (jobs.c.attempts < max_attempts))
                                 .values(status="queued", worker_id=None, progress=0.0,
                                         progress_message="requeued after lost heartbeat")).rowcount
        return int(requeued + failed)

    # ------------------------------------------------------------------- reads
    def get_job(self, job_id: str, tenant_id: str | None = None) -> JobRecord | None:
        q = select(jobs).where(jobs.c.id == job_id)
        if tenant_id is not None:
            q = q.where(jobs.c.tenant_id == tenant_id)
        with self.engine.connect() as c:
            r = c.execute(q).mappings().first()
        return JobRecord.from_row(r) if r else None

    def list_jobs(self, tenant_id: str, status: str | None = None, limit: int = 50, offset: int = 0) -> list[JobRecord]:
        q = select(jobs).where(jobs.c.tenant_id == tenant_id)
        if status:
            q = q.where(jobs.c.status == status)
        q = q.order_by(jobs.c.created_at.desc()).limit(limit).offset(offset)
        with self.engine.connect() as c:
            return [JobRecord.from_row(r) for r in c.execute(q).mappings()]

    def count_active(self, tenant_id: str) -> int:
        with self.engine.connect() as c:
            return int(c.execute(select(func.count()).select_from(jobs)
                                 .where(jobs.c.tenant_id == tenant_id, jobs.c.status.in_(ACTIVE))).scalar_one())

    def usage_seconds_since(self, tenant_id: str, since: datetime) -> float:
        with self.engine.connect() as c:
            v: Any = c.execute(select(func.coalesce(func.sum(usage.c.compute_seconds), 0.0))
                          .where(usage.c.tenant_id == tenant_id, usage.c.recorded_at >= since)).scalar_one()
        return float(v)

    def usage_summary(self, tenant_id: str, since: datetime) -> dict[str, float]:
        with self.engine.connect() as c:
            r = c.execute(select(func.count(), func.coalesce(func.sum(usage.c.compute_seconds), 0.0),
                                 func.coalesce(func.sum(usage.c.cells * usage.c.candidates), 0))
                          .where(usage.c.tenant_id == tenant_id, usage.c.recorded_at >= since)).first()
        assert r is not None
        return {"jobs": float(r[0]), "compute_seconds": float(r[1]), "cell_candidates": float(r[2])}

    def queue_depth(self) -> int:
        with self.engine.connect() as c:
            return int(c.execute(select(func.count()).select_from(jobs).where(jobs.c.status == "queued")).scalar_one())

    def status_counts(self) -> dict[str, int]:
        with self.engine.connect() as c:
            return {s: int(n) for s, n in c.execute(select(jobs.c.status, func.count()).group_by(jobs.c.status))}


def month_start(now: datetime | None = None) -> datetime:
    n = now or utcnow()
    return datetime(n.year, n.month, 1)
