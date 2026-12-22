"""Job workers: claim → execute pipeline → persist result → meter usage.

Each running job has a background heartbeat thread that (a) proves liveness so crashed
workers' jobs are re-queued by ``requeue_stale``, and (b) picks up cancellation requests.
Workers stop gracefully on SIGTERM: they finish (or cancel) the current job, then exit —
set ``terminationGracePeriodSeconds`` accordingly in Kubernetes.
"""

from __future__ import annotations

import logging
import os
import signal
import socket
import threading
import time
import traceback
from typing import Any

from dbcm.pipeline.runner import JobCancelled, run_job
from dbcm.pipeline.spec import JobSpec
from dbcm.service import metrics as m
from dbcm.service.config import Settings
from dbcm.service.logging import job_id_var, log, tenant_var
from dbcm.service.store import JobRecord, JobStore

logger = logging.getLogger("dbcm.worker")


class _Heartbeat(threading.Thread):
    def __init__(self, store: JobStore, job_id: str, worker_id: str, interval: float) -> None:
        super().__init__(daemon=True)
        self.store, self.job_id, self.worker_id, self.interval = store, job_id, worker_id, interval
        self.progress, self.message = 0.0, "running"
        self.cancel = threading.Event()
        self._stop_evt = threading.Event()

    def run(self) -> None:
        while not self._stop_evt.wait(self.interval):
            self.beat()

    def beat(self) -> None:
        try:
            if self.store.heartbeat(self.job_id, self.worker_id, self.progress, self.message):
                self.cancel.set()
        except Exception:  # pragma: no cover - transient DB errors must not kill the job
            logger.exception("heartbeat failed")

    def stop(self) -> None:
        self._stop_evt.set()


class Worker:
    def __init__(self, store: JobStore, worker_id: str | None = None, poll_seconds: float = 1.0,
                 heartbeat_timeout: float = 300.0, max_attempts: int = 3, heartbeat_interval: float = 5.0) -> None:
        self.store = store
        self.worker_id = worker_id or f"{socket.gethostname()}-{os.getpid()}-{threading.get_ident() % 10000}"
        self.poll_seconds = poll_seconds
        self.heartbeat_timeout = heartbeat_timeout
        self.max_attempts = max_attempts
        self.heartbeat_interval = heartbeat_interval
        self._stop = threading.Event()

    @classmethod
    def from_settings(cls, s: Settings, store: JobStore | None = None) -> Worker:
        return cls(store or JobStore(s.database_url), poll_seconds=s.worker_poll_seconds,
                   heartbeat_timeout=s.heartbeat_timeout_seconds, max_attempts=s.max_attempts)

    def stop(self) -> None:
        self._stop.set()

    def run_once(self) -> bool:
        recovered = self.store.requeue_stale(self.heartbeat_timeout, self.max_attempts)
        if recovered:
            m.STALE_REQUEUED.inc(recovered)
            log(logger, logging.WARNING, "recovered stale jobs", count=recovered)
        job = self.store.claim_next(self.worker_id)
        if job is None:
            return False
        self.execute(job)
        return True

    def execute(self, job: JobRecord) -> dict[str, Any] | None:
        job_id_var.set(job.id)
        tenant_var.set(job.tenant_id)
        hb = _Heartbeat(self.store, job.id, self.worker_id, self.heartbeat_interval)
        hb.start()
        m.WORKER_BUSY.labels(self.worker_id).set(1)
        t0 = time.perf_counter()
        log(logger, logging.INFO, "job started", physics=job.physics, cells=job.cells, attempt=job.attempts)

        def progress(frac: float, msg: str) -> None:
            hb.progress, hb.message = frac, msg

        result: dict[str, Any] | None = None
        try:
            spec = JobSpec.model_validate_json(job.spec_json)
            result = run_job(spec, progress, hb.cancel.is_set)
            elapsed = time.perf_counter() - t0
            self.store.complete(job.id, self.worker_id, result, elapsed)
            m.JOBS_FINISHED.labels(job.physics, "succeeded").inc()
            for c in result["candidates"]:
                m.CANDIDATES.labels(job.physics, c["verification"]["status"]).inc()
            log(logger, logging.INFO, "job succeeded", seconds=round(elapsed, 3),
                status_counts=result["summary"]["status_counts"])
        except JobCancelled:
            elapsed = time.perf_counter() - t0
            self.store.mark_cancelled(job.id, self.worker_id, elapsed)
            m.JOBS_FINISHED.labels(job.physics, "cancelled").inc()
            log(logger, logging.INFO, "job cancelled", seconds=round(elapsed, 3))
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            self.store.fail(job.id, self.worker_id, f"{type(exc).__name__}: {exc}", elapsed)
            m.JOBS_FINISHED.labels(job.physics, "failed").inc()
            log(logger, logging.ERROR, "job failed", error=str(exc), trace=traceback.format_exc(limit=8))
        finally:
            hb.stop()
            m.WORKER_BUSY.labels(self.worker_id).set(0)
            m.JOB_DURATION.labels(job.physics).observe(time.perf_counter() - t0)
            job_id_var.set(None)
            tenant_var.set(None)
        return result

    def run_forever(self, install_signal_handlers: bool = True) -> None:
        if install_signal_handlers and threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGINT):
                signal.signal(sig, lambda *_: self.stop())
        log(logger, logging.INFO, "worker started", worker_id=self.worker_id)
        while not self._stop.is_set():
            try:
                if not self.run_once():
                    self._stop.wait(self.poll_seconds)
            except Exception:  # pragma: no cover - keep the worker alive on DB hiccups
                logger.exception("worker loop error")
                self._stop.wait(self.poll_seconds * 5)
        log(logger, logging.INFO, "worker stopped", worker_id=self.worker_id)


class InlineWorkerPool:
    """Worker threads inside the API process — for local development and demos only."""

    def __init__(self, store: JobStore, n: int, settings: Settings) -> None:
        self.workers = [Worker(store, f"inline-{i}", settings.worker_poll_seconds,
                               settings.heartbeat_timeout_seconds, settings.max_attempts) for i in range(n)]
        self.threads = [threading.Thread(target=w.run_forever, kwargs={"install_signal_handlers": False},
                                         daemon=True) for w in self.workers]

    def start(self) -> None:
        for t in self.threads:
            t.start()

    def stop(self) -> None:
        for w in self.workers:
            w.stop()
