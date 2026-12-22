"""Prometheus metrics (dedicated registry so tests and multiple apps do not collide)."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

REGISTRY = CollectorRegistry(auto_describe=True)

HTTP_REQUESTS = Counter("dbcm_http_requests_total", "HTTP requests", ["method", "route", "status"],
                        registry=REGISTRY)
HTTP_LATENCY = Histogram("dbcm_http_request_duration_seconds", "HTTP request latency", ["method", "route"],
                         buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5), registry=REGISTRY)
JOBS_SUBMITTED = Counter("dbcm_jobs_submitted_total", "Jobs accepted", ["physics", "plan"], registry=REGISTRY)
JOBS_REJECTED = Counter("dbcm_jobs_rejected_total", "Jobs rejected at admission", ["reason"], registry=REGISTRY)
JOBS_FINISHED = Counter("dbcm_jobs_finished_total", "Jobs finished", ["physics", "status"], registry=REGISTRY)
JOB_DURATION = Histogram("dbcm_job_duration_seconds", "Wall time of executed jobs", ["physics"],
                         buckets=(1, 5, 15, 30, 60, 120, 300, 600, 1800, 3600, 7200), registry=REGISTRY)
CANDIDATES = Counter("dbcm_candidates_total", "Verified candidates by status", ["physics", "status"],
                     registry=REGISTRY)
QUEUE_DEPTH = Gauge("dbcm_queue_depth", "Jobs waiting in the queue", registry=REGISTRY)
JOBS_RUNNING = Gauge("dbcm_jobs_running", "Jobs currently running", registry=REGISTRY)
WORKER_BUSY = Gauge("dbcm_worker_busy", "1 while this worker executes a job", ["worker"], registry=REGISTRY)
STALE_REQUEUED = Counter("dbcm_stale_jobs_recovered_total", "Jobs recovered after lost heartbeat",
                         registry=REGISTRY)
