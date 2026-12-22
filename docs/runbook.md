# Operations runbook

## Service level objectives

| SLO | Target | Indicator (Prometheus) |
|---|---|---|
| API availability | 99.9% monthly | `1 − rate(dbcm_http_requests_total{status=~"5.."}) / rate(dbcm_http_requests_total)` |
| API latency | p95 < 500 ms (non-result endpoints) | `dbcm_http_request_duration_seconds` |
| Job start latency (Pro) | p95 < 60 s from submit to `running` | `started_at − created_at` (job table) / queue depth |
| Job success | ≥ 95% of admitted jobs reach `succeeded` | `dbcm_jobs_finished_total{status}` |
| Durability | no admitted job lost | stale-heartbeat recovery + PostgreSQL PITR |

Error budget for 99.9%: about 43 minutes per 30 days. Alerts are in
`deploy/observability/alerts.yml`. Severity `page` means wake someone; `ticket` means next
business day.

## Dashboards

Grafana → *DBCM Platform — Overview* shows queue depth, running jobs, busy workers, availability,
throughput by outcome, job duration p50/p95, candidates by verification status, API latency by
route, admission rejections and stale-job recoveries.

## Alerts and procedures

### api-down
1. `kubectl -n dbcm get pods -l app.kubernetes.io/component=api` and check restarts/events.
2. `/readyz` failing while `/healthz` passes points to the database. Check PostgreSQL
   connectivity and credentials (`dbcm-secrets/database-url`).
3. A recent deploy is suspect: `kubectl -n dbcm rollout undo deploy/dbcm-api`.

### elevated-5xx
1. Group logs by `request_id`: `kubectl logs -l app.kubernetes.io/component=api | jq 'select(.level=="ERROR")'`.
2. DB pool exhaustion shows as slow requests followed by timeouts. Scale the API or raise
   PostgreSQL `max_connections` / add PgBouncer.

### slow-api
Usually large `result` payloads or DB contention. Check p95 by route. Results above a few MB
should move to object storage (see roadmap).

### queue-backlog
1. Is KEDA scaling? `kubectl -n dbcm get scaledobject dbcm-worker` and the HPA it generated.
2. Did the cluster hit `maxReplicaCount` or node capacity? Raise the limit or add compute nodes.
3. For bursts, attach HPC workers: `sbatch --array=1-16 deploy/hpc/burst_workers.sbatch`.
4. A single tenant flooding the queue is bounded by plan concurrency limits. Priority comes
   from the plan.

### job-failures
1. `SELECT error, count(*) FROM jobs WHERE status='failed' AND finished_at > now() - interval '1 hour' GROUP BY 1;`
2. Failures concentrated in one spec type or method point to a regression. Roll back the worker
   image, which is independent of the API.
3. Specs that pass validation but fail in the solver should become a validation rule and a
   regression test.

### stale-jobs
Workers are dying mid-job (OOM-kill, preemption, node loss).
1. `kubectl -n dbcm get events --field-selector reason=OOMKilling` and check
   `container_memory_working_set_bytes` for the worker.
2. Raise the worker memory limit or lower plan `max_cells`. Memory grows with LU fill-in
   (≈ O(n log n)).
3. Recovered jobs are re-queued up to `DBCM_MAX_ATTEMPTS` (default 3), then fail.

## Routine operations

| Task | How |
|---|---|
| Deploy | merge to main → CI builds, scans and attests → tag `vX.Y.Z` → release pushes the image → bump the tag in `overlays/prod` (GitOps) |
| Roll back | `kubectl rollout undo` or revert the overlay tag; jobs are idempotent per attempt |
| Drain workers | scale down: SIGTERM → current job completes (≤ 30 min grace) → exit |
| Rotate an API key | `dbcm keys create`, add the digest to `api-keys.json` in the secret manager, roll the API pods, remove the old digest later |
| Backups | managed PostgreSQL with point-in-time recovery; test restore quarterly |
| Capacity review | monthly: `usage_records` compute-seconds by plan versus node-hours |

## Configuration reference

| Variable | Default | Meaning |
|---|---|---|
| `DBCM_DATABASE_URL` | `sqlite:///./dbcm.db` | SQLAlchemy URL (`postgresql+psycopg://…` in prod) |
| `DBCM_API_KEYS_FILE` / `DBCM_API_KEYS_JSON` | – | list of `{sha256, tenant_id, plan}` |
| `DBCM_INLINE_WORKERS` | 0 | worker threads inside the API process (dev only) |
| `DBCM_WORKER_POLL_SECONDS` | 1.0 | idle poll interval |
| `DBCM_HEARTBEAT_TIMEOUT_SECONDS` | 300 | stale threshold for re-queueing |
| `DBCM_MAX_ATTEMPTS` | 3 | attempts before a stale job fails |
| `DBCM_LOG_LEVEL`, `DBCM_LOG_JSON` | INFO, true | structured logging |
| `DBCM_MAX_REQUEST_BYTES` | 5 000 000 | request size limit |
| `DBCM_CORS_ORIGINS` | – | comma-separated origins |
| `DBCM_GIT_SHA` | image build arg | recorded in result provenance |
