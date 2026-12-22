# Architecture

## System context

```mermaid
flowchart LR
  user[Engineer / CAD-PLM integration] -->|HTTPS + API key| ing[Ingress / API gateway]
  ing --> api[API pods<br/>FastAPI, stateless]
  api -->|admission, enqueue| db[(PostgreSQL<br/>jobs, usage)]
  w[Worker pods<br/>KEDA-scaled] -->|claim SKIP LOCKED,<br/>heartbeat, results| db
  hpc[HPC burst workers<br/>Slurm + Apptainer] -->|same queue| db
  keda[KEDA] -->|queue depth query| db
  keda -->|scale| w
  prom[Prometheus] -->|scrape /metrics| api
  prom -->|scrape :9100| w
  prom --> graf[Grafana + Alertmanager]
```

* **API pods are stateless.** They authenticate, validate the spec, run admission control
  (plan limits, concurrency, monthly compute quota), select the method with the same policy
  function the workers use, and insert a `queued` row. They never run solvers, which keeps
  latency predictable.
* **Workers** claim jobs atomically, run the pipeline, persist results and record a usage row
  for billing. A background heartbeat thread proves liveness and picks up cancellations.
* **The database is the queue.** PostgreSQL `FOR UPDATE SKIP LOCKED` gives contention-free
  claims for tens of workers without adding a broker (see ADR-0003). SQLite is supported for
  development and single-node use.
* **HPC burst capacity** attaches to the same queue (`deploy/hpc/burst_workers.sbatch`), so
  cloud and on-prem clusters drain one backlog.

## Package layering

```mermaid
flowchart TB
  service[service: API, store, worker, metrics] --> pipeline
  cli --> pipeline
  pipeline[pipeline: spec → builder → runner] --> verification
  pipeline --> problems
  pipeline --> core
  problems[problems: design problems] --> optim
  problems --> design
  problems --> physics
  verification --> physics
  verification --> design
  optim[optim: SPG, OC, ALM, minimax] --> base((Problem protocol))
  design[design: fields, filters, generators] --> physics
  physics[physics: FEM, diffusion, MD, surrogate] --> core
  core[core: brackets, classification, Dirac flow, policy]
```

Dependencies point downward only. `dbcm.core`, `dbcm.physics`, `dbcm.optim` and
`dbcm.verification` need only NumPy/SciPy/pydantic. The service layer is an optional extra.

## Job lifecycle

```mermaid
stateDiagram-v2
  [*] --> queued: POST /v1/jobs (admitted)
  queued --> running: worker claim (attempts += 1)
  queued --> cancelled: POST /cancel
  running --> succeeded: pipeline done
  running --> failed: exception
  running --> cancelled: cancel flag seen by heartbeat
  running --> queued: heartbeat stale & attempts < max
  running --> failed: heartbeat stale & attempts ≥ max
  succeeded --> [*]
  failed --> [*]
  cancelled --> [*]
```

## Pipeline

```
JobSpec ─▶ decide_method (policy, spec-only) ─▶ build (solver, field, problem, verifier)
        ─▶ generator.sample(n)                     # diverse starts, baseline included
        ─▶ optimizer.run(problem, x0) × n          # constraint enforcement
        ─▶ deduplicate (mean |Δfield| < threshold)
        ─▶ verify each unique candidate            # independent re-analysis
        ─▶ rank: status (PASSED < NEEDS_REVIEW < FAILED), then objective
        ─▶ result JSON (+ provenance, disclaimer)
```

The run is a pure function of the spec: the same spec and seed give identical results, which is
tested. `provenance` records the spec SHA-256, platform version, git SHA, Python/NumPy/SciPy
versions, seed and timestamps, which gives engineering QA a traceable record.

## Data model

| Table | Key columns |
|---|---|
| `jobs` | `id`, `tenant_id`, `status`, `priority` (from plan), `spec_json`, `spec_hash`, `result_json`, `progress`, `heartbeat_at`, `worker_id`, `attempts`, `cancel_requested`, `compute_seconds`, `idempotency_key` (unique per tenant) |
| `usage_records` | `tenant_id`, `job_id`, `compute_seconds`, `cells`, `candidates`, `recorded_at`: the billing source of truth |

Design fields are stored in the result as base64 little-endian float32 arrays
(`dbcm.pipeline.results.decode_field`), about 4 bytes per cell. Moving large results to object
storage (S3/GCS) is on the roadmap.

## Scaling characteristics (measured on 2 vCPU, single-threaded BLAS)

| Problem | Cells | Candidates | Wall time incl. verification |
|---|---|---|---|
| Cantilever bracket | 3 200 | 4 | ~29 s |
| Battery cooling plate | 3 600 | 3 | ~6 s |
| Stress-limited bracket (ALM) | 1 800 | 2 | ~13 s |
| Robust 3-load bracket (minimax) | 1 800 | 3 | ~11 s |

The cost per solve is dominated by the sparse LU factorization (2-D Q4: roughly O(n^1.5)). Jobs
are embarrassingly parallel across candidates. Horizontal scaling (more workers) is the primary
lever, and per-candidate fan-out is on the roadmap.

## Failure handling

| Failure | Mechanism |
|---|---|
| Worker crash / OOM-kill / node loss | heartbeat stops → `requeue_stale` re-queues (max 3 attempts) → `failed` |
| Graceful shutdown (deploy, scale-in, Slurm walltime) | SIGTERM → finish the current job → exit; `terminationGracePeriodSeconds: 1800`, Slurm `--signal=B:TERM@600` |
| Duplicate submission (client retry) | `Idempotency-Key` → same job returned (unique constraint, race-safe) |
| Double claim | atomic claim (SKIP LOCKED / conditional UPDATE); test with 4 concurrent workers |
| Solver/optimizer exception | job `failed` with a sanitized error message; metrics and logs carry the trace |
| Database unavailable | `/readyz` returns 503 → pods are taken out of rotation; workers back off |
