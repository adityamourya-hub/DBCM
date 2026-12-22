# ADR-0003: PostgreSQL as job store and queue

* Status: accepted
* Date: 2026-12

## Context
Jobs are long-running (seconds to hours), low-rate (≤ hundreds per minute) and must be durable,
cancellable, tenant-scoped and billable. The options were Redis/RQ, RabbitMQ/Celery, a cloud
queue (SQS/PubSub), or the database itself.

## Decision
Use one SQLAlchemy Core schema for jobs and usage. Claims use `FOR UPDATE SKIP LOCKED` on
PostgreSQL and a conditional `UPDATE … WHERE status='queued'` on SQLite (dev). Liveness comes
from heartbeats; crashed workers' jobs are recovered by `requeue_stale`. KEDA scales workers
directly from a `COUNT(*)` query.

## Consequences
* + One stateful dependency; transactional consistency between job state and usage records
  (billing); trivial to inspect with SQL; HPC workers can join the same queue.
* + Idempotency through a unique constraint.
* − Not designed for ≫10⁴ jobs per minute. If needed, swap the `JobStore` claim path for a
  broker while keeping the table as the system of record.
