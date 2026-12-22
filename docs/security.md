# Security

## Threat model (summary)

| Asset | Threat | Control |
|---|---|---|
| Customer designs and specs (often proprietary, possibly export-controlled) | cross-tenant access | every query is scoped by `tenant_id`; other tenants' jobs return `404` (tested) |
| API keys | leakage from storage or logs | only SHA-256 digests are stored and configured; constant-time comparison; keys never logged |
| Compute | abuse / denial of wallet | plan limits at admission (cells, candidates, MC samples, training rows), concurrency limits, monthly compute quota, request size limit, ingress rate limit |
| Job queue | duplicate execution, poisoned jobs | atomic claims, idempotency keys, bounded attempts, terminal `failed` state |
| Platform | container breakout / lateral movement | non-root UID 10001, read-only root FS, all capabilities dropped, seccomp `RuntimeDefault`, `restricted` Pod Security, default-deny NetworkPolicies, no service-account token |
| Supply chain | compromised dependency or image | pinned base, multi-stage build, Trivy scan, SBOM, build-provenance attestation, release by tag |

## Data handling

* The spec and the result are the only customer data stored. There is no CAD upload in this
  version.
* Results include the full design field. Retention should follow the contract (default
  proposal: 90 days, then purge the `result_json` and `spec_json` columns). Usage records are
  kept for billing.
* TLS terminates at the ingress. The database connection requires TLS (`sslmode=require`).
* Logs carry `request_id`, `job_id` and `tenant_id` for correlation, but never spec contents
  or keys.

## Export control and sovereignty (aerospace/defense customers)

Design data for defense articles or dual-use items may be export-controlled technical data
(for example under ITAR or EAR in the United States, or the EU dual-use regulation).
Multi-tenant SaaS in a shared region may not be acceptable for such data. The architecture
supports:

* **single-tenant VPC deployment** (same Kustomize base, customer cloud account),
* **on-prem / air-gapped** operation (container image + PostgreSQL; no outbound calls are
  required at runtime),
* **HPC-only batch mode** (`deploy/hpc/run_spec.sbatch`), with no API or database at all.

Classification of data and deployment choice belong to the customer's export-compliance
function. This document is not legal advice.

## Hardening backlog

* OIDC/SSO for enterprise tenants, plus scoped keys (read-only, submit-only)
* per-tenant encryption keys (envelope encryption of `result_json`)
* audit-log export (who submitted, read and cancelled what)
* Alembic migrations with a reviewed change process
* rate limiting per key at the application layer (in addition to the ingress)

## Reporting vulnerabilities

See [`SECURITY.md`](../SECURITY.md).
