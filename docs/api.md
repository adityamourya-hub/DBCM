# API and job specification

Base URL: `https://api.<your-domain>`. Authenticate with `X-API-Key: <key>` or
`Authorization: Bearer <key>`. Only SHA-256 digests of keys are stored server-side
(`dbcm keys create --tenant acme --plan pro`). Errors have one shape:

```json
{"error": {"code": "plan_limit_cells", "message": "Grid has 5000 cells; plan 'free' allows 3600.", "details": null}}
```

| Status | Codes |
|---|---|
| 401 | `unauthorized` |
| 403 | `plan_limit_cells`, `plan_limit_candidates`, `plan_limit_mc_samples`, `plan_limit_training_rows` |
| 404 | `not_found` (also returned for other tenants' jobs, by design) |
| 409 | `result_not_available` |
| 413 | `payload_too_large` |
| 422 | `invalid_spec` (schema; `details` lists field errors), `unsupported_configuration` (policy) |
| 429 | `concurrency_limit`, `compute_quota_exhausted` |

## Endpoints

| Method | Path | Notes |
|---|---|---|
| POST | `/v1/specs/validate` | Schema + plan limits + chosen method. No compute. |
| POST | `/v1/jobs` | `202 Accepted`, `Location: /v1/jobs/{id}`. Optional `Idempotency-Key` header. |
| GET | `/v1/jobs?status=&limit=&offset=` | Newest first, tenant-scoped. |
| GET | `/v1/jobs/{id}` | Status, progress (0–1), message, attempts, compute seconds. |
| GET | `/v1/jobs/{id}/spec` | The canonical stored spec. |
| GET | `/v1/jobs/{id}/result` | Only for `succeeded` jobs. |
| POST | `/v1/jobs/{id}/cancel` | Queued jobs → `cancelled` immediately; running jobs stop at the next heartbeat. |
| GET | `/v1/account` | Plan limits, active jobs, usage this month. |
| GET | `/healthz` `/readyz` `/metrics` | Liveness, DB readiness, Prometheus. |

## Job spec (schema version 1.0)

Unknown fields are rejected. Coordinates are physical (element size × index), so boundary
conditions are invariant under the verification layer's mesh refinement.

```jsonc
{
  "schema_version": "1.0",
  "name": "cantilever-bracket-lightweighting",
  "physics": {
    "type": "linear_elasticity",            // | heat_conduction | electrostatics | darcy_flow | surrogate_process
    "grid": {"nelx": 80, "nely": 40, "element_size": 1.0, "thickness": 1.0},
    "material": {"E0": 1.0, "Emin_ratio": 1e-9, "nu": 0.3, "penal": 3.0},
    "orthotropic": null,                    // {"E1","E2","nu12","G12"} for fiber steering
    "supports": [{"where": {"kind": "edge", "edge": "left"}, "components": ["x", "y"]}],
    "load_cases": [{"name": "tip", "weight": 1.0,
                    "forces": [{"where": {"kind": "point", "x": 80, "y": 20}, "fx": 0, "fy": -1}]}]
  },
  "design": {"kind": "density",             // | fiber_orientation
             "filter_radius": 2.0,          // in element sizes (minimum feature size)
             "projection_beta": 0,          // > 0 → Heaviside projection (volume becomes nonlinear → ALM)
             "passive_solid": [{"kind": "box", "x0": 0, "x1": 4, "y0": 2, "y1": 10}],
             "passive_void": []},
  "objective": {"type": "compliance"},      // worst_case_compliance | max_field | energy_max | minimize | maximize
  "constraints": {"volume_fraction": 0.4, "max_von_mises": null, "surrogate_trust_region": true},
  "optimizer": {"method": "auto", "max_iter": 150, "tol": 1e-3},
  "generation": {"n_candidates": 4, "prior": "random_field", "seed": 7, "diversity_threshold": 0.05},
  "verification": {"mesh_refinement": true, "binary_threshold": true, "mc_samples": 16,
                   "modulus_cov": 0.05, "load_cov": 0.05, "load_angle_std_deg": 5,
                   "constraint_tol": 0.01, "refinement_tol": 0.05, "binary_tol": 0.15, "grayness_tol": 0.35},
  "tags": {"program": "demo"}
}
```

Selectors: `{"kind": "edge", "edge": "left|right|top|bottom", "start": 0..1, "end": 0..1}`,
`{"kind": "point", "x", "y"}` (nearest node), `{"kind": "box", "x0", "x1", "y0", "y1"}`. Forces
are **totals** distributed over the selected nodes (trapezoidal weights on edges).

### Compatibility rules (enforced at validation)

* `linear_elasticity`: `compliance` or `worst_case_compliance` (≥ 2 load cases, minimax);
  stress limits only for isotropic density design; `fiber_orientation` requires `orthotropic`.
* diffusion physics: `compliance` (homogeneous Dirichlet values plus a source), `max_field`
  (optional `region` box) or `energy_max`.
* `surrogate_process`: `parameters` (name, lower, upper) plus `training_data` (X, y); objective
  `minimize` or `maximize` with `risk_kappa` (μ ± κσ); the trust-region constraint keeps the
  optimizer inside the data.

## Result

```jsonc
{
  "job_name": "...", "physics": "linear_elasticity", "design_kind": "elasticity_density",
  "method": {"method": "projected_gradient", "rationale": "...", "warnings": ["Dirac correction not applied: ..."],
             "dirac_correction": false},
  "summary": {"candidates_requested": 4, "candidates_unique": 4,
              "status_counts": {"PASSED_SCREENING": 4, "NEEDS_REVIEW": 0, "FAILED": 0},
              "best_objective_physical": 86.53, "elapsed_seconds": 28.7},
  "candidates": [{
    "rank": 1, "objective_name": "compliance", "objective_physical": 86.53, "objective_normalized": 0.139,
    "verification": {"status": "PASSED_SCREENING", "certification": "NOT_CERTIFIED", "disclaimer": "...",
                     "checks": [{"name": "solver_residual", "passed": true, "severity": "hard", "value": 1e-14, ...}],
                     "metrics": {"refinement_relative_change": 0.02, "mc_compliance_p95": 91.2, ...},
                     "required_next_steps": ["Re-analyze the interpreted geometry with an independent ..."]},
    "optimization": {"method": "projected_gradient", "converged": true, "iterations": 92, "history_f": [...]},
    "field_name": "density",
    "field": {"encoding": "float32-le-base64", "shape": [80, 40], "order": "element_id = ex*nely + ey", "data": "..."}
  }],
  "certification": "NOT_CERTIFIED",
  "provenance": {"spec_hash": "…", "platform_version": "0.4.0", "git_sha": "…", "seed": 7, ...}
}
```

Decode a field in Python with `dbcm.pipeline.decode_field(candidate["field"])`, which returns an
array of shape `(nelx, nely)`. In other languages: base64-decode, read little-endian float32,
reshape row-major to `shape`.
