# DBCM Platform — physics-constrained generative design

AI-assisted generation of **constraint-satisfying design candidates** for structures, thermal
systems, fields and manufacturing processes. You submit a design study; the platform generates
a diverse portfolio of candidates and refines each one against a differentiable physics solver
with exact constraint enforcement. It then checks every candidate independently and returns them
ranked, each with a screening-level verification report.

> **Not a certification tool.** Results are reported at the fidelity of the platform's own
> discretization. Every report carries `"certification": "NOT_CERTIFIED"`. Before any
> engineering use you still need independent high-fidelity solver validation, uncertainty
> bounds, physical testing and the applicable domain standards. See
> [docs/verification_and_certification.md](docs/verification_and_certification.md).

![generative portfolio](docs/images/cantilever_bracket_candidates.png)

## What is in the box

| Layer | Implemented | Module |
|---|---|---|
| **Dirac-bracket core** | Poisson/Dirac brackets, constraint matrix *C*, oblique projector *P_D*, **second-class vs first-class classification**, constrained Hamiltonian integrator (RK4 + retraction), method-selection policy | `dbcm.core` |
| **Differentiable physics** (adjoint gradients, all checked against finite differences) | 2-D linear elasticity (SIMP, compliance, linear functionals, von Mises p-norm), orthotropic composites with **fiber steering**, scalar diffusion family: **heat conduction / electrostatics / Darcy flow**, bond-constrained **molecular dynamics** (Dirac flow + independent RATTLE), uncertainty-aware **surrogate** with a validity-domain check | `dbcm.physics` |
| **Design parameterization** | density with min-length-scale filter, Heaviside projection, passive solid/void regions; fiber-angle fields; normalized process parameters | `dbcm.design` |
| **Generative priors** | Gaussian random fields (portfolio exploration), learned PCA prior (encode/decode/sample) | `dbcm.design.generators` |
| **Constraint enforcement** | spectral **projected gradient** (feasible at every iterate), optimality criteria, **augmented Lagrangian** (PHR), **robust minimax** over load scenarios | `dbcm.optim` |
| **Verification** | solver residual, constraint margins, volume-preserving 0/1 threshold re-analysis, 2× mesh refinement, load-path connectivity, grayness, Monte Carlo material/load uncertainty, surrogate cross-validation and extrapolation | `dbcm.verification` |
| **Pipeline** | versioned JSON job spec → generate → refine → deduplicate → verify → rank, with provenance (spec hash, versions, seed) | `dbcm.pipeline` |
| **SaaS / HPC service** | FastAPI, API-key tenancy, plan quotas, usage metering, idempotent submission, durable queue (SQLite/PostgreSQL, `SKIP LOCKED`), heartbeat/stale-job recovery, cancellation, Prometheus metrics, JSON logs | `dbcm.service` |
| **Ops** | Dockerfile (non-root, multi-stage), Compose stack, Kustomize (HPA, KEDA queue-depth autoscaling, PDB, NetworkPolicies, ServiceMonitor), Slurm batch + burst workers, CI/CD with image scan, SBOM and provenance | `deploy/`, `.github/` |

### Where the Dirac bracket is used — and where it is not

The policy engine (`dbcm.core.policy`) applies a Dirac correction **only** to Hamiltonian
dynamics whose constraints are **second class**, i.e. where `C_ab = {Φ_a, Φ_b}` is invertible.
Constrained molecular dynamics with rigid bonds is one such case. First-class or mixed
constraint sets are detected and refused. Static design optimization has no symplectic
structure, so it is routed to projection or multiplier methods, and every job result says so
in `method.warnings`. Details are in [docs/theory.md](docs/theory.md).

## Quick start

```bash
pip install -e ".[all]"            # Python ≥ 3.10
make check                         # ruff + mypy + 86 tests
dbcm validate examples/specs/cantilever_bracket.json
dbcm run examples/specs/cantilever_bracket.json -o out --plot
```

```
cantilever-bracket-lightweighting  method=projected_gradient  elapsed=28.7s
rank  status                 objective  iters  converged
   1  PASSED_SCREENING          86.528     92  True
   2  PASSED_SCREENING          92.882    150  False
   ...
certification: NOT_CERTIFIED — Screening-level result ...
```

### Run the service

```bash
make serve                                        # API + 2 in-process workers, SQLite (dev)
# or the production-like stack: API, 2 workers, PostgreSQL, Prometheus, Grafana
docker compose up -d --build
DBCM_API_KEY=dbcm_demo_pro_key python examples/06_api_client.py examples/specs/cantilever_bracket.json
```

| Endpoint | Purpose |
|---|---|
| `POST /v1/specs/validate` | dry run: schema, plan limits, chosen method (no compute) |
| `POST /v1/jobs` | submit (`Idempotency-Key` supported) → `202` + `Location` |
| `GET /v1/jobs`, `GET /v1/jobs/{id}` | list / status and progress |
| `GET /v1/jobs/{id}/result` | ranked candidates + verification reports |
| `POST /v1/jobs/{id}/cancel` | cancel queued or running jobs |
| `GET /v1/account` | plan limits and metered usage this month |
| `GET /healthz`, `/readyz`, `/metrics` | ops |

Interactive OpenAPI docs are served at `/docs`. See [docs/api.md](docs/api.md).

## Example results

| | |
|---|---|
| ![](docs/images/optimizer_comparison.png) | ![](docs/images/robust_minimax.png) |
| Constraint-enforcement strategies on the MBB beam | Worst-case (minimax) vs weighted-sum design |
| ![](docs/images/battery_cooling_plate_candidates.png) | ![](docs/images/dirac_pendulum.png) |
| Battery cooling-plate conductor layouts (flagged `NEEDS_REVIEW`: thin branch tips disconnect after thresholding) | Dirac flow vs RATTLE vs reduced dynamics |

Regenerate all figures with `make examples`.

## Repository layout

```
src/dbcm/        core · physics · design · optim · problems · verification · pipeline · service · cli
tests/           86 tests: bracket identities, adjoint-vs-FD checks, patch tests, optimizer KKT,
                 pipeline determinism, atomic queue claims, API tenancy/quotas
examples/        runnable scripts + job specs (aerospace bracket, battery plate, composite, …)
notebooks/       the original DBCM notebook
deploy/          k8s (Kustomize + KEDA), observability, HPC (Slurm), dev secrets
docs/            theory · architecture · API · V&V and certification · product/business ·
                 runbook · security · roadmap · ADRs
```

## Documentation

* [Theory](docs/theory.md): brackets, projectors, when Dirac applies, optimizers, minimax
* [Architecture](docs/architecture.md): components, job lifecycle, scaling, data model
* [API](docs/api.md): job spec schema and endpoints
* [Verification & certification](docs/verification_and_certification.md): what a report means, and what it does not mean
* [Product & business](docs/product_and_business.md): use cases, plans, unit economics, go-to-market
* [Runbook](docs/runbook.md): SLOs, alerts, incident procedures
* [Security](docs/security.md): threat model, tenancy, export-control considerations
* [Roadmap](docs/roadmap.md) and [ADRs](docs/adr/)

## License

Apache-2.0 (open core). See [docs/product_and_business.md](docs/product_and_business.md) for how
the commercial service layers on top.
