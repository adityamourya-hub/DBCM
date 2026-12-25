# DBCM

A Python package for constrained design optimization on 2-D physics models. A job specification describes geometry, loads, material and constraints. The pipeline generates starting designs, optimizes each against an adjoint-differentiated solver, re-checks the results with separate analyses and returns a ranked list. An optional service exposes the same pipeline through an HTTP API and a database-backed job queue.

Results are screening-level. Every report carries `"certification": "NOT_CERTIFIED"`, and the code has no certified state. The models are two-dimensional, linear and static, and have not been validated against experiment or an external solver.

Status: version-controlled baseline, tested locally. The container, Kubernetes, Slurm and monitoring configurations are provided as templates and are not known to have been deployed.

## Scope

| Package | Contents |
|---|---|
| `dbcm.physics` | Plane-stress elasticity with SIMP interpolation, orthotropic composites with fibre angles, steady diffusion (heat, electrostatics, Darcy flow), bond-constrained molecular dynamics, a regression surrogate with a validity check |
| `dbcm.design` | Density filters, Heaviside projection, fixed solid and void regions, Gaussian random-field and PCA generators |
| `dbcm.optim` | Projected gradient, optimality criteria, augmented Lagrangian, minimax over load cases |
| `dbcm.core` | Poisson and Dirac brackets, constraint classification, constrained Hamiltonian integration, method selection |
| `dbcm.verification` | Residual, constraint margins, thresholded re-analysis, mesh refinement, connectivity, Monte Carlo sensitivity |
| `dbcm.pipeline` | Versioned job specification, builder and runner |
| `dbcm.service` | FastAPI application, API keys, quotas, queue, workers, metrics |

"Generative" here means sampling starting fields from a random field or a fitted PCA basis. No deep generative model is involved.

## Method selection

`dbcm.core.policy` chooses the constraint treatment from the structure of the problem.

- Linear constraints use Euclidean projection, so every iterate is feasible.
- Nonlinear constraints use an augmented Lagrangian, and feasibility holds only to a tolerance at convergence.
- A Dirac bracket is applied only to Hamiltonian dynamics whose constraints are second class, meaning that the matrix of constraint brackets is invertible. First-class and mixed sets are rejected.

Despite the package name, static design problems have no symplectic structure and never use the Dirac correction. Job results state this explicitly. See [docs/theory.md](docs/theory.md).

## Usage

Python 3.10 or newer.

    pip install -e ".[all]"
    make check                         # ruff, mypy, 86 tests
    dbcm validate examples/specs/cantilever_bracket.json
    dbcm run examples/specs/cantilever_bracket.json -o out --plot

The core needs only NumPy, SciPy and pydantic. `pip install -e .` omits the service, and its tests then fail to import.

The bracket example has 3,200 cells and four candidates and takes about 40 s on one core. Two of its four candidates reach the iteration limit without converging and still pass screening, so read the `converged` column as well as the status.

![Candidates for the bracket example](docs/images/cantilever_bracket_candidates.png)

Runs are deterministic for a given specification, seed and set of library versions. The result records the specification hash, versions and seed.

## Verification of results

Each candidate is reported as `PASSED_SCREENING`, `NEEDS_REVIEW` or `FAILED`.

- A solver residual above 1e-8, a violated constraint, or a surrogate used outside its training range is a failure.
- Loss of performance after thresholding to solid and void, sensitivity to a mesh refined by two, disconnected regions, intermediate densities and stress under sampled uncertainty lead to review.

The uncertainty model is assumed, not calibrated. The checks reuse the package's own solver, so they detect numerical problems but not modelling errors shared by both analyses. The complete list is in [docs/verification_and_certification.md](docs/verification_and_certification.md).

The test suite checks adjoint gradients against finite differences, element patch tests, bracket identities, optimizer optimality conditions, pipeline determinism, queue claims and tenant isolation.

## Service

    make serve                         # API and two in-process workers on SQLite
    docker compose up -d --build       # API, workers, PostgreSQL, Prometheus, Grafana

API processes validate and enqueue. Workers claim jobs with `FOR UPDATE SKIP LOCKED` on PostgreSQL, send heartbeats and record usage. Stale jobs are recovered. The database is the only queue, a tradeoff recorded in [ADR-0003](docs/adr/0003-postgres-as-queue.md). SQLite is for development and single-node use.

Endpoints are documented in [docs/api.md](docs/api.md) and at `/docs` on a running server. The keys in `deploy/dev/api_keys.json` are public examples and must not be used in a deployment.

## Limitations

- Structured 2-D grids only. No contact, plasticity, buckling, fatigue, dynamics or thermal stress.
- Worst-case objectives support linear constraints only.
- No CAD output. Results are density or angle fields.
- Topology optimization is non-convex. Ranking compares the candidates found and does not bound the distance to an optimum.
- Molecular dynamics and brackets are available from Python and are not part of the design pipeline.

## Documentation

[Architecture](docs/architecture.md), [theory](docs/theory.md), [API](docs/api.md), [runbook](docs/runbook.md), [security](docs/security.md), [roadmap](docs/roadmap.md), [decision records](docs/adr).

## License

Apache-2.0. See [LICENSE](LICENSE).
