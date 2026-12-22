# Roadmap

Status today (v0.4): 2-D structured-grid physics with adjoints, four constraint-enforcement
methods, screening verification, a multi-tenant job service and cloud/HPC deployment.

## Next (v0.5 – v0.7)

| Theme | Item |
|---|---|
| Physics | 3-D hexahedral elasticity and conduction; matrix-free CG with geometric multigrid (replaces direct LU at scale) |
| Physics | Stokes/Brinkman flow and frequency-domain electromagnetics (Helmholtz), or adapters to FEniCSx/dolfin-adjoint, OpenFOAM adjoint, MFEM |
| Physics | periodic boundary conditions and homogenization for metamaterial unit cells |
| Optimizers | MMA/GCMMA (the industry default for many nonlinear constraints) |
| Optimizers | robust formulations: eroded/dilated projection for manufacturing tolerance; reliability-based stress margins |
| Generative | neural priors (VAE / diffusion) behind the existing `Generator` protocol, trained on the platform's own verified designs |
| Generative | latent-space optimization through the decoder (`PCAGenerator.decode_jacobian_T` is the first step) |
| Output | level-set smoothing → STL/STEP export; manufacturability checks (overhang angle, minimum hole size) |
| Verification | cross-solver check against an external qualified solver via adapters; calibrated uncertainty inputs from test data |

## Platform

| Item | Why |
|---|---|
| Object storage for results (S3/GCS, signed URLs) | large 3-D fields; smaller API payloads |
| Alembic migrations | controlled schema evolution |
| Per-candidate fan-out across workers | lower latency for large portfolios |
| OIDC/SSO, scoped keys, audit export | enterprise readiness |
| Billing integration (usage_records → invoicing) | metered HPC revenue |
| GPU workers (JAX/CuPy backend behind the solver interface) | 3-D throughput |
| OpenTelemetry tracing | end-to-end latency analysis across API, queue and worker |

## Research

* Dirac-bracket structure-preserving integrators for constrained MD at scale (symplectic
  projection, comparison with SHAKE/RATTLE), feeding property surrogates for materials design.
* Saddle-point dynamics for the Lagrangian with provable convergence rates (primal-dual
  methods), compared with ALM on physics residual constraints (simultaneous analysis and design).
