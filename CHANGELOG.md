# Changelog

## 0.4.0 — 2026-12
### Added
- Core: Poisson/Dirac brackets, constraint classification (second/first/mixed), oblique projector,
  Dirac-flow integrator with retraction, method-selection policy.
- Physics: Q4 plane-stress elasticity (SIMP, compliance, linear functionals, von Mises p-norm),
  orthotropic fiber steering, scalar diffusion (heat, electrostatics, Darcy), bond-constrained MD
  with RATTLE reference, RFF-ensemble surrogate with a validity domain.
- Design: density filter, Heaviside projection, passive regions, orientation and process fields,
  random-field and PCA generators.
- Optimizers: spectral projected gradient, optimality criteria, augmented Lagrangian, robust minimax.
- Verification: residual, constraint margins, threshold re-analysis, mesh refinement,
  connectivity, grayness, Monte Carlo uncertainty, surrogate cross-validation.
- Pipeline with versioned JobSpec and provenance; CLI.
- Service: FastAPI, API-key tenancy, plans and quotas, usage metering, idempotency,
  SQLite/PostgreSQL queue, heartbeats, cancellation, Prometheus metrics.
- Deployment: Docker, Compose, Kustomize + KEDA, Slurm, CI/CD, observability.
