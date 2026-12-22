# Verification and certification

## The rule

**DBCM results are never "certified".** The platform produces *screening-level* evidence that a
candidate satisfies its constraints **at the fidelity of the platform's own model**. That is
useful for triage and design-space exploration. It is not a substitute for qualification.

This is enforced in code, not only in documentation:

* `VerificationStatus` has exactly three values: `PASSED_SCREENING`, `NEEDS_REVIEW` and `FAILED`.
  There is no "certified" state.
* Every report and every job result carries `"certification": "NOT_CERTIFIED"` and the
  platform disclaimer (`dbcm.DISCLAIMER`). Tests assert both.
* Every report lists `required_next_steps`.

## What is checked

| Check | Severity | What it catches |
|---|---|---|
| `solver_residual` | HARD | relative residual of K(ρ)U = F on free dofs ≤ 1e-8 (solver or assembly failure) |
| `volume_fraction` / `max_von_mises` | HARD | constraint violated beyond `constraint_tol` on the continuous design. Stress uses the **true** element maximum, not the p-norm surrogate. |
| `surrogate_domain` | HARD | process optimum outside the training data (extrapolation) |
| `binary_design_performance` | SOFT | objective degradation after a volume-preserving 0/1 threshold (the design depends on gray material) |
| `binary_max_von_mises` | SOFT | stress on the thresholded geometry (jagged boundaries raise peaks) |
| `mesh_refinement` | SOFT | objective change on a 2× refined grid (discretization sensitivity) |
| `load_path_connectivity` / `conduction_path_connectivity` | SOFT | floating islands; supports and loads not joined by one solid component |
| `grayness` | SOFT | Sigmund non-discreteness measure above tolerance |
| `stress_tail_risk` | SOFT | 95th percentile of max stress under spatially correlated modulus uncertainty and load magnitude/direction scatter exceeds the limit |
| `predictive_uncertainty`, `surrogate_cross_validation` | SOFT | the surrogate is not trustworthy enough to act on |

The Monte Carlo statistics (`mc_*_mean/std/p05/p95`) quantify sensitivity to the *assumed*
uncertainty model (lognormal correlated modulus field, Gaussian load scatter). They are not
calibrated reliability numbers. Replace the assumptions with test-based distributions before
using them for decisions.

## Interpreting status

* **FAILED**: do not use. Something is wrong with the solve, the constraint satisfaction or the
  surrogate's validity.
* **NEEDS_REVIEW**: usable as a concept, with a named risk. For example, the battery-plate
  example is flagged because thin conductor branches disconnect after thresholding, and the
  stress-limited bracket is flagged because the deterministic design sits at the limit and
  exceeds it under the assumed scatter. The right response is a design change (a robust stress
  margin, a larger filter radius) or explicit acceptance by an engineer.
* **PASSED_SCREENING**: every implemented check passed. The candidate is a good input to the
  qualification process below. It is not the output of that process.

## What is NOT modeled (scope of the screening)

2-D plane stress and steady scalar diffusion on structured grids; linear, small-strain,
isotropic or orthotropic material; no buckling, fatigue, fracture, contact, plasticity,
dynamics, thermal stress or manufacturing defects; no geometric reconstruction (CAD
interpretation changes performance); idealized boundary conditions and loads.

## Path to certification (the customer's responsibility)

1. **Interpret the geometry**: smooth the design, reconstruct it in CAD, apply manufacturing
   rules (minimum wall thickness, overhangs for AM, drill access, fiber steering radius).
2. **Independent high-fidelity analysis** in a qualified solver, with a mesh-convergence study
   and the governing load envelope, following a recognized verification-and-validation
   framework.
3. **Material allowables and factors of safety** from the applicable standard or handbook, not
   the nominal values used here.
4. **Failure modes beyond this model**: buckling, fatigue, damage tolerance, thermal, crash,
   environmental.
5. **Physical testing**: coupon, element, subcomponent and full-scale tests, as the standard
   requires.
6. **Conformity and documentation** for the certifying authority or customer.

Examples of frameworks and standards commonly involved (confirm current revisions and
applicability with your certification authority; this list is neither exhaustive nor legal
advice):

| Domain | Examples |
|---|---|
| Computational V&V | ASME V&V 10 (computational solid mechanics), ASME V&V 20 (CFD and heat transfer) |
| Aerospace structures | FAA AC 20-107B (composite aircraft structure), NASA-STD-5001 (structural design and test factors of safety for spaceflight hardware), MMPDS (metallic allowables), CMH-17 (composites) |
| Additive manufacturing | ISO/ASTM 52900-series terminology and design guidelines; customer and OEM AM qualification specifications |
| Batteries | UN Manual of Tests and Criteria §38.3 (transport), IEC 62619 (industrial lithium cells and batteries), automotive OEM specifications |

## Recommended customer workflow

```
DBCM study ─▶ PASSED_SCREENING / reviewed NEEDS_REVIEW candidates
          ─▶ CAD interpretation ─▶ qualified high-fidelity analysis (V&V plan)
          ─▶ allowables + factors of safety ─▶ test program ─▶ certification package
```

The platform's provenance block (spec hash, platform version, git SHA, seed) belongs in the
V&V package so that every candidate can be regenerated exactly.
