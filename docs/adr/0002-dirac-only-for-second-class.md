# ADR-0002: Dirac corrections only for second-class Hamiltonian constraints

* Status: accepted
* Date: 2026-12

## Context
The original DBCM concept proposes Dirac-bracket corrections for constrained minimax. The Dirac
bracket requires (1) a symplectic or Poisson structure and (2) an invertible constraint matrix
`C_ab = {Φ_a, Φ_b}`. Static design optimization has neither. Applying "Dirac" language there
would be mathematically unfounded and a marketing liability.

## Decision
* `dbcm.core.policy.select_method` routes problems: Hamiltonian dynamics with second-class
  constraints → Dirac flow; first-class or mixed → refuse (gauge-fix first); design optimization
  → projection / OC / ALM / minimax.
* Every job result carries `method.dirac_correction` and a warning when no correction is applied.
* `DiracIntegrator` and `dirac_tensor` raise `NotSecondClassError` on singular `C`.

## Consequences
* + Mathematical claims stay defensible; sales materials follow the claims policy.
* + Constrained MD and multibody dynamics get a correct, tested Dirac implementation,
  cross-checked against RATTLE.
* − The "DBCM" brand name covers more than the Dirac component. Documentation explains the split.
