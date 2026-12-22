# Theory: Dirac-bracket constrained minimax and the platform's optimizers

This note is the mathematical companion to `src/dbcm/core`, `src/dbcm/optim` and the original
notebook (`notebooks/dirac_bracket_constrained_minimax.ipynb`). It also sets the scope: it states
where Dirac brackets are the right tool, and where the platform deliberately uses something else.

## 1. Brackets on a canonical phase space

State `z = (q₁…qₙ, p₁…pₙ)`, symplectic matrix `J = [[0, I], [−I, 0]]`.

* Poisson bracket: `{f, g} = ∇fᵀ J ∇g`
* Constraints `Φ_a(z) = 0`, `a = 1…m`, with Jacobian `Aᵀ` (rows `∇Φ_aᵀ`)
* Constraint matrix: `C = Aᵀ J A`, i.e. `C_ab = {Φ_a, Φ_b}`

If `C` is invertible, the set is **second class** and the Dirac bracket

```
{f, g}* = {f, g} − {f, Φ_a} (C⁻¹)^{ab} {Φ_b, g}
```

is well defined. In matrix form, `{f, g}* = ∇fᵀ J* ∇g` with

```
J* = J − J A C⁻¹ Aᵀ J = P_D J,        P_D = I − J A C⁻¹ Aᵀ
```

Properties (all verified in `tests/test_brackets.py`):

| Property | Meaning |
|---|---|
| `J*ᵀ = −J*` | still a Poisson tensor |
| `J* ∇Φ_a = 0` | constraints are Casimirs: the flow cannot leave the manifold |
| `P_D² = P_D`, `Aᵀ P_D = 0` | `P_D` projects onto the tangent space `ker Aᵀ` … |
| range of `I − P_D` = span `JA` | … **obliquely**, along the symplectic complement |

The orthogonal projector `P = I − A(AᵀA)⁻¹Aᵀ` used in the notebook's minimization demo is a
different object. It needs only a metric, not a symplectic form. The two coincide only when
`span(JA) = span(A)`. That is exactly the case in the notebook's example `Φ = (q₁, p₁)`,
which is a canonical pair. For a general constraint pair they differ, and `P_D` is not
symmetric, so `−P_D ∇L` is not guaranteed to be a descent direction.

### First-class constraints

If `C` is singular, some combination of constraints commutes with all the others. That
combination is **first class**: it generates gauge transformations, `C⁻¹` does not exist, and
no Dirac correction can be formed. `classify_constraints` computes the rank of `C` from its
singular values, using a threshold relative to `‖A‖²`, and returns `second_class`,
`first_class` or `mixed`. `DiracIntegrator` and `dirac_tensor` raise `NotSecondClassError`
unless every constraint is second class. The remedies are gauge fixing (adding conditions until
the set becomes second class) or switching to projection or multiplier methods.

## 2. Constrained Hamiltonian dynamics

The exact constrained flow is `ż = J*(z) ∇H(z)`, and `Φ̇ = Aᵀż = 0` holds automatically.
`DiracIntegrator` takes an RK4 step and then applies a minimum-norm Gauss–Newton retraction
`z ← z − A(AᵀA)⁻¹Φ(z)` to remove the O(dt⁵) drift. It records energy and the constraint
residual at every recorded step.

* **Pendulum** (`Φ₁ = |q|² − L²`, `Φ₂ = q·p`, `C₁₂ = 2|q|² ≠ 0`): matches the reduced
  θ-equation to ~1e-10 rad over 1 000 steps.
* **Bond-constrained chain**: holonomic bonds `g_k(q)` plus their velocity constraints `ġ_k`
  form a second-class set. The integrator is cross-checked against an independently coded
  RATTLE integrator in `dbcm.physics.md`.

RK4 + retraction is not symplectic. Energy drift is small and is reported, but very long runs
should use RATTLE or a symplectic projection scheme instead.

**This is the domain where "DBCM" is mathematically legitimate:** molecular dynamics with
rigid bonds or angles, multibody mechanics with joints, and constrained field theories.

## 3. Static design optimization: no symplectic structure

A design study is `min_x f(x)` subject to `x ∈ box`, linear constraints and nonlinear
constraints `g(x) ≤ 0`. There is no phase space and no Hamiltonian, so a "Dirac correction"
has no meaning here. The platform uses methods with known convergence behaviour:

### 3.1 Spectral projected gradient (`ProjectedGradient`)

```
d_k = Π_C(x_k − α_k g_k) − x_k,      x_{k+1} = x_k + λ_k d_k
```

* `Π_C` is the **exact** Euclidean projection onto box ∩ {linear constraints}. For one linear
  constraint, the KKT solution is `x(λ) = clip(y − λa)`, and `φ(λ) = a·x(λ)` is monotone, so
  bisection on the scalar multiplier is exact. Several constraints use Dykstra's algorithm.
* `α_k` is a safeguarded Barzilai–Borwein step and `λ_k` comes from non-monotone Armijo
  backtracking (Birgin–Martínez–Raydan).
* `x_k + λd_k` is a convex combination of feasible points, so **every iterate is feasible**.
  This is the inequality- and bound-aware generalization of the notebook's
  `v = −P_tangent ∇L`.
* Stationarity is measured scale-invariantly as `‖Π_C(x − s·g/‖g‖_∞) − x‖_∞`.

### 3.2 Optimality criteria (`OptimalityCriteria`)

This is the industry-standard fixed-point method for compliance with one resource constraint:
`x ← clip(x · (−∂f/∂x ⁄ λa)^η)` inside move limits, with λ found by bisection. It is included
as a baseline. The policy allows it only for monotone (compliance-like) objectives.

### 3.3 Augmented Lagrangian (`AugmentedLagrangian`)

```
L_ρ(x, λ, μ) = f + λᵀh + ρ/2 ‖h‖² + 1/(2ρ) Σ (max(0, μ_i + ρ g_i)² − μ_i²)
```

minimized over the box with L-BFGS-B, followed by `λ ← λ + ρh` and `μ ← max(0, μ + ρg)`.
This is the saddle-point formulation `min_x max_{λ, μ≥0}`, which is the "constrained minimax"
of the original DBCM idea stated in its well-posed form. The penalty grows only when the
violation fails to shrink. The optimizer returns the best feasible outer iterate. Linear
constraints are rescaled to relative units so that multipliers are commensurate.

Stress constraints use the von Mises p-norm with qp-relaxation (`σ_e = ρ_e^q σ₀,e`) and the
adaptive normalization `c_k · PN_k ≈ max σ_vm`, refreshed between outer iterations. The
verification layer re-checks the **true** element maximum.

### 3.4 Robust minimax over scenarios (`RobustMinimax`)

```
min_{x∈C} max_{w∈Δ} Σ_k w_k f_k(x) + τ H(w)
```

The entropy-regularized inner maximum has the closed form `w* = softmax(f/τ)`. By Danskin's
theorem the outer problem is the smooth soft-max `S_τ(x) = τ log Σ exp(f_k/τ)` with gradient
`Σ w*_k ∇f_k`, and `max_k f_k ≤ S_τ ≤ max_k f_k + τ log K`. A three-stage τ-continuation
tightens the bound, and each stage runs the feasible SPG. On the three-load bracket example the
worst-case compliance improves from 97.8 (weighted sum) to 93.5.

## 4. Differentiable physics and adjoints

All solvers use bilinear Q4 elements on structured grids, with sparse LU factorization reused
across load cases and adjoint solves.

| Response | Adjoint |
|---|---|
| compliance `c = Fᵀu` | self-adjoint: `∂c/∂ρ_e = −u_eᵀ ∂K_e u_e` |
| linear functional `Lᵀu` | `Kλ = L`, `∂J/∂ρ_e = −λ_eᵀ ∂K_e u_e` |
| equilibrium energy `Π* = min ½uᵀKu − sᵀu` | envelope theorem: `∂Π*/∂ρ_e = ½u_eᵀ ∂K_e u_e` (any Dirichlet data) |
| field p-norm (hot spot) | `Kλ = ∂J/∂u`, `λ = 0` on Dirichlet nodes |
| von Mises p-norm | explicit `ρ^q` term + adjoint term |
| fiber angle | `∂K_e/∂θ = Σ ∂D_ij/∂θ K^{(ij)}`, `D(θ) = T_εᵀ D_loc T_ε` |

Every gradient is checked against central finite differences along random directions in
`tests/test_adjoints.py` (relative error < 5e-4). The quadrature element is checked against an
independent closed-form element. Patch tests and nodal-exactness tests guard the
discretization itself.

## 5. Why a portfolio

Topology optimization is non-convex: different starting points reach different local optima of
comparable quality. `RandomFieldGenerator` seeds diverse starts (the uniform baseline is always
included), and the pipeline refines, deduplicates and verifies each one. The learned
`PCAGenerator` (fitted on previously optimized designs) is the first step toward data-driven
priors. Neural priors (VAE, diffusion) plug into the same `Generator` protocol. Generators never
bypass constraint enforcement: every proposal is refined by a physics-coupled optimizer and then
verified.
