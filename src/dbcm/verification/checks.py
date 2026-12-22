"""Screening-level verification of design candidates.

Independent of the optimizer: every check re-solves the physics from the final design
(and perturbed / refined / thresholded variants of it). Nothing here can promote a
candidate beyond ``PASSED_SCREENING``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter, label

from dbcm.design.fields import DensityField, OrientationField, ProcessParameters
from dbcm.physics.diffusion import ScalarDiffusionSolver
from dbcm.physics.elasticity import LinearElasticitySolver
from dbcm.physics.mesh import StructuredGrid
from dbcm.physics.surrogate import RFFEnsembleSurrogate
from dbcm.verification.report import CheckResult, Severity, VerificationReport

Array = NDArray[np.float64]
IntArray = NDArray[np.int64]

RESIDUAL_TOL = 1e-8


# --------------------------------------------------------------------------- helpers
def grayness(rho: Array) -> float:
    """Sigmund's measure of non-discreteness, 4·mean(ρ(1−ρ)) ∈ [0, 1]."""
    return float(4.0 * np.mean(rho * (1.0 - rho)))


def volume_preserving_threshold(rho: Array, field: DensityField) -> Array:
    """0/1 design with the same amount of active material (largest densities become solid)."""
    out = np.where(field.solid, 1.0, 0.0)
    act = np.flatnonzero(field.active)
    k = round(float(np.sum(rho[act])))
    if k > 0:
        order = act[np.argsort(-rho[act], kind="stable")]
        out[order[:k]] = 1.0
    return out


def connectivity(grid: StructuredGrid, binary: Array, anchors: list[IntArray]) -> tuple[bool, int, float]:
    """Is there one solid component touching every anchor node set? Returns
    (connected, number of floating islands, fraction of solid in islands)."""
    img = binary.reshape(grid.nelx, grid.nely) > 0.5
    labels, n = label(img, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
    lab = labels.ravel()
    en = grid.elem_nodes()
    touching = []
    for nodes in anchors:
        t = np.isin(en, nodes).any(axis=1)
        touching.append(set(np.unique(lab[t & (lab > 0)]).tolist()))
    common = set.intersection(*touching) if touching else set()
    connected = bool(common)
    main = common if connected else (touching[0] if touching else set())
    islands = [k for k in range(1, n + 1) if k not in main]
    solid = max(int(img.sum()), 1)
    frac = float(sum(int((lab == k).sum()) for k in islands)) / solid
    return connected, len(islands), frac


def correlated_lognormal(grid: StructuredGrid, cov: float, corr_len: float, rng: np.random.Generator) -> Array:
    """Mean-one lognormal element field with Gaussian spatial correlation."""
    if cov <= 0:
        return np.ones(grid.n_elem)
    z = gaussian_filter(rng.standard_normal((grid.nelx, grid.nely)), corr_len, mode="reflect")
    z = (z - z.mean()) / (z.std() + 1e-12)
    s = np.sqrt(np.log1p(cov**2))
    return np.exp(s * z.ravel() - 0.5 * s * s)


def _stats(samples: Array, prefix: str) -> dict[str, float]:
    return {
        f"{prefix}_mean": float(np.mean(samples)),
        f"{prefix}_std": float(np.std(samples)),
        f"{prefix}_p05": float(np.quantile(samples, 0.05)),
        f"{prefix}_p95": float(np.quantile(samples, 0.95)),
    }


def _rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-30)


def _perturbed_loads(solver: LinearElasticitySolver, settings: Any, rng: np.random.Generator) -> Array:
    F = solver.F.copy()
    n_nodes = solver.grid.n_nodes
    for k in range(F.shape[1]):
        mag = 1.0 + settings.load_cov * rng.standard_normal()
        ang = np.deg2rad(settings.load_angle_std_deg) * rng.standard_normal()
        c, s = np.cos(ang), np.sin(ang)
        f = F[:, k].reshape(n_nodes, 2)
        F[:, k] = (mag * f @ np.array([[c, s], [-s, c]])).ravel()
    return F


# ---------------------------------------------------------------------- elasticity
def verify_elasticity_density(solver: LinearElasticitySolver, field: DensityField, x: Array, settings: Any,
                              volfrac: float, weights: Array, stress_limit: float | None = None,
                              seed: int = 0) -> VerificationReport:
    rng = np.random.default_rng(seed)
    g = solver.grid
    rho = field.forward(x)
    st = solver.solve(rho)
    c = np.einsum("dk,dk->k", solver.F, st.U)
    comp = float(weights @ c)
    res = solver.relative_residual(st)
    checks: list[CheckResult] = []
    metrics: dict[str, float] = {"compliance": comp, "volume_fraction": float(np.mean(rho)),
                                 "solver_relative_residual": res}
    for k, ck in enumerate(c):
        metrics[f"compliance_case_{k}"] = float(ck)
    tol = settings.constraint_tol
    checks.append(CheckResult("solver_residual", res <= RESIDUAL_TOL, Severity.HARD, res, RESIDUAL_TOL,
                              "Relative residual of K(ρ)U = F on free dofs."))
    vf = float(np.mean(rho))
    checks.append(CheckResult("volume_fraction", vf <= volfrac * (1 + tol), Severity.HARD, vf, volfrac,
                              "Mean physical density vs. limit (continuous design)."))
    vm_max = 0.0
    if stress_limit is not None:
        vm_max = max(float(np.max(solver.von_mises(rho, st, k))) for k in range(solver.n_load))
        metrics["max_von_mises"] = vm_max
        checks.append(CheckResult("max_von_mises", vm_max <= stress_limit * (1 + tol), Severity.HARD, vm_max,
                                  stress_limit, "True element-centre maximum (not the p-norm surrogate)."))
    gr = grayness(rho)
    metrics["grayness"] = gr
    checks.append(CheckResult("grayness", gr <= settings.grayness_tol, Severity.SOFT, gr, settings.grayness_tol,
                              "Intermediate densities need interpretation before manufacturing."))
    anchors = [np.unique(solver.fixed // 2)]
    for case in solver.load_cases:
        nodes = np.unique(np.concatenate([g.select_nodes(sel) for sel, _, _ in case]))
        anchors.append(nodes)
    binary = volume_preserving_threshold(rho, field)
    if settings.binary_threshold:
        stb = solver.solve(binary)
        cb = float(weights @ np.einsum("dk,dk->k", solver.F, stb.U))
        drop = (cb - comp) / comp
        metrics["binary_compliance"] = cb
        metrics["binary_relative_change"] = drop
        checks.append(CheckResult("binary_design_performance", drop <= settings.binary_tol, Severity.SOFT, drop,
                                  settings.binary_tol, "Compliance increase after volume-preserving 0/1 threshold."))
        if stress_limit is not None:
            vmb = max(float(np.max(solver.von_mises(binary, stb, k))) for k in range(solver.n_load))
            metrics["binary_max_von_mises"] = vmb
            checks.append(CheckResult("binary_max_von_mises", vmb <= stress_limit * (1 + settings.binary_tol),
                                      Severity.SOFT, vmb, stress_limit,
                                      "Stress on the thresholded geometry (jagged boundaries raise peaks)."))
    connected, n_isl, frac = connectivity(g, binary, anchors)
    metrics["islands"] = float(n_isl)
    metrics["island_solid_fraction"] = frac
    checks.append(CheckResult("load_path_connectivity", connected and frac <= 0.01, Severity.SOFT, frac, 0.01,
                              "One solid component must connect supports and all load points; "
                              f"{n_isl} floating island(s)."))
    if settings.mesh_refinement:
        s2 = solver.with_grid(g.refine(2))
        st2 = s2.solve(g.upsample(rho))
        c2 = float(weights @ np.einsum("dk,dk->k", s2.F, st2.U))
        d = _rel(c2, comp)
        metrics["refined_compliance"] = c2
        metrics["refinement_relative_change"] = d
        checks.append(CheckResult("mesh_refinement", d <= settings.refinement_tol, Severity.SOFT, d,
                                  settings.refinement_tol, "Change in compliance on a 2x refined grid."))
    if settings.mc_samples > 0:
        cs, vms = [], []
        for _ in range(settings.mc_samples):
            E = correlated_lognormal(g, settings.modulus_cov, settings.correlation_length, rng)
            Fp = _perturbed_loads(solver, settings, rng)
            stp = solver.solve(rho, elem_scale=E, F=Fp)
            cs.append(float(weights @ np.einsum("dk,dk->k", Fp, stp.U)))
            if stress_limit is not None:
                vms.append(max(float(np.max(E * solver.von_mises(rho, stp, k))) for k in range(solver.n_load)))
        metrics.update(_stats(np.array(cs), "mc_compliance"))
        metrics["mc_samples"] = float(settings.mc_samples)
        if stress_limit is not None:
            vms_a = np.array(vms)
            metrics.update(_stats(vms_a, "mc_max_von_mises"))
            p_exc = float(np.mean(vms_a > stress_limit))
            metrics["mc_stress_exceedance_probability"] = p_exc
            p95 = float(np.quantile(vms_a, 0.95))
            checks.append(CheckResult("stress_tail_risk", p95 <= stress_limit, Severity.SOFT, p95, stress_limit,
                                      f"95th percentile of max stress under material/load uncertainty "
                                      f"(P(exceed) ≈ {p_exc:.2f}, n={settings.mc_samples})."))
    return VerificationReport.from_checks(checks, metrics)


def verify_fiber(solver: LinearElasticitySolver, field: OrientationField, x: Array, rho: Array, settings: Any,
                 weights: Array, seed: int = 0) -> VerificationReport:
    rng = np.random.default_rng(seed)
    g = solver.grid
    theta = field.forward(x)
    st = solver.solve(rho, theta)
    comp = float(weights @ np.einsum("dk,dk->k", solver.F, st.U))
    res = solver.relative_residual(st)
    metrics = {"compliance": comp, "solver_relative_residual": res}
    checks = [CheckResult("solver_residual", res <= RESIDUAL_TOL, Severity.HARD, res, RESIDUAL_TOL,
                          "Relative residual of K(ρ,θ)U = F on free dofs.")]
    if settings.mesh_refinement:
        s2 = solver.with_grid(g.refine(2))
        st2 = s2.solve(g.upsample(rho), g.upsample(theta))
        c2 = float(weights @ np.einsum("dk,dk->k", s2.F, st2.U))
        d = _rel(c2, comp)
        metrics.update({"refined_compliance": c2, "refinement_relative_change": d})
        checks.append(CheckResult("mesh_refinement", d <= settings.refinement_tol, Severity.SOFT, d,
                                  settings.refinement_tol, "Change in compliance on a 2x refined grid."))
    if settings.mc_samples > 0:
        cs = []
        for _ in range(settings.mc_samples):
            E = correlated_lognormal(g, settings.modulus_cov, settings.correlation_length, rng)
            Fp = _perturbed_loads(solver, settings, rng)
            stp = solver.solve(rho, theta, elem_scale=E, F=Fp)
            cs.append(float(weights @ np.einsum("dk,dk->k", Fp, stp.U)))
        metrics.update(_stats(np.array(cs), "mc_compliance"))
        metrics["mc_samples"] = float(settings.mc_samples)
    steps = [
        "Confirm that the steered fiber paths respect the manufacturing process limits (minimum steering "
        "radius, tow gaps/overlaps) for AFP/ATL or the chosen process.",
        *VerificationReport.from_checks([], {}).required_next_steps,
    ]
    return VerificationReport.from_checks(checks, metrics, steps)


# ------------------------------------------------------------------------ diffusion
DiffusionObjective = Callable[[ScalarDiffusionSolver, Array, "Array | None", float], float]


def verify_diffusion(solver: ScalarDiffusionSolver, field: DensityField, x: Array, settings: Any, volfrac: float,
                     objective_fn: DiffusionObjective, objective_name: str, seed: int = 0) -> VerificationReport:
    rng = np.random.default_rng(seed)
    g = solver.grid
    rho = field.forward(x)
    st = solver.solve(rho)
    res = solver.relative_residual(st)
    J = objective_fn(solver, rho, None, 1.0)
    metrics: dict[str, float] = {objective_name: J, "volume_fraction": float(np.mean(rho)),
                                 "solver_relative_residual": res, "max_abs_field": float(np.max(np.abs(st.u)))}
    tol = settings.constraint_tol
    checks = [
        CheckResult("solver_residual", res <= RESIDUAL_TOL, Severity.HARD, res, RESIDUAL_TOL,
                    "Relative residual of K(ρ)u = s on free dofs."),
        CheckResult("volume_fraction", float(np.mean(rho)) <= volfrac * (1 + tol), Severity.HARD,
                    float(np.mean(rho)), volfrac, "Mean physical density vs. limit."),
    ]
    gr = grayness(rho)
    metrics["grayness"] = gr
    checks.append(CheckResult("grayness", gr <= settings.grayness_tol, Severity.SOFT, gr, settings.grayness_tol,
                              "Intermediate densities need interpretation before manufacturing."))
    binary = volume_preserving_threshold(rho, field)
    if settings.binary_threshold:
        Jb = objective_fn(solver, binary, None, 1.0)
        change = (Jb - J) / max(abs(J), 1e-30)
        metrics["binary_" + objective_name] = Jb
        metrics["binary_relative_change"] = change
        checks.append(CheckResult("binary_design_performance", change <= settings.binary_tol, Severity.SOFT, change,
                                  settings.binary_tol, "Objective increase after volume-preserving 0/1 threshold."))
    anchors = [solver.fixed_nodes]
    connected, n_isl, frac = connectivity(g, binary, anchors)
    metrics["islands"] = float(n_isl)
    metrics["island_solid_fraction"] = frac
    checks.append(CheckResult("conduction_path_connectivity", connected and frac <= 0.01, Severity.SOFT, frac,
                              0.01, f"High-k material must connect to the Dirichlet boundary; {n_isl} island(s)."))
    if settings.mesh_refinement:
        s2 = solver.with_grid(g.refine(2))
        J2 = objective_fn(s2, g.upsample(rho), None, 1.0)
        d = _rel(J2, J)
        metrics["refined_" + objective_name] = J2
        metrics["refinement_relative_change"] = d
        checks.append(CheckResult("mesh_refinement", d <= settings.refinement_tol, Severity.SOFT, d,
                                  settings.refinement_tol, "Change in objective on a 2x refined grid."))
    if settings.mc_samples > 0:
        js = []
        for _ in range(settings.mc_samples):
            kf = correlated_lognormal(g, settings.modulus_cov, settings.correlation_length, rng)
            js.append(objective_fn(solver, rho, kf, 1.0 + settings.load_cov * rng.standard_normal()))
        metrics.update(_stats(np.array(js), "mc_" + objective_name))
        metrics["mc_samples"] = float(settings.mc_samples)
    return VerificationReport.from_checks(checks, metrics)


# -------------------------------------------------------------------------- process
def verify_process(surrogate: RFFEnsembleSurrogate, params: ProcessParameters, x: Array, X: Array, y: Array,
                   settings: Any, seed: int = 0) -> VerificationReport:
    phys = params.forward(x)
    mean, std = surrogate.predict(phys[None, :])
    _, ratio = surrogate.in_domain(phys[None, :])
    rel_std = float(std[0]) / max(surrogate.y_std, 1e-30)
    checks = [
        CheckResult("surrogate_domain", float(ratio[0]) <= 1.05, Severity.HARD, float(ratio[0]), 1.0,
                    "Normalized distance to nearest training sample / domain radius; >1 means extrapolation."),
        CheckResult("predictive_uncertainty", rel_std <= 0.25, Severity.SOFT, rel_std, 0.25,
                    "Predictive std relative to the spread of training outputs."),
    ]
    # 5-fold cross-validation of the surrogate itself
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, min(5, len(y)))
    errs = []
    for f in folds:
        tr = np.setdiff1d(idx, f)
        if tr.size < 4:
            continue
        m = RFFEnsembleSurrogate(surrogate.n_features, surrogate.n_members, surrogate.lengthscale,
                                 surrogate.ridge, seed).fit(X[tr], y[tr])
        errs.append(m.predict(X[f])[0] - y[f])
    rmse = float(np.sqrt(np.mean(np.concatenate(errs) ** 2))) if errs else float("nan")
    rel_rmse = rmse / max(float(np.std(y)), 1e-30)
    checks.append(CheckResult("surrogate_cross_validation", rel_rmse <= 0.3, Severity.SOFT, rel_rmse, 0.3,
                              "5-fold CV RMSE relative to output std."))
    metrics = {"predicted_mean": float(mean[0]), "predicted_std": float(std[0]),
               "domain_distance_ratio": float(ratio[0]), "cv_relative_rmse": rel_rmse,
               "n_training_samples": float(len(y))}
    steps = [
        "Run confirmation experiments at the recommended setting and at two nearby settings; surrogate "
        "predictions are not measurements.",
        "Add the confirmation results to the training data and re-run before scaling to production.",
        "Qualify the process per the governing manufacturing/quality standard (e.g. first-article inspection).",
    ]
    return VerificationReport.from_checks(checks, metrics, steps)
