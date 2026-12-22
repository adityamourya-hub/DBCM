"""Translate a validated JobSpec into solver, design field, problem, policy decision,
generator and verifier objects."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter

from dbcm.core.policy import ConstraintProfile, Method, MethodDecision, select_method
from dbcm.design.fields import DensityField, OrientationField, ProcessParameters
from dbcm.design.generators import Generator, RandomFieldGenerator, UniformGenerator
from dbcm.optim import AugmentedLagrangian, OptimalityCriteria, ProjectedGradient, RobustMinimax
from dbcm.physics.diffusion import DiffusionMaterial, ScalarDiffusionSolver
from dbcm.physics.elasticity import IsotropicMaterial, LinearElasticitySolver, OrthotropicMaterial
from dbcm.physics.mesh import BoxSelector, EdgeSelector, PointSelector, Selector, StructuredGrid
from dbcm.physics.surrogate import RFFEnsembleSurrogate
from dbcm.pipeline.spec import (
    BoxSel,
    DiffusionPhysicsSpec,
    EdgeSel,
    ElasticityPhysicsSpec,
    JobSpec,
    OptimizerSpec,
    PointSel,
)
from dbcm.problems import (
    DiffusionDesignProblem,
    ElasticityDesignProblem,
    FiberSteeringProblem,
    ProcessDesignProblem,
)
from dbcm.verification import (
    VerificationReport,
    verify_diffusion,
    verify_elasticity_density,
    verify_fiber,
    verify_process,
)

Array = NDArray[np.float64]
Kind = Literal["elasticity_density", "elasticity_fiber", "diffusion", "process"]


def to_selector(s: EdgeSel | PointSel | BoxSel) -> Selector:
    if isinstance(s, EdgeSel):
        return EdgeSelector(s.edge, s.start, s.end)
    if isinstance(s, PointSel):
        return PointSelector(s.x, s.y)
    return BoxSelector(s.x0, s.x1, s.y0, s.y1)


def to_box(s: BoxSel) -> BoxSelector:
    return BoxSelector(s.x0, s.x1, s.y0, s.y1)


@dataclass
class BuiltJob:
    kind: Kind
    problem: Any
    decision: MethodDecision
    initial_designs: Callable[[int, np.random.Generator], Array]
    verify: Callable[[Array, int], VerificationReport]
    physical_field: Callable[[Array], Array]
    physical_objective: Callable[[Array], float]
    objective_name: str
    grid: StructuredGrid | None = None
    field_name: str = "density"
    extras: dict[str, Any] = field(default_factory=dict)


def profile_from_spec(spec: JobSpec) -> ConstraintProfile:
    """Constraint profile derived from the spec alone (no solves) — used for admission and dry runs.
    Builders use the same function, so dry-run and execution always agree on the method."""
    ph = spec.physics
    if isinstance(ph, ElasticityPhysicsSpec):
        if spec.design.kind == "fiber_orientation":
            return ConstraintProfile()
        proj = spec.design.projection_beta > 0
        n_stress = len(ph.load_cases) if spec.constraints.max_von_mises is not None else 0
        return ConstraintProfile(n_linear=0 if proj else 1, n_nonlinear=int(proj) + n_stress,
                                 n_scenarios=len(ph.load_cases),
                                 worst_case=spec.objective.type == "worst_case_compliance",
                                 objective_is_compliance_like=True)
    if isinstance(ph, DiffusionPhysicsSpec):
        return ConstraintProfile(n_linear=1,
                                 objective_is_compliance_like=spec.objective.type in ("compliance", "energy_max"))
    return ConstraintProfile(n_nonlinear=int(spec.constraints.surrogate_trust_region))


def decide_method(spec: JobSpec) -> MethodDecision:
    decision = select_method(profile_from_spec(spec), spec.optimizer.method)
    if spec.objective.type == "worst_case_compliance" and decision.method is not Method.MINIMAX:
        raise ValueError("worst_case_compliance must be solved with the minimax method.")
    return decision


def grid_of(spec_grid: Any) -> StructuredGrid:
    return StructuredGrid(spec_grid.nelx, spec_grid.nely, spec_grid.element_size, spec_grid.thickness)


def _density_generator(spec: JobSpec, grid: StructuredGrid,
                       volfrac: float) -> Callable[[int, np.random.Generator], Array]:
    gen = spec.generation
    g: Generator
    if gen.prior == "uniform":
        g = UniformGenerator(grid, volfrac)
    else:
        g = RandomFieldGenerator(grid, volfrac, gen.length_scale, gen.amplitude)
    return g.sample


def build_elasticity(spec: JobSpec) -> BuiltJob:
    ph = spec.physics
    assert isinstance(ph, ElasticityPhysicsSpec)
    grid = grid_of(ph.grid)
    supports: list[tuple[Selector, tuple[str, ...]]] = [
        (to_selector(s.where), tuple(str(c) for c in s.components)) for s in ph.supports]
    loads = [[(to_selector(f.where), f.fx, f.fy) for f in lc.forces] for lc in ph.load_cases]
    weights = np.array([lc.weight for lc in ph.load_cases], dtype=float)
    if weights.sum() <= 0:
        raise ValueError("At least one load case needs a positive weight.")
    weights = weights / weights.sum()
    vs = spec.verification

    if spec.design.kind == "fiber_orientation":
        o = ph.orthotropic
        assert o is not None
        mat = OrthotropicMaterial(o.E1, o.E2, o.nu12, o.G12, 1e-9, o.penal)
        solver = LinearElasticitySolver(grid, mat, supports, loads)
        of = OrientationField(grid, smoothing_radius=spec.design.filter_radius)
        rho = np.ones(grid.n_elem)
        fiber_problem = FiberSteeringProblem(solver, of, rho, weights)
        decision = decide_method(spec)

        def init(n: int, rng: np.random.Generator) -> Array:
            out = np.zeros((n, grid.n_elem))
            for k in range(1, n):
                z = gaussian_filter(rng.standard_normal((grid.nelx, grid.nely)), spec.generation.length_scale)
                out[k] = np.clip(z.ravel() / (z.std() + 1e-12) * np.pi / 4, -np.pi / 2, np.pi / 2)
            return out

        def comp(x: Array) -> float:
            c, _, _, _ = solver.compliance(rho, of.forward(x))
            return float(weights @ c)

        return BuiltJob("elasticity_fiber", fiber_problem, decision, init,
                        lambda x, seed: verify_fiber(solver, of, x, rho, vs, weights, seed),
                        of.forward, comp, "compliance", grid, "fiber_angle_rad")

    m = ph.material
    mat_i = IsotropicMaterial(m.E0, m.E0 * m.Emin_ratio, m.nu, m.penal)
    solver = LinearElasticitySolver(grid, mat_i, supports, loads)
    df = DensityField(grid, spec.design.filter_radius, spec.design.projection_beta, 0.5,
                      [to_box(b) for b in spec.design.passive_solid], [to_box(b) for b in spec.design.passive_void])
    volfrac = spec.constraints.volume_fraction
    assert volfrac is not None
    problem = ElasticityDesignProblem(solver, df, volfrac, weights, spec.constraints.max_von_mises)
    decision = decide_method(spec)
    assert len(problem.nonlinear_names) == profile_from_spec(spec).n_nonlinear

    def objective(x: Array) -> float:
        c, _, _, _ = solver.compliance(df.forward(x))
        return float(np.max(c)) if spec.objective.type == "worst_case_compliance" else float(weights @ c)

    def verify(x: Array, seed: int) -> VerificationReport:
        return verify_elasticity_density(solver, df, x, vs, volfrac, weights, spec.constraints.max_von_mises, seed)

    return BuiltJob("elasticity_density", problem, decision, _density_generator(spec, grid, volfrac), verify,
                    df.forward, objective,
                    "worst_case_compliance" if spec.objective.type == "worst_case_compliance" else "compliance",
                    grid, "density")


def build_diffusion(spec: JobSpec) -> BuiltJob:
    ph = spec.physics
    assert isinstance(ph, DiffusionPhysicsSpec)
    grid = grid_of(ph.grid)
    m = ph.material
    mat = DiffusionMaterial(m.k0, m.k0 * m.kmin_ratio, m.penal)
    fixed = [(to_selector(f.where), f.value) for f in ph.fixed]
    pts = [(to_selector(p.where), p.value) for p in ph.point_sources]
    solver = ScalarDiffusionSolver(grid, mat, fixed, ph.uniform_source, pts, ph.type)
    df = DensityField(grid, spec.design.filter_radius, 0.0, 0.5,
                      [to_box(b) for b in spec.design.passive_solid], [to_box(b) for b in spec.design.passive_void])
    volfrac = spec.constraints.volume_fraction
    assert volfrac is not None
    region_sel = to_box(spec.objective.region) if spec.objective.region is not None else None
    region = grid.select_nodes(region_sel) if region_sel is not None else None
    obj = spec.objective.type
    problem = DiffusionDesignProblem(solver, df, volfrac, obj, spec.objective.pnorm, region)  # type: ignore[arg-type]
    decision = decide_method(spec)
    P = spec.objective.pnorm

    def objective_fn(slv: ScalarDiffusionSolver, rho: Array, elem_scale: Array | None, source_scale: float) -> float:
        src = slv.s * source_scale
        st = slv.solve(rho, elem_scale=elem_scale, source=src)
        if obj == "compliance":
            return float(src @ st.u)
        if obj == "max_field":
            nodes = slv.grid.select_nodes(region_sel) if region_sel is not None else np.arange(slv.ndof)
            a = np.abs(st.u[nodes])
            return float(np.mean(a**P) ** (1.0 / P))
        return float(0.5 * st.u @ (st.system.K @ st.u) - src @ st.u)

    name = {"compliance": "compliance", "max_field": "field_pnorm", "energy_max": "equilibrium_energy"}[obj]
    labels = solver.labels

    def verify(x: Array, seed: int) -> VerificationReport:
        if obj == "energy_max":
            # maximization: verify on the negated objective so that "increase" means "worse"
            return verify_diffusion(solver, df, x, spec.verification, volfrac,
                                    lambda s, r, e, f: -objective_fn(s, r, e, f), "negative_" + name, seed)
        return verify_diffusion(solver, df, x, spec.verification, volfrac, objective_fn, name, seed)

    return BuiltJob("diffusion", problem, decision, _density_generator(spec, grid, volfrac), verify, df.forward,
                    lambda x: objective_fn(solver, df.forward(x), None, 1.0), name, grid, "density",
                    {"field_label": labels[0], "coefficient_label": labels[1]})


def build_process(spec: JobSpec) -> BuiltJob:
    ph = spec.physics
    X = np.array(ph.training_data.X, dtype=float)  # type: ignore[union-attr]
    y = np.array(ph.training_data.y, dtype=float)  # type: ignore[union-attr]
    params = ProcessParameters([p.name for p in ph.parameters],  # type: ignore[union-attr]
                               np.array([p.lower for p in ph.parameters]),  # type: ignore[union-attr]
                               np.array([p.upper for p in ph.parameters]))  # type: ignore[union-attr]
    sur = RFFEnsembleSurrogate(lengthscale=ph.lengthscale, n_members=ph.n_members,  # type: ignore[union-attr]
                               seed=spec.generation.seed).fit(X, y)
    sense = spec.objective.type
    problem = ProcessDesignProblem(sur, params, sense, spec.objective.risk_kappa,  # type: ignore[arg-type]
                                   spec.constraints.surrogate_trust_region)
    decision = decide_method(spec)
    Xn = np.clip(params.normalize(X), 0.0, 1.0)

    def init(n: int, rng: np.random.Generator) -> Array:
        order = np.argsort(y if sense == "minimize" else -y)
        out = Xn[order[: min(n, len(order))]].copy()
        if out.shape[0] < n:
            extra = Xn[rng.integers(0, len(Xn), n - out.shape[0])]
            out = np.vstack([out, extra])
        return np.clip(out + 0.01 * rng.standard_normal(out.shape), 0.0, 1.0)

    return BuiltJob("process", problem, decision, init,
                    lambda x, seed: verify_process(sur, params, x, X, y, spec.verification, seed),
                    params.forward, lambda x: float(sur.predict(params.forward(x)[None, :])[0][0]),
                    "predicted_" + ("minimum" if sense == "minimize" else "maximum"), None, "process_parameters",
                    {"parameter_names": params.names})


def build(spec: JobSpec) -> BuiltJob:
    if isinstance(spec.physics, ElasticityPhysicsSpec):
        return build_elasticity(spec)
    if isinstance(spec.physics, DiffusionPhysicsSpec):
        return build_diffusion(spec)
    return build_process(spec)


def make_optimizer(method: Method, opt: OptimizerSpec, constraint_tol: float = 1e-3) -> Any:
    if method is Method.OPTIMALITY_CRITERIA:
        return OptimalityCriteria(max_iter=opt.max_iter, tol=opt.tol)
    if method is Method.PROJECTED_GRADIENT:
        return ProjectedGradient(max_iter=opt.max_iter, tol=opt.tol)
    if method is Method.MINIMAX:
        return RobustMinimax(max_iter=opt.max_iter, tol=opt.tol)
    if method is Method.AUGMENTED_LAGRANGIAN:
        return AugmentedLagrangian(max_outer=max(5, min(30, opt.max_iter // 10)), inner_iter=40,
                                   tol=max(constraint_tol, 1e-4))
    raise ValueError(f"No optimizer for method {method}")
