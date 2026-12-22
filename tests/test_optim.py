import numpy as np
import pytest

from dbcm.design import DensityField
from dbcm.optim import (
    AugmentedLagrangian,
    Evaluation,
    LinearConstraint,
    OptimalityCriteria,
    ProjectedGradient,
    RobustMinimax,
    project_box_linear,
    project_polytope,
    project_simplex,
)
from dbcm.optim.projection import InfeasibleConstraintError
from dbcm.physics import (
    EdgeSelector,
    IsotropicMaterial,
    LinearElasticitySolver,
    PointSelector,
    StructuredGrid,
)
from dbcm.problems import ElasticityDesignProblem


def test_box_linear_projection_satisfies_kkt(rng):
    n = 200
    y = rng.uniform(-0.5, 1.5, n)
    lo, hi = np.zeros(n), np.ones(n)
    a = rng.uniform(0.1, 1.0, n)
    b = 0.3 * a.sum()
    x = project_box_linear(y, lo, hi, a, b, "<=")
    assert a @ x == pytest.approx(b, rel=1e-9)
    assert np.all(x >= 0) and np.all(x <= 1)
    # KKT: x = clip(y - λ a) for a single λ ≥ 0
    free = (x > 1e-12) & (x < 1 - 1e-12)
    lam = (y[free] - x[free]) / a[free]
    assert np.ptp(lam) < 1e-8 and lam.mean() > 0
    # inactive constraint returns plain box projection
    np.testing.assert_allclose(project_box_linear(y, lo, hi, a, 10 * a.sum()), np.clip(y, 0, 1))


def test_equality_and_infeasible_projection(rng):
    n = 50
    y = rng.uniform(0, 1, n)
    x = project_box_linear(y, np.zeros(n), np.ones(n), np.ones(n), 40.0, "==")
    assert x.sum() == pytest.approx(40.0, rel=1e-9)
    with pytest.raises(InfeasibleConstraintError):
        project_box_linear(y, np.zeros(n), np.ones(n), np.ones(n), -1.0, "<=")


def test_dykstra_two_constraints(rng):
    n = 30
    y = rng.uniform(0, 1, n)
    cons = [LinearConstraint(np.ones(n), 10.0), LinearConstraint(np.r_[np.ones(15), np.zeros(15)], 3.0)]
    x = project_polytope(y, np.zeros(n), np.ones(n), cons)
    assert x.sum() <= 10.0 + 1e-6 and x[:15].sum() <= 3.0 + 1e-6


def test_simplex_projection(rng):
    for _ in range(10):
        w = project_simplex(rng.standard_normal(6) * 3)
        assert w.min() >= 0 and w.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(project_simplex(np.array([0.2, 0.3, 0.5])), [0.2, 0.3, 0.5])


class _Analytic:
    """min (x−2)² + (y−1)²  s.t.  x + y ≤ 1 (linear),  x² − y ≤ 0 (nonlinear). Optimum (0.618, 0.382)."""

    n = 2
    lower = np.array([-3.0, -3.0])
    upper = np.array([3.0, 3.0])
    linear_constraints = [LinearConstraint(np.array([1.0, 1.0]), 1.0, "<=", "sum")]
    nonlinear_names = ["parabola"]

    def evaluate(self, x):
        f = (x[0] - 2) ** 2 + (x[1] - 1) ** 2
        return Evaluation(f, np.array([2 * (x[0] - 2), 2 * (x[1] - 1)]),
                          np.array([x[0] ** 2 - x[1]]), np.array([[2 * x[0], -1.0]]))


def test_augmented_lagrangian_analytic_kkt():
    r = AugmentedLagrangian(max_outer=30, tol=1e-6, ftol=1e-8).run(_Analytic(), np.array([0.0, 2.0]))
    xs = (np.sqrt(5) - 1) / 2
    np.testing.assert_allclose(r.x, [xs, 1 - xs], atol=1e-3)
    assert r.max_violation < 1e-5


@pytest.fixture(scope="module")
def mbb():
    g = StructuredGrid(30, 10)
    s = LinearElasticitySolver(g, IsotropicMaterial(), [(EdgeSelector("left"), ("x",)), (PointSelector(30, 0), ("y",))],
                               [[(PointSelector(0, 10), 0.0, -1.0)]])
    f = DensityField(g, 1.5)
    return ElasticityDesignProblem(s, f, 0.5), f


@pytest.mark.parametrize("opt", [OptimalityCriteria(max_iter=80), ProjectedGradient(max_iter=80),
                                 AugmentedLagrangian(max_outer=6)])
def test_optimizers_reduce_compliance_and_stay_feasible(mbb, opt):
    pb, f = mbb
    x0 = f.initial(0.5)
    f0 = pb.evaluate(x0).f
    r = opt.run(pb, x0)
    assert r.f < 0.6 * f0
    assert f.volume_fraction(r.x) <= 0.5 * (1 + 2e-3)
    assert np.all(r.x >= -1e-12) and np.all(r.x <= 1 + 1e-12)


def test_projected_gradient_iterates_are_always_feasible(mbb):
    pb, f = mbb
    seen = []
    def cb(it, x, ev):
        seen.append(f.volume_fraction(x))
        return False

    ProjectedGradient(max_iter=25).run(pb, f.initial(0.5), cb)
    assert max(seen) <= 0.5 + 1e-9


def test_callback_can_stop(mbb):
    pb, f = mbb
    r = ProjectedGradient(max_iter=100).run(pb, f.initial(0.5), lambda it, x, ev: it >= 3)
    assert r.stopped and r.n_iter == 3


def test_minimax_improves_worst_case_over_weighted_sum():
    g = StructuredGrid(30, 15)
    s = LinearElasticitySolver(g, IsotropicMaterial(), [(EdgeSelector("left"), ("x", "y"))],
                               [[(PointSelector(30, 7), 0.0, -1.0)], [(PointSelector(30, 7), 1.5, 0.0)]])
    f = DensityField(g, 1.5)
    pb = ElasticityDesignProblem(s, f, 0.4)
    x0 = f.initial(0.4)
    r_mm = RobustMinimax(max_iter=150).run(pb, x0)
    r_ws = ProjectedGradient(max_iter=150).run(pb, x0)
    worst_ws = float(np.max(pb.evaluate_scenarios(r_ws.x)[0]))
    assert r_mm.f <= worst_ws * 1.001
    assert sum(r_mm.extras["scenario_weights"]) == pytest.approx(1.0)
