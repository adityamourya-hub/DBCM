"""Every adjoint gradient in the platform is checked against finite differences."""

import numpy as np
import pytest

from dbcm.core.numerics import directional_gradient_check as dgc
from dbcm.design import DensityField, OrientationField
from dbcm.physics import (
    BoxSelector,
    DiffusionMaterial,
    EdgeSelector,
    Electrostatics,
    HeatConduction,
    LinearElasticitySolver,
    OrthotropicMaterial,
    PointSelector,
    StructuredGrid,
)
from dbcm.problems import DiffusionDesignProblem, ElasticityDesignProblem, FiberSteeringProblem

TOL = 5e-4


def test_compliance_gradient(small_cantilever, rng):
    g, s = small_cantilever
    rho = rng.uniform(0.2, 0.9, g.n_elem)
    _, dc, _, _ = s.compliance(rho)
    for k in range(s.n_load):
        assert dgc(lambda r, k=k: s.compliance(r)[0][k], dc[k], rho) < TOL


def test_linear_functional_gradient(small_cantilever, rng):
    g, s = small_cantilever
    rho = rng.uniform(0.2, 0.9, g.n_elem)
    L = np.zeros(s.ndof)
    L[s.node_dof(PointSelector(16, 4), "y")] = 1.0
    _, dJ, _ = s.linear_functional(rho, L)
    assert dgc(lambda r: s.linear_functional(r, L)[0], dJ, rho) < TOL


@pytest.mark.parametrize("q", [0.5, 1.0])
def test_stress_pnorm_gradient(small_cantilever, rng, q):
    g, s = small_cantilever
    rho = rng.uniform(0.2, 0.9, g.n_elem)
    for k in range(s.n_load):
        _, d, _, _ = s.stress_pnorm(rho, 8.0, q, k)
        assert dgc(lambda r, k=k: s.stress_pnorm(r, 8.0, q, k)[0], d, rho) < TOL


def test_orthotropic_density_and_angle_gradients(rng):
    g = StructuredGrid(12, 6)
    s = LinearElasticitySolver(g, OrthotropicMaterial(), [(EdgeSelector("left"), ("x", "y"))],
                               [[(PointSelector(12, 3), 0.0, -1.0)]])
    rho, th = rng.uniform(0.3, 1.0, g.n_elem), rng.uniform(-1.2, 1.2, g.n_elem)
    _, dc, dct, _ = s.compliance(rho, th)
    assert dgc(lambda r: s.compliance(r, th)[0][0], dc[0], rho) < TOL
    assert dgc(lambda t: s.compliance(rho, t)[0][0], dct[0], th) < TOL


def test_diffusion_gradients(rng):
    g = StructuredGrid(12, 10)
    rho = rng.uniform(0.2, 0.9, g.n_elem)
    h = HeatConduction(g, DiffusionMaterial(), fixed=[(EdgeSelector("left", 0.3, 0.7), 0.0)], uniform_source=1.0)
    _, d, _ = h.compliance(rho)
    assert dgc(lambda r: h.compliance(r)[0], d, rho) < TOL
    _, d, _ = h.field_pnorm(rho, 8.0)
    assert dgc(lambda r: h.field_pnorm(r, 8.0)[0], d, rho) < TOL
    e = Electrostatics(g, DiffusionMaterial(), fixed=[(EdgeSelector("left"), 0.0), (EdgeSelector("right"), 1.0)])
    _, d, _ = e.equilibrium_energy(rho)
    assert dgc(lambda r: e.equilibrium_energy(r)[0], d, rho) < TOL
    region = g.select_nodes(BoxSelector(3, 9, 0, 10))
    _, d, _ = e.field_pnorm(rho, 6.0, region)
    assert dgc(lambda r: e.field_pnorm(r, 6.0, region)[0], d, rho) < TOL


def test_design_problem_gradients_through_filter(small_cantilever, rng):
    g, s = small_cantilever
    f = DensityField(g, filter_radius=2.0, passive_void=[BoxSelector(6, 8, 3, 5)])
    pb = ElasticityDesignProblem(s, f, 0.5, stress_limit=1.0)
    x = np.clip(0.5 + 0.1 * rng.standard_normal(g.n_elem), 0.05, 0.95)
    ev = pb.evaluate(x)
    assert dgc(lambda x: pb.evaluate(x).f, ev.grad, x) < TOL
    for i in range(ev.g.size):
        assert dgc(lambda x, i=i: pb.evaluate(x).g[i], ev.dg[i], x) < TOL
    fk, G = pb.evaluate_scenarios(x)
    for k in range(fk.size):
        assert dgc(lambda x, k=k: pb.evaluate_scenarios(x)[0][k], G[k], x) < TOL


def test_projected_volume_constraint_gradient(small_cantilever, rng):
    g, s = small_cantilever
    f = DensityField(g, filter_radius=1.5, beta=4.0)
    pb = ElasticityDesignProblem(s, f, 0.5)
    assert pb.nonlinear_names == ["volume_fraction"]
    x = np.clip(0.5 + 0.1 * rng.standard_normal(g.n_elem), 0.05, 0.95)
    ev = pb.evaluate(x)
    assert dgc(lambda x: pb.evaluate(x).f, ev.grad, x) < TOL
    assert dgc(lambda x: pb.evaluate(x).g[0], ev.dg[0], x) < TOL


def test_fiber_and_diffusion_problem_gradients(rng):
    g = StructuredGrid(10, 6)
    so = LinearElasticitySolver(g, OrthotropicMaterial(), [(EdgeSelector("left"), ("x", "y"))],
                                [[(EdgeSelector("right"), 0.0, -1.0)]])
    fp = FiberSteeringProblem(so, OrientationField(g, smoothing_radius=1.5))
    x = rng.uniform(-1, 1, g.n_elem)
    assert dgc(lambda x: fp.evaluate(x).f, fp.evaluate(x).grad, x) < TOL
    h = HeatConduction(g, DiffusionMaterial(), fixed=[(EdgeSelector("left"), 0.0)], uniform_source=1.0)
    for obj in ("compliance", "max_field"):
        dp = DiffusionDesignProblem(h, DensityField(g, 1.5), 0.4, obj)
        x = rng.uniform(0.2, 0.8, g.n_elem)
        assert dgc(lambda x, dp=dp: dp.evaluate(x).f, dp.evaluate(x).grad, x) < TOL
