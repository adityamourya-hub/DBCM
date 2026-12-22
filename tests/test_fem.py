import numpy as np
import pytest

from dbcm.physics import (
    DiffusionMaterial,
    EdgeSelector,
    HeatConduction,
    IsotropicMaterial,
    LinearElasticitySolver,
    PointSelector,
    StructuredGrid,
)
from dbcm.physics.fem import (
    closed_form_isotropic_q4,
    diffusion_stiffness,
    elasticity_stiffness,
    plane_stress_isotropic,
    plane_stress_orthotropic,
    rotate_constitutive,
)


@pytest.mark.parametrize("nu", [0.0, 0.25, 0.3, 0.45])
def test_quadrature_element_matches_independent_closed_form(nu):
    np.testing.assert_allclose(elasticity_stiffness(plane_stress_isotropic(1.0, nu)),
                               closed_form_isotropic_q4(1.0, nu), atol=1e-14)


def test_element_matrices_are_symmetric_with_rigid_modes():
    KE = elasticity_stiffness(plane_stress_isotropic(1.0, 0.3))
    np.testing.assert_allclose(KE, KE.T, atol=1e-14)
    w = np.linalg.eigvalsh(KE)
    assert np.sum(np.abs(w) < 1e-12) == 3  # two translations + one rotation
    KD = diffusion_stiffness()
    np.testing.assert_allclose(KD * 6, [[4, -1, -2, -1], [-1, 4, -1, -2], [-2, -1, 4, -1], [-1, -2, -1, 4]], atol=1e-13)
    np.testing.assert_allclose(KD @ np.ones(4), 0.0, atol=1e-14)


def test_isotropic_constitutive_is_rotation_invariant():
    D = plane_stress_isotropic(2.0, 0.3)
    for th in (0.1, 0.7, -1.2):
        Dr, dD = rotate_constitutive(D, th)
        np.testing.assert_allclose(Dr, D, atol=1e-12)
        np.testing.assert_allclose(dD, 0.0, atol=1e-12)


def test_orthotropic_rotation_by_90_swaps_axes_and_derivative():
    D = plane_stress_orthotropic(10.0, 1.0, 0.25, 0.5)
    Dr, _ = rotate_constitutive(D, np.pi / 2)
    assert Dr[0, 0] == pytest.approx(D[1, 1])
    assert Dr[1, 1] == pytest.approx(D[0, 0])
    th, h = 0.37, 1e-6
    _, dD = rotate_constitutive(D, th)
    fd = (rotate_constitutive(D, th + h)[0] - rotate_constitutive(D, th - h)[0]) / (2 * h)
    np.testing.assert_allclose(dD, fd, atol=1e-6)


def test_patch_test_uniform_tension_is_exact():
    g = StructuredGrid(6, 4)
    s = LinearElasticitySolver(g, IsotropicMaterial(E0=1.0, Emin=1.0, nu=0.3),
                               [(EdgeSelector("left"), ("x",)), (PointSelector(0, 0), ("y",))],
                               [[(EdgeSelector("right"), 4.0, 0.0)]])   # traction 1 on height 4
    st = s.solve(np.ones(g.n_elem))
    U = st.U[:, 0]
    xy = g.node_coords()
    np.testing.assert_allclose(U[0::2], xy[:, 0] * 1.0, atol=1e-12)   # ε_xx = σ/E = 1
    np.testing.assert_allclose(U[1::2], -0.3 * xy[:, 1], atol=1e-12)  # ε_yy = -ν σ/E
    assert s.relative_residual(st) < 1e-12


def test_1d_heat_conduction_nodally_exact():
    # -k u'' = q on [0, L], u(0)=0, u'(L)=0  →  u = q/k (L x − x²/2)
    L, q = 12, 1.0
    g = StructuredGrid(L, 3)
    h = HeatConduction(g, DiffusionMaterial(k0=1.0, kmin=1.0), fixed=[(EdgeSelector("left"), 0.0)], uniform_source=q)
    st = h.solve(np.ones(g.n_elem))
    x = g.node_coords()[:, 0]
    np.testing.assert_allclose(st.u, q * (L * x - x**2 / 2), atol=1e-9)


def test_refinement_preserves_total_load_and_converges(small_cantilever):
    g, s = small_cantilever
    s2 = s.with_grid(g.refine(2))
    np.testing.assert_allclose(s.F.sum(axis=0), s2.F.sum(axis=0))
    rho = np.ones(g.n_elem)
    c1 = s.compliance(rho)[0]
    c2 = s2.compliance(g.upsample(rho))[0]
    assert np.all(c2 >= c1 * 0.999)          # stiffer coarse discretization (compatible FEM)
    assert np.all(np.abs(c2 - c1) / c1 < 0.2)
