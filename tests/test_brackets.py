import numpy as np
import pytest

from dbcm.core import (
    ConstraintKind,
    ConstraintSet,
    NotSecondClassError,
    PhaseSpace,
    classify_constraints,
    dirac_projector,
    dirac_tensor,
    metric_projector,
    symplectic_matrix,
)

NOTEBOOK_CONSTRAINTS = ConstraintSet.from_functions([lambda z: z[0], lambda z: z[2]])


def test_constraint_matrix_matches_notebook():
    ps = PhaseSpace(2)
    jac = NOTEBOOK_CONSTRAINTS.jacobian(np.zeros(4))
    C = jac @ ps.J @ jac.T
    np.testing.assert_allclose(C, [[0, 1], [-1, 0]], atol=1e-9)


def test_notebook_example_bracket_values():
    ps = PhaseSpace(2)
    z = np.array([0.0, 1.1, 0.0, -0.3])
    f = lambda z: z[0] * z[1] + z[1] ** 2 + 0.3 * z[3]  # noqa: E731
    g = lambda z: z[1] * z[3] - z[0] ** 2  # noqa: E731
    assert ps.poisson(f, g, z) == pytest.approx(2.51, abs=1e-6)
    # for these functions the correction vanishes at this point (as in the notebook)
    assert ps.dirac(f, g, z, NOTEBOOK_CONSTRAINTS) == pytest.approx(2.51, abs=1e-6)


def test_dirac_correction_nonzero_example():
    ps = PhaseSpace(2)
    z = np.array([0.0, 1.1, 0.0, -0.3])
    f = lambda z: z[0] * z[1] + z[1] ** 2 + 0.3 * z[3] + z[2] * z[3]  # noqa: E731
    g = lambda z: z[1] * z[3] - z[0] ** 2 + z[0] * z[3]  # noqa: E731
    pb, db = ps.poisson(f, g, z), ps.dirac(f, g, z, NOTEBOOK_CONSTRAINTS)
    assert abs(pb - db) > 0.05
    assert ps.dirac_correction(f, g, z, NOTEBOOK_CONSTRAINTS) == pytest.approx(pb - db)


def _random_second_class(rng, n=3):
    # nonlinear constraints in 2n-dim phase space: Φ1 = q1² + q2 - 1, Φ2 = p1 + q3 p2
    fns = [lambda z: z[0] ** 2 + z[1] - 1.0, lambda z: z[n] + z[2] * z[n + 1]]
    return ConstraintSet.from_functions(fns), rng.standard_normal(2 * n)


def test_dirac_structure_properties(rng):
    n = 3
    cs, z = _random_second_class(rng, n)
    J = symplectic_matrix(n)
    jac = cs.jacobian(z)
    assert classify_constraints(jac, J).kind is ConstraintKind.SECOND_CLASS
    Js = dirac_tensor(jac, J)
    P = dirac_projector(jac, J)
    np.testing.assert_allclose(Js, -Js.T, atol=1e-9)          # antisymmetric
    np.testing.assert_allclose(Js @ jac.T, 0.0, atol=1e-9)    # constraints are Casimirs
    np.testing.assert_allclose(P @ P, P, atol=1e-9)           # projector
    np.testing.assert_allclose(jac @ P, 0.0, atol=1e-9)       # range = tangent space
    np.testing.assert_allclose(P @ J, Js, atol=1e-12)


def test_metric_projector_is_orthogonal(rng):
    cs, z = _random_second_class(rng)
    jac = cs.jacobian(z)
    P = metric_projector(jac)
    np.testing.assert_allclose(P, P.T, atol=1e-12)
    np.testing.assert_allclose(P @ P, P, atol=1e-12)
    np.testing.assert_allclose(jac @ P, 0.0, atol=1e-10)


def test_first_class_detected_and_refused():
    ps = PhaseSpace(2)
    z = np.array([0.3, 0.2, 0.1, 0.4])
    cs = ConstraintSet.from_functions([lambda z: z[0], lambda z: z[1]])  # {q1, q2} = 0
    cls = ps.classify(z, cs)
    assert cls.kind is ConstraintKind.FIRST_CLASS
    assert not cls.dirac_applicable
    with pytest.raises(NotSecondClassError):
        dirac_tensor(cs.jacobian(z), ps.J)


def test_mixed_constraints_detected():
    ps = PhaseSpace(2)
    z = np.zeros(4)
    cs = ConstraintSet.from_functions([lambda z: z[0], lambda z: z[2], lambda z: z[1]])
    cls = ps.classify(z, cs)
    assert cls.kind is ConstraintKind.MIXED
    assert cls.n_first_class == 1


def test_analytic_and_fd_gradients_agree(rng):
    z = rng.standard_normal(4)
    cs_fd = ConstraintSet.from_functions([lambda z: z[0] ** 2 + z[1] ** 2 - 1.0])
    cs_an = ConstraintSet.from_functions([lambda z: z[0] ** 2 + z[1] ** 2 - 1.0],
                                         [lambda z: np.array([2 * z[0], 2 * z[1], 0.0, 0.0])])
    np.testing.assert_allclose(cs_fd.jacobian(z), cs_an.jacobian(z), atol=1e-7)
