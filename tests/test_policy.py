import numpy as np
import pytest

from dbcm.core import ConstraintProfile, ConstraintSet, Method, PhaseSpace, PolicyError, select_method


def _cls(fns, z):
    return PhaseSpace(2).classify(z, ConstraintSet.from_functions(fns))


def test_dirac_only_for_second_class_hamiltonian():
    z = np.zeros(4)
    d = select_method(ConstraintProfile(hamiltonian_dynamics=True,
                                        classification=_cls([lambda z: z[0], lambda z: z[2]], z)))
    assert d.method is Method.DIRAC_FLOW and d.dirac_correction
    with pytest.raises(PolicyError):
        select_method(ConstraintProfile(hamiltonian_dynamics=True,
                                        classification=_cls([lambda z: z[0], lambda z: z[1]], z)))


def test_design_optimization_never_gets_dirac():
    d = select_method(ConstraintProfile(n_linear=1))
    assert d.method is Method.PROJECTED_GRADIENT
    assert not d.dirac_correction
    assert any("no symplectic structure" in w for w in d.warnings)
    with pytest.raises(PolicyError):
        select_method(ConstraintProfile(n_linear=1), "dirac_flow")


@pytest.mark.parametrize("profile,expected", [
    (ConstraintProfile(n_linear=1, n_nonlinear=2), Method.AUGMENTED_LAGRANGIAN),
    (ConstraintProfile(n_linear=1, n_scenarios=3, worst_case=True), Method.MINIMAX),
    (ConstraintProfile(), Method.PROJECTED_GRADIENT),
])
def test_auto_routing(profile, expected):
    assert select_method(profile).method is expected


def test_explicit_method_validation():
    with pytest.raises(PolicyError):
        select_method(ConstraintProfile(n_linear=1, n_nonlinear=1), "projected_gradient")
    with pytest.raises(PolicyError):
        select_method(ConstraintProfile(n_linear=1), "minimax")
    with pytest.raises(PolicyError):
        select_method(ConstraintProfile(n_linear=1, objective_is_compliance_like=False), "oc")
    assert select_method(ConstraintProfile(n_linear=1, objective_is_compliance_like=True), "oc").method \
        is Method.OPTIMALITY_CRITERIA
