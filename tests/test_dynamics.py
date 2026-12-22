import numpy as np
import pytest

from dbcm.core import (
    ConstrainedHamiltonianSystem,
    ConstraintKind,
    ConstraintSet,
    DiracIntegrator,
    NotSecondClassError,
    PhaseSpace,
)
from dbcm.physics.md import BondConstrainedChain, Pendulum2D, rattle_integrate


def test_pendulum_matches_reduced_dynamics():
    p = Pendulum2D()
    z0 = p.state_from_angle(1.0, 0.0)
    dt, n = 2e-3, 1000
    tr = DiracIntegrator(p.system()).integrate(z0, dt, n)
    ref = p.reduced_reference(1.0, 0.0, dt, n)
    assert np.max(np.abs(Pendulum2D.angle(tr.z) - ref)) < 1e-8
    assert tr.max_violation < 1e-10
    assert tr.relative_energy_drift < 1e-9


def test_rattle_reference_agrees_with_dirac_on_pendulum():
    p = Pendulum2D()
    z0 = p.state_from_angle(0.7, 0.5)
    dt, n = 1e-3, 1000
    a = DiracIntegrator(p.system()).integrate(z0, dt, n)
    b = rattle_integrate(p, z0, dt, n)
    assert np.max(np.abs(Pendulum2D.angle(a.z) - Pendulum2D.angle(b.z))) < 1e-4  # RATTLE is O(dt^2)


def test_bond_constrained_chain_is_second_class_and_conserves():
    ch = BondConstrainedChain(4)
    z0 = ch.initial_state(0.4, seed=2)
    cls = PhaseSpace(ch.n_dof).classify(z0, ch.constraints())
    assert cls.kind is ConstraintKind.SECOND_CLASS
    tr = DiracIntegrator(ch.system()).integrate(z0, 2e-3, 200, record_every=50)
    ref = rattle_integrate(ch, z0, 2e-3, 200, record_every=50)
    assert tr.max_violation < 1e-10
    assert tr.relative_energy_drift < 1e-6
    assert np.max(np.abs(tr.z - ref.z)) < 1e-3


def test_integrator_refuses_first_class_system():
    sysm = ConstrainedHamiltonianSystem(
        2, lambda z: 0.5 * float(z @ z), ConstraintSet.from_functions([lambda z: z[2]]))  # single constraint: C = 0
    with pytest.raises(NotSecondClassError):
        DiracIntegrator(sysm).integrate(np.array([0.1, 0.2, 0.0, 0.3]), 1e-2, 2)
