r"""Constrained Hamiltonian dynamics with the Dirac bracket.

The constrained flow is :math:`\dot z = J^*(z)\,\nabla H(z)`. Because
:math:`A^T J^* = 0`, :math:`\dot\Phi = A^T \dot z = 0`: the exact flow stays on the
constraint manifold. A time-discretization does not, so every step is followed by a
Gauss–Newton *retraction* back to :math:`\Phi=0` and the residual drift is reported.

Notes
-----
* RK4 + retraction is accurate but not symplectic; long-time energy behaviour should be
  checked (the trajectory records energy). For holonomic mechanical constraints an
  independent RATTLE integrator is provided in :mod:`dbcm.physics.md` and is used in the
  test-suite to cross-validate this integrator.
* The integrator refuses to run when the constraints are not second class.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from dbcm.core.brackets import (
    ConstraintSet,
    NotSecondClassError,
    classify_constraints,
    dirac_tensor,
    symplectic_matrix,
)
from dbcm.core.numerics import fd_gradient

Array = NDArray[np.float64]


@dataclass
class ConstrainedHamiltonianSystem:
    n_dof: int
    hamiltonian: Callable[[Array], float]
    constraints: ConstraintSet
    grad_hamiltonian: Callable[[Array], Array] | None = None

    def __post_init__(self) -> None:
        self.J = symplectic_matrix(self.n_dof)

    def grad_H(self, z: Array) -> Array:
        if self.grad_hamiltonian is not None:
            return np.asarray(self.grad_hamiltonian(z), dtype=float)
        return fd_gradient(self.hamiltonian, z)

    def vector_field(self, z: Array) -> Array:
        return dirac_tensor(self.constraints.jacobian(z), self.J) @ self.grad_H(z)


@dataclass
class Trajectory:
    t: Array
    z: Array
    energy: Array
    constraint_violation: Array
    projection_iterations: list[int] = field(default_factory=list)

    @property
    def max_violation(self) -> float:
        return float(np.max(self.constraint_violation))

    @property
    def relative_energy_drift(self) -> float:
        e0 = self.energy[0]
        return float(np.max(np.abs(self.energy - e0)) / max(abs(e0), 1e-12))


class DiracIntegrator:
    """RK4 integration of ż = J*∇H with Gauss–Newton retraction onto Φ(z)=0."""

    def __init__(self, system: ConstrainedHamiltonianSystem, project: bool = True,
                 proj_tol: float = 1e-12, max_proj_iter: int = 25) -> None:
        self.system = system
        self.project = project
        self.proj_tol = proj_tol
        self.max_proj_iter = max_proj_iter

    def check(self, z: Array) -> None:
        cls = classify_constraints(self.system.constraints.jacobian(z), self.system.J)
        if not cls.dirac_applicable:
            raise NotSecondClassError(cls.explain())

    def retract(self, z: Array) -> tuple[Array, int]:
        """Minimum-norm Gauss–Newton projection onto Φ(z)=0."""
        cs = self.system.constraints
        for it in range(self.max_proj_iter):
            phi = cs.values(z)
            if np.max(np.abs(phi)) < self.proj_tol:
                return z, it
            A = cs.jacobian(z)
            z = z - A.T @ np.linalg.solve(A @ A.T, phi)
        return z, self.max_proj_iter

    def step(self, z: Array, dt: float) -> tuple[Array, int]:
        f = self.system.vector_field
        k1 = f(z)
        k2 = f(z + 0.5 * dt * k1)
        k3 = f(z + 0.5 * dt * k2)
        k4 = f(z + dt * k3)
        z_new = z + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        if self.project:
            return self.retract(z_new)
        return z_new, 0

    def integrate(self, z0: Array, dt: float, n_steps: int, record_every: int = 1) -> Trajectory:
        z = np.asarray(z0, dtype=float).copy()
        self.check(z)
        if self.project:
            z, _ = self.retract(z)
        ts, zs, es, vs, its = [0.0], [z.copy()], [self.system.hamiltonian(z)], [
            float(np.max(np.abs(self.system.constraints.values(z))))], []
        for k in range(1, n_steps + 1):
            z, it = self.step(z, dt)
            its.append(it)
            if k % record_every == 0 or k == n_steps:
                ts.append(k * dt)
                zs.append(z.copy())
                es.append(self.system.hamiltonian(z))
                vs.append(float(np.max(np.abs(self.system.constraints.values(z)))))
        return Trajectory(np.array(ts), np.array(zs), np.array(es), np.array(vs), its)
