r"""Poisson brackets, Dirac brackets and second-class constraint classification.

Phase space is canonical, ``z = (q_1..q_n, p_1..p_n)``, with symplectic matrix

.. math::  J = \begin{pmatrix} 0 & I \\ -I & 0 \end{pmatrix},\qquad \{f,g\} = \nabla f^T J \nabla g .

For constraints :math:`\Phi_a(z)=0` with Jacobian :math:`A^T` (rows :math:`\nabla\Phi_a^T`),
the constraint matrix is :math:`C = A^T J A`, :math:`C_{ab} = \{\Phi_a,\Phi_b\}`.

* If :math:`C` is invertible the set is **second class** and the Dirac bracket

  .. math:: \{f,g\}^* = \{f,g\} - \{f,\Phi_a\}(C^{-1})^{ab}\{\Phi_b,g\}

  is well defined. Its Poisson tensor is :math:`J^* = P_D J` with the *oblique* projector
  :math:`P_D = I - J A C^{-1} A^T`, which satisfies :math:`P_D^2 = P_D`,
  :math:`A^T P_D = 0` (range is the tangent space) and :math:`J^*\nabla\Phi_a = 0`
  (constraints are Casimirs).
* If :math:`C` is singular, some combination of constraints is **first class**: it
  generates gauge transformations, :math:`C^{-1}` does not exist and a Dirac correction
  must NOT be applied. Gauge-fix first, or use metric projection / augmented Lagrangian.

The platform's policy (``dbcm.core.policy``) uses :func:`classify_constraints` to decide
whether a Dirac correction is legitimate.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from numpy.typing import NDArray

from dbcm.core.numerics import fd_gradient

Array = NDArray[np.float64]
ScalarFn = Callable[[Array], float]
GradFn = Callable[[Array], Array]


class NotSecondClassError(ValueError):
    """Raised when a Dirac correction is requested for constraints that are not second class."""


def symplectic_matrix(n_dof: int) -> Array:
    """Canonical symplectic matrix for ``n_dof`` configuration coordinates."""
    eye = np.eye(n_dof)
    zero = np.zeros((n_dof, n_dof))
    return np.block([[zero, eye], [-eye, zero]])


@dataclass(frozen=True)
class PhaseSpaceConstraint:
    """A scalar constraint Φ(z)=0 with optional analytic gradient."""

    fn: ScalarFn
    grad: GradFn | None = None
    name: str = ""

    def value(self, z: Array) -> float:
        return float(self.fn(z))

    def gradient(self, z: Array) -> Array:
        if self.grad is not None:
            return np.asarray(self.grad(z), dtype=float)
        return fd_gradient(self.fn, z)


@dataclass
class ConstraintSet:
    """Ordered collection of phase-space constraints."""

    constraints: list[PhaseSpaceConstraint] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.constraints)

    @classmethod
    def from_functions(
        cls,
        fns: Sequence[ScalarFn],
        grads: Sequence[GradFn | None] | None = None,
        names: Sequence[str] | None = None,
    ) -> ConstraintSet:
        grads = list(grads) if grads is not None else [None] * len(fns)
        names = list(names) if names is not None else [f"phi_{i}" for i in range(len(fns))]
        return cls([PhaseSpaceConstraint(f, g, n) for f, g, n in zip(fns, grads, names, strict=True)])

    def values(self, z: Array) -> Array:
        return np.array([c.value(z) for c in self.constraints], dtype=float)

    def jacobian(self, z: Array) -> Array:
        """Matrix with rows ∇Φ_a(z)^T, shape (m, 2n)."""
        if not self.constraints:
            return np.zeros((0, np.size(z)))
        return np.vstack([c.gradient(z) for c in self.constraints])


class ConstraintKind(str, Enum):
    NONE = "none"
    SECOND_CLASS = "second_class"
    FIRST_CLASS = "first_class"
    MIXED = "mixed"


@dataclass(frozen=True)
class ConstraintClassification:
    kind: ConstraintKind
    n_constraints: int
    rank: int
    n_first_class: int
    singular_values: tuple[float, ...]
    condition_number: float

    @property
    def dirac_applicable(self) -> bool:
        return self.kind is ConstraintKind.SECOND_CLASS

    def explain(self) -> str:
        if self.kind is ConstraintKind.NONE:
            return "No constraints: ordinary Poisson dynamics."
        if self.kind is ConstraintKind.SECOND_CLASS:
            return (
                f"All {self.n_constraints} constraints are second class (C invertible, "
                f"cond={self.condition_number:.3g}); the Dirac bracket is well defined."
            )
        return (
            f"{self.n_first_class} first-class combination(s) among {self.n_constraints} constraints "
            f"(rank C = {self.rank}). First-class constraints generate gauge transformations; "
            "C is singular and a Dirac correction is undefined. Gauge-fix, or use metric "
            "projection / augmented Lagrangian instead."
        )


def constraint_matrix(jac: Array, J: Array) -> Array:
    """C_ab = {Φ_a, Φ_b} = ∇Φ_a^T J ∇Φ_b."""
    return jac @ J @ jac.T


def classify_constraints(jac: Array, J: Array, rtol: float = 1e-9) -> ConstraintClassification:
    """Classify constraints at a point from the rank of the constraint matrix C.

    The threshold is relative to ``||jac||^2`` so that a C that vanishes identically
    (pure first class) is detected even though its largest singular value is ~0.
    """
    m = jac.shape[0]
    if m == 0:
        return ConstraintClassification(ConstraintKind.NONE, 0, 0, 0, (), 1.0)
    C = constraint_matrix(jac, J)
    s = np.linalg.svd(C, compute_uv=False)
    scale = max(float(np.linalg.norm(jac, 2)) ** 2, np.finfo(float).tiny)
    rank = int(np.sum(s > rtol * scale))
    n_first = m - rank
    if rank == m:
        kind = ConstraintKind.SECOND_CLASS
    elif rank == 0:
        kind = ConstraintKind.FIRST_CLASS
    else:
        kind = ConstraintKind.MIXED
    cond = float(s[0] / s[-1]) if s[-1] > 0 else float("inf")
    return ConstraintClassification(kind, m, rank, n_first, tuple(float(v) for v in s), cond)


def _require_second_class(jac: Array, J: Array) -> Array:
    cls = classify_constraints(jac, J)
    if not cls.dirac_applicable:
        raise NotSecondClassError(cls.explain())
    return constraint_matrix(jac, J)


def dirac_projector(jac: Array, J: Array) -> Array:
    """Oblique projector P_D = I − J A C⁻¹ Aᵀ onto the tangent space (along span JA)."""
    C = _require_second_class(jac, J)
    n = J.shape[0]
    return np.eye(n) - (J @ jac.T) @ np.linalg.solve(C, jac)


def dirac_tensor(jac: Array, J: Array) -> Array:
    """Dirac Poisson tensor J* = J − J A C⁻¹ Aᵀ J (= P_D J)."""
    C = _require_second_class(jac, J)
    return J - (J @ jac.T) @ np.linalg.solve(C, jac @ J)


def metric_projector(jac: Array) -> Array:
    """Orthogonal projector I − A (AᵀA)⁺ Aᵀ onto the tangent space (no symplectic structure needed)."""
    n = jac.shape[1]
    if jac.shape[0] == 0:
        return np.eye(n)
    return np.eye(n) - jac.T @ np.linalg.pinv(jac @ jac.T) @ jac


@dataclass
class PhaseSpace:
    """Canonical phase space of ``n_dof`` configuration coordinates."""

    n_dof: int

    def __post_init__(self) -> None:
        self.J = symplectic_matrix(self.n_dof)

    @property
    def dim(self) -> int:
        return 2 * self.n_dof

    def poisson(self, f: ScalarFn, g: ScalarFn, z: Array, grad_f: Array | None = None,
                grad_g: Array | None = None) -> float:
        gf = fd_gradient(f, z) if grad_f is None else grad_f
        gg = fd_gradient(g, z) if grad_g is None else grad_g
        return float(gf @ self.J @ gg)

    def dirac(self, f: ScalarFn, g: ScalarFn, z: Array, constraints: ConstraintSet,
              grad_f: Array | None = None, grad_g: Array | None = None) -> float:
        gf = fd_gradient(f, z) if grad_f is None else grad_f
        gg = fd_gradient(g, z) if grad_g is None else grad_g
        Js = dirac_tensor(constraints.jacobian(z), self.J)
        return float(gf @ Js @ gg)

    def dirac_correction(self, f: ScalarFn, g: ScalarFn, z: Array, constraints: ConstraintSet) -> float:
        """The subtracted term {f,Φ_a}(C⁻¹)^{ab}{Φ_b,g} — useful for diagnostics."""
        return self.poisson(f, g, z) - self.dirac(f, g, z, constraints)

    def classify(self, z: Array, constraints: ConstraintSet) -> ConstraintClassification:
        return classify_constraints(constraints.jacobian(z), self.J)
