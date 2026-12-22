r"""Exact Euclidean projections used for constraint enforcement.

* :func:`project_box_linear` — :math:`\arg\min \|x-y\|` s.t. box and one linear constraint.
  The KKT solution is :math:`x(\lambda) = \mathrm{clip}(y-\lambda a)`; because
  :math:`\varphi(\lambda) = a\cdot x(\lambda)` is monotone non-increasing, bisection on the
  scalar multiplier is exact and robust (O(n log 1/ε)).
* :func:`project_polytope` — several linear constraints via Dykstra's algorithm.
* :func:`project_simplex` — probability simplex (scenario weights in minimax).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from dbcm.optim.base import LinearConstraint

Array = NDArray[np.float64]


class InfeasibleConstraintError(ValueError):
    pass


def project_box(y: Array, lo: Array, hi: Array) -> Array:
    return np.minimum(np.maximum(y, lo), hi)


def project_box_linear(y: Array, lo: Array, hi: Array, a: Array, b: float, kind: str = "<=",
                       tol: float = 1e-12, max_iter: int = 200) -> Array:
    lo_val = float(np.sum(np.minimum(a * lo, a * hi)))
    hi_val = float(np.sum(np.maximum(a * lo, a * hi)))
    scale = 1.0 + abs(b)
    if lo_val > b + 1e-9 * scale or (kind == "==" and hi_val < b - 1e-9 * scale):
        raise InfeasibleConstraintError(
            f"Linear constraint infeasible within bounds (range [{lo_val}, {hi_val}], b={b}).")

    def phi(lam: float) -> float:
        return float(a @ project_box(y - lam * a, lo, hi)) - b

    p0 = phi(0.0)
    if kind == "<=" and p0 <= 0.0:
        return project_box(y, lo, hi)
    if abs(p0) <= tol * scale:
        return project_box(y, lo, hi)
    # bracket the root
    step = 1.0 / max(float(a @ a), 1e-300) * max(abs(p0), 1e-12)
    if p0 > 0:
        l1, l2 = 0.0, step
        while phi(l2) > 0:
            l1, l2 = l2, 2 * l2
            if l2 > 1e300:
                break
    else:
        l1, l2 = -step, 0.0
        while phi(l1) < 0:
            l1, l2 = 2 * l1, l1
            if l1 < -1e300:
                break
    for _ in range(max_iter):
        mid = 0.5 * (l1 + l2)
        pm = phi(mid)
        if abs(pm) <= tol * scale:
            l1 = l2 = mid
            break
        if pm > 0:
            l1 = mid
        else:
            l2 = mid
    return project_box(y - 0.5 * (l1 + l2) * a, lo, hi)


def project_polytope(y: Array, lo: Array, hi: Array, constraints: list[LinearConstraint],
                     max_iter: int = 500, tol: float = 1e-10) -> Array:
    if not constraints:
        return project_box(y, lo, hi)
    if len(constraints) == 1:
        c = constraints[0]
        return project_box_linear(y, lo, hi, c.a, c.b, c.kind)
    # Dykstra's algorithm over sets (box ∩ {constraint_i})
    x = y.copy()
    incr = [np.zeros_like(y) for _ in constraints]
    for _ in range(max_iter):
        x_old = x.copy()
        for i, c in enumerate(constraints):
            z = x + incr[i]
            x = project_box_linear(z, lo, hi, c.a, c.b, c.kind)
            incr[i] = z - x
        if np.max(np.abs(x - x_old)) < tol:
            break
    return x


def project_simplex(v: Array) -> Array:
    """Euclidean projection onto {w ≥ 0, Σw = 1} (sort-based)."""
    v = np.asarray(v, dtype=float)
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1.0
    ind = np.arange(1, v.size + 1)
    rho = ind[u - css / ind > 0][-1]
    theta = css[rho - 1] / rho
    return np.maximum(v - theta, 0.0)
