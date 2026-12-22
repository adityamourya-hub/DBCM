"""Numerical helpers: finite-difference derivatives and gradient checks.

Finite differences are used only as a *fallback* (when a constraint does not supply an
analytic gradient) and as an *independent check* of adjoint gradients in tests and in
the verification layer.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
ScalarFn = Callable[[Array], float]


def _step(x: Array, rel: float) -> Array:
    return rel * np.maximum(1.0, np.abs(x))


def fd_gradient(f: ScalarFn, x: Array, rel_step: float = 6e-6) -> Array:
    """Central-difference gradient of a scalar function (O(h^2) accurate)."""
    x = np.asarray(x, dtype=float)
    h = _step(x, rel_step)
    g = np.empty_like(x)
    for i in range(x.size):
        e = np.zeros_like(x)
        e[i] = h[i]
        g[i] = (f(x + e) - f(x - e)) / (2.0 * h[i])
    return g


def fd_jacobian(fs: Sequence[ScalarFn], x: Array, rel_step: float = 6e-6) -> Array:
    """Central-difference Jacobian; row ``a`` is the gradient of ``fs[a]``."""
    return np.vstack([fd_gradient(f, x, rel_step) for f in fs]) if fs else np.zeros((0, np.size(x)))


def directional_gradient_check(
    f: ScalarFn,
    grad: Array,
    x: Array,
    n_directions: int = 4,
    eps: float = 1e-6,
    seed: int = 0,
    lower: Array | None = None,
    upper: Array | None = None,
) -> float:
    """Return the max relative error between ``grad·d`` and a central difference along ``d``.

    Random directions make this O(1) solves per direction regardless of dimension, which is
    how adjoint gradients of large design fields are checked in practice.
    When bounds are supplied the perturbation is scaled so that ``x ± eps·d`` stays feasible.
    """
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(n_directions):
        d = rng.standard_normal(x.shape)
        d /= np.linalg.norm(d)
        step = eps
        if lower is not None and upper is not None:
            room = np.minimum(x - lower, upper - x)
            if np.any(room <= 0):
                d = np.where(room > 0, d, 0.0)
                nrm = np.linalg.norm(d)
                if nrm == 0:
                    continue
                d /= nrm
            limit = np.min(np.where(np.abs(d) > 0, room / np.maximum(np.abs(d), 1e-300), np.inf))
            step = min(eps, 0.5 * float(limit))
        fd = (f(x + step * d) - f(x - step * d)) / (2.0 * step)
        an = float(grad @ d)
        denom = max(abs(fd), abs(an), 1e-12)
        worst = max(worst, abs(fd - an) / denom)
    return worst
