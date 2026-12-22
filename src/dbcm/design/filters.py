r"""Density filtering (minimum length scale) and smoothed Heaviside projection.

* Linear cone filter :math:`\tilde x = W x`, :math:`W = \mathrm{diag}(1/H_s) H`,
  :math:`H_{ij} = \max(0, r_{min} - \|c_i - c_j\|)`. It imposes a minimum feature size
  (a manufacturability constraint) and regularizes checkerboarding.
* Projection :math:`\bar x = \frac{\tanh(\beta\eta) + \tanh(\beta(\tilde x-\eta))}
  {\tanh(\beta\eta) + \tanh(\beta(1-\eta))}` drives designs toward 0/1.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from dbcm.physics.mesh import StructuredGrid

Array = NDArray[np.float64]


def density_filter_matrix(grid: StructuredGrid, radius: float) -> sp.csr_matrix:
    """Row-normalized cone filter; ``radius`` is in physical length units (≥ h for effect)."""
    nelx, nely, h = grid.nelx, grid.nely, grid.h
    if radius <= h:
        return sp.identity(grid.n_elem, format="csr")
    r = int(np.ceil(radius / h))
    exg, eyg = np.meshgrid(np.arange(nelx), np.arange(nely), indexing="ij")
    ex, ey = exg.ravel(), eyg.ravel()
    rows, cols, vals = [], [], []
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            w = radius - h * np.hypot(dx, dy)
            if w <= 0:
                continue
            nx, ny = ex + dx, ey + dy
            ok = (nx >= 0) & (nx < nelx) & (ny >= 0) & (ny < nely)
            rows.append((ex * nely + ey)[ok])
            cols.append((nx * nely + ny)[ok])
            vals.append(np.full(int(ok.sum()), w))
    H = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(grid.n_elem, grid.n_elem)).tocsr()
    Hs = np.asarray(H.sum(axis=1)).ravel()
    return sp.diags(1.0 / Hs) @ H


def heaviside(x: Array, beta: float, eta: float = 0.5) -> tuple[Array, Array]:
    """Projected field and its elementwise derivative."""
    if beta <= 0:
        return x.copy(), np.ones_like(x)
    den = np.tanh(beta * eta) + np.tanh(beta * (1 - eta))
    t = np.tanh(beta * (x - eta))
    return (np.tanh(beta * eta) + t) / den, beta * (1 - t**2) / den
