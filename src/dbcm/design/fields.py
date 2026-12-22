"""Design parameterizations: material density, fiber orientation and process parameters.

Every parameterization exposes the same contract used by optimizers:

* ``forward(x)``  → physical field
* ``backward(x, dJ_dfield)`` → dJ/dx (chain rule through filters/projections)
* ``lower`` / ``upper`` bounds on the design vector ``x``
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from dbcm.design.filters import density_filter_matrix, heaviside
from dbcm.physics.mesh import BoxSelector, StructuredGrid

Array = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass
class DensityField:
    """Element densities with min-length-scale filter, optional projection and passive regions.

    ``passive_solid`` elements are forced to 1 (bolt bosses, mounting pads, load paths that
    must exist); ``passive_void`` to 0 (keep-out zones, ducts, fastener clearance).
    """

    grid: StructuredGrid
    filter_radius: float = 1.5
    beta: float = 0.0
    eta: float = 0.5
    passive_solid: list[BoxSelector] = field(default_factory=list)
    passive_void: list[BoxSelector] = field(default_factory=list)

    def __post_init__(self) -> None:
        n = self.grid.n_elem
        self.W: sp.csr_matrix = density_filter_matrix(self.grid, self.filter_radius * self.grid.h)
        self.solid = np.zeros(n, dtype=bool)
        self.void = np.zeros(n, dtype=bool)
        for b in self.passive_solid:
            self.solid[self.grid.select_elements(b)] = True
        for b in self.passive_void:
            self.void[self.grid.select_elements(b)] = True
        if np.any(self.solid & self.void):
            raise ValueError("Passive solid and void regions overlap.")
        self.active = ~(self.solid | self.void)
        self.lower = np.zeros(n)
        self.upper = np.ones(n)

    @property
    def n(self) -> int:
        return self.grid.n_elem

    def filtered(self, x: Array) -> Array:
        return self.W @ x

    def forward(self, x: Array) -> Array:
        rho, _ = heaviside(self.W @ x, self.beta, self.eta)
        rho = np.where(self.solid, 1.0, np.where(self.void, 0.0, rho))
        return rho

    def backward(self, x: Array, dJ_drho: Array) -> Array:
        _, dh = heaviside(self.W @ x, self.beta, self.eta)
        g = np.where(self.active, dJ_drho, 0.0) * dh
        return self.W.T @ g

    def volume_vector(self) -> tuple[Array, float]:
        """(a, b0) such that mean(ρ) = a·x + b0 when no projection is active."""
        n = self.n
        w = np.where(self.active, 1.0 / n, 0.0)
        return self.W.T @ w, float(np.sum(self.solid)) / n

    def volume_fraction(self, x: Array) -> float:
        return float(np.mean(self.forward(x)))

    def initial(self, volfrac: float) -> Array:
        return np.full(self.n, volfrac)


@dataclass
class OrientationField:
    """Fiber angle per element in [−π/2, π/2], optionally smoothed (steering curvature limit)."""

    grid: StructuredGrid
    smoothing_radius: float = 0.0

    def __post_init__(self) -> None:
        self.W = density_filter_matrix(self.grid, self.smoothing_radius * self.grid.h)
        self.lower = np.full(self.grid.n_elem, -np.pi / 2)
        self.upper = np.full(self.grid.n_elem, np.pi / 2)

    @property
    def n(self) -> int:
        return self.grid.n_elem

    def forward(self, x: Array) -> Array:
        return self.W @ x

    def backward(self, x: Array, dJ_dtheta: Array) -> Array:
        return self.W.T @ dJ_dtheta


@dataclass
class ProcessParameters:
    """Named scalar process parameters, optimized in normalized [0, 1] coordinates."""

    names: list[str]
    lower_phys: Array
    upper_phys: Array

    def __post_init__(self) -> None:
        self.lower_phys = np.asarray(self.lower_phys, dtype=float)
        self.upper_phys = np.asarray(self.upper_phys, dtype=float)
        if np.any(self.upper_phys <= self.lower_phys):
            raise ValueError("Each process parameter needs upper > lower.")
        self.lower = np.zeros(len(self.names))
        self.upper = np.ones(len(self.names))

    @property
    def n(self) -> int:
        return len(self.names)

    def forward(self, x: Array) -> Array:
        return self.lower_phys + np.asarray(x) * (self.upper_phys - self.lower_phys)

    def backward(self, x: Array, dJ_dphys: Array) -> Array:
        return np.asarray(dJ_dphys) * (self.upper_phys - self.lower_phys)

    def normalize(self, phys: Array) -> Array:
        return (np.asarray(phys) - self.lower_phys) / (self.upper_phys - self.lower_phys)

    def as_dict(self, x: Array) -> dict[str, float]:
        return {n: float(v) for n, v in zip(self.names, self.forward(x), strict=True)}
