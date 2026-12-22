"""Structured quadrilateral grids and geometric node selectors.

Conventions
-----------
* Nodes ``(i, j)``, ``i = 0..nelx`` along x, ``j = 0..nely`` along y (y points *up*).
  Node id ``= i * (nely + 1) + j``; coordinates ``(i*h, j*h)``.
* Element ``(ex, ey)`` has id ``ex * nely + ey`` and nodes counter-clockwise from the
  bottom-left: ``(ex,ey), (ex+1,ey), (ex+1,ey+1), (ex,ey+1)``.
* Selectors use *physical* coordinates, so boundary conditions are invariant under
  mesh refinement (required by the verification layer's refinement check).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class EdgeSelector:
    edge: Literal["left", "right", "top", "bottom"]
    start: float = 0.0  # fraction along the edge
    end: float = 1.0


@dataclass(frozen=True)
class PointSelector:
    x: float
    y: float


@dataclass(frozen=True)
class BoxSelector:
    x0: float
    x1: float
    y0: float
    y1: float


Selector = EdgeSelector | PointSelector | BoxSelector


@dataclass(frozen=True)
class StructuredGrid:
    nelx: int
    nely: int
    h: float = 1.0
    thickness: float = 1.0

    def __post_init__(self) -> None:
        if self.nelx < 1 or self.nely < 1:
            raise ValueError("Grid must have at least one element in each direction.")
        if self.h <= 0 or self.thickness <= 0:
            raise ValueError("Element size and thickness must be positive.")

    # ----------------------------------------------------------------- sizes
    @property
    def n_elem(self) -> int:
        return self.nelx * self.nely

    @property
    def n_nodes(self) -> int:
        return (self.nelx + 1) * (self.nely + 1)

    @property
    def width(self) -> float:
        return self.nelx * self.h

    @property
    def height(self) -> float:
        return self.nely * self.h

    def node_id(self, i: int | IntArray, j: int | IntArray) -> int | IntArray:
        return i * (self.nely + 1) + j

    # ------------------------------------------------------------- geometry
    def node_coords(self) -> Array:
        i, j = np.meshgrid(np.arange(self.nelx + 1), np.arange(self.nely + 1), indexing="ij")
        return np.column_stack([i.ravel() * self.h, j.ravel() * self.h])

    def elem_nodes(self) -> IntArray:
        exg, eyg = np.meshgrid(np.arange(self.nelx), np.arange(self.nely), indexing="ij")
        ex, ey = exg.ravel(), eyg.ravel()
        n = self.nely + 1
        n0 = ex * n + ey
        return np.column_stack([n0, n0 + n, n0 + n + 1, n0 + 1]).astype(np.int64)

    def elem_centroids(self) -> Array:
        ex, ey = np.meshgrid(np.arange(self.nelx), np.arange(self.nely), indexing="ij")
        return np.column_stack([(ex.ravel() + 0.5) * self.h, (ey.ravel() + 0.5) * self.h])

    def edof(self, n_comp: int) -> IntArray:
        """Element → global dof map, dofs ordered node-major: (n0c0, n0c1, n1c0, ...)."""
        nodes = self.elem_nodes()
        if n_comp == 1:
            return nodes
        cols = [nodes[:, a] * n_comp + c for a in range(4) for c in range(n_comp)]
        return np.column_stack(cols).astype(np.int64)

    def elem_grid(self, field: Array) -> Array:
        """Reshape an element field to an image of shape (nely, nelx) with row 0 at the top."""
        return np.asarray(field).reshape(self.nelx, self.nely).T[::-1, :]

    # ------------------------------------------------------------ selection
    def select_nodes(self, sel: Selector) -> IntArray:
        xy = self.node_coords()
        tol = 1e-9 * max(self.width, self.height)
        if isinstance(sel, EdgeSelector):
            if not (0.0 <= sel.start <= sel.end <= 1.0):
                raise ValueError("Edge selector fractions must satisfy 0 <= start <= end <= 1.")
            if sel.edge in ("left", "right"):
                x = 0.0 if sel.edge == "left" else self.width
                lo, hi = sel.start * self.height, sel.end * self.height
                mask = (np.abs(xy[:, 0] - x) < tol) & (xy[:, 1] >= lo - tol) & (xy[:, 1] <= hi + tol)
            else:
                y = 0.0 if sel.edge == "bottom" else self.height
                lo, hi = sel.start * self.width, sel.end * self.width
                mask = (np.abs(xy[:, 1] - y) < tol) & (xy[:, 0] >= lo - tol) & (xy[:, 0] <= hi + tol)
            ids = np.flatnonzero(mask)
        elif isinstance(sel, PointSelector):
            d = (xy[:, 0] - sel.x) ** 2 + (xy[:, 1] - sel.y) ** 2
            ids = np.array([int(np.argmin(d))])
        elif isinstance(sel, BoxSelector):
            mask = (
                (xy[:, 0] >= sel.x0 - tol) & (xy[:, 0] <= sel.x1 + tol)
                & (xy[:, 1] >= sel.y0 - tol) & (xy[:, 1] <= sel.y1 + tol)
            )
            ids = np.flatnonzero(mask)
        else:  # pragma: no cover - type guard
            raise TypeError(f"Unknown selector {sel!r}")
        if ids.size == 0:
            raise ValueError(f"Selector {sel!r} matched no nodes on a {self.nelx}x{self.nely} grid.")
        return ids.astype(np.int64)

    def node_weights(self, sel: Selector, ids: IntArray) -> Array:
        """Weights (sum 1) that distribute a *total* load over selected nodes.

        Edges use trapezoidal weights (consistent nodal loads for a uniform traction);
        boxes and points use uniform weights. Totals are therefore refinement invariant.
        """
        if isinstance(sel, EdgeSelector) and ids.size > 1:
            w = np.ones(ids.size)
            w[0] = w[-1] = 0.5
            return w / w.sum()
        return np.full(ids.size, 1.0 / ids.size)

    def select_elements(self, sel: BoxSelector) -> IntArray:
        c = self.elem_centroids()
        mask = (c[:, 0] >= sel.x0) & (c[:, 0] <= sel.x1) & (c[:, 1] >= sel.y0) & (c[:, 1] <= sel.y1)
        return np.flatnonzero(mask).astype(np.int64)

    # ----------------------------------------------------------- refinement
    def refine(self, factor: int = 2) -> StructuredGrid:
        return StructuredGrid(self.nelx * factor, self.nely * factor, self.h / factor, self.thickness)

    def upsample(self, field: Array, factor: int = 2) -> Array:
        """Element-wise constant prolongation of an element field to ``refine(factor)``."""
        img = np.asarray(field).reshape(self.nelx, self.nely)
        return np.asarray(np.kron(img, np.ones((factor, factor))), dtype=float).ravel()
