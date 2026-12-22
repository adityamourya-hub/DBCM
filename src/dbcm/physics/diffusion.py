r"""Differentiable scalar elliptic solvers: −∇·(k(ρ)∇u) = s.

One discretization, three physics (the governing equations are identical in 2-D steady
state; only the interpretation of the symbols changes):

==================  ===============  ==================  ======================
physics             field u          coefficient k       source s
==================  ===============  ==================  ======================
heat conduction     temperature rise conductivity        volumetric heat
electrostatics      potential        permittivity        free charge density
Darcy flow          pressure         permeability/μ      volumetric injection
==================  ===============  ==================  ======================

Responses and sensitivities:

* ``compliance``  c = sᵀu (thermal compliance / dissipation), self-adjoint;
  requires homogeneous Dirichlet values.
* ``equilibrium_energy``  Π* = min_u ½uᵀKu − sᵀu with arbitrary Dirichlet data; by the
  envelope theorem ∂Π*/∂ρ_e = ½ u_eᵀ ∂K_e u_e (e.g. capacitance between electrodes).
* ``field_pnorm``  (mean over region of |u|^P)^{1/P} ≈ max |u| (hot-spot temperature),
  adjoint gradient.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from dbcm.physics.fem import FactorizedSystem, SparseAssembler, diffusion_stiffness
from dbcm.physics.mesh import Selector, StructuredGrid

Array = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class DiffusionMaterial:
    k0: float = 1.0
    kmin: float = 1e-3
    penal: float = 3.0


@dataclass
class DiffusionState:
    u: Array
    system: FactorizedSystem
    dKE_drho: Array


PHYSICS_LABELS = {
    "heat_conduction": ("temperature", "conductivity", "heat source"),
    "electrostatics": ("potential", "permittivity", "charge density"),
    "darcy_flow": ("pressure", "permeability", "injection rate"),
}


@dataclass
class ScalarDiffusionSolver:
    """Q4 solver. ``fixed``: list of (selector, value); ``point_sources``: (selector, total);
    ``uniform_source``: source per unit area applied to every element."""

    grid: StructuredGrid
    material: DiffusionMaterial
    fixed: list[tuple[Selector, float]]
    uniform_source: float = 0.0
    point_sources: list[tuple[Selector, float]] | None = None
    physics: str = "heat_conduction"

    def __post_init__(self) -> None:
        if self.physics not in PHYSICS_LABELS:
            raise ValueError(f"Unknown physics '{self.physics}'.")
        g = self.grid
        self.ndof = g.n_nodes
        self.edof = g.edof(1)
        self.assembler = SparseAssembler(self.edof, self.ndof)
        self.KE0 = diffusion_stiffness(g.h, g.thickness)
        if not self.fixed:
            raise ValueError("At least one Dirichlet boundary is required.")
        prescribed = np.zeros(self.ndof)
        fixed: list[int] = []
        for sel, val in self.fixed:
            ids = g.select_nodes(sel)
            prescribed[ids] = val
            fixed.extend(ids.tolist())
        self.fixed_nodes = np.unique(np.array(fixed, dtype=np.int64))
        self.prescribed = prescribed
        s = np.zeros(self.ndof)
        if self.uniform_source:
            area = g.h * g.h * g.thickness
            np.add.at(s, self.edof.ravel(), np.full(self.edof.size, self.uniform_source * area / 4.0))
        for sel, total in self.point_sources or []:
            ids = g.select_nodes(sel)
            np.add.at(s, ids, total * g.node_weights(sel, ids))
        self.s = s
        self.homogeneous = bool(np.allclose(prescribed[self.fixed_nodes], 0.0))

    @property
    def labels(self) -> tuple[str, str, str]:
        return PHYSICS_LABELS[self.physics]

    def solve(self, rho: Array, elem_scale: Array | None = None, source: Array | None = None) -> DiffusionState:
        m = self.material
        rho = np.clip(np.asarray(rho, dtype=float), 0.0, 1.0)
        k = m.kmin + rho**m.penal * (m.k0 - m.kmin)
        dk = m.penal * np.power(rho, m.penal - 1) * (m.k0 - m.kmin)
        if elem_scale is not None:
            k, dk = k * elem_scale, dk * elem_scale
        K = self.assembler.assemble_scaled(self.KE0, k)
        system = FactorizedSystem.build(K, self.fixed_nodes)
        rhs = self.s if source is None else source
        u = system.solve(rhs, prescribed=self.prescribed if not self.homogeneous else None)
        return DiffusionState(u, system, dk[:, None, None] * self.KE0)

    def _elem_quadratic(self, dKE: Array, a: Array, b: Array) -> Array:
        return np.einsum("ea,eab,eb->e", a[self.edof], dKE, b[self.edof])

    def compliance(self, rho: Array, state: DiffusionState | None = None) -> tuple[float, Array, DiffusionState]:
        if not self.homogeneous:
            raise ValueError("compliance requires homogeneous Dirichlet data; use equilibrium_energy.")
        st = self.solve(rho) if state is None else state
        return float(self.s @ st.u), -self._elem_quadratic(st.dKE_drho, st.u, st.u), st

    def equilibrium_energy(self, rho: Array,
                           state: DiffusionState | None = None) -> tuple[float, Array, DiffusionState]:
        st = self.solve(rho) if state is None else state
        Ku = st.system.K @ st.u
        val = 0.5 * float(st.u @ Ku) - float(self.s @ st.u)
        return val, 0.5 * self._elem_quadratic(st.dKE_drho, st.u, st.u), st

    def field_pnorm(self, rho: Array, P: float = 10.0, region: IntArray | None = None,
                    state: DiffusionState | None = None) -> tuple[float, Array, DiffusionState]:
        st = self.solve(rho) if state is None else state
        nodes = np.arange(self.ndof) if region is None else np.asarray(region)
        u = st.u[nodes]
        a = np.abs(u) + 1e-30
        n = nodes.size
        mean = float(np.sum(a**P) / n)
        J = mean ** (1.0 / P)
        dJdu = np.zeros(self.ndof)
        dJdu[nodes] = J ** (1 - P) / n * a ** (P - 1) * np.sign(u)
        lam = st.system.adjoint(dJdu)
        return J, -self._elem_quadratic(st.dKE_drho, lam, st.u), st

    def relative_residual(self, state: DiffusionState) -> float:
        return state.system.relative_residual(state.u, self.s)

    def with_grid(self, grid: StructuredGrid) -> ScalarDiffusionSolver:
        return ScalarDiffusionSolver(grid, self.material, self.fixed, self.uniform_source,
                                     self.point_sources, self.physics)

    def with_material(self, material: DiffusionMaterial) -> ScalarDiffusionSolver:
        return ScalarDiffusionSolver(self.grid, material, self.fixed, self.uniform_source,
                                     self.point_sources, self.physics)

    def with_source_scale(self, factor: float) -> ScalarDiffusionSolver:
        pts = [(s, v * factor) for s, v in (self.point_sources or [])]
        return ScalarDiffusionSolver(self.grid, self.material, self.fixed, self.uniform_source * factor,
                                     pts, self.physics)


def HeatConduction(grid: StructuredGrid, material: DiffusionMaterial, **kw: object) -> ScalarDiffusionSolver:
    return ScalarDiffusionSolver(grid, material, physics="heat_conduction", **kw)  # type: ignore[arg-type]


def Electrostatics(grid: StructuredGrid, material: DiffusionMaterial, **kw: object) -> ScalarDiffusionSolver:
    return ScalarDiffusionSolver(grid, material, physics="electrostatics", **kw)  # type: ignore[arg-type]


def DarcyFlow(grid: StructuredGrid, material: DiffusionMaterial, **kw: object) -> ScalarDiffusionSolver:
    return ScalarDiffusionSolver(grid, material, physics="darcy_flow", **kw)  # type: ignore[arg-type]
