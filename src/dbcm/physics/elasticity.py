r"""Differentiable 2-D linear elasticity (plane stress) with adjoint sensitivities.

Material interpolation (modified SIMP):

* isotropic:   :math:`E(\rho) = E_{min} + \rho^p (E_0 - E_{min})`
* orthotropic: :math:`D_e = s(\rho_e)\,D(\theta_e)`, :math:`s = r + \rho^p(1-r)`,
  :math:`D(\theta) = T_\varepsilon^T D_{loc} T_\varepsilon` (fiber steering)

Sensitivities (all adjoint, one factorization per evaluation):

* compliance :math:`c_k = F_k^T U_k`: self-adjoint, :math:`\partial c/\partial\rho_e = -u_e^T \partial K_e u_e`
* linear functional :math:`J = L^T U`: :math:`K\lambda = L`, :math:`\partial J = -\lambda_e^T \partial K_e u_e`
* von Mises p-norm with qp-relaxation (isotropic): explicit term + adjoint term.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from dbcm.physics.fem import (
    VON_MISES_V,
    FactorizedSystem,
    SparseAssembler,
    center_B,
    elasticity_basis,
    plane_stress_isotropic,
    plane_stress_orthotropic,
    rotate_constitutive,
)
from dbcm.physics.mesh import Selector, StructuredGrid

Array = NDArray[np.float64]
IntArray = NDArray[np.int64]

_COMP = {"x": 0, "y": 1}


@dataclass(frozen=True)
class IsotropicMaterial:
    E0: float = 1.0
    Emin: float = 1e-9
    nu: float = 0.3
    penal: float = 3.0


@dataclass(frozen=True)
class OrthotropicMaterial:
    E1: float = 1.0
    E2: float = 0.1
    nu12: float = 0.25
    G12: float = 0.05
    void_ratio: float = 1e-9
    penal: float = 3.0


@dataclass
class ElasticState:
    U: Array                 # (ndof, n_load)
    system: FactorizedSystem
    KE: Array                # (n_elem, 8, 8) element stiffness incl. density scaling
    dKE_drho: Array          # (n_elem, 8, 8)
    dKE_dtheta: Array | None


@dataclass
class LinearElasticitySolver:
    """Plane-stress Q4 solver on a structured grid.

    ``supports``: list of (selector, components) with components ⊂ {"x","y"}.
    ``load_cases``: list of load cases, each a list of (selector, fx, fy) *total* forces.
    """

    grid: StructuredGrid
    material: IsotropicMaterial | OrthotropicMaterial
    supports: list[tuple[Selector, tuple[str, ...]]]
    load_cases: list[list[tuple[Selector, float, float]]]
    _cache: dict[str, object] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        g = self.grid
        self.ndof = 2 * g.n_nodes
        self.edof = g.edof(2)
        self.assembler = SparseAssembler(self.edof, self.ndof)
        self.basis = elasticity_basis(g.h, g.thickness)
        fixed: list[int] = []
        for sel, comps in self.supports:
            ids = g.select_nodes(sel)
            for c in comps:
                fixed.extend((2 * ids + _COMP[c]).tolist())
        if not fixed:
            raise ValueError("At least one support is required (rigid-body modes).")
        self.fixed = np.unique(np.array(fixed, dtype=np.int64))
        F = np.zeros((self.ndof, len(self.load_cases)))
        for k, case in enumerate(self.load_cases):
            for sel, fx, fy in case:
                ids = g.select_nodes(sel)
                w = g.node_weights(sel, ids)
                np.add.at(F[:, k], 2 * ids, fx * w)
                np.add.at(F[:, k], 2 * ids + 1, fy * w)
        if not np.any(F):
            raise ValueError("All load cases are zero.")
        self.F = F
        self.n_load = F.shape[1]
        self.Bc = center_B(g.h)
        if isinstance(self.material, IsotropicMaterial):
            self.D0 = plane_stress_isotropic(self.material.E0, self.material.nu)
            self.KE0 = np.einsum("ij,ijab->ab", plane_stress_isotropic(1.0, self.material.nu), self.basis)
        else:
            m = self.material
            self.D_local = plane_stress_orthotropic(m.E1, m.E2, m.nu12, m.G12)

    @property
    def orthotropic(self) -> bool:
        return isinstance(self.material, OrthotropicMaterial)

    # --------------------------------------------------------------- assembly
    def _element_matrices(self, rho: Array, theta: Array | None) -> tuple[Array, Array, Array | None]:
        p = self.material.penal
        rho = np.clip(rho, 0.0, 1.0)
        if isinstance(self.material, IsotropicMaterial):
            m = self.material
            E = m.Emin + rho**p * (m.E0 - m.Emin)
            dE = p * np.power(rho, p - 1) * (m.E0 - m.Emin)
            return E[:, None, None] * self.KE0, dE[:, None, None] * self.KE0, None
        mo = self.material
        assert isinstance(mo, OrthotropicMaterial)
        if theta is None:
            raise ValueError("Orthotropic material requires an orientation field theta.")
        s = mo.void_ratio + rho**p * (1 - mo.void_ratio)
        ds = p * np.power(rho, p - 1) * (1 - mo.void_ratio)
        D, dD = rotate_constitutive(self.D_local, np.asarray(theta, dtype=float))
        KEu = np.einsum("eij,ijab->eab", D, self.basis)
        dKEt = np.einsum("eij,ijab->eab", dD, self.basis)
        return s[:, None, None] * KEu, ds[:, None, None] * KEu, s[:, None, None] * dKEt

    def solve(self, rho: Array, theta: Array | None = None, elem_scale: Array | None = None,
              F: Array | None = None) -> ElasticState:
        """Assemble, factorize and solve. ``elem_scale`` multiplies each element's stiffness
        (used for spatially varying material uncertainty); ``F`` overrides the load matrix."""
        KE, dKr, dKt = self._element_matrices(np.asarray(rho, dtype=float), theta)
        if elem_scale is not None:
            sc = np.asarray(elem_scale, dtype=float)[:, None, None]
            KE, dKr = KE * sc, dKr * sc
            dKt = dKt * sc if dKt is not None else None
        K = self.assembler.assemble(KE)
        system = FactorizedSystem.build(K, self.fixed)
        U = system.solve(self.F if F is None else F)
        return ElasticState(U, system, KE, dKr, dKt)

    def _elem_quadratic(self, dKE: Array, a: Array, b: Array) -> Array:
        """Per-element a_eᵀ dK_e b_e for every element (a, b full dof vectors)."""
        ae, be = a[self.edof], b[self.edof]
        return np.einsum("ea,eab,eb->e", ae, dKE, be)

    # -------------------------------------------------------------- responses
    def compliance(self, rho: Array, theta: Array | None = None,
                   state: ElasticState | None = None) -> tuple[Array, Array, Array | None, ElasticState]:
        """Per-load-case compliance and sensitivities (n_load,), (n_load, n_elem), (n_load, n_elem)|None."""
        st = self.solve(rho, theta) if state is None else state
        c = np.einsum("dk,dk->k", self.F, st.U)
        dc = np.empty((self.n_load, self.grid.n_elem))
        dct = np.empty_like(dc) if st.dKE_dtheta is not None else None
        for k in range(self.n_load):
            u = st.U[:, k]
            dc[k] = -self._elem_quadratic(st.dKE_drho, u, u)
            if dct is not None and st.dKE_dtheta is not None:
                dct[k] = -self._elem_quadratic(st.dKE_dtheta, u, u)
        return c, dc, dct, st

    def linear_functional(self, rho: Array, L: Array, load_index: int = 0, theta: Array | None = None,
                          state: ElasticState | None = None) -> tuple[float, Array, ElasticState]:
        """J = Lᵀ U_k (e.g. a tip displacement) and dJ/dρ via the adjoint."""
        st = self.solve(rho, theta) if state is None else state
        u = st.U[:, load_index]
        lam = st.system.adjoint(L)
        return float(L @ u), -self._elem_quadratic(st.dKE_drho, lam, u), st

    def node_dof(self, sel: Selector, comp: str) -> IntArray:
        return 2 * self.grid.select_nodes(sel) + _COMP[comp]

    def von_mises(self, rho: Array, state: ElasticState, load_index: int = 0, q: float = 0.5) -> Array:
        """Relaxed element-centre von Mises stress σ_vm,e = ρ_e^q · vm(D0 B u_e) (isotropic only)."""
        if self.orthotropic:
            raise NotImplementedError("Stress measures are implemented for isotropic material only.")
        ue = state.U[:, load_index][self.edof]
        s0 = ue @ (self.D0 @ self.Bc).T
        vm0 = np.sqrt(np.maximum(np.einsum("ei,ij,ej->e", s0, VON_MISES_V, s0), 0.0))
        return np.clip(rho, 0, 1) ** q * vm0

    def stress_pnorm(self, rho: Array, P: float = 8.0, q: float = 0.5, load_index: int = 0,
                     state: ElasticState | None = None) -> tuple[float, Array, Array, ElasticState]:
        """P-norm of relaxed von Mises stress, its adjoint gradient, and element stresses."""
        if self.orthotropic:
            raise NotImplementedError("Stress measures are implemented for isotropic material only.")
        rho = np.clip(np.asarray(rho, dtype=float), 0.0, 1.0)
        st = self.solve(rho) if state is None else state
        u = st.U[:, load_index]
        ue = u[self.edof]
        DB = self.D0 @ self.Bc                      # (3, 8)
        s0 = ue @ DB.T                              # (n_elem, 3)
        eps = 1e-30
        vm0 = np.sqrt(np.einsum("ei,ij,ej->e", s0, VON_MISES_V, s0) + eps)
        rq = rho**q
        vm = rq * vm0
        pn = float(np.sum(vm**P) ** (1.0 / P))
        dpn_dvm = pn ** (1 - P) * vm ** (P - 1)
        # explicit dependence through ρ^q
        explicit = dpn_dvm * q * np.power(np.maximum(rho, 1e-12), q - 1) * vm0
        # dPN/du assembled from element contributions
        coef = dpn_dvm * rq / vm0                   # (n_elem,)
        dvm0_due = (s0 @ VON_MISES_V) @ DB          # (n_elem, 8)  (VON_MISES_V symmetric)
        dJdu = np.zeros(self.ndof)
        np.add.at(dJdu, self.edof.ravel(), (coef[:, None] * dvm0_due).ravel())
        lam = st.system.adjoint(dJdu)
        implicit = -self._elem_quadratic(st.dKE_drho, lam, u)
        return pn, explicit + implicit, vm, st

    def relative_residual(self, state: ElasticState) -> float:
        return state.system.relative_residual(state.U, self.F)

    # ------------------------------------------------------------- utilities
    def with_grid(self, grid: StructuredGrid) -> LinearElasticitySolver:
        """Same physical problem on another grid (selectors are in physical coordinates)."""
        return LinearElasticitySolver(grid, self.material, self.supports, self.load_cases)

    def with_material(self, material: IsotropicMaterial | OrthotropicMaterial) -> LinearElasticitySolver:
        return LinearElasticitySolver(self.grid, material, self.supports, self.load_cases)

    def with_loads(self, load_cases: list[list[tuple[Selector, float, float]]]) -> LinearElasticitySolver:
        return LinearElasticitySolver(self.grid, self.material, self.supports, load_cases)
