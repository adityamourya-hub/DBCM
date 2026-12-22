r"""Bilinear quadrilateral (Q4) finite elements, constitutive laws and sparse linear algebra.

Element stiffness for elasticity is written as a linear function of the constitutive
matrix, :math:`K_e(D) = \sum_{ij} D_{ij} K^{(ij)}`, with the basis matrices
:math:`K^{(ij)} = \sum_{gp} t\,|J|\,B_i^T B_j` precomputed once. This makes stiffness and
its derivative w.r.t. fiber angle cheap: :math:`\partial K_e/\partial\theta = \sum
\partial D_{ij}/\partial\theta\,K^{(ij)}`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.typing import NDArray

Array = NDArray[np.float64]
IntArray = NDArray[np.int64]

_G = 1.0 / np.sqrt(3.0)
GAUSS_2X2 = ((-_G, -_G), (_G, -_G), (_G, _G), (-_G, _G))
_XI = np.array([-1.0, 1.0, 1.0, -1.0])
_ETA = np.array([-1.0, -1.0, 1.0, 1.0])

# Voigt von Mises matrix: vm^2 = s^T V s for s = (sxx, syy, txy), plane stress.
VON_MISES_V = np.array([[1.0, -0.5, 0.0], [-0.5, 1.0, 0.0], [0.0, 0.0, 3.0]])


def shape_grad_ref(xi: float, eta: float) -> Array:
    """dN/dξ and dN/dη for the 4 nodes, shape (4, 2)."""
    return 0.25 * np.column_stack([_XI * (1 + eta * _ETA), _ETA * (1 + xi * _XI)])


def _phys_grad(xi: float, eta: float, h: float) -> tuple[Array, float]:
    # square element of side h: x = h/2 (ξ+1), J = h/2 I
    return shape_grad_ref(xi, eta) * (2.0 / h), (h / 2.0) ** 2


def strain_displacement(xi: float, eta: float, h: float) -> tuple[Array, float]:
    """B (3x8) for dof order (u0, v0, u1, v1, ...) and det J."""
    dN, detJ = _phys_grad(xi, eta, h)
    B = np.zeros((3, 8))
    B[0, 0::2] = dN[:, 0]
    B[1, 1::2] = dN[:, 1]
    B[2, 0::2] = dN[:, 1]
    B[2, 1::2] = dN[:, 0]
    return B, detJ


def elasticity_basis(h: float = 1.0, t: float = 1.0) -> Array:
    """K^{(ij)} basis, shape (3, 3, 8, 8)."""
    Kb = np.zeros((3, 3, 8, 8))
    for xi, eta in GAUSS_2X2:
        B, detJ = strain_displacement(xi, eta, h)
        Kb += t * detJ * np.einsum("ia,jb->ijab", B, B)
    return Kb


def elasticity_stiffness(D: Array, h: float = 1.0, t: float = 1.0, basis: Array | None = None) -> Array:
    Kb = elasticity_basis(h, t) if basis is None else basis
    return np.einsum("ij,ijab->ab", D, Kb)


def diffusion_stiffness(h: float = 1.0, t: float = 1.0) -> Array:
    """Unit-coefficient Q4 diffusion matrix (4x4)."""
    KE = np.zeros((4, 4))
    for xi, eta in GAUSS_2X2:
        dN, detJ = _phys_grad(xi, eta, h)
        KE += t * detJ * dN @ dN.T
    return KE


def center_B(h: float = 1.0) -> Array:
    return strain_displacement(0.0, 0.0, h)[0]


def closed_form_isotropic_q4(E: float, nu: float) -> Array:
    """Closed-form plane-stress Q4 stiffness for a unit square, unit thickness.

    Independent reference implementation (Andreassen et al., 2011) used to cross-check
    the quadrature-based element in the test-suite and verification layer.
    """
    k = np.array([
        1 / 2 - nu / 6, 1 / 8 + nu / 8, -1 / 4 - nu / 12, -1 / 8 + 3 * nu / 8,
        -1 / 4 + nu / 12, -1 / 8 - nu / 8, nu / 6, 1 / 8 - 3 * nu / 8,
    ])
    idx = np.array([
        [0, 1, 2, 3, 4, 5, 6, 7],
        [1, 0, 7, 6, 5, 4, 3, 2],
        [2, 7, 0, 5, 6, 3, 4, 1],
        [3, 6, 5, 0, 7, 2, 1, 4],
        [4, 5, 6, 7, 0, 1, 2, 3],
        [5, 4, 3, 2, 1, 0, 7, 6],
        [6, 3, 4, 1, 2, 7, 0, 5],
        [7, 2, 1, 4, 3, 6, 5, 0],
    ])
    return E / (1 - nu**2) * k[idx]


# ------------------------------------------------------------------ constitutive laws
def plane_stress_isotropic(E: float, nu: float) -> Array:
    return E / (1 - nu**2) * np.array([[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, (1 - nu) / 2]])


def plane_stress_orthotropic(E1: float, E2: float, nu12: float, G12: float) -> Array:
    nu21 = nu12 * E2 / E1
    d = 1.0 - nu12 * nu21
    if d <= 0:
        raise ValueError("Orthotropic constants violate positive definiteness (nu12*nu21 >= 1).")
    return np.array([[E1 / d, nu12 * E2 / d, 0.0], [nu12 * E2 / d, E2 / d, 0.0], [0.0, 0.0, G12]])


def strain_rotation(theta: float | Array) -> tuple[Array, Array]:
    """T_ε (global → material-axis engineering strains) and dT/dθ; supports vectorized θ."""
    th = np.asarray(theta, dtype=float)
    c, s = np.cos(th), np.sin(th)
    c2, s2, cs, d = c * c, s * s, c * s, c * c - s * s
    T = np.array([[c2, s2, cs], [s2, c2, -cs], [-2 * cs, 2 * cs, d]])
    dT = np.array([[-2 * cs, 2 * cs, d], [2 * cs, -2 * cs, -d], [-2 * d, 2 * d, -4 * cs]])
    if th.ndim:
        T = np.moveaxis(T, -1, 0)
        dT = np.moveaxis(dT, -1, 0)
    return T, dT


def rotate_constitutive(D_local: Array, theta: float | Array) -> tuple[Array, Array]:
    """D(θ) = T_εᵀ D_local T_ε and its derivative; vectorized over θ."""
    T, dT = strain_rotation(theta)
    if T.ndim == 2:
        D = T.T @ D_local @ T
        dD = dT.T @ D_local @ T + T.T @ D_local @ dT
        return D, dD
    D = np.einsum("eki,kl,elj->eij", T, D_local, T)
    dD = np.einsum("eki,kl,elj->eij", dT, D_local, T) + np.einsum("eki,kl,elj->eij", T, D_local, dT)
    return D, dD


# ------------------------------------------------------------------ linear algebra
class SparseAssembler:
    """Fast COO assembly of element matrices into a global CSC matrix."""

    def __init__(self, edof: IntArray, ndof: int) -> None:
        self.edof = edof
        self.ndof = ndof
        nd = edof.shape[1]
        self.rows = np.repeat(edof, nd, axis=1).ravel()
        self.cols = np.tile(edof, (1, nd)).ravel()

    def assemble(self, element_matrices: Array) -> sp.csc_matrix:
        """``element_matrices`` has shape (n_elem, nd, nd)."""
        vals = element_matrices.reshape(-1)
        return sp.coo_matrix((vals, (self.rows, self.cols)), shape=(self.ndof, self.ndof)).tocsc()

    def assemble_scaled(self, KE: Array, scale: Array) -> sp.csc_matrix:
        vals = (scale[:, None] * KE.reshape(1, -1)).ravel()
        return sp.coo_matrix((vals, (self.rows, self.cols)), shape=(self.ndof, self.ndof)).tocsc()


@dataclass
class FactorizedSystem:
    """K restricted to free dofs, LU-factorized once and reused (multi-load, adjoint)."""

    K: sp.csc_matrix
    free: IntArray
    lu: spla.SuperLU

    @classmethod
    def build(cls, K: sp.csc_matrix, fixed: IntArray) -> FactorizedSystem:
        ndof = K.shape[0]
        mask = np.ones(ndof, dtype=bool)
        mask[fixed] = False
        free = np.flatnonzero(mask)
        Kff = K[free][:, free].tocsc()
        return cls(K, free, spla.splu(Kff))

    def solve(self, rhs: Array, prescribed: Array | None = None) -> Array:
        """Solve K u = rhs with u = prescribed on fixed dofs (default 0). Supports 2-D rhs."""
        rhs = np.asarray(rhs, dtype=float)
        u = np.zeros_like(rhs) if prescribed is None else np.array(prescribed, dtype=float, copy=True)
        r = rhs[self.free]
        if prescribed is not None:
            r = r - (self.K @ u)[self.free]
        u[self.free] = self.lu.solve(r)
        return u

    def adjoint(self, dJdu: Array) -> Array:
        """Solve Kᵀ λ = dJ/du on free dofs, λ = 0 on fixed dofs (K is symmetric)."""
        lam = np.zeros_like(dJdu, dtype=float)
        lam[self.free] = self.lu.solve(np.asarray(dJdu, dtype=float)[self.free])
        return lam

    def relative_residual(self, u: Array, rhs: Array) -> float:
        r = (self.K @ u - rhs)[self.free]
        return float(np.linalg.norm(r) / max(np.linalg.norm(rhs[self.free]), 1e-300))
