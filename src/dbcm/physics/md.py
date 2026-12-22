r"""Constrained molecular dynamics: where Dirac brackets genuinely apply.

Rigid bonds :math:`g_k(q) = |q_{k+1}-q_k|^2 - b^2 = 0` are holonomic constraints. In phase
space they come with their secondary (velocity) constraints
:math:`\dot g_k \propto (q_{k+1}-q_k)\cdot(p_{k+1}-p_k)/m = 0`. The pair is **second class**
(C is invertible for non-degenerate geometry), so the Dirac bracket is the correct
reduced Poisson structure and :class:`dbcm.core.DiracIntegrator` applies.

An independent RATTLE integrator (Andersen, 1983) is provided as a reference; agreement
between the two is part of the verification suite.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from dbcm.core.brackets import ConstraintSet, PhaseSpaceConstraint
from dbcm.core.dynamics import ConstrainedHamiltonianSystem, Trajectory

Array = NDArray[np.float64]


@dataclass
class Pendulum2D:
    """Point mass on a rigid massless rod — the minimal second-class example."""

    mass: float = 1.0
    length: float = 1.0
    gravity: float = 9.81

    def hamiltonian(self, z: Array) -> float:
        return 0.5 * (z[2] ** 2 + z[3] ** 2) / self.mass + self.mass * self.gravity * z[1]

    def grad_hamiltonian(self, z: Array) -> Array:
        return np.array([0.0, self.mass * self.gravity, z[2] / self.mass, z[3] / self.mass])

    def constraints(self) -> ConstraintSet:
        L = self.length
        return ConstraintSet([
            PhaseSpaceConstraint(lambda z: z[0] ** 2 + z[1] ** 2 - L**2,
                                 lambda z: np.array([2 * z[0], 2 * z[1], 0.0, 0.0]), "rod_length"),
            PhaseSpaceConstraint(lambda z: z[0] * z[2] + z[1] * z[3],
                                 lambda z: np.array([z[2], z[3], z[0], z[1]]), "rod_velocity"),
        ])

    def system(self) -> ConstrainedHamiltonianSystem:
        return ConstrainedHamiltonianSystem(2, self.hamiltonian, self.constraints(), self.grad_hamiltonian)

    def state_from_angle(self, theta: float, omega: float = 0.0) -> Array:
        L, m = self.length, self.mass
        q = np.array([L * np.sin(theta), -L * np.cos(theta)])
        v = omega * np.array([L * np.cos(theta), L * np.sin(theta)])
        return np.concatenate([q, m * v])

    @staticmethod
    def angle(z: Array) -> Array:
        z = np.atleast_2d(z)
        return np.arctan2(z[:, 0], -z[:, 1])

    def reduced_reference(self, theta0: float, omega0: float, dt: float, n_steps: int) -> Array:
        """High-accuracy RK4 on θ¨ = −(g/L) sin θ (independent reference)."""
        g_l = self.gravity / self.length
        y = np.array([theta0, omega0])
        out = [y[0]]
        f = lambda s: np.array([s[1], -g_l * np.sin(s[0])])  # noqa: E731
        sub = 10
        h = dt / sub
        for _ in range(n_steps):
            for _ in range(sub):
                k1 = f(y)
                k2 = f(y + 0.5 * h * k1)
                k3 = f(y + 0.5 * h * k2)
                k4 = f(y + h * k3)
                y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            out.append(y[0])
        return np.array(out)


@dataclass
class BondConstrainedChain:
    """2-D chain of ``n`` particles with rigid bonds and Lennard-Jones non-bonded forces."""

    n_particles: int = 5
    bond_length: float = 1.0
    mass: float = 1.0
    lj_epsilon: float = 1.0
    lj_sigma: float = 1.0

    @property
    def n_dof(self) -> int:
        return 2 * self.n_particles

    def _pairs(self) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
        i, j = np.triu_indices(self.n_particles, k=2)
        return i, j

    def potential(self, q: Array) -> tuple[float, Array]:
        x = q.reshape(-1, 2)
        i, j = self._pairs()
        d = x[j] - x[i]
        r2 = (d**2).sum(axis=1)
        sr6 = (self.lj_sigma**2 / r2) ** 3
        V = float(np.sum(4 * self.lj_epsilon * (sr6**2 - sr6)))
        # dV/dr2 = 4ε(-6 sr6²/r2 + 3 sr6/r2)
        dV_dr2 = 4 * self.lj_epsilon * (-6 * sr6**2 + 3 * sr6) / r2
        f = 2 * dV_dr2[:, None] * d          # gradient w.r.t. x[j]
        grad = np.zeros_like(x)
        np.add.at(grad, j, f)
        np.add.at(grad, i, -f)
        return V, grad.ravel()

    def hamiltonian(self, z: Array) -> float:
        n = self.n_dof
        return 0.5 * float(z[n:] @ z[n:]) / self.mass + self.potential(z[:n])[0]

    def grad_hamiltonian(self, z: Array) -> Array:
        n = self.n_dof
        return np.concatenate([self.potential(z[:n])[1], z[n:] / self.mass])

    def holonomic(self, q: Array) -> tuple[Array, Array]:
        """g_k(q) and its Jacobian G (n_bonds × n_dof)."""
        x = q.reshape(-1, 2)
        d = x[1:] - x[:-1]
        g = (d**2).sum(axis=1) - self.bond_length**2
        G = np.zeros((self.n_particles - 1, self.n_dof))
        for k in range(self.n_particles - 1):
            G[k, 2 * (k + 1):2 * (k + 2)] = 2 * d[k]
            G[k, 2 * k:2 * k + 2] = -2 * d[k]
        return g, G

    def constraints(self) -> ConstraintSet:
        n, m, b = self.n_dof, self.mass, self.bond_length
        cons: list[PhaseSpaceConstraint] = []
        for k in range(self.n_particles - 1):
            a, c = slice(2 * k, 2 * k + 2), slice(2 * (k + 1), 2 * (k + 2))

            def phi(z: Array, a: slice = a, c: slice = c) -> float:
                d = z[c] - z[a]
                return float(d @ d - b**2)

            def dphi(z: Array, a: slice = a, c: slice = c) -> Array:
                gr = np.zeros(2 * n)
                d = z[c] - z[a]
                gr[c], gr[a] = 2 * d, -2 * d
                return gr

            def psi(z: Array, a: slice = a, c: slice = c) -> float:
                d = z[c] - z[a]
                dp = z[n:][c] - z[n:][a]
                return float(d @ dp) / m

            def dpsi(z: Array, a: slice = a, c: slice = c) -> Array:
                gr = np.zeros(2 * n)
                d = z[c] - z[a]
                dp = z[n:][c] - z[n:][a]
                gr[c], gr[a] = dp / m, -dp / m
                gr[n:][c], gr[n:][a] = d / m, -d / m
                return gr

            cons.append(PhaseSpaceConstraint(phi, dphi, f"bond_{k}"))
            cons.append(PhaseSpaceConstraint(psi, dpsi, f"bond_rate_{k}"))
        return ConstraintSet(cons)

    def system(self) -> ConstrainedHamiltonianSystem:
        return ConstrainedHamiltonianSystem(self.n_dof, self.hamiltonian, self.constraints(),
                                            self.grad_hamiltonian)

    def initial_state(self, temperature: float = 0.5, seed: int = 0, angle_deg: float = 120.0) -> Array:
        """Zig-zag chain with Maxwell–Boltzmann momenta projected onto the velocity constraints."""
        rng = np.random.default_rng(seed)
        half = np.deg2rad(angle_deg) / 2
        x = np.zeros((self.n_particles, 2))
        for k in range(1, self.n_particles):
            sgn = 1 if k % 2 else -1
            x[k] = x[k - 1] + self.bond_length * np.array([np.sin(half), sgn * np.cos(half)])
        q = x.ravel()
        p = rng.standard_normal(self.n_dof) * np.sqrt(self.mass * temperature)
        _, G = self.holonomic(q)
        p = p - G.T @ np.linalg.solve(G @ G.T, G @ p)   # G M⁻¹ p = 0 (uniform mass)
        p = p.reshape(-1, 2)
        p -= p.mean(axis=0)                             # zero total momentum
        p = p.ravel()
        p = p - G.T @ np.linalg.solve(G @ G.T, G @ p)
        return np.concatenate([q, p])

    def end_to_end(self, z: Array) -> float:
        x = z[: self.n_dof].reshape(-1, 2)
        return float(np.linalg.norm(x[-1] - x[0]))


def rattle_integrate(model: BondConstrainedChain | Pendulum2D, z0: Array, dt: float, n_steps: int,
                     record_every: int = 1, tol: float = 1e-12, max_iter: int = 50) -> Trajectory:
    """RATTLE for holonomic constraints with uniform mass (reference integrator)."""
    if isinstance(model, Pendulum2D):
        n, m = 2, model.mass

        def grad_v(q: Array) -> Array:
            return np.array([0.0, m * model.gravity])

        def hol(q: Array) -> tuple[Array, Array]:
            return np.array([q @ q - model.length**2]), (2 * q)[None, :]

        def H(z: Array) -> float:
            return model.hamiltonian(z)

        def cons(z: Array) -> Array:
            return model.constraints().values(z)
    else:
        n, m = model.n_dof, model.mass

        def grad_v(q: Array) -> Array:
            return model.potential(q)[1]

        hol = model.holonomic
        H = model.hamiltonian
        cs = model.constraints()

        def cons(z: Array) -> Array:
            return cs.values(z)

    z = np.asarray(z0, dtype=float).copy()
    q, p = z[:n].copy(), z[n:].copy()
    ts, zs, es, vs = [0.0], [z.copy()], [H(z)], [float(np.max(np.abs(cons(z))))]
    for k in range(1, n_steps + 1):
        _, G0 = hol(q)
        p_half0 = p - 0.5 * dt * grad_v(q)
        lam = np.zeros(G0.shape[0])
        for _ in range(max_iter):
            p_half = p_half0 - 0.5 * dt * G0.T @ lam
            q_new = q + dt * p_half / m
            g, G1 = hol(q_new)
            if np.max(np.abs(g)) < tol:
                break
            Jg = G1 @ (-0.5 * dt * dt / m * G0.T)
            lam = lam - np.linalg.solve(Jg, g)
        p_half = p_half0 - 0.5 * dt * G0.T @ lam
        q = q + dt * p_half / m
        _, G1 = hol(q)
        p_tmp = p_half - 0.5 * dt * grad_v(q)
        mu = np.linalg.solve(G1 @ G1.T, G1 @ p_tmp)
        p = p_tmp - G1.T @ mu
        if k % record_every == 0 or k == n_steps:
            z = np.concatenate([q, p])
            ts.append(k * dt)
            zs.append(z.copy())
            es.append(H(z))
            vs.append(float(np.max(np.abs(cons(z)))))
    return Trajectory(np.array(ts), np.array(zs), np.array(es), np.array(vs))
