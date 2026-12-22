r"""Powell–Hestenes–Rockafellar augmented Lagrangian for general constraints.

.. math::
   \mathcal L_\rho(x,\lambda,\mu) = f(x) + \sum_j \lambda_j h_j + \tfrac{\rho}{2}\sum_j h_j^2
      + \tfrac{1}{2\rho}\sum_i\big(\max(0,\mu_i+\rho g_i)^2-\mu_i^2\big)

minimized over the box with L-BFGS-B, followed by first-order multiplier updates
:math:`\lambda\leftarrow\lambda+\rho h`, :math:`\mu\leftarrow\max(0,\mu+\rho g)`. This is the
saddle-point (min over design, max over multipliers) formulation; the penalty grows only
when the violation fails to decrease, which keeps the subproblems well conditioned —
the stable alternative to pure penalties for physics residual constraints.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.optimize import minimize

from dbcm.optim.base import Callback, Evaluation, OptimizationResult, Problem, StopRequested, total_violation


class AugmentedLagrangian:
    def __init__(self, max_outer: int = 15, inner_iter: int = 40, rho0: float = 10.0, rho_growth: float = 5.0,
                 rho_max: float = 1e6, tol: float = 1e-3, ftol: float = 1e-3) -> None:
        self.max_outer = max_outer
        self.inner_iter = inner_iter
        self.rho0 = rho0
        self.rho_growth = rho_growth
        self.rho_max = rho_max
        self.tol = tol
        self.ftol = ftol

    def run(self, problem: Problem, x0: np.ndarray, callback: Callback | None = None) -> OptimizationResult:
        lin = problem.linear_constraints
        eq = [c for c in lin if c.kind == "=="]
        ineq_lin = [c for c in lin if c.kind == "<="]
        n_ineq = len(ineq_lin) + len(problem.nonlinear_names)
        lam = np.zeros(len(eq))
        mu = np.zeros(n_ineq)
        rho = self.rho0
        bounds = list(zip(problem.lower, problem.upper, strict=True))
        x = np.clip(np.asarray(x0, dtype=float), problem.lower, problem.upper)
        history: list[dict[str, float]] = []
        state: dict[str, Any] = {"evals": 0, "last": None}
        t0 = time.perf_counter()

        # linear constraints are scaled to relative units so that multipliers and penalties are
        # commensurate with the normalized nonlinear constraints
        s_eq = np.array([1.0 / max(abs(c.b), 1e-12) for c in eq])
        s_in = np.array([1.0 / max(abs(c.b), 1e-12) for c in ineq_lin])

        def pieces(x: np.ndarray) -> tuple[Evaluation, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            ev = problem.evaluate(x)
            state["evals"] += 1
            state["last"] = (x.copy(), ev)
            h = np.array([c.value(x) for c in eq]) * s_eq
            dh = np.array([c.a * s for c, s in zip(eq, s_eq, strict=True)]).reshape(len(eq), problem.n)
            g = np.concatenate([np.array([c.value(x) for c in ineq_lin]) * s_in, ev.g])
            rows = [c.a * s for c, s in zip(ineq_lin, s_in, strict=True)] + ([ev.dg] if ev.g.size else [])
            dg = np.vstack(rows) if rows else np.zeros((0, problem.n))
            if callback is not None and callback(state["evals"], x, ev):
                raise StopRequested
            return ev, h, dh, g, dg

        def lagrangian(x: np.ndarray) -> tuple[float, np.ndarray]:
            ev, h, dh, g, dg = pieces(x)
            val = ev.f + float(lam @ h) + 0.5 * rho * float(h @ h)
            grad = ev.grad + dh.T @ (lam + rho * h)
            if g.size:
                s = np.maximum(0.0, mu + rho * g)
                val += float(np.sum(s**2 - mu**2)) / (2 * rho)
                grad = grad + dg.T @ s
            return val, grad

        converged, stopped, msg, outer = False, False, "max outer iterations reached", 0
        f_prev, v_prev = np.inf, np.inf
        best: tuple[float, np.ndarray] | None = None  # best feasible (f, x) across outer iterations
        try:
            for outer in range(1, self.max_outer + 1):
                res = minimize(lagrangian, x, jac=True, method="L-BFGS-B", bounds=bounds,
                               options={"maxiter": self.inner_iter, "ftol": 1e-10, "gtol": 1e-8})
                x = np.clip(res.x, problem.lower, problem.upper)
                outer_update = getattr(problem, "outer_update", None)
                if callable(outer_update):
                    outer_update(x)
                ev, h, _, g, _ = pieces(x)
                v = total_violation(x, lin, ev.g)
                lam = lam + rho * h
                if g.size:
                    mu = np.maximum(0.0, mu + rho * g)
                history.append({"iter": outer, "f": ev.f, "violation": v, "rho": rho,
                                "inner_iters": float(res.nit), "time_s": time.perf_counter() - t0, **ev.info})
                if v <= self.tol and (best is None or ev.f < best[0]):
                    best = (ev.f, x.copy())
                rel = abs(ev.f - f_prev) / max(abs(ev.f), 1e-12)
                if v <= self.tol and rel < self.ftol:
                    converged, msg = True, f"feasible (viol {v:.2e}) and objective stationary"
                    break
                if v > 0.25 * v_prev and v > self.tol:
                    rho = min(rho * self.rho_growth, self.rho_max)
                f_prev, v_prev = ev.f, v
        except StopRequested:
            stopped, msg = True, "stopped by callback"
            last = state["last"]
            if last is not None:
                x = last[0]
        if best is not None and not stopped:
            x = best[1]
        ev = problem.evaluate(x)
        multipliers = {"eq": lam.tolist(), "ineq": mu.tolist()}
        return OptimizationResult(x, ev.f, converged, outer, int(state["evals"]) + 1, "augmented_lagrangian", msg,
                                  total_violation(x, lin, ev.g), history,
                                  extras={"multipliers": multipliers, "final_penalty": rho}, stopped=stopped)
