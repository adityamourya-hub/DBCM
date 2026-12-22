"""Optimality Criteria (OC) — the industry baseline for compliance + one resource constraint.

Fixed-point update x ← clip(x·(−∂f/∂x / (λ a))^η) inside move limits, with λ found by
bisection so the (linear) resource constraint holds exactly at every iterate.
Valid for monotone ("more material is never worse") objectives such as compliance.
"""

from __future__ import annotations

import time

import numpy as np

from dbcm.optim.base import Callback, OptimizationResult, Problem, StopRequested, total_violation
from dbcm.optim.projection import project_box_linear


class OptimalityCriteria:
    def __init__(self, max_iter: int = 200, move: float = 0.2, damping: float = 0.5,
                 tol: float = 1e-3, ftol: float = 1e-5, patience: int = 5) -> None:
        self.max_iter = max_iter
        self.move = move
        self.damping = damping
        self.tol = tol
        self.ftol = ftol
        self.patience = patience

    def run(self, problem: Problem, x0: np.ndarray, callback: Callback | None = None) -> OptimizationResult:
        if problem.nonlinear_names or len(problem.linear_constraints) != 1:
            raise ValueError("OC supports exactly one linear resource constraint and no nonlinear constraints.")
        con = problem.linear_constraints[0]
        if con.kind != "<=" or np.any(con.a < 0):
            raise ValueError("OC requires a '<=' constraint with non-negative coefficients.")
        lo, hi, a, b = problem.lower, problem.upper, con.a, con.b
        x = project_box_linear(np.asarray(x0, dtype=float), lo, hi, a, b)
        history: list[dict[str, float]] = []
        fs: list[float] = []
        n_evals, converged, stopped, msg = 0, False, False, "max iterations reached"
        t0 = time.perf_counter()
        ev = problem.evaluate(x)
        n_evals += 1
        it = 0
        try:
            for it in range(1, self.max_iter + 1):
                dc = np.minimum(ev.grad, -1e-12 * max(1.0, float(np.max(np.abs(ev.grad)))))
                a_safe = np.maximum(a, 1e-12)
                xl, xu = np.maximum(lo, x - self.move), np.minimum(hi, x + self.move)

                def update(lam: float, x: np.ndarray = x, dc: np.ndarray = dc, a_safe: np.ndarray = a_safe,
                           xl: np.ndarray = xl, xu: np.ndarray = xu) -> np.ndarray:
                    return np.clip(x * (-dc / (lam * a_safe)) ** self.damping, xl, xu)

                l1, l2 = 1e-20, 1e20
                if a @ update(l1) <= b:
                    x_new = update(l1)
                else:
                    while (l2 - l1) / (l1 + l2) > 1e-9:
                        mid = np.sqrt(l1 * l2)
                        if a @ update(mid) > b:
                            l1 = mid
                        else:
                            l2 = mid
                    x_new = update(l2)
                change = float(np.max(np.abs(x_new - x)))
                x = x_new
                ev = problem.evaluate(x)
                n_evals += 1
                fs.append(ev.f)
                history.append({"iter": it, "f": ev.f, "change": change,
                                "violation": total_violation(x, problem.linear_constraints, ev.g),
                                "time_s": time.perf_counter() - t0, **ev.info})
                if callback is not None and callback(it, x, ev):
                    raise StopRequested
                if change < self.tol:
                    converged, msg = True, f"design change {change:.2e} < tol"
                    break
                if len(fs) > self.patience:
                    window = fs[-self.patience - 1:]
                    if (max(window) - min(window)) / max(abs(fs[-1]), 1e-12) < self.ftol:
                        converged, msg = True, "objective stagnated within ftol"
                        break
        except StopRequested:
            stopped, msg = True, "stopped by callback"
        return OptimizationResult(x, ev.f, converged, it, n_evals, "oc", msg,
                                  total_violation(x, problem.linear_constraints, ev.g), history, stopped=stopped)
