r"""Spectral projected gradient (SPG) with exact constraint projection.

Each iteration computes the projected direction
:math:`d_k = \Pi_{\mathcal C}(x_k - \alpha_k g_k) - x_k` where :math:`\Pi_{\mathcal C}` is the
exact Euclidean projection onto box ∩ linear constraints, and moves along it with a
non-monotone Armijo backtracking (Birgin, Martínez & Raydan, 2000). Since
:math:`x_k + \lambda d_k` is a convex combination of feasible points, **every iterate is
feasible** — the Euclidean analogue of the tangent-space projection
:math:`P = I - AA^\dagger` in the DBCM notebook, extended to inequalities and bounds.

* :math:`\alpha_k` is the Barzilai–Borwein step :math:`s^Ts/s^Ty` (safeguarded),
* a move limit caps :math:`\|d_k\|_\infty` (trust-region-like robustness on SIMP landscapes),
* convergence is declared when the projected-gradient step vanishes.
"""

from __future__ import annotations

import time

import numpy as np

from dbcm.optim.base import Callback, OptimizationResult, Problem, StopRequested, total_violation
from dbcm.optim.projection import project_polytope


class ProjectedGradient:
    def __init__(self, max_iter: int = 200, max_move: float = 0.2, alpha_range: float = 1e3,
                 memory: int = 5, armijo: float = 1e-4, tol: float = 1e-3,
                 ftol: float = 1e-5, patience: int = 10, max_backtracks: int = 12) -> None:
        self.max_iter = max_iter
        self.max_move = max_move
        self.alpha_range = alpha_range
        self.memory = memory
        self.armijo = armijo
        self.tol = tol
        self.ftol = ftol
        self.patience = patience
        self.max_backtracks = max_backtracks

    def run(self, problem: Problem, x0: np.ndarray, callback: Callback | None = None) -> OptimizationResult:
        if problem.nonlinear_names:
            raise ValueError("ProjectedGradient handles linear constraints only; use AugmentedLagrangian.")
        proj = lambda y: project_polytope(y, problem.lower, problem.upper,  # noqa: E731
                                          problem.linear_constraints)
        x = proj(np.asarray(x0, dtype=float))
        ev = problem.evaluate(x)
        n_evals = 1
        gmax = float(np.max(np.abs(ev.grad))) or 1.0
        alpha = self.max_move / gmax
        recent = [ev.f]
        history: list[dict[str, float]] = []
        converged, stopped, msg, it = False, False, "max iterations reached", 0
        t0 = time.perf_counter()
        try:
            for it in range(1, self.max_iter + 1):
                gmax = float(np.max(np.abs(ev.grad)))
                if gmax == 0.0:
                    converged, msg = True, "zero gradient"
                    break
                # scale-invariant stationarity measure: projected step of a normalized gradient
                alpha_ref = self.max_move / gmax
                stat = float(np.max(np.abs(proj(x - alpha_ref * ev.grad) - x)))
                if stat < self.tol:
                    converged, msg = True, f"projected-gradient measure {stat:.2e} < tol (stationary)"
                    break
                # safeguarded Barzilai-Borwein step, relative to the normalized step
                alpha = float(np.clip(alpha, alpha_ref / self.alpha_range, alpha_ref * self.alpha_range))
                d = proj(x - alpha * ev.grad) - x
                dmax = float(np.max(np.abs(d)))
                if dmax == 0.0:
                    d = proj(x - alpha_ref * ev.grad) - x
                    dmax = float(np.max(np.abs(d)))
                if dmax > self.max_move:
                    d *= self.max_move / dmax
                gd = float(ev.grad @ d)
                f_ref = max(recent[-self.memory:])
                lam, accepted = 1.0, False
                for _ in range(self.max_backtracks):
                    x_t = x + lam * d
                    ev_t = problem.evaluate(x_t)
                    n_evals += 1
                    if ev_t.f <= f_ref + self.armijo * lam * gd:
                        accepted = True
                        break
                    lam *= 0.5
                if not accepted:
                    converged, msg = True, "line search failed to find descent (stationary to tolerance)"
                    break
                s, y = x_t - x, ev_t.grad - ev.grad
                sty = float(s @ y)
                alpha = float(s @ s / sty) if sty > 0 else np.inf
                change = float(np.max(np.abs(s)))
                x, ev = x_t, ev_t
                recent.append(ev.f)
                history.append({"iter": it, "f": ev.f, "change": change, "step": lam, "alpha": alpha,
                                "violation": total_violation(x, problem.linear_constraints, ev.g),
                                "time_s": time.perf_counter() - t0, **ev.info})
                if callback is not None and callback(it, x, ev):
                    raise StopRequested
                if len(recent) > self.patience:
                    w = recent[-self.patience - 1:]
                    if (max(w) - min(w)) / max(abs(w[-1]), 1e-12) < self.ftol:
                        converged, msg = True, "objective stagnated within ftol"
                        break
        except StopRequested:
            stopped, msg = True, "stopped by callback"
        return OptimizationResult(x, ev.f, converged, it, n_evals, "projected_gradient", msg,
                                  total_violation(x, problem.linear_constraints, ev.g), history, stopped=stopped)
