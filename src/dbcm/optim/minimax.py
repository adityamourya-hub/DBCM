r"""Robust minimax design: min over design, max over scenario weights.

.. math:: \min_{x\in\mathcal C}\ \max_{w\in\Delta}\ \sum_k w_k f_k(x) + \tau H(w)

The inner maximization (entropy-regularized) has the closed-form best response
:math:`w^* = \mathrm{softmax}(f/\tau)`, and by Danskin's theorem the outer objective is the
smooth soft-max :math:`S_\tau(x) = \tau\log\sum_k e^{f_k/\tau}` with gradient
:math:`\sum_k w^*_k\nabla f_k`. Since
:math:`\max_k f_k \le S_\tau \le \max_k f_k + \tau\log K`, a continuation
:math:`\tau_0 \to \tau_0/\gamma \to \dots` tightens the bound. The outer problem in each stage
is solved with the feasible spectral projected gradient, so every iterate satisfies the
linear constraints exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from dbcm.optim.base import Callback, Evaluation, LinearConstraint, OptimizationResult, ScenarioProblem
from dbcm.optim.projected_gradient import ProjectedGradient


def softmax_value(f: np.ndarray, tau: float) -> tuple[float, np.ndarray]:
    z = f / tau
    zmax = float(np.max(z))
    e = np.exp(z - zmax)
    s = float(e.sum())
    return tau * (zmax + np.log(s)), e / s


@dataclass
class _SoftMaxProblem:
    base: ScenarioProblem
    tau: float
    last: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.n = self.base.n
        self.lower, self.upper = self.base.lower, self.base.upper
        self.linear_constraints: list[LinearConstraint] = self.base.linear_constraints
        self.nonlinear_names: list[str] = []

    def evaluate(self, x: np.ndarray) -> Evaluation:
        fk, Gk = self.base.evaluate_scenarios(x)
        S, w = softmax_value(fk, self.tau)
        self.last = {"fk": fk, "w": w}
        return Evaluation(S, w @ Gk, info={"worst_case": float(np.max(fk))})


class RobustMinimax:
    def __init__(self, max_iter: int = 200, tau_rel: float = 0.05, stages: int = 3, tau_decay: float = 4.0,
                 max_move: float = 0.2, tol: float = 1e-3) -> None:
        self.max_iter = max_iter
        self.tau_rel = tau_rel
        self.stages = stages
        self.tau_decay = tau_decay
        self.max_move = max_move
        self.tol = tol

    def run(self, problem: ScenarioProblem, x0: np.ndarray, callback: Callback | None = None) -> OptimizationResult:
        if problem.nonlinear_names:
            raise ValueError("RobustMinimax supports linear constraints only.")
        fk0, _ = problem.evaluate_scenarios(np.asarray(x0, dtype=float))
        tau = self.tau_rel * max(float(np.max(np.abs(fk0))), 1e-12)
        x = np.asarray(x0, dtype=float)
        history: list[dict[str, float]] = []
        n_evals, n_iter = 1, 0
        per_stage = max(self.max_iter // self.stages, 10)
        res: OptimizationResult | None = None
        sm = _SoftMaxProblem(problem, tau)
        for stage in range(self.stages):
            sm = _SoftMaxProblem(problem, tau)
            spg = ProjectedGradient(max_iter=per_stage, max_move=self.max_move, tol=self.tol)
            res = spg.run(sm, x, callback)
            x = res.x
            n_evals += res.n_evals
            for h in res.history:
                history.append({**h, "iter": n_iter + h["iter"], "stage": float(stage), "tau": tau})
            n_iter += res.n_iter
            if res.stopped:
                break
            tau /= self.tau_decay
        assert res is not None
        fk, _ = problem.evaluate_scenarios(x)
        S, w = softmax_value(fk, sm.tau)
        return OptimizationResult(
            x, float(np.max(fk)), res.converged, n_iter, n_evals + 1, "minimax", res.message,
            res.max_violation, history,
            extras={"scenario_weights": w.tolist(), "scenario_objectives": fk.tolist(), "softmax_value": S,
                    "final_tau": sm.tau},
            stopped=res.stopped,
        )
