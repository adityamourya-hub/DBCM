r"""Manufacturing-process parameter optimization on an uncertainty-aware surrogate.

Objective (risk-adjusted): minimize :math:`\pm\mu(x) + \kappa\,\sigma(x)`.
Constraint: stay inside the surrogate's domain of validity,
:math:`d_{soft}(x)/r - 1 \le 0`, where :math:`d_{soft}` is a smooth (log-sum-exp)
nearest-neighbour distance to the training data. This prevents the optimizer from
"discovering" spurious optima in regions where the surrogate is extrapolating.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray

from dbcm.design.fields import ProcessParameters
from dbcm.optim.base import Evaluation, LinearConstraint
from dbcm.physics.surrogate import RFFEnsembleSurrogate

Array = NDArray[np.float64]


class ProcessDesignProblem:
    def __init__(self, surrogate: RFFEnsembleSurrogate, params: ProcessParameters,
                 sense: Literal["minimize", "maximize"] = "minimize", kappa: float = 1.0,
                 trust_region: bool = True, softness: float = 0.1) -> None:
        self.s, self.params, self.sense, self.kappa = surrogate, params, sense, kappa
        self.n = params.n
        self.lower, self.upper = params.lower, params.upper
        self.linear_constraints: list[LinearConstraint] = []
        self.nonlinear_names = ["surrogate_domain"] if trust_region else []
        self.softness = softness
        self.scale = max(surrogate.y_std, 1e-12)

    objective_is_compliance_like = False

    def _soft_distance(self, xs: Array) -> tuple[float, Array]:
        diff = xs[None, :] - self.s.X_train_s
        d = np.sqrt((diff**2).sum(axis=1) + 1e-18)
        T = self.softness * self.s.domain_radius
        m = d.min()
        e = np.exp(-(d - m) / T)
        dsoft = m - T * np.log(e.sum())
        wts = e / e.sum()
        grad_xs = (wts[:, None] * diff / d[:, None]).sum(axis=0)
        return float(dsoft), grad_xs

    def evaluate(self, x: Array) -> Evaluation:
        phys = self.params.forward(x)
        mean, dmean, std, dstd = self.s.gradient(phys)
        sign = 1.0 if self.sense == "minimize" else -1.0
        f = (sign * mean + self.kappa * std) / self.scale
        grad = self.params.backward(x, (sign * dmean + self.kappa * dstd) / self.scale)
        info = {"predicted_mean": mean, "predicted_std": std}
        if not self.nonlinear_names:
            return Evaluation(f, grad, info=info)
        xs = (phys - self.s.x_mean) / self.s.x_std
        dsoft, gxs = self._soft_distance(xs)
        g = np.array([dsoft / self.s.domain_radius - 1.0])
        dg = self.params.backward(x, gxs / self.s.x_std / self.s.domain_radius)[None, :]
        info["domain_distance_ratio"] = dsoft / self.s.domain_radius
        return Evaluation(f, grad, g, dg, info)
