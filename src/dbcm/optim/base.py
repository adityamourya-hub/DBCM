"""Optimizer-facing problem contract and result types."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


@dataclass
class Evaluation:
    """Objective and *normalized* nonlinear inequality constraints g(x) ≤ 0 at a point."""

    f: float
    grad: Array
    g: Array = field(default_factory=lambda: np.zeros(0))
    dg: Array = field(default_factory=lambda: np.zeros((0, 0)))
    info: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class LinearConstraint:
    a: Array
    b: float
    kind: Literal["<=", "=="] = "<="
    name: str = "linear"

    def value(self, x: Array) -> float:
        return float(self.a @ x - self.b)

    def violation(self, x: Array) -> float:
        v = self.value(x)
        return abs(v) if self.kind == "==" else max(v, 0.0)


@runtime_checkable
class Problem(Protocol):
    n: int
    lower: Array
    upper: Array
    linear_constraints: list[LinearConstraint]
    nonlinear_names: list[str]

    def evaluate(self, x: Array) -> Evaluation: ...


@runtime_checkable
class ScenarioProblem(Problem, Protocol):
    def evaluate_scenarios(self, x: Array) -> tuple[Array, Array]:
        """Per-scenario normalized objectives (K,) and gradients (K, n)."""
        ...


# Callback(iteration, x, evaluation) -> True to request stop (e.g. job cancellation)
Callback = Callable[[int, Array, Evaluation], bool]


class StopRequested(Exception):
    pass


@dataclass
class OptimizationResult:
    x: Array
    f: float
    converged: bool
    n_iter: int
    n_evals: int
    method: str
    message: str
    max_violation: float
    history: list[dict[str, float]] = field(default_factory=list)
    extras: dict[str, object] = field(default_factory=dict)
    stopped: bool = False


def total_violation(x: Array, lin: list[LinearConstraint], g: Array) -> float:
    v = max((c.violation(x) for c in lin), default=0.0)
    if g.size:
        v = max(v, float(np.max(np.maximum(g, 0.0))))
    return v
