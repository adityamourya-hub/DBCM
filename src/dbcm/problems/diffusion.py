"""Thermal / electrostatic / porous-flow design problems on the scalar diffusion solver."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray

from dbcm.design.fields import DensityField
from dbcm.optim.base import Evaluation, LinearConstraint
from dbcm.physics.diffusion import DiffusionState, ScalarDiffusionSolver

Array = NDArray[np.float64]


class DiffusionDesignProblem:
    """Distribute a limited amount of high-k material.

    objective ``compliance``: minimize sᵀu (average temperature / dissipation)
    objective ``max_field``: minimize the P-norm of the field (hot-spot temperature)
    objective ``energy_max``: maximize equilibrium energy (e.g. capacitance between electrodes)
    """

    def __init__(self, solver: ScalarDiffusionSolver, field: DensityField, volfrac: float,
                 objective: Literal["compliance", "max_field", "energy_max"] = "compliance",
                 P: float = 10.0, region: NDArray[np.int64] | None = None) -> None:
        self.solver, self.field, self.volfrac = solver, field, volfrac
        self.objective, self.P, self.region = objective, P, region
        self.n = field.n
        self.lower, self.upper = field.lower, field.upper
        a, b0 = field.volume_vector()
        self.linear_constraints = [LinearConstraint(a, volfrac - b0, "<=", "volume_fraction")]
        self.nonlinear_names: list[str] = []
        if field.beta > 0:
            raise ValueError("Projection (beta > 0) is not supported for diffusion problems; use the filter.")
        self.ref = abs(self._raw(field.forward(field.initial(volfrac)))[0]) or 1.0

    @property
    def objective_is_compliance_like(self) -> bool:
        return self.objective in ("compliance", "energy_max")

    def _raw(self, rho: Array) -> tuple[float, Array, DiffusionState]:
        if self.objective == "compliance":
            return self.solver.compliance(rho)
        if self.objective == "max_field":
            return self.solver.field_pnorm(rho, self.P, self.region)
        v, d, st = self.solver.equilibrium_energy(rho)
        return -v, -d, st

    def evaluate(self, x: Array) -> Evaluation:
        rho = self.field.forward(x)
        v, d, st = self._raw(rho)
        info = {"objective_raw": float(v), "volume_fraction": float(np.mean(rho)),
                "max_field": float(np.max(np.abs(st.u)))}
        return Evaluation(v / self.ref, self.field.backward(x, d) / self.ref, info=info)
