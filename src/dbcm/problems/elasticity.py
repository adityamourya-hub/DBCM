"""Structural design problems: compliance / worst-case compliance with volume and stress limits,
and fiber steering for orthotropic composites."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from dbcm.design.fields import DensityField, OrientationField
from dbcm.optim.base import Evaluation, LinearConstraint
from dbcm.physics.elasticity import LinearElasticitySolver

Array = NDArray[np.float64]


class ElasticityDesignProblem:
    """min Σ_k w_k c_k(ρ(x))/c_ref   s.t.  mean ρ ≤ V,  ‖σ_vm‖_P,k ≤ σ_allow (optional)."""

    def __init__(self, solver: LinearElasticitySolver, field: DensityField, volfrac: float,
                 load_weights: Array | None = None, stress_limit: float | None = None,
                 stress_P: float = 8.0, stress_q: float = 0.5) -> None:
        if not 0.0 < volfrac < 1.0:
            raise ValueError("volfrac must be in (0, 1).")
        self.solver, self.field, self.volfrac = solver, field, volfrac
        self.n = field.n
        self.lower, self.upper = field.lower, field.upper
        K = solver.n_load
        w = np.ones(K) if load_weights is None else np.asarray(load_weights, dtype=float)
        if w.size != K or np.any(w < 0) or w.sum() <= 0:
            raise ValueError("load_weights must be non-negative, one per load case.")
        self.weights = w / w.sum()
        self.stress_limit, self.stress_P, self.stress_q = stress_limit, stress_P, stress_q
        self.linear_constraints: list[LinearConstraint] = []
        self.nonlinear_names: list[str] = []
        if field.beta > 0:
            self.nonlinear_names.append("volume_fraction")
        else:
            a, b0 = field.volume_vector()
            self.linear_constraints.append(LinearConstraint(a, volfrac - b0, "<=", "volume_fraction"))
        if stress_limit is not None:
            if solver.orthotropic:
                raise ValueError("Stress constraints are available for isotropic material only.")
            self.nonlinear_names += [f"von_mises_pnorm_case_{k}" for k in range(K)]
        # adaptive p-norm normalization (Le et al., 2010): c_k·PN_k ≈ max σ_vm, refreshed between
        # outer iterations via outer_update(); the true max is re-checked by verification.
        self.stress_scaling = np.ones(K)
        x_ref = field.initial(volfrac)
        c_ref, _, _, _ = solver.compliance(field.forward(x_ref))
        self.c_ref_cases = np.maximum(c_ref, 1e-30)
        self.c_ref = float(self.weights @ c_ref)
        self.scenario_scale = float(np.max(c_ref))

    @property
    def objective_is_compliance_like(self) -> bool:
        return True

    def evaluate(self, x: Array) -> Evaluation:
        rho = self.field.forward(x)
        c, dc, _, st = self.solver.compliance(rho)
        f = float(self.weights @ c) / self.c_ref
        grad = self.field.backward(x, self.weights @ dc) / self.c_ref
        g_list, dg_list = [], []
        info = {"compliance": float(self.weights @ c), "volume_fraction": float(np.mean(rho))}
        if "volume_fraction" in self.nonlinear_names:
            g_list.append(float(np.mean(rho)) / self.volfrac - 1.0)
            dg_list.append(self.field.backward(x, np.full(self.n, 1.0 / (self.n * self.volfrac))))
        if self.stress_limit is not None:
            vmax = 0.0
            for k in range(self.solver.n_load):
                pn, dpn, vm, _ = self.solver.stress_pnorm(rho, self.stress_P, self.stress_q, k, state=st)
                ck = self.stress_scaling[k]
                g_list.append(ck * pn / self.stress_limit - 1.0)
                dg_list.append(ck * self.field.backward(x, dpn) / self.stress_limit)
                vmax = max(vmax, float(np.max(vm)))
            info["max_von_mises"] = vmax
        g = np.array(g_list)
        dg = np.vstack(dg_list) if dg_list else np.zeros((0, self.n))
        return Evaluation(f, grad, g, dg, info)

    def outer_update(self, x: Array, damping: float = 0.5) -> None:
        """Refresh the p-norm → max-stress normalization at the current design."""
        if self.stress_limit is None:
            return
        rho = self.field.forward(x)
        st = self.solver.solve(rho)
        for k in range(self.solver.n_load):
            pn, _, vm, _ = self.solver.stress_pnorm(rho, self.stress_P, self.stress_q, k, state=st)
            ratio = float(np.max(vm)) / max(pn, 1e-30)
            self.stress_scaling[k] = damping * self.stress_scaling[k] + (1 - damping) * ratio

    def evaluate_scenarios(self, x: Array) -> tuple[Array, Array]:
        rho = self.field.forward(x)
        c, dc, _, _ = self.solver.compliance(rho)
        G = np.vstack([self.field.backward(x, dc[k]) for k in range(len(c))])
        return c / self.scenario_scale, G / self.scenario_scale


class FiberSteeringProblem:
    """min compliance over fiber angles θ for a fixed (e.g. fully solid) orthotropic lamina."""

    def __init__(self, solver: LinearElasticitySolver, field: OrientationField, density: Array | None = None,
                 load_weights: Array | None = None) -> None:
        if not solver.orthotropic:
            raise ValueError("Fiber steering requires an orthotropic material.")
        self.solver, self.field = solver, field
        self.n = field.n
        self.lower, self.upper = field.lower, field.upper
        self.rho = np.ones(self.n) if density is None else np.asarray(density, dtype=float)
        K = solver.n_load
        w = np.ones(K) if load_weights is None else np.asarray(load_weights, dtype=float)
        self.weights = w / w.sum()
        self.linear_constraints: list[LinearConstraint] = []
        self.nonlinear_names: list[str] = []
        c0, _, _, _ = solver.compliance(self.rho, np.zeros(self.n))
        self.c_ref = float(self.weights @ c0)

    objective_is_compliance_like = False

    def evaluate(self, x: Array) -> Evaluation:
        theta = self.field.forward(x)
        c, _, dct, _ = self.solver.compliance(self.rho, theta)
        assert dct is not None
        f = float(self.weights @ c) / self.c_ref
        grad = self.field.backward(x, self.weights @ dct) / self.c_ref
        return Evaluation(f, grad, info={"compliance": float(self.weights @ c)})
