"""Commercial plan tiers and admission control.

Limits are enforced at submission time (before any compute is spent) and map directly to
the revenue model: problem size, candidate count, verification depth, concurrency and a
monthly compute-seconds allowance (metered for billing / overage).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from dbcm.pipeline.spec import JobSpec


@dataclass(frozen=True)
class Plan:
    name: str
    max_cells: int
    max_candidates: int
    max_mc_samples: int
    max_concurrent_jobs: int
    monthly_compute_seconds: float | None   # None = unmetered cap (billed as usage)
    priority: int
    max_training_rows: int

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


PLANS: dict[str, Plan] = {
    "free": Plan("free", 3_600, 2, 8, 1, 1_800.0, 0, 500),
    "pro": Plan("pro", 40_000, 8, 64, 4, 36_000.0, 5, 5_000),
    "enterprise": Plan("enterprise", 250_000, 64, 1024, 32, None, 10, 20_000),
}


class AdmissionError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def check_spec_against_plan(spec: JobSpec, plan: Plan) -> None:
    if spec.cells > plan.max_cells:
        raise AdmissionError(403, "plan_limit_cells",
                             f"Grid has {spec.cells} cells; plan '{plan.name}' allows {plan.max_cells}.")
    if spec.generation.n_candidates > plan.max_candidates:
        raise AdmissionError(403, "plan_limit_candidates",
                             f"{spec.generation.n_candidates} candidates requested; plan allows {plan.max_candidates}.")
    if spec.verification.mc_samples > plan.max_mc_samples:
        raise AdmissionError(403, "plan_limit_mc_samples",
                             f"{spec.verification.mc_samples} Monte Carlo samples requested; plan allows "
                             f"{plan.max_mc_samples}.")
    td = getattr(spec.physics, "training_data", None)
    if td is not None and len(td.y) > plan.max_training_rows:
        raise AdmissionError(403, "plan_limit_training_rows",
                             f"{len(td.y)} training rows; plan allows {plan.max_training_rows}.")


def check_capacity(plan: Plan, active_jobs: int, used_seconds: float) -> None:
    if active_jobs >= plan.max_concurrent_jobs:
        raise AdmissionError(429, "concurrency_limit",
                             f"{active_jobs} active job(s); plan '{plan.name}' allows {plan.max_concurrent_jobs}.")
    if plan.monthly_compute_seconds is not None and used_seconds >= plan.monthly_compute_seconds:
        raise AdmissionError(429, "compute_quota_exhausted",
                             f"Monthly compute allowance of {plan.monthly_compute_seconds:.0f}s is exhausted.")
