"""Verification report model.

Status semantics (deliberately conservative):

* ``FAILED``            a HARD check failed (solver residual, constraint violation beyond
                        tolerance, surrogate extrapolation). The candidate must not be used.
* ``NEEDS_REVIEW``      all HARD checks passed, at least one SOFT check flagged a risk
                        (mesh sensitivity, gray material, disconnected islands, tail risk).
* ``PASSED_SCREENING``  every implemented check passed **at the platform's own fidelity**.

There is no "certified" state, by design. ``certification`` is always ``NOT_CERTIFIED``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum

from dbcm import DISCLAIMER


class VerificationStatus(str, Enum):
    PASSED_SCREENING = "PASSED_SCREENING"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    FAILED = "FAILED"


class Severity(str, Enum):
    HARD = "hard"
    SOFT = "soft"
    INFO = "info"


STATUS_ORDER = {VerificationStatus.PASSED_SCREENING: 0, VerificationStatus.NEEDS_REVIEW: 1,
                VerificationStatus.FAILED: 2}


@dataclass
class CheckResult:
    name: str
    passed: bool
    severity: Severity
    value: float | None = None
    threshold: float | None = None
    message: str = ""

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["severity"] = self.severity.value
        return d


DEFAULT_NEXT_STEPS = [
    "Re-analyze the interpreted (smoothed, CAD-reconstructed) geometry with an independent, qualified "
    "high-fidelity solver, including a mesh-convergence study.",
    "Replace nominal material properties and loads with test-based allowables and the load envelope; "
    "apply the factors of safety mandated by the governing standard.",
    "Assess failure modes outside this model's scope (e.g. buckling, fatigue, fracture, thermal stress, "
    "manufacturing defects, nonlinear material or contact behaviour).",
    "Validate by physical testing per the applicable domain standard before any engineering release.",
]


@dataclass
class VerificationReport:
    status: VerificationStatus
    checks: list[CheckResult]
    metrics: dict[str, float] = field(default_factory=dict)
    required_next_steps: list[str] = field(default_factory=lambda: list(DEFAULT_NEXT_STEPS))
    certification: str = "NOT_CERTIFIED"
    disclaimer: str = DISCLAIMER

    @classmethod
    def from_checks(cls, checks: list[CheckResult], metrics: dict[str, float],
                    next_steps: list[str] | None = None) -> VerificationReport:
        if any(not c.passed and c.severity is Severity.HARD for c in checks):
            status = VerificationStatus.FAILED
        elif any(not c.passed and c.severity is Severity.SOFT for c in checks):
            status = VerificationStatus.NEEDS_REVIEW
        else:
            status = VerificationStatus.PASSED_SCREENING
        return cls(status, checks, metrics, list(next_steps or DEFAULT_NEXT_STEPS))

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status.value,
            "certification": self.certification,
            "disclaimer": self.disclaimer,
            "checks": [c.to_dict() for c in self.checks],
            "metrics": self.metrics,
            "required_next_steps": self.required_next_steps,
        }
