"""Method-selection policy: decide *how* constraints are enforced for a given problem.

The policy encodes the product rule: **Dirac-bracket corrections are used only where the
underlying dynamics genuinely have second-class constraints.** Static design optimization
has no symplectic structure, so it is routed to projected gradients, optimality criteria,
augmented Lagrangian or robust minimax — never to a "Dirac" label for marketing purposes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from dbcm.core.brackets import ConstraintClassification, ConstraintKind


class Method(str, Enum):
    DIRAC_FLOW = "dirac_flow"
    PROJECTED_GRADIENT = "projected_gradient"
    OPTIMALITY_CRITERIA = "oc"
    AUGMENTED_LAGRANGIAN = "augmented_lagrangian"
    MINIMAX = "minimax"


@dataclass(frozen=True)
class ConstraintProfile:
    """What the policy needs to know about a problem."""

    hamiltonian_dynamics: bool = False
    classification: ConstraintClassification | None = None
    n_linear: int = 0
    n_nonlinear: int = 0
    n_scenarios: int = 1
    worst_case: bool = False
    objective_is_compliance_like: bool = False


@dataclass
class MethodDecision:
    method: Method
    rationale: str
    warnings: list[str] = field(default_factory=list)
    dirac_correction: bool = False

    def as_dict(self) -> dict[str, object]:
        return {
            "method": self.method.value,
            "rationale": self.rationale,
            "warnings": list(self.warnings),
            "dirac_correction": self.dirac_correction,
        }


class PolicyError(ValueError):
    pass


def select_method(profile: ConstraintProfile, requested: str | None = "auto") -> MethodDecision:
    requested = (requested or "auto").lower()

    if profile.hamiltonian_dynamics:
        cls = profile.classification
        if cls is None:
            raise PolicyError("Hamiltonian problems must supply a constraint classification.")
        if cls.kind in (ConstraintKind.SECOND_CLASS, ConstraintKind.NONE):
            if requested not in ("auto", Method.DIRAC_FLOW.value):
                raise PolicyError(f"Method '{requested}' is not available for Hamiltonian dynamics.")
            return MethodDecision(Method.DIRAC_FLOW, cls.explain(), dirac_correction=cls.dirac_applicable)
        raise PolicyError(cls.explain())

    warnings = [
        "Dirac correction not applied: static design optimization has no symplectic structure; "
        "constraints are enforced by projection / multipliers."
    ]
    if requested == Method.DIRAC_FLOW.value:
        raise PolicyError("Dirac flow requested for a problem without Hamiltonian dynamics. " + warnings[0])

    if requested != "auto":
        try:
            method = Method(requested)
        except ValueError as exc:
            raise PolicyError(f"Unknown method '{requested}'.") from exc
        if method is Method.MINIMAX and profile.n_scenarios < 2:
            raise PolicyError("Minimax requires at least two scenarios (load cases).")
        if method in (Method.PROJECTED_GRADIENT, Method.OPTIMALITY_CRITERIA) and profile.n_nonlinear:
            raise PolicyError(
                f"{method.value} handles only linear constraints exactly; this problem has "
                f"{profile.n_nonlinear} nonlinear constraint(s). Use augmented_lagrangian."
            )
        if method is Method.MINIMAX and profile.n_nonlinear:
            raise PolicyError("Minimax currently supports linear constraints only.")
        if method is Method.OPTIMALITY_CRITERIA and not profile.objective_is_compliance_like:
            raise PolicyError("Optimality criteria requires a compliance-like (monotone) objective.")
        return MethodDecision(method, "Explicitly requested by the job specification.", warnings)

    if profile.worst_case and profile.n_scenarios >= 2:
        if profile.n_nonlinear:
            raise PolicyError("Worst-case objectives currently support linear constraints only.")
        return MethodDecision(
            Method.MINIMAX,
            f"Worst case over {profile.n_scenarios} scenarios: min over design, max over scenario weights "
            "(projected descent / regularized best-response ascent).",
            warnings,
        )
    if profile.n_nonlinear:
        return MethodDecision(
            Method.AUGMENTED_LAGRANGIAN,
            f"{profile.n_nonlinear} nonlinear constraint(s): augmented Lagrangian (PHR) with bound-constrained "
            "L-BFGS-B inner solves.",
            warnings,
        )
    return MethodDecision(
        Method.PROJECTED_GRADIENT,
        "Only linear constraints: exact Euclidean projection onto box ∩ linear constraints at every step.",
        warnings,
    )
