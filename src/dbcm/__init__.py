"""DBCM — physics-constrained generative design.

Layers
------
``dbcm.core``          Poisson/Dirac brackets, constraint classification, constrained
                       Hamiltonian integration and the method-selection policy.
``dbcm.physics``       Differentiable (adjoint) solvers: linear elasticity, scalar
                       diffusion (heat / electrostatics / Darcy flow), constrained MD,
                       and an uncertainty-aware surrogate.
``dbcm.design``        Design parameterizations (density, fiber orientation, process
                       parameters), filters and generative priors.
``dbcm.optim``         Projected gradient, optimality criteria, augmented Lagrangian
                       and robust minimax optimizers.
``dbcm.verification``  Screening-level verification. Results are never "certified".
``dbcm.pipeline``      Job specification, problem builder and the generate → refine →
                       verify → rank pipeline.
``dbcm.service``       Multi-tenant REST job service and workers.
"""

from dbcm._version import __version__

DISCLAIMER = (
    "Screening-level result produced by the DBCM design platform. Constraint satisfaction is "
    "reported at the fidelity of the platform's own discretization and is NOT a certification. "
    "Independent high-fidelity solver validation, quantified uncertainty bounds, physical testing "
    "and compliance with the applicable domain standards are required before any engineering use."
)

__all__ = ["DISCLAIMER", "__version__"]
