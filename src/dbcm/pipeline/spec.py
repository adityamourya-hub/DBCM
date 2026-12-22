"""Versioned job specification (the public API contract of the platform).

A ``JobSpec`` fully describes a design study: physics, design space, objective,
constraints, optimizer, candidate generation and verification. It is validated
strictly (unknown fields are rejected) and hashed canonically for provenance.
"""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "1.0"


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ----------------------------------------------------------------------- selectors
class EdgeSel(_Base):
    kind: Literal["edge"] = "edge"
    edge: Literal["left", "right", "top", "bottom"]
    start: float = Field(0.0, ge=0.0, le=1.0)
    end: float = Field(1.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _order(self) -> EdgeSel:
        if self.start > self.end:
            raise ValueError("edge selector requires start <= end")
        return self


class PointSel(_Base):
    kind: Literal["point"] = "point"
    x: float
    y: float


class BoxSel(_Base):
    kind: Literal["box"] = "box"
    x0: float
    x1: float
    y0: float
    y1: float

    @model_validator(mode="after")
    def _order(self) -> BoxSel:
        if self.x0 > self.x1 or self.y0 > self.y1:
            raise ValueError("box selector requires x0 <= x1 and y0 <= y1")
        return self


SelectorSpec = Annotated[EdgeSel | PointSel | BoxSel, Field(discriminator="kind")]


# ------------------------------------------------------------------------- physics
class GridSpec(_Base):
    nelx: int = Field(..., ge=4, le=1000)
    nely: int = Field(..., ge=4, le=1000)
    element_size: float = Field(1.0, gt=0)
    thickness: float = Field(1.0, gt=0)

    @property
    def cells(self) -> int:
        return self.nelx * self.nely


class IsotropicMaterialSpec(_Base):
    E0: float = Field(1.0, gt=0)
    Emin_ratio: float = Field(1e-9, gt=0, lt=1e-2)
    nu: float = Field(0.3, gt=-1.0, lt=0.5)
    penal: float = Field(3.0, ge=1.0, le=5.0)


class OrthotropicMaterialSpec(_Base):
    E1: float = Field(1.0, gt=0)
    E2: float = Field(0.1, gt=0)
    nu12: float = Field(0.25, gt=-1.0, lt=1.0)
    G12: float = Field(0.05, gt=0)
    penal: float = Field(3.0, ge=1.0, le=5.0)


class SupportSpec(_Base):
    where: SelectorSpec
    components: list[Literal["x", "y"]] = Field(default_factory=lambda: ["x", "y"],  # type: ignore[arg-type]
                                                min_length=1)


class ForceSpec(_Base):
    where: SelectorSpec
    fx: float = 0.0
    fy: float = 0.0


class LoadCaseSpec(_Base):
    name: str = Field("case", max_length=64)
    forces: list[ForceSpec] = Field(..., min_length=1)
    weight: float = Field(1.0, ge=0.0)


class ElasticityPhysicsSpec(_Base):
    type: Literal["linear_elasticity"]
    grid: GridSpec
    material: IsotropicMaterialSpec = Field(default_factory=IsotropicMaterialSpec)
    orthotropic: OrthotropicMaterialSpec | None = None
    supports: list[SupportSpec] = Field(..., min_length=1)
    load_cases: list[LoadCaseSpec] = Field(..., min_length=1, max_length=16)


class DiffusionMaterialSpec(_Base):
    k0: float = Field(1.0, gt=0)
    kmin_ratio: float = Field(1e-3, gt=0, lt=1.0)
    penal: float = Field(3.0, ge=1.0, le=5.0)


class FixedValueSpec(_Base):
    where: SelectorSpec
    value: float = 0.0


class PointSourceSpec(_Base):
    where: SelectorSpec
    value: float


class DiffusionPhysicsSpec(_Base):
    type: Literal["heat_conduction", "electrostatics", "darcy_flow"]
    grid: GridSpec
    material: DiffusionMaterialSpec = Field(default_factory=DiffusionMaterialSpec)
    fixed: list[FixedValueSpec] = Field(..., min_length=1)
    uniform_source: float = 0.0
    point_sources: list[PointSourceSpec] = Field(default_factory=list)


class ProcessParamSpec(_Base):
    name: str = Field(..., pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
    lower: float
    upper: float

    @model_validator(mode="after")
    def _bounds(self) -> ProcessParamSpec:
        if self.upper <= self.lower:
            raise ValueError(f"parameter {self.name}: upper must exceed lower")
        return self


class TrainingDataSpec(_Base):
    X: list[list[float]] = Field(..., min_length=8, max_length=20000)
    y: list[float] = Field(..., min_length=8, max_length=20000)

    @model_validator(mode="after")
    def _shapes(self) -> TrainingDataSpec:
        if len(self.X) != len(self.y):
            raise ValueError("training_data.X and training_data.y must have the same length")
        widths = {len(r) for r in self.X}
        if len(widths) != 1:
            raise ValueError("training_data.X rows must all have the same length")
        return self


class SurrogateProcessSpec(_Base):
    type: Literal["surrogate_process"]
    parameters: list[ProcessParamSpec] = Field(..., min_length=1, max_length=20)
    training_data: TrainingDataSpec
    lengthscale: float = Field(0.5, gt=0)
    n_members: int = Field(8, ge=2, le=64)

    @model_validator(mode="after")
    def _dims(self) -> SurrogateProcessSpec:
        if len(self.training_data.X[0]) != len(self.parameters):
            raise ValueError("training_data.X width must equal the number of parameters")
        names = [p.name for p in self.parameters]
        if len(set(names)) != len(names):
            raise ValueError("parameter names must be unique")
        return self


PhysicsSpec = Annotated[
    ElasticityPhysicsSpec | DiffusionPhysicsSpec | SurrogateProcessSpec, Field(discriminator="type")
]


# ------------------------------------------------------------- design / objective
class DesignSpec(_Base):
    kind: Literal["density", "fiber_orientation"] = "density"
    filter_radius: float = Field(1.5, ge=1.0, le=10.0, description="in element sizes")
    projection_beta: float = Field(0.0, ge=0.0, le=64.0)
    passive_solid: list[BoxSel] = Field(default_factory=list)
    passive_void: list[BoxSel] = Field(default_factory=list)


class ObjectiveSpec(_Base):
    type: Literal["compliance", "worst_case_compliance", "max_field", "energy_max", "minimize", "maximize"] = \
        "compliance"
    pnorm: float = Field(10.0, ge=2.0, le=64.0)
    region: BoxSel | None = None
    risk_kappa: float = Field(1.0, ge=0.0, le=5.0)


class ConstraintSpec(_Base):
    volume_fraction: float | None = Field(0.4, gt=0.02, lt=0.98)
    max_von_mises: float | None = Field(None, gt=0)
    surrogate_trust_region: bool = True


class OptimizerSpec(_Base):
    method: Literal["auto", "oc", "projected_gradient", "augmented_lagrangian", "minimax"] = "auto"
    max_iter: int = Field(150, ge=5, le=2000)
    tol: float = Field(1e-3, gt=0, le=0.1)


class GenerationSpec(_Base):
    n_candidates: int = Field(4, ge=1, le=64)
    prior: Literal["uniform", "random_field"] = "random_field"
    seed: int = Field(0, ge=0)
    length_scale: float = Field(4.0, gt=0, le=100)
    amplitude: float = Field(0.35, ge=0.0, le=1.0)
    diversity_threshold: float = Field(0.05, ge=0.0, le=1.0)


class VerificationSpec(_Base):
    mesh_refinement: bool = True
    binary_threshold: bool = True
    mc_samples: int = Field(16, ge=0, le=1024)
    modulus_cov: float = Field(0.05, ge=0.0, le=0.5)
    load_cov: float = Field(0.05, ge=0.0, le=0.5)
    load_angle_std_deg: float = Field(5.0, ge=0.0, le=45.0)
    correlation_length: float = Field(3.0, gt=0, le=100, description="material field, in elements")
    constraint_tol: float = Field(0.01, ge=0.0, le=0.2)
    refinement_tol: float = Field(0.05, gt=0.0, le=1.0)
    binary_tol: float = Field(0.15, gt=0.0, le=1.0)
    grayness_tol: float = Field(0.35, gt=0.0, le=1.0)


class JobSpec(_Base):
    schema_version: Literal["1.0"] = "1.0"
    name: str = Field("design-job", min_length=1, max_length=120)
    physics: PhysicsSpec
    design: DesignSpec = Field(default_factory=DesignSpec)
    objective: ObjectiveSpec = Field(default_factory=ObjectiveSpec)
    constraints: ConstraintSpec = Field(default_factory=ConstraintSpec)
    optimizer: OptimizerSpec = Field(default_factory=OptimizerSpec)
    generation: GenerationSpec = Field(default_factory=GenerationSpec)
    verification: VerificationSpec = Field(default_factory=VerificationSpec)
    tags: dict[str, str] = Field(default_factory=dict)

    @field_validator("tags")
    @classmethod
    def _tags(cls, v: dict[str, str]) -> dict[str, str]:
        if len(v) > 32 or any(len(k) > 64 or len(val) > 256 for k, val in v.items()):
            raise ValueError("at most 32 tags; keys <= 64 chars, values <= 256 chars")
        return v

    @model_validator(mode="after")
    def _compatibility(self) -> JobSpec:
        ph, obj, con, des = self.physics, self.objective, self.constraints, self.design
        if isinstance(ph, ElasticityPhysicsSpec):
            if obj.type not in ("compliance", "worst_case_compliance"):
                raise ValueError("linear_elasticity supports objectives: compliance, worst_case_compliance")
            if obj.type == "worst_case_compliance" and len(ph.load_cases) < 2:
                raise ValueError("worst_case_compliance requires at least two load cases")
            if des.kind == "fiber_orientation":
                if ph.orthotropic is None:
                    raise ValueError("fiber_orientation design requires physics.orthotropic material")
                if con.max_von_mises is not None or obj.type != "compliance":
                    raise ValueError("fiber_orientation supports only the compliance objective without stress limits")
            else:
                if con.volume_fraction is None:
                    raise ValueError("density design requires constraints.volume_fraction")
                if con.max_von_mises is not None and ph.orthotropic is not None:
                    raise ValueError("stress constraints are available for isotropic material only")
                if con.max_von_mises is not None and obj.type == "worst_case_compliance":
                    raise ValueError("worst_case_compliance does not support stress constraints yet")
                if ph.orthotropic is not None:
                    raise ValueError("orthotropic material is supported with fiber_orientation design only")
        elif isinstance(ph, DiffusionPhysicsSpec):
            if obj.type not in ("compliance", "max_field", "energy_max"):
                raise ValueError(f"{ph.type} supports objectives: compliance, max_field, energy_max")
            if des.kind != "density":
                raise ValueError(f"{ph.type} supports density design only")
            if con.volume_fraction is None:
                raise ValueError("density design requires constraints.volume_fraction")
            if con.max_von_mises is not None:
                raise ValueError("max_von_mises applies to linear_elasticity only")
            if des.projection_beta > 0:
                raise ValueError("projection is not supported for diffusion physics")
            if obj.type == "compliance":
                if any(f.value != 0.0 for f in ph.fixed):
                    raise ValueError("compliance objective requires all fixed values = 0; use energy_max")
                if ph.uniform_source == 0.0 and not ph.point_sources:
                    raise ValueError("compliance objective requires a source term")
        else:
            if obj.type not in ("minimize", "maximize"):
                raise ValueError("surrogate_process supports objectives: minimize, maximize")
        return self

    # ----------------------------------------------------------------- helpers
    @property
    def cells(self) -> int:
        return self.physics.grid.cells if hasattr(self.physics, "grid") else 0

    def canonical_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))

    def spec_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()
