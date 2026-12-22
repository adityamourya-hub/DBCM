import numpy as np
import pytest

from dbcm import DISCLAIMER
from dbcm.design import DensityField
from dbcm.physics import EdgeSelector, StructuredGrid
from dbcm.verification import (
    CheckResult,
    Severity,
    VerificationReport,
    VerificationStatus,
    connectivity,
    correlated_lognormal,
    grayness,
    verify_elasticity_density,
    volume_preserving_threshold,
)


def test_status_semantics_and_no_certification():
    ok = CheckResult("a", True, Severity.HARD)
    soft = CheckResult("b", False, Severity.SOFT)
    hard = CheckResult("c", False, Severity.HARD)
    assert VerificationReport.from_checks([ok], {}).status is VerificationStatus.PASSED_SCREENING
    assert VerificationReport.from_checks([ok, soft], {}).status is VerificationStatus.NEEDS_REVIEW
    assert VerificationReport.from_checks([soft, hard], {}).status is VerificationStatus.FAILED
    d = VerificationReport.from_checks([ok], {}).to_dict()
    assert d["certification"] == "NOT_CERTIFIED"
    assert d["disclaimer"] == DISCLAIMER and "NOT a certification" in DISCLAIMER
    assert "CERTIFIED" not in [s.value for s in VerificationStatus]
    assert d["required_next_steps"]


def test_threshold_preserves_material(rng):
    g = StructuredGrid(10, 6)
    f = DensityField(g, 1.0)
    rho = rng.uniform(0, 1, g.n_elem)
    b = volume_preserving_threshold(rho, f)
    assert set(np.unique(b)) <= {0.0, 1.0}
    assert b.sum() == round(rho.sum())
    assert grayness(b) == 0.0 and grayness(np.full(5, 0.5)) == pytest.approx(1.0)


def test_connectivity_detects_islands():
    g = StructuredGrid(6, 3)
    img = np.zeros((6, 3))
    img[:, 1] = 1          # a horizontal bar
    img[0, 0] = 0
    b = img.ravel()
    left, right = g.select_nodes(EdgeSelector("left")), g.select_nodes(EdgeSelector("right"))
    ok, n_isl, _ = connectivity(g, b, [left, right])
    assert ok and n_isl == 0
    img[3, 1] = 0          # break the bar
    img[5, 0] = 0
    ok, n_isl, _ = connectivity(g, img.ravel(), [left, right])
    assert not ok and n_isl >= 1


def test_lognormal_field_statistics(rng):
    g = StructuredGrid(40, 40)
    E = correlated_lognormal(g, 0.1, 3.0, rng)
    assert E.min() > 0 and abs(np.mean(E) - 1.0) < 0.05


def test_verification_flags_violations(small_cantilever):
    g, s = small_cantilever

    class S:
        mesh_refinement = True
        binary_threshold = True
        mc_samples = 4
        modulus_cov = 0.05
        load_cov = 0.05
        load_angle_std_deg = 5.0
        correlation_length = 2.0
        constraint_tol = 0.01
        refinement_tol = 0.05
        binary_tol = 0.15
        grayness_tol = 0.35

    f = DensityField(g, 1.5)
    w = np.array([0.5, 0.5])
    over = verify_elasticity_density(s, f, np.full(g.n_elem, 0.6), S, 0.5, w)
    assert over.status is VerificationStatus.FAILED  # volume 0.6 > 0.5
    names = {c.name for c in over.checks}
    assert {"solver_residual", "volume_fraction", "mesh_refinement", "grayness", "load_path_connectivity"} <= names
    assert "mc_compliance_p95" in over.metrics
