import numpy as np
import pytest

from dbcm.pipeline import JobCancelled, JobSpec, decode_field, run_job

from conftest import small_spec_dict


def test_end_to_end_density_job_is_deterministic():
    spec = JobSpec.model_validate(small_spec_dict())
    r1 = run_job(spec)
    r2 = run_job(spec)
    assert r1["certification"] == "NOT_CERTIFIED"
    assert r1["method"]["method"] == "projected_gradient"
    assert not r1["method"]["dirac_correction"]
    assert [c["objective_physical"] for c in r1["candidates"]] == [c["objective_physical"] for c in r2["candidates"]]
    best = r1["candidates"][0]
    assert best["rank"] == 1
    fld = decode_field(best["field"])
    assert fld.shape == (20, 10) and fld.min() >= 0.0 and fld.max() <= 1.0
    assert abs(float(fld.mean()) - 0.5) < 5e-3
    assert best["verification"]["status"] in ("PASSED_SCREENING", "NEEDS_REVIEW")
    assert r1["provenance"]["spec_hash"] == spec.spec_hash()


def test_progress_and_cancellation():
    spec = JobSpec.model_validate(small_spec_dict())
    seen = []
    with pytest.raises(JobCancelled):
        run_job(spec, lambda f, m: seen.append(f), lambda: len(seen) > 2)


def test_diffusion_fiber_and_process_jobs_run():
    heat = small_spec_dict(physics={
        "type": "heat_conduction", "grid": {"nelx": 16, "nely": 16},
        "fixed": [{"where": {"kind": "edge", "edge": "left", "start": 0.4, "end": 0.6}}], "uniform_source": 0.01})
    heat["constraints"] = {"volume_fraction": 0.3}
    r = run_job(JobSpec.model_validate(heat))
    assert r["design_kind"] == "diffusion" and r["candidates"]

    fiber = small_spec_dict(physics={
        "type": "linear_elasticity", "grid": {"nelx": 16, "nely": 8},
        "orthotropic": {"E1": 1.0, "E2": 0.1, "nu12": 0.3, "G12": 0.05},
        "supports": [{"where": {"kind": "edge", "edge": "left"}}],
        "load_cases": [{"forces": [{"where": {"kind": "edge", "edge": "right"}, "fy": -1.0}]}]})
    fiber["design"] = {"kind": "fiber_orientation", "filter_radius": 2.0}
    fiber["constraints"] = {"volume_fraction": None}
    r = run_job(JobSpec.model_validate(fiber))
    assert r["candidates"][0]["field_name"] == "fiber_angle_rad"

    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (40, 2))
    y = (X[:, 0] - 0.5) ** 2 + (X[:, 1] - 0.3) ** 2
    proc = {"name": "am-process", "physics": {
        "type": "surrogate_process",
        "parameters": [{"name": "laser_power", "lower": 150, "upper": 350},
                       {"name": "scan_speed", "lower": 0.5, "upper": 1.5}],
        "training_data": {"X": (X * [200, 1.0] + [150, 0.5]).tolist(), "y": y.tolist()}},
        "objective": {"type": "minimize", "risk_kappa": 1.0},
        "generation": {"n_candidates": 2}}
    r = run_job(JobSpec.model_validate(proc))
    params = r["candidates"][0]["field"]["parameters"]
    assert set(params) == {"laser_power", "scan_speed"}
    assert r["method"]["method"] == "augmented_lagrangian"
