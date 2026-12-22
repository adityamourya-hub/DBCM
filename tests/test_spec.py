
import pytest
from pydantic import ValidationError

from dbcm.pipeline import JobSpec
from dbcm.pipeline.builder import decide_method

from conftest import small_spec_dict
from tests_helpers import EXAMPLES


def test_examples_validate_and_have_stable_hash():
    for p in EXAMPLES.glob("*.json"):
        spec = JobSpec.model_validate_json(p.read_text())
        assert spec.spec_hash() == JobSpec.model_validate_json(spec.canonical_json()).spec_hash()
        decide_method(spec)


def test_unknown_fields_rejected():
    d = small_spec_dict()
    d["physics"]["grid"]["nelz"] = 3
    with pytest.raises(ValidationError):
        JobSpec.model_validate(d)


@pytest.mark.parametrize("mutate,msg", [
    (lambda d: d.update(objective={"type": "worst_case_compliance"}), "at least two load cases"),
    (lambda d: d.update(objective={"type": "max_field"}), "supports objectives"),
    (lambda d: d["constraints"].update(volume_fraction=None), "requires constraints.volume_fraction"),
    (lambda d: d.update(design={"kind": "fiber_orientation"}), "orthotropic"),
    (lambda d: d["physics"]["supports"][0]["where"].update(start=0.9, end=0.1), "start <= end"),
])
def test_compatibility_rules(mutate, msg):
    d = small_spec_dict()
    mutate(d)
    with pytest.raises(ValidationError, match=msg):
        JobSpec.model_validate(d)


def test_diffusion_compliance_requires_homogeneous_bc():
    d = small_spec_dict(physics={
        "type": "heat_conduction", "grid": {"nelx": 10, "nely": 10},
        "fixed": [{"where": {"kind": "edge", "edge": "left"}, "value": 1.0}], "uniform_source": 1.0})
    with pytest.raises(ValidationError, match="energy_max"):
        JobSpec.model_validate(d)


def test_surrogate_spec_shape_validation():
    base = {"type": "surrogate_process", "parameters": [{"name": "p", "lower": 0, "upper": 1}],
            "training_data": {"X": [[0.1]] * 9, "y": [0.0] * 8}}
    with pytest.raises(ValidationError, match="same length"):
        JobSpec.model_validate({"physics": base, "objective": {"type": "minimize"}})


def test_method_decision_is_spec_derived():
    d = small_spec_dict()
    d["constraints"]["max_von_mises"] = 1.0
    assert decide_method(JobSpec.model_validate(d)).method.value == "augmented_lagrangian"
    assert decide_method(JobSpec.model_validate(small_spec_dict())).method.value == "projected_gradient"
