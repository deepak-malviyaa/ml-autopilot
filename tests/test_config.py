import pytest
from pydantic import ValidationError

from ml_autopilot.config import Metadata, Runtime
from ml_autopilot.vertex import endpoint_name


@pytest.mark.parametrize("bad_fields", [
    {"version": 2},
    {"target": "injected column"},
    {"features": {"numeric": ["target"], "categorical": []}},
    {"features": {"numeric": ["amount"]}},
    {"evaluation": {"metrics": ["mae"], "gate_metric": "mae", "threshold": 0.5}},
    {"compute": {"timeout_seconds": 59}},
    {"compute": {"machine_type": "n1-standard-4", "threads": 8}},
    {"training": {"algorithm": "logistic_regression", "hyperparameters": {"typo": 2}}},
    {"deployment": {"enabled": True}},
])
def test_invalid_contract_is_rejected(config, bad_fields):
    with pytest.raises(ValidationError):
        Metadata.model_validate(config.model_dump() | bad_fields)


def test_deployment_requires_metadata_and_submission_approval(config, runtime):
    assert endpoint_name(runtime, config) is None
    endpoint = f"{runtime.parent}/endpoints/1234"
    enabled = Metadata.model_validate(config.model_dump() | {
        "deployment": {"enabled": True, "endpoint": endpoint},
    })
    with pytest.raises(ValueError, match="allow-deploy"):
        endpoint_name(runtime, enabled)
    assert endpoint_name(runtime.model_copy(update={"allow_deploy": True}), enabled) == endpoint


def test_runtime_rejects_mutable_and_wrong_region_images(runtime):
    for image in (runtime.image.split("@")[0] + ":latest", runtime.image.replace("us-central1", "us-east1")):
        with pytest.raises(ValidationError, match="digest"):
            Runtime.model_validate(runtime.model_dump() | {"image": image})
