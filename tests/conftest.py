from pathlib import Path

import pytest

from ml_autopilot.config import Runtime, load_metadata


IMAGE = "us-central1-docker.pkg.dev/test-project/example/ml-autopilot@sha256:" + "0" * 64


@pytest.fixture
def config():
    return load_metadata(Path(__file__).resolve().parents[1] / "examples/classification.yaml")


@pytest.fixture
def runtime():
    return Runtime(
        project="test-project", region="us-central1", bucket="test-autopilot-bucket",
        service_account="runner@test-project.iam.gserviceaccount.com", image=IMAGE, run_id="run-test",
    )
