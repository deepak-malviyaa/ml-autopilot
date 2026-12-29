from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
import yaml
from google.api_core.exceptions import NotFound
from google.cloud import aiplatform_v1 as vertex
from google.cloud import bigquery

from ml_autopilot import tasks, vertex as cloud
from ml_autopilot.artifacts import canonical_json, digest
from ml_autopilot.bigquery_source import extract_rows, inspect_table, profile
from ml_autopilot.config import Metadata
from ml_autopilot.pipeline import compile_pipeline
from ml_autopilot.vertex import training_job_spec


def mock_bigquery(n=120, estimate=3000):
    client = Mock(project="test-project")
    client.get_dataset.return_value = SimpleNamespace(location="EU")
    client.get_table.return_value = SimpleNamespace(
        table_type="TABLE", external_data_configuration=None, num_rows=9000, modified=None,
        schema=[bigquery.SchemaField("amount", "INTEGER"),
                bigquery.SchemaField("segment", "STRING"),
                bigquery.SchemaField("target", "STRING"),
                bigquery.SchemaField("unsupported", "RECORD")],
    )
    rows = [{"amount": i, "segment": "A" if i % 2 == 0 else "B",
             "target": "A" if i % 2 == 0 else "B"} for i in range(n)]
    query_job = Mock(job_id="test-bq", total_bytes_processed=estimate, total_bytes_billed=10000)
    query_job.result.return_value = iter(rows)
    client.query.side_effect = [Mock(total_bytes_processed=estimate), query_job]
    return client


def test_discovery_projects_schema_and_bounds_queries(config):
    client = mock_bigquery()
    plan = inspect_table(client, config)
    assert plan.row_count == 9000
    assert plan.location == "EU"
    assert plan.numeric == ["amount"]
    assert plan.categorical == ["segment"]
    sample = extract_rows(client, plan, config)
    calls = client.query.call_args_list
    assert calls[0].kwargs["job_config"].dry_run
    assert not calls[1].kwargs["job_config"].dry_run
    for call in calls:
        assert "LIMIT @row_limit" in call.args[0]
        assert "unsupported" not in call.args[0]
        assert call.kwargs["location"] == "EU"
        spec = call.kwargs["job_config"]
        assert spec.maximum_bytes_billed == config.source.max_bytes_billed
        assert spec.query_parameters[0].value == config.source.max_rows
    report = profile(sample.frame, plan, config.problem_type)
    assert report["columns"]["amount"]["missing"] == 0
    assert report["columns"]["amount"]["quantiles"]["0.5"] == 59.5
    assert report["class_imbalance"]["top_class_counts"] == {"A": 60, "B": 60}


def test_budget_exceeded_never_executes_real_query(config):
    client = mock_bigquery(estimate=config.source.max_bytes_billed + 1)
    plan = inspect_table(client, config)
    with pytest.raises(ValueError, match="exceeds"):
        extract_rows(client, plan, config)
    assert client.query.call_count == 1


def test_training_spec_contains_run_identity_and_server_timeout(runtime, config):
    spec = training_job_spec(runtime, config, ["runtime", "metadata", "features", "model"])
    pool, = spec.job_spec.worker_pool_specs
    assert spec.labels["autopilot_run"] == runtime.run_id
    assert pool.replica_count == 1
    assert pool.machine_spec.machine_type == config.compute.machine_type
    assert pool.container_spec.image_uri == runtime.image
    assert list(pool.container_spec.command) == ["python", "-m", "ml_autopilot.tasks", "fit"]
    assert spec.job_spec.service_account == runtime.service_account
    assert spec.job_spec.scheduling.timeout.total_seconds() == config.compute.timeout_seconds
    assert spec.job_spec.scheduling.disable_retries


def test_compiled_pipeline_links_artifacts_and_applies_both_conditions(runtime, tmp_path):
    file = tmp_path / "pipeline.yaml"
    compile_pipeline(runtime.image, file)
    ir = yaml.safe_load(file.read_text(encoding="utf-8"))
    root = ir["root"]["dag"]["tasks"]
    final = root["record-status"]
    assert final["triggerPolicy"]["strategy"] == "ALL_UPSTREAM_TASKS_COMPLETED"
    assert "taskFinalStatus" in final["inputs"]["parameters"]["status"]
    graphs = [component["dag"]["tasks"] for component in ir["components"].values() if "dag" in component]
    conditions = {task["componentRef"]["name"]: task["triggerPolicy"]["condition"]
                  for graph in graphs for task in graph.values()
                  if "condition" in task.get("triggerPolicy", {})}
    assert any("check-quality-passed" in value for value in conditions.values())
    assert any("validate-metadata-deploy_enabled" in value for value in conditions.values())
    for action in ("validate-metadata", "prepare-data", "feature-engineering", "train-model", "evaluate-model",
                   "check-quality", "register-model", "deploy-model"):
        assert ir["deploymentSpec"]["executors"][f"exec-{action}"]["container"]["image"] == runtime.image


class MemoryStore:
    def __init__(self):
        self.objects = {}

    def read_bytes(self, uri):
        return self.objects[uri]

    def write_once(self, uri, value):
        assert uri not in self.objects or self.objects[uri] == value
        self.objects[uri] = value

    def write_json(self, uri, value):
        self.objects[uri] = value

    write_object = write_json

    def read_json(self, uri):
        return self.objects[uri]

    read_object = read_json

    def blob(self, uri):
        return SimpleNamespace(exists=lambda: uri in self.objects)


def test_task_artifacts_flow_from_metadata_to_registry(runtime, config, monkeypatch, tmp_path):
    store = MemoryStore()
    data = canonical_json(config.model_dump())
    store.write_once(f"{runtime.root_uri}/config.json", data)
    run = Mock()
    monkeypatch.setattr(tasks, "experiment_run", Mock(return_value=run))
    monkeypatch.setattr(tasks, "check_resources", Mock())
    monkeypatch.setattr(tasks.bigquery, "Client", Mock(return_value=mock_bigquery()))

    def fake_custom_worker(spec_runtime, metadata, worker_args):
        assert spec_runtime == runtime
        assert metadata == config
        assert worker_args[1:] == ["config", "features", "model"]
        tasks.fit(runtime, store, *worker_args[1:])
        return f"{runtime.parent}/customJobs/1"

    monkeypatch.setattr(tasks, "train_on_vertex", fake_custom_worker)
    registry = Mock(return_value=f"{runtime.parent}/models/ml-{runtime.run_id}")
    monkeypatch.setattr(tasks, "register_model", registry)
    deployment = tmp_path / "deploy-enabled"
    passed = tmp_path / "passed"
    tasks.validate(runtime, store, digest(data), config.use_case, "config", str(deployment))
    tasks.prepare(runtime, store, "config", "raw")
    tasks.engineer(runtime, store, "config", "raw", "features")
    tasks.train(runtime, store, "config", "features", "model")
    tasks.evaluate(runtime, store, "config", "features", "model", "report")
    store.read_json("report/metrics.json")["test"]["f1"] = 0.0
    tasks.quality_gate(runtime, store, "config", "report", "gate", str(passed))
    assert deployment.read_text() == "false"
    assert passed.read_text() == "true"
    tasks.register(runtime, store, "config", "features", "model", "gate", "registered")
    assert store.read_json("registered/registry.json")["dataset_version"] == (
        store.read_json("raw/manifest.json")["dataset_version"]
    )
    assert isinstance(store.read_object("raw/train.joblib"), pd.DataFrame)
    assert "test_f1" in run.log_metrics.call_args.args[0]
    store.write_json("gate/decision.json", {"passed": False})
    with pytest.raises(ValueError, match="passing quality gate"):
        tasks.register(runtime, store, "config", "features", "model", "gate", "rejected")
    registry.assert_called_once()


def test_failed_run_triggers_cleanup_and_records_terminal_state(runtime, monkeypatch):
    store = MemoryStore()
    experiment = Mock()
    canceller = Mock()
    monkeypatch.setattr(tasks, "experiment_run", Mock(return_value=experiment))
    monkeypatch.setattr(tasks, "cancel_training", canceller)
    monkeypatch.setattr(tasks.aiplatform.PipelineJob, "get", Mock(return_value=Mock()))
    tasks.finalize(runtime, store, "tabular-classification", '{"state":"FAILED"}')
    canceller.assert_called_once_with(runtime)
    experiment.update_state.assert_called_once_with(vertex.Execution.State.FAILED)
    assert store.read_json(f"{runtime.root_uri}/status.json")["state"] == "FAILED"


def test_concurrent_deployment_never_replaces_existing_endpoint_traffic(runtime, config, monkeypatch):
    runtime = runtime.model_copy(update={"allow_deploy": True})
    name = f"{runtime.parent}/endpoints/1234"
    metadata = Metadata.model_validate(config.model_dump() | {
        "deployment": {"enabled": True, "endpoint": name},
    })
    empty = vertex.Endpoint(name=name)
    occupied = vertex.Endpoint(name=name, deployed_models=[
        {"id": "10", "model": f"{runtime.parent}/models/other"},
    ])
    client = Mock()
    client.get_endpoint.side_effect = [empty, occupied]
    monkeypatch.setattr(cloud.vertex, "EndpointServiceClient", Mock(return_value=client))
    store = Mock()
    store.blob.return_value.generation = 4
    with pytest.raises(ValueError, match="different model"):
        cloud.deploy_model(runtime, metadata, f"{runtime.parent}/models/ml-run-test", store)
    client.deploy_model.assert_not_called()
    store.blob.return_value.delete.assert_called_once_with(if_generation_match=4)


def test_registry_upload_uses_exact_model_version_and_serving_contract(runtime, config, monkeypatch):
    artifact = f"{runtime.root_uri}/candidate"
    registered = SimpleNamespace(
        gca_resource=SimpleNamespace(artifact_uri=artifact),
        versioned_resource_name=f"{runtime.parent}/models/ml-run-test@1",
    )
    model_type = Mock(side_effect=NotFound("model has not been uploaded"))
    model_type.upload.return_value = registered
    monkeypatch.setattr(cloud.aiplatform, "Model", model_type)
    assert cloud.register_model(runtime, config, artifact, "a" * 64) == registered.versioned_resource_name
    request = model_type.upload.call_args.kwargs
    assert request["artifact_uri"] == artifact
    assert request["serving_container_image_uri"] == runtime.image
    assert request["serving_container_predict_route"] == "/predict"
    assert request["serving_container_environment_variables"] == {"GOOGLE_CLOUD_PROJECT": runtime.project}
