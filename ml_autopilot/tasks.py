"""Runtime entry points for compiled pipeline tasks and the custom training worker."""

import argparse
import json
import logging
from pathlib import Path

from google.api_core.exceptions import NotFound
from google.cloud import aiplatform, aiplatform_v1, bigquery

from ml_autopilot.artifacts import GcsStore, canonical_json, digest, event
from ml_autopilot.bigquery_source import extract_rows, inspect_table, profile
from ml_autopilot.config import Metadata, Runtime
from ml_autopilot.evaluation import gate, score
from ml_autopilot.model import MODEL_FILE, ModelBundle
from ml_autopilot.preparation import SPLITS, FeatureSchema, fit_features, split_rows
from ml_autopilot.training import fit_model
from ml_autopilot.vertex import (
    cancel_training, check_resources, deploy_model, endpoint_name, experiment_run, register_model,
    train_on_vertex,
)


def config_at(store: GcsStore, config_uri: str) -> Metadata:
    return Metadata.model_validate_json(store.read_bytes(f"{config_uri}/metadata.json"))


def parameter(path: str, value: bool) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(canonical_json(value))


def validate(runtime: Runtime, store: GcsStore, sha: str, use_case: str, config_uri: str, deploy_out: str) -> None:
    data = store.read_bytes(f"{runtime.root_uri}/config.json")
    if digest(data) != sha:
        raise ValueError("Staged metadata does not match the submitted digest")
    metadata = Metadata.model_validate_json(data)
    if metadata.use_case != use_case:
        raise ValueError("Staged metadata use case does not match the submitted experiment")
    check_resources(runtime, metadata, store)
    run = experiment_run(runtime, use_case, create=True)
    run.log_params({
        "metadata_uri": f"{config_uri}/metadata.json",
        "metadata_sha256": sha,
        "metadata_version": metadata.version,
        "code_version": runtime.code_version,
        "algorithm": metadata.training.algorithm,
        "hyperparameters": canonical_json(metadata.training.hyperparameters.model_dump()).decode(),
        "machine_type": metadata.compute.machine_type,
        "training_timeout_seconds": metadata.compute.timeout_seconds,
        "pipeline_status": "running",
    })
    store.write_once(f"{config_uri}/metadata.json", data)
    parameter(deploy_out, endpoint_name(runtime, metadata) is not None)


def prepare(runtime: Runtime, store: GcsStore, config_uri: str, dataset_uri: str) -> None:
    metadata = config_at(store, config_uri)
    client = bigquery.Client(project=runtime.project)
    plan = inspect_table(client, metadata)
    extracted = extract_rows(client, plan, metadata)
    splits = split_rows(extracted.frame, metadata)
    version = digest(canonical_json({
        "table": plan.table_id, "target": metadata.target, "problem_type": metadata.problem_type,
        "sample": extracted.version, "validation": metadata.validation.model_dump(), "code_version": runtime.code_version,
        "missing_target": metadata.preprocessing.missing_target,
    }))
    for name, split in splits.items():
        store.write_object(f"{dataset_uri}/{name}.joblib", split)
    store.write_json(f"{dataset_uri}/manifest.json", {
        **plan.describe(),
        "dataset_version": version,
        "sample_version": extracted.version,
        "code_version": runtime.code_version,
        "profile": profile(extracted.frame, plan, metadata.problem_type),
        "query": extracted.scan,
        "split_rows": {name: len(split) for name, split in splits.items()},
        "split_artifacts": {name: f"{dataset_uri}/{name}.joblib" for name in SPLITS},
    })
    experiment_run(runtime, metadata.use_case).log_params({
        "dataset_version": version, "source_table": plan.table_id, "dataset_artifact": dataset_uri,
    })
    event("dataset_prepared", run_id=runtime.run_id, dataset_version=version, **extracted.scan)


def engineer(runtime: Runtime, store: GcsStore, config_uri: str, dataset_uri: str, features_uri: str) -> None:
    metadata = config_at(store, config_uri)
    manifest = store.read_json(f"{dataset_uri}/manifest.json")
    schema = FeatureSchema(tuple(manifest["numeric_features"]), tuple(manifest["categorical_features"]))
    train = store.read_object(f"{dataset_uri}/train.joblib")
    fitted = fit_features(train, schema, metadata)
    store.write_object(f"{features_uri}/preprocessor.joblib", fitted)
    for name in SPLITS:
        frame = train if name == "train" else store.read_object(f"{dataset_uri}/{name}.joblib")
        store.write_object(
            f"{features_uri}/{name}.joblib",
            (fitted.transform(frame), fitted.target(frame[metadata.target])),
        )
    feature_version = digest(canonical_json({
        "dataset_version": manifest["dataset_version"], "preprocessing": metadata.preprocessing.model_dump(),
        "labels": fitted.labels, "code_version": runtime.code_version,
    }))
    store.write_json(f"{features_uri}/manifest.json", {
        "dataset_version": manifest["dataset_version"],
        "feature_version": feature_version,
        "dataset_artifact": dataset_uri,
        "preprocessor": f"{features_uri}/preprocessor.joblib",
        "split_artifacts": {name: f"{features_uri}/{name}.joblib" for name in SPLITS},
        "labels_by_index": fitted.labels,
    })
    experiment_run(runtime, metadata.use_case).log_params({
        "feature_version": feature_version, "features_artifact": features_uri,
    })


def fit(runtime: Runtime, store: GcsStore, config_uri: str, features_uri: str, model_uri: str) -> None:
    metadata = config_at(store, config_uri)
    fitted = store.read_object(f"{features_uri}/preprocessor.joblib")
    features, target = store.read_object(f"{features_uri}/train.joblib")
    model = fit_model(metadata, features, target)
    store.write_object(f"{model_uri}/{MODEL_FILE}", ModelBundle(fitted, model, metadata.training.algorithm))


def train(runtime: Runtime, store: GcsStore, config_uri: str, features_uri: str, model_uri: str) -> None:
    metadata = config_at(store, config_uri)
    worker_args = [runtime.model_dump_json(), config_uri, features_uri, model_uri]
    job = train_on_vertex(runtime, metadata, worker_args)
    if not store.blob(f"{model_uri}/{MODEL_FILE}").exists():
        raise RuntimeError("Training completed without the expected model artifact")
    experiment_run(runtime, metadata.use_case).log_params({
        "training_job": job, "candidate_artifact": model_uri,
    })


def evaluate(
    runtime: Runtime, store: GcsStore, config_uri: str, features_uri: str, model_uri: str, report_uri: str
) -> None:
    metadata = config_at(store, config_uri)
    bundle = store.read_object(f"{model_uri}/{MODEL_FILE}")
    values = {}
    for name in ("validation", "test"):
        features, target = store.read_object(f"{features_uri}/{name}.joblib")
        values[name] = score(metadata, bundle.estimator, features, target, allow_undefined=name == "test")
    store.write_json(f"{report_uri}/metrics.json", values)
    run = experiment_run(runtime, metadata.use_case)
    run.log_params({"evaluation_artifact": report_uri})
    run.log_metrics({
        f"{name}_{key}": value for name, metrics in values.items() for key, value in metrics.items()
        if value is not None
    })


def quality_gate(
    runtime: Runtime, store: GcsStore, config_uri: str, report_uri: str, gate_uri: str, passed_out: str
) -> None:
    metadata = config_at(store, config_uri)
    scores = store.read_json(f"{report_uri}/metrics.json")
    decision = gate(metadata, scores["validation"])
    store.write_json(f"{gate_uri}/decision.json", decision)
    experiment_run(runtime, metadata.use_case).log_params({
        "quality_gate": "passed" if decision["passed"] else "rejected", "quality_gate_artifact": gate_uri,
    })
    parameter(passed_out, decision["passed"])
    event("quality_gate", run_id=runtime.run_id, **decision)


def register(
    runtime: Runtime, store: GcsStore, config_uri: str, features_uri: str, model_uri: str, gate_uri: str,
    registered_uri: str,
) -> None:
    metadata = config_at(store, config_uri)
    if store.read_json(f"{gate_uri}/decision.json")["passed"] is not True:
        raise ValueError("Registration requires a passing quality gate")
    manifest = store.read_json(f"{features_uri}/manifest.json")
    name = register_model(runtime, metadata, model_uri, manifest["dataset_version"])
    store.write_json(f"{registered_uri}/registry.json", {
        "model": name, "model_artifact": model_uri, "dataset_version": manifest["dataset_version"],
        "feature_version": manifest["feature_version"], "code_version": runtime.code_version,
    })
    experiment_run(runtime, metadata.use_case).log_params({"registry_model": name})


def deploy(runtime: Runtime, store: GcsStore, config_uri: str, registered_uri: str, deployed_uri: str) -> None:
    metadata = config_at(store, config_uri)
    name = store.read_json(f"{registered_uri}/registry.json")["model"]
    outcome = deploy_model(runtime, metadata, name, store)
    store.write_json(f"{deployed_uri}/deployment.json", outcome)
    experiment_run(runtime, metadata.use_case).log_params({
        "endpoint": outcome["endpoint"], "deployed_model_id": outcome["deployed_model_id"],
    })


def finalize(runtime: Runtime, store: GcsStore, use_case: str, status_json: str) -> None:
    status = json.loads(status_json).get("state", "").removeprefix("PIPELINE_STATE_").upper()
    states = aiplatform_v1.Execution.State
    terminal = {"SUCCEEDED": states.COMPLETE, "FAILED": states.FAILED, "CANCELLED": states.CANCELLED,
                "CANCELED": states.CANCELLED}
    if status not in terminal:
        raise ValueError(f"Expected a terminal pipeline state, received {status!r}")
    name = f"{runtime.parent}/pipelineJobs/{runtime.run_id}"
    store.write_json(f"{runtime.root_uri}/status.json", {"pipeline": name, "state": status})
    try:
        if status != "SUCCEEDED":
            cancel_training(runtime)
    finally:
        try:
            run = experiment_run(runtime, use_case)
        except NotFound:
            event("experiment_run_not_created", run_id=runtime.run_id)
        else:
            run.log_params({"pipeline_status": status.lower(), "pipeline_job": name})
            run.update_state(terminal[status])
            run.log(pipeline_job=aiplatform.PipelineJob.get(name, project=runtime.project, location=runtime.region))


TASKS = {
    "validate": (validate, 4), "prepare": (prepare, 2), "engineer": (engineer, 3),
    "fit": (fit, 3), "train": (train, 3), "evaluate": (evaluate, 4), "quality-gate": (quality_gate, 4),
    "register": (register, 5), "deploy": (deploy, 3), "finalize": (finalize, 2),
}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("runtime")
    parser.add_argument("inputs", nargs="*")
    args = parser.parse_args()
    task, count = TASKS[args.task]
    if len(args.inputs) != count:
        parser.error(f"{args.task} expects {count} task arguments")
    runtime = Runtime.model_validate_json(args.runtime)
    event("task_started", task=args.task, run_id=runtime.run_id)
    try:
        task(runtime, GcsStore(runtime.project), *args.inputs)
    except Exception:
        logging.getLogger("ml_autopilot").exception(canonical_json({
            "severity": "ERROR", "event": "task_failed", "task": args.task, "run_id": runtime.run_id,
        }).decode())
        raise
    event("task_completed", task=args.task, run_id=runtime.run_id)


if __name__ == "__main__":
    main()
