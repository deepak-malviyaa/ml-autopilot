"""Cloud Shell entry points. Only submit can launch the training pipeline."""

import argparse
import json
import logging
import os
import re
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from google.api_core.exceptions import AlreadyExists, GoogleAPICallError, NotFound
from google.auth.exceptions import GoogleAuthError
from google.cloud import aiplatform, bigquery
from pydantic import TypeAdapter
from yaml import YAMLError

from ml_autopilot.artifacts import GcsStore, canonical_json, digest, event
from ml_autopilot.bigquery_source import estimate_bytes, extract_rows, inspect_table, profile
from ml_autopilot.config import IMAGE_PATTERN, Metadata, Project, Runtime, Slug, load_metadata
from ml_autopilot.control_plane import plan_weekly_scoring
from ml_autopilot.pipeline import compile_pipeline
from ml_autopilot.tasks import finalize
from ml_autopilot.vertex import check_image, check_resources, endpoint_name, run_labels


def _settings(parser: argparse.ArgumentParser, *names: str) -> None:
    for name in names:
        default = os.getenv(f"AUTOPILOT_{name.upper().replace('-', '_')}")
        parser.add_argument(f"--{name}", default=default, required=default is None)


def _show(value: dict) -> None:
    print(json.dumps(value, indent=2, allow_nan=False))


def _discover(metadata: Metadata, project: str, with_profile: bool) -> None:
    client = bigquery.Client(project=TypeAdapter(Project).validate_python(project))
    plan = inspect_table(client, metadata)
    result = plan.describe()
    if with_profile:
        extracted = extract_rows(client, plan, metadata)
        result.update(scan=extracted.scan, profile=profile(extracted.frame, plan, metadata.problem_type))
    else:
        result["estimated_bytes"] = estimate_bytes(client, plan, metadata)
    _show(result)


def _preflight(runtime: Runtime, metadata: Metadata, store: GcsStore) -> dict:
    check_resources(runtime, metadata, store)
    check_image(runtime)
    client = bigquery.Client(project=runtime.project)
    plan = inspect_table(client, metadata)
    return {**plan.describe(), "estimated_bytes": estimate_bytes(client, plan, metadata)}


def _submit(runtime: Runtime, metadata: Metadata, store: GcsStore, wait: bool) -> None:
    endpoint_name(runtime, metadata)
    name = f"{runtime.parent}/pipelineJobs/{runtime.run_id}"
    event("pipeline_submission_requested", run_id=runtime.run_id, pipeline=name)
    data = canonical_json(metadata.model_dump(mode="json"))
    config_sha = digest(data)
    reservation = canonical_json({
        "runtime": runtime.model_dump(mode="json"), "config_sha256": config_sha, "use_case": metadata.use_case,
    })
    reservation_uri = f"{runtime.root_uri}/submission.json"
    try:
        job = aiplatform.PipelineJob.get(name, project=runtime.project, location=runtime.region)
    except NotFound:
        _preflight(runtime, metadata, store)
        store.write_once(reservation_uri, reservation)
        store.write_once(f"{runtime.root_uri}/config.json", data)
        with TemporaryDirectory(prefix="ml-autopilot-") as work:
            template = Path(work) / "pipeline.yaml"
            compile_pipeline(runtime.image, template)
            job = aiplatform.PipelineJob(
                display_name=f"{metadata.use_case}-{runtime.run_id}",
                job_id=runtime.run_id,
                template_path=str(template),
                project=runtime.project,
                location=runtime.region,
                pipeline_root=f"{runtime.root_uri}/pipeline",
                parameter_values={
                    "runtime": runtime.model_dump_json(), "config_sha": config_sha, "use_case": metadata.use_case,
                },
                enable_caching=False,
                labels=run_labels(runtime),
            )
            try:
                job.submit(
                    service_account=runtime.service_account,
                    create_request_timeout=90,
                    enable_preflight_validations=True,
                )
            except AlreadyExists:
                job = aiplatform.PipelineJob.get(name, project=runtime.project, location=runtime.region)
    labels = job.gca_resource.labels
    if (store.read_bytes(reservation_uri) != reservation or
            any(labels.get(key) != value for key, value in run_labels(runtime).items())):
        raise ValueError("Pipeline ID already exists for a different submission")
    _show({"pipeline": job.resource_name, "artifacts": runtime.root_uri, "run_id": runtime.run_id})
    if wait:
        job.wait()


def _reconcile(project: str, region: str, bucket: str, run_id: str) -> None:
    store = GcsStore(project)
    # Validate run ID before using it as part of a Cloud Storage path.
    TypeAdapter(Slug).validate_python(run_id)
    payload = store.read_json(f"gs://{bucket}/ml-autopilot/{run_id}/submission.json")
    runtime = Runtime.model_validate(payload["runtime"])
    if (runtime.project, runtime.region, runtime.bucket, runtime.run_id) != (project, region, bucket, run_id):
        raise ValueError("Submission manifest does not match requested resources")
    job = aiplatform.PipelineJob.get(
        f"{runtime.parent}/pipelineJobs/{run_id}", project=project, location=region,
    )
    finalize(runtime, store, payload["use_case"], json.dumps({"state": job.state.name}))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ml-autopilot", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate", help="Validate a metadata file locally").add_argument("metadata", type=Path)
    discover = commands.add_parser("discover", help="Inspect schema and estimate bytes")
    discover.add_argument("metadata", type=Path)
    _settings(discover, "project")
    discover.add_argument("--profile", action="store_true", help="Execute a byte-capped sample query for distributions")
    scoring_plan = commands.add_parser("scoring-plan", help="Propose a weekly churn scoring run")
    scoring_plan.add_argument("contract", type=Path)
    scoring_plan.add_argument("--as-of", required=True, type=date.fromisoformat)
    scoring_plan.add_argument("--contacts", type=int)
    scoring_plan.add_argument("--preflight", action="store_true", help="Dry-run SQL and resolve the production alias")
    compile_command = commands.add_parser("compile", help="Compile the pipeline locally")
    _settings(compile_command, "image")
    compile_command.add_argument("--output", type=Path, default=Path("pipeline.yaml"))
    for command in ("preflight", "submit"):
        sub = commands.add_parser(command, help="Verify cloud prerequisites" if command == "preflight" else "Launch Vertex")
        sub.add_argument("metadata", type=Path)
        _settings(sub, "project", "region", "bucket", "service-account", "image")
        sub.add_argument("--run-id", default=f"run-{uuid4().hex}")
        sub.add_argument("--allow-deploy", action="store_true")
        if command == "submit":
            sub.add_argument("--wait", action="store_true")
    reconcile = commands.add_parser("reconcile", help="Finalize a terminal run and cancel orphaned training")
    _settings(reconcile, "project", "region", "bucket")
    reconcile.add_argument("--run-id", required=True)
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = _parser()
    args = parser.parse_args()
    try:
        if args.command == "scoring-plan":
            _show(plan_weekly_scoring(args.contract, args.as_of, args.contacts, preflight=args.preflight))
            return
        if args.command == "compile":
            if not re.fullmatch(IMAGE_PATTERN, args.image):
                raise ValueError("Compile requires a regional Artifact Registry image pinned to a digest")
            compile_pipeline(args.image, args.output)
            _show({"template": str(args.output.resolve())})
            return
        if args.command == "reconcile":
            _reconcile(args.project, args.region, args.bucket, args.run_id)
            return
        metadata = load_metadata(args.metadata)
        if args.command == "validate":
            _show({"metadata_version": metadata.version, "use_case": metadata.use_case, "valid": True})
        elif args.command == "discover":
            _discover(metadata, args.project, args.profile)
        else:
            runtime = Runtime.model_validate({
                name: getattr(args, name)
                for name in ("project", "region", "bucket", "service_account", "image", "run_id", "allow_deploy")
            })
            store = GcsStore(runtime.project)
            if args.command == "preflight":
                _show(_preflight(runtime, metadata, store))
            else:
                _submit(runtime, metadata, store, args.wait)
    except (GoogleAPICallError, GoogleAuthError, OSError, RuntimeError, ValueError, YAMLError) as exc:
        parser.exit(1, f"ml-autopilot: {exc}\n")


if __name__ == "__main__":
    main()
