"""Vertex resource validation, Custom Jobs, experiments, registry and deployment."""

import time
from urllib.parse import quote

import google.auth
from google.api_core.exceptions import AlreadyExists, FailedPrecondition, NotFound
from google.auth.transport.requests import AuthorizedSession
from google.cloud import aiplatform, aiplatform_v1 as vertex

from ml_autopilot.artifacts import GcsStore, canonical_json, event
from ml_autopilot.config import Metadata, Runtime

TERMINAL_JOBS = {
    vertex.JobState.JOB_STATE_SUCCEEDED,
    vertex.JobState.JOB_STATE_FAILED,
    vertex.JobState.JOB_STATE_CANCELLED,
    vertex.JobState.JOB_STATE_EXPIRED,
    vertex.JobState.JOB_STATE_PARTIALLY_SUCCEEDED,
}


def options(runtime: Runtime) -> dict[str, str]:
    return {"api_endpoint": f"{runtime.region}-aiplatform.googleapis.com"}


def endpoint_name(runtime: Runtime, metadata: Metadata) -> str | None:
    if not metadata.deployment.enabled:
        return None
    if not runtime.allow_deploy:
        raise ValueError("Deployment enabled in metadata requires --allow-deploy at submission")
    name = metadata.deployment.endpoint
    if not name or not name.startswith(f"{runtime.parent}/endpoints/"):
        raise ValueError("Endpoint must use the configured project ID and Vertex region")
    return name


def check_resources(runtime: Runtime, metadata: Metadata, store: GcsStore) -> None:
    endpoint = endpoint_name(runtime, metadata)
    api = vertex.PipelineServiceClient(client_options=options(runtime))
    api.get_location(name=runtime.parent, timeout=30)
    bucket = store.client.get_bucket(runtime.bucket)
    if (bucket.location or "").lower() != runtime.region:
        raise ValueError("The artifacts bucket must be in the configured Vertex region")
    if endpoint:
        resource = vertex.EndpointServiceClient(client_options=options(runtime)).get_endpoint(name=endpoint)
        if resource.deployed_models:
            raise ValueError("Deployment requires an empty endpoint reserved for this run")


def check_image(runtime: Runtime) -> None:
    host, project, repository, image = runtime.image.split("/", 3)
    resource = f"projects/{project}/locations/{runtime.region}/repositories/{repository}"
    credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    with AuthorizedSession(credentials) as session:
        url = f"https://artifactregistry.googleapis.com/v1/{resource}/dockerImages/{quote(image, safe='')}"
        response = session.get(url, timeout=30)
        if not response.ok:
            raise RuntimeError(f"Artifact Registry could not verify {host}/{project}/{repository} image "
                               f"digest (HTTP {response.status_code})")


def experiment_run(runtime: Runtime, use_case: str, *, create: bool = False) -> aiplatform.ExperimentRun:
    args = {"project": runtime.project, "location": runtime.region, "experiment": use_case}
    if create:
        aiplatform.init(**args, experiment_tensorboard=False)
    try:
        return aiplatform.ExperimentRun(runtime.run_id, **args)
    except NotFound:
        if not create:
            raise
    return aiplatform.ExperimentRun.create(runtime.run_id, **args)


def run_labels(runtime: Runtime) -> dict[str, str]:
    return {"application": "ml-autopilot", "autopilot_run": runtime.run_id}


def custom_jobs(client: vertex.JobServiceClient, runtime: Runtime) -> list[vertex.CustomJob]:
    return list(client.list_custom_jobs(
        parent=runtime.parent,
        filter=f'labels.application="ml-autopilot" AND labels.autopilot_run="{runtime.run_id}"',
        timeout=30,
    ))


def training_job_spec(runtime: Runtime, metadata: Metadata, args: list[str]) -> vertex.CustomJob:
    return vertex.CustomJob(
        display_name=f"{runtime.run_id}-train",
        labels=run_labels(runtime),
        job_spec=vertex.CustomJobSpec(
            service_account=runtime.service_account,
            scheduling={
                "timeout": {"seconds": metadata.compute.timeout_seconds},
                "restart_job_on_worker_restart": False,
                "disable_retries": True,
            },
            worker_pool_specs=[{
                "machine_spec": {"machine_type": metadata.compute.machine_type},
                "replica_count": 1,
                "container_spec": {
                    "image_uri": runtime.image,
                    "command": ["python", "-m", "ml_autopilot.tasks", "fit"],
                    "args": args,
                },
            }],
        ),
    )


def _cancel(client: vertex.JobServiceClient, job: vertex.CustomJob) -> None:
    if job.state in TERMINAL_JOBS or job.state == vertex.JobState.JOB_STATE_CANCELLING:
        return
    try:
        client.cancel_custom_job(name=job.name, timeout=30)
        event("training_cancel_requested", job=job.name)
    except FailedPrecondition:
        refreshed = client.get_custom_job(name=job.name, timeout=30)
        if refreshed.state not in TERMINAL_JOBS and refreshed.state != vertex.JobState.JOB_STATE_CANCELLING:
            raise


def cancel_training(runtime: Runtime) -> None:
    client = vertex.JobServiceClient(client_options=options(runtime))
    for job in custom_jobs(client, runtime):
        _cancel(client, job)


def train_on_vertex(runtime: Runtime, metadata: Metadata, worker_args: list[str]) -> str:
    client = vertex.JobServiceClient(client_options=options(runtime))
    jobs = custom_jobs(client, runtime)
    if len(jobs) > 1:
        raise RuntimeError("Multiple training jobs already exist for this pipeline run")
    if jobs:
        job = jobs[0]
        container = job.job_spec.worker_pool_specs[0].container_spec
        if list(container.args) != worker_args:
            raise RuntimeError("Existing training job points to different pipeline artifacts")
        if container.image_uri != runtime.image:
            raise RuntimeError("Existing training job uses a different image")
    else:
        job = client.create_custom_job(
            parent=runtime.parent, custom_job=training_job_spec(runtime, metadata, worker_args),
            retry=None, timeout=60,
        )
    event("training_job_attached", job=job.name, run_id=runtime.run_id)
    # The provider enforces training duration. This wait also bounds time spent queuing.
    deadline = time.monotonic() + metadata.compute.timeout_seconds + 900
    while job.state not in TERMINAL_JOBS and time.monotonic() < deadline:
        time.sleep(15)
        job = client.get_custom_job(name=job.name, timeout=30)
    if job.state not in TERMINAL_JOBS:
        _cancel(client, job)
        raise TimeoutError(f"Training job exceeded its bounded wait: {job.name}")
    if job.state != vertex.JobState.JOB_STATE_SUCCEEDED:
        raise RuntimeError(f"Training job {job.name} ended {job.state.name}: {job.error.message}")
    return job.name


def register_model(runtime: Runtime, metadata: Metadata, model_uri: str, dataset_version: str) -> str:
    args = {"project": runtime.project, "location": runtime.region}
    model_id = f"ml-{runtime.run_id}"
    name = f"{runtime.parent}/models/{model_id}"
    try:
        model = aiplatform.Model(name, **args)
    except NotFound:
        try:
            model = aiplatform.Model.upload(
                display_name=f"{metadata.use_case}-{runtime.run_id}",
                model_id=model_id,
                artifact_uri=model_uri,
                serving_container_image_uri=runtime.image,
                serving_container_command=["python", "-m", "ml_autopilot.serving"],
                serving_container_health_route="/health",
                serving_container_predict_route="/predict",
                serving_container_ports=[8080],
                serving_container_environment_variables={"GOOGLE_CLOUD_PROJECT": runtime.project},
                labels={**run_labels(runtime), "dataset-version": dataset_version[:32]},
                **args,
            )
        except AlreadyExists:
            model = aiplatform.Model(name, **args)
    if model.gca_resource.artifact_uri.rstrip("/") != model_uri.rstrip("/"):
        raise ValueError("Registry ID already points to a different artifact")
    return model.versioned_resource_name


def _active_deployment(endpoint: vertex.Endpoint, model_ref: str) -> dict[str, str] | None:
    if not endpoint.deployed_models:
        return None
    deployed = endpoint.deployed_models[0]
    actual_id, _, actual_version = deployed.model.rsplit("/", 1)[-1].partition("@")
    model_id, _, version = model_ref.partition("@")
    version_matches = not version or version == (deployed.model_version_id or actual_version)
    if len(endpoint.deployed_models) != 1 or actual_id != model_id or not version_matches:
        raise ValueError("Endpoint already serves a different model")
    return {"endpoint": endpoint.name, "deployed_model_id": deployed.id}


def deploy_model(runtime: Runtime, metadata: Metadata, model_name: str, store: GcsStore) -> dict[str, str]:
    name = endpoint_name(runtime, metadata)
    if not name:
        raise ValueError("Deployment is disabled")
    client = vertex.EndpointServiceClient(client_options=options(runtime))
    model_ref = model_name.rsplit("/", 1)[-1]
    if active := _active_deployment(client.get_endpoint(name=name), model_ref):
        return active
    lock_id = name.rsplit("/", 1)[-1]
    lock = store.blob(f"gs://{runtime.bucket}/ml-autopilot/endpoint-locks/{lock_id}.json")
    lock.upload_from_string(
        canonical_json({"run_id": runtime.run_id, "endpoint": name, "model": model_name}),
        content_type="application/json", if_generation_match=0,
    )
    # Re-read under the lock in case another workflow deployed between the first read and lock acquisition.
    endpoint = client.get_endpoint(name=name)
    try:
        active = _active_deployment(endpoint, model_ref)
    except ValueError:
        lock.delete(if_generation_match=lock.generation)
        raise
    if active:
        lock.delete(if_generation_match=lock.generation)
        return active
    # Leave the lock on an ambiguous failure for operator reconciliation.
    reply = client.deploy_model(
        endpoint=name,
        deployed_model=vertex.DeployedModel(
            model=model_name,
            display_name=runtime.run_id,
            dedicated_resources={
                "machine_spec": {"machine_type": metadata.deployment.machine_type},
                "min_replica_count": 1,
                "max_replica_count": metadata.deployment.max_replicas,
            },
        ),
        traffic_split={"0": 100},
        retry=None,
        timeout=60,
    ).result(timeout=3600)
    lock.delete(if_generation_match=lock.generation)
    return {"endpoint": endpoint.name, "deployed_model_id": reply.deployed_model.id}
