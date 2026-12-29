"""Compile the Vertex pipeline graph with a digest-pinned worker image."""

from pathlib import Path

from kfp import compiler, dsl
from kfp.dsl import Artifact, Dataset, Input, Model, Output, OutputPath


def build_pipeline(image: str):
    def container(task: str, runtime, *args) -> dsl.ContainerSpec:
        return dsl.ContainerSpec(
            image=image,
            command=["python", "-m", "ml_autopilot.tasks"],
            args=[task, runtime, *args],
        )

    @dsl.container_component
    def validate_metadata(
        runtime: str, config_sha: str, use_case: str, config: Output[Artifact], deploy_enabled: OutputPath(bool)
    ):
        return container("validate", runtime, config_sha, use_case, config.uri, deploy_enabled)

    @dsl.container_component
    def prepare_data(runtime: str, config: Input[Artifact], raw: Output[Dataset]):
        return container("prepare", runtime, config.uri, raw.uri)

    @dsl.container_component
    def feature_engineering(
        runtime: str, config: Input[Artifact], raw: Input[Dataset], prepared: Output[Dataset]
    ):
        return container("engineer", runtime, config.uri, raw.uri, prepared.uri)

    @dsl.container_component
    def train_model(runtime: str, config: Input[Artifact], prepared: Input[Dataset], candidate: Output[Model]):
        return container("train", runtime, config.uri, prepared.uri, candidate.uri)

    @dsl.container_component
    def evaluate_model(
        runtime: str, config: Input[Artifact], prepared: Input[Dataset], candidate: Input[Model],
        report: Output[Artifact],
    ):
        return container("evaluate", runtime, config.uri, prepared.uri, candidate.uri, report.uri)

    @dsl.container_component
    def check_quality(
        runtime: str, config: Input[Artifact], report: Input[Artifact],
        decision: Output[Artifact], passed: OutputPath(bool),
    ):
        return container("quality-gate", runtime, config.uri, report.uri, decision.uri, passed)

    @dsl.container_component
    def register_model(
        runtime: str, config: Input[Artifact], prepared: Input[Dataset], candidate: Input[Model],
        decision: Input[Artifact], registered: Output[Model],
    ):
        return container("register", runtime, config.uri, prepared.uri, candidate.uri, decision.uri, registered.uri)

    @dsl.container_component
    def deploy_model(runtime: str, config: Input[Artifact], registered: Input[Model], deployed: Output[Artifact]):
        return container("deploy", runtime, config.uri, registered.uri, deployed.uri)

    @dsl.container_component
    def record_status(runtime: str, use_case: str, status: dsl.PipelineTaskFinalStatus):
        return container("finalize", runtime, use_case, status)

    @dsl.pipeline(name="ml-autopilot-phase-one")
    def workflow(runtime: str, config_sha: str, use_case: str):
        final = record_status(runtime=runtime, use_case=use_case)
        with dsl.ExitHandler(final, name="record-status-and-cleanup"):
            validated = validate_metadata(runtime=runtime, config_sha=config_sha, use_case=use_case)
            config = validated.outputs["config"]
            raw = prepare_data(runtime=runtime, config=config)
            features = feature_engineering(runtime=runtime, config=config, raw=raw.outputs["raw"])
            prepared = features.outputs["prepared"]
            training = train_model(runtime=runtime, config=config, prepared=prepared)
            candidate = training.outputs["candidate"]
            report = evaluate_model(runtime=runtime, config=config, prepared=prepared, candidate=candidate)
            quality = check_quality(runtime=runtime, config=config, report=report.outputs["report"])
            with dsl.If(quality.outputs["passed"] == True, name="model-meets-quality-threshold"):
                registry = register_model(
                    runtime=runtime, config=config, prepared=prepared, candidate=candidate,
                    decision=quality.outputs["decision"],
                )
                with dsl.If(validated.outputs["deploy_enabled"] == True, name="deployment-opted-in"):
                    deploy_model(runtime=runtime, config=config, registered=registry.outputs["registered"])

    return workflow


def compile_pipeline(image: str, output: Path) -> None:
    compiler.Compiler().compile(build_pipeline(image), package_path=str(output))
