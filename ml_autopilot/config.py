"""Versioned metadata and validated runtime resource identifiers."""

import re
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Column = Annotated[str, StringConstraints(pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,299}$")]
Identifier = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_]{1,128}$")]
Project = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9-]{4,28}[a-z0-9]$")]
Slug = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9-]{0,37}[a-z0-9]$")]
TrainMachine = Literal[
    "n1-standard-4", "n1-standard-8", "n1-standard-16",
    "n2-standard-4", "n2-standard-8", "n2-standard-16",
    "e2-standard-4", "e2-standard-8", "e2-standard-16",
]
PredictMachine = Literal["n1-standard-2", "n1-standard-4", "n1-standard-8"]
Problem = Literal["classification", "regression"]
Metric = Literal["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "mae", "rmse", "r2"]
METRICS = {
    "classification": {"accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"},
    "regression": {"mae", "rmse", "r2"},
}
MINIMIZE = {"mae", "rmse"}
ENDPOINT_PATTERN = r"^projects/([a-z0-9-]+)/locations/([a-z0-9-]+)/endpoints/[0-9]+$"
IMAGE_PATTERN = (
    r"^(?P<region>[a-z0-9-]+)-docker\.pkg\.dev/(?P<project>[a-z0-9-]+)/"
    r"[a-z0-9][a-z0-9._-]*/[a-z0-9][a-z0-9._/-]*@sha256:[a-f0-9]{64}$"
)


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Source(Contract):
    project: Project | None = None
    dataset: Identifier
    table: Identifier
    max_rows: int = Field(default=20_000, ge=20, le=100_000, strict=True)
    max_bytes_billed: int = Field(ge=1, le=1_099_511_627_776, strict=True)
    max_result_mib: int = Field(default=32, ge=1, le=64, strict=True)


class Features(Contract):
    numeric: list[Column] | None = None
    categorical: list[Column] | None = None
    exclude: list[Column] = Field(default_factory=list)

    @model_validator(mode="after")
    def disjoint(self) -> Self:
        names = [*(self.numeric or []), *(self.categorical or []), *self.exclude]
        if len(set(names)) != len(names):
            raise ValueError("feature lists and exclusions must be unique and disjoint")
        if (self.numeric is None) != (self.categorical is None):
            raise ValueError("set both feature lists, or omit both to infer them")
        if self.numeric == [] and self.categorical == []:
            raise ValueError("at least one feature is required")
        return self


class Preprocessing(Contract):
    numeric_imputation: Literal["mean", "median"] = "median"
    categorical_imputation: Literal["most_frequent", "constant"] = "most_frequent"
    scale_numeric: bool = True
    max_categories: int = Field(default=64, ge=2, le=256, strict=True)
    max_feature_missing_fraction: float = Field(default=0.95, ge=0, lt=1)
    missing_target: Literal["error", "drop"] = "error"


class Validation(Contract):
    strategy: Literal["random", "stratified"] = "random"
    validation_fraction: float = Field(default=0.2, gt=0, lt=1)
    test_fraction: float = Field(default=0.2, gt=0, lt=1)
    seed: int = Field(default=42, ge=0, le=2**32 - 1, strict=True)
    min_rows: int = Field(default=50, ge=20, le=100_000, strict=True)

    @model_validator(mode="after")
    def valid_holdouts(self) -> Self:
        if self.validation_fraction + self.test_fraction >= 1:
            raise ValueError("validation and test fractions must leave training rows")
        return self


class LogisticParams(Contract):
    c: float = Field(default=1.0, gt=0)
    max_iter: int = Field(default=500, ge=1, le=10_000, strict=True)


class ForestParams(Contract):
    n_estimators: int = Field(default=100, ge=1, le=1000, strict=True)
    max_depth: int | None = Field(default=12, ge=1, le=64, strict=True)
    min_samples_leaf: int = Field(default=1, ge=1, strict=True)


class XGBoostParams(Contract):
    n_estimators: int = Field(default=100, ge=1, le=1000, strict=True)
    max_depth: int = Field(default=6, ge=1, le=16, strict=True)
    learning_rate: float = Field(default=0.1, gt=0, le=1)
    subsample: float = Field(default=1.0, gt=0, le=1)
    colsample_bytree: float = Field(default=1.0, gt=0, le=1)


class Logistic(Contract):
    algorithm: Literal["logistic_regression"]
    hyperparameters: LogisticParams = Field(default_factory=LogisticParams)


class Forest(Contract):
    algorithm: Literal["random_forest"]
    hyperparameters: ForestParams = Field(default_factory=ForestParams)


class XGBoost(Contract):
    algorithm: Literal["xgboost"]
    hyperparameters: XGBoostParams = Field(default_factory=XGBoostParams)


Training = Annotated[Logistic | Forest | XGBoost, Field(discriminator="algorithm")]


class Evaluation(Contract):
    metrics: list[Metric] = Field(min_length=1)
    gate_metric: Metric
    threshold: float
    positive_label: str | None = Field(default=None, min_length=1, max_length=128)

    @model_validator(mode="after")
    def valid_gate(self) -> Self:
        if len(set(self.metrics)) != len(self.metrics) or self.gate_metric not in self.metrics:
            raise ValueError("metrics must be unique and include gate_metric")
        upper_ok = self.threshold <= 1
        if self.gate_metric in METRICS["classification"] and not 0 <= self.threshold <= 1:
            raise ValueError("classification thresholds must be between 0 and 1")
        if self.gate_metric == "r2" and not upper_ok:
            raise ValueError("R² threshold must be at most 1")
        if self.gate_metric in MINIMIZE and self.threshold < 0:
            raise ValueError("error thresholds must be nonnegative")
        return self


class Compute(Contract):
    machine_type: TrainMachine = "n1-standard-4"
    timeout_seconds: int = Field(default=1800, ge=60, le=14_400, strict=True)
    threads: int = Field(default=2, ge=1, le=16, strict=True)

    @model_validator(mode="after")
    def within_machine(self) -> Self:
        if self.threads > int(self.machine_type.rsplit("-", 1)[1]):
            raise ValueError("threads cannot exceed machine vCPUs")
        return self


class Deployment(Contract):
    enabled: bool = False
    endpoint: Annotated[str, StringConstraints(pattern=ENDPOINT_PATTERN)] | None = None
    machine_type: PredictMachine = "n1-standard-2"
    max_replicas: int = Field(default=1, ge=1, le=3, strict=True)

    @model_validator(mode="after")
    def needs_endpoint(self) -> Self:
        if self.enabled and not self.endpoint:
            raise ValueError("enabled deployment requires an existing endpoint resource name")
        return self


class Metadata(Contract):
    version: Literal[1]
    use_case: Slug
    business_objective: str = Field(min_length=1, max_length=500)
    source: Source
    target: Column
    problem_type: Problem
    features: Features = Field(default_factory=Features)
    preprocessing: Preprocessing = Field(default_factory=Preprocessing)
    validation: Validation = Field(default_factory=Validation)
    training: Training
    evaluation: Evaluation
    compute: Compute = Field(default_factory=Compute)
    deployment: Deployment = Field(default_factory=Deployment)

    @model_validator(mode="after")
    def compatible_fields(self) -> Self:
        if self.target in [*(self.features.numeric or []), *(self.features.categorical or []),
                           *self.features.exclude]:
            raise ValueError("target must not appear in feature lists or exclusions")
        if not set(self.evaluation.metrics) <= METRICS[self.problem_type]:
            raise ValueError("evaluation metrics must match problem_type")
        if self.validation.min_rows > self.source.max_rows:
            raise ValueError("min_rows cannot exceed max_rows")
        if self.problem_type == "regression":
            if self.training.algorithm == "logistic_regression":
                raise ValueError("logistic_regression requires classification")
            if self.validation.strategy == "stratified" or self.evaluation.positive_label is not None:
                raise ValueError("stratification and positive_label require classification")
        return self


class Runtime(Contract):
    project: Project
    region: Annotated[str, StringConstraints(pattern=r"^[a-z]+(?:-[a-z0-9]+)+[0-9]$")]
    bucket: Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]$")]
    service_account: Annotated[str, StringConstraints(
        pattern=r"^[a-z0-9-]+@[a-z0-9-]+\.iam\.gserviceaccount\.com$"
    )]
    image: str
    run_id: Slug
    allow_deploy: bool = False

    @model_validator(mode="after")
    def regional_image(self) -> Self:
        match = re.fullmatch(IMAGE_PATTERN, self.image)
        if not match or match["region"] != self.region or match["project"] != self.project:
            raise ValueError("image must use a digest in same-project, same-region Artifact Registry")
        return self

    @property
    def code_version(self) -> str:
        return self.image.split("@", 1)[1]

    @property
    def root_uri(self) -> str:
        return f"gs://{self.bucket}/ml-autopilot/{self.run_id}"

    @property
    def parent(self) -> str:
        return f"projects/{self.project}/locations/{self.region}"


def load_metadata(path: Path) -> Metadata:
    with path.open(encoding="utf-8") as stream:
        return Metadata.model_validate(yaml.safe_load(stream))
