"""A common trainer interface for the Phase 1 tabular algorithms."""

from typing import Any, Protocol

import numpy as np
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from ml_autopilot.config import Metadata


class Trainer(Protocol):
    def fit(self, features: Any, target: np.ndarray) -> Any: ...
    def predict(self, features: Any) -> np.ndarray: ...


class Classifier(Trainer, Protocol):
    classes_: np.ndarray

    def predict_proba(self, features: Any) -> np.ndarray: ...


def model_matrix(algorithm: str, features: Any) -> Any:
    if algorithm == "xgboost" and sparse.issparse(features):
        # XGBoost treats absent sparse entries as missing, while encoded zeros are values.
        if features.shape[0] * features.shape[1] > 16_000_000:
            raise ValueError("XGBoost feature matrix is too large. Reduce rows or encoded categories.")
        return features.astype(np.float32).toarray()
    return features


def make_trainer(metadata: Metadata) -> Trainer:
    training = metadata.training
    parameters = training.hyperparameters.model_dump()
    seed = metadata.validation.seed
    threads = metadata.compute.threads
    classification = metadata.problem_type == "classification"
    if training.algorithm == "logistic_regression":
        return LogisticRegression(C=parameters["c"], max_iter=parameters["max_iter"], random_state=seed)
    if training.algorithm == "random_forest":
        family = RandomForestClassifier if classification else RandomForestRegressor
        return family(**parameters, random_state=seed, n_jobs=threads)
    if training.algorithm == "xgboost":
        from xgboost import XGBClassifier, XGBRegressor

        family = XGBClassifier if classification else XGBRegressor
        return family(**parameters, tree_method="hist", random_state=seed, n_jobs=threads)
    raise ValueError(f"Unsupported algorithm: {training.algorithm}")


def fit_model(metadata: Metadata, features: Any, target: np.ndarray) -> Trainer:
    model = make_trainer(metadata)
    # Bound native BLAS/OpenMP pools as well as estimator worker counts.
    with threadpool_limits(limits=metadata.compute.threads):
        model.fit(model_matrix(metadata.training.algorithm, features), target)
    return model
