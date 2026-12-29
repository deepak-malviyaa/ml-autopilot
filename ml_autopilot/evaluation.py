"""Compute problem-specific metrics and apply the validation-only quality gate."""

from collections.abc import Callable
from typing import Any, cast

import numpy as np
from sklearn import metrics

from ml_autopilot.config import MINIMIZE, Metadata
from ml_autopilot.training import Classifier, Trainer, model_matrix


def _pr_auc(target: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, _ = metrics.precision_recall_curve(target, scores)
    return float(metrics.auc(recall, precision))


def score(
    metadata: Metadata, model: Trainer, features: Any, target: np.ndarray, *, allow_undefined: bool = False
) -> dict[str, float | None]:
    features = model_matrix(metadata.training.algorithm, features)
    predicted = model.predict(features)
    if metadata.problem_type == "regression":
        calculators: dict[str, Callable[[], float]] = {
            "mae": lambda: metrics.mean_absolute_error(target, predicted),
            "rmse": lambda: metrics.root_mean_squared_error(target, predicted),
            "r2": lambda: metrics.r2_score(target, predicted, force_finite=False),
        }
    else:
        classifier = cast(Classifier, model)
        binary = len(classifier.classes_) == 2
        average = "binary" if binary else "macro"
        options = {"average": average, "zero_division": 0}
        rank = {"roc_auc", "pr_auc"}.intersection(metadata.evaluation.metrics)
        probabilities = classifier.predict_proba(features) if rank else None

        def roc_auc() -> float:
            assert probabilities is not None
            if binary:
                return metrics.roc_auc_score(target, probabilities[:, 1])
            return metrics.roc_auc_score(target, probabilities, multi_class="ovr", average="macro")

        def pr_auc() -> float:
            assert probabilities is not None
            if binary:
                return _pr_auc(target, probabilities[:, 1])
            return float(np.mean([
                _pr_auc(target == label, probabilities[:, index])
                for index, label in enumerate(classifier.classes_)
            ]))

        calculators = {
            "accuracy": lambda: metrics.accuracy_score(target, predicted),
            "precision": lambda: metrics.precision_score(target, predicted, **options),
            "recall": lambda: metrics.recall_score(target, predicted, **options),
            "f1": lambda: metrics.f1_score(target, predicted, **options),
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
        }
    result = {name: float(calculators[name]()) for name in metadata.evaluation.metrics}
    undefined = [name for name, value in result.items() if not np.isfinite(value)]
    if undefined and not allow_undefined:
        raise ValueError(f"Undefined metrics on this split: {', '.join(undefined)}")
    return {name: None if name in undefined else value for name, value in result.items()}


def gate(metadata: Metadata, validation_metrics: dict[str, float | None]) -> dict[str, Any]:
    cfg = metadata.evaluation
    value = validation_metrics[cfg.gate_metric]
    if value is None or not np.isfinite(value):
        raise ValueError("Quality gate requires a finite validation metric")
    minimize = cfg.gate_metric in MINIMIZE
    return {
        "metric": cfg.gate_metric,
        "value": value,
        "threshold": cfg.threshold,
        "direction": "minimize" if minimize else "maximize",
        "passed": value <= cfg.threshold if minimize else value >= cfg.threshold,
    }
