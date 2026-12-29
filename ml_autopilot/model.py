"""The deployable estimator and its fitted preprocessing."""

from dataclasses import dataclass
from typing import Any, cast

import pandas as pd

from ml_autopilot.bigquery_source import finite_number
from ml_autopilot.preparation import PreparedFeatures
from ml_autopilot.training import Classifier, Trainer, model_matrix

MODEL_FILE = "model.joblib"


@dataclass(frozen=True)
class ModelBundle:
    fitted_features: PreparedFeatures
    estimator: Trainer
    algorithm: str

    def predict(self, instances: list[dict[str, Any]]) -> list[Any]:
        schema = self.fitted_features.schema
        for row in instances:
            if not isinstance(row, dict) or set(row) != set(schema.names):
                raise ValueError("Every instance must be an object with exactly the registered feature names")
            for name in schema.numeric:
                value = row[name]
                if value is not None and type(value) not in (int, float):
                    raise ValueError(f"Expected a number or null for {name}")
                finite_number(value)
            for name in schema.categorical:
                value = row[name]
                if value is not None and not isinstance(value, (str, bool)):
                    raise ValueError(f"Expected a string, boolean or null for {name}")
        frame = pd.DataFrame.from_records(instances)
        features = model_matrix(self.algorithm, self.fitted_features.transform(frame))
        predictions = self.estimator.predict(features)
        labels = self.fitted_features.labels
        if not labels:
            return [float(prediction) for prediction in predictions]
        probabilities = cast(Classifier, self.estimator).predict_proba(features)
        return [
            {
                "label": labels[index],
                "probabilities": dict(zip(labels, map(float, values))),
            }
            for index, values in zip(predictions, probabilities)
        ]
