"""Split tabular data and fit a reusable feature/label transformation."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml_autopilot.config import Metadata

SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class FeatureSchema:
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]

    @property
    def names(self) -> tuple[str, ...]:
        return self.numeric + self.categorical

    def normalize(self, frame: pd.DataFrame) -> pd.DataFrame:
        if missing := set(self.names) - set(frame.columns):
            raise ValueError(f"Required features are missing: {', '.join(sorted(missing))}")
        columns = {name: pd.to_numeric(frame[name]).astype(float) for name in self.numeric}
        for name in self.categorical:
            # Prefix observed values so the imputer's constant is reserved for missing data.
            columns[name] = frame[name].map(lambda item: f"value:{item}" if pd.notna(item) else np.nan).astype(object)
        return pd.DataFrame(columns, index=frame.index)


@dataclass(frozen=True)
class PreparedFeatures:
    schema: FeatureSchema
    transformer: ColumnTransformer
    labels: tuple[str, ...]

    def transform(self, frame: pd.DataFrame) -> Any:
        return self.transformer.transform(self.schema.normalize(frame))

    def target(self, series: pd.Series) -> np.ndarray:
        if not self.labels:
            return series.to_numpy(dtype=float)
        encoded = series.map({label: index for index, label in enumerate(self.labels)})
        if encoded.isna().any():
            raise ValueError("Found a target class absent from training")
        return encoded.to_numpy(dtype=int)


def split_rows(frame: pd.DataFrame, metadata: Metadata) -> dict[str, pd.DataFrame]:
    target = metadata.target
    if frame[target].isna().any():
        if metadata.preprocessing.missing_target == "error":
            raise ValueError("Target contains missing values")
        frame = frame.dropna(subset=[target])
    cfg = metadata.validation
    if len(frame) < cfg.min_rows:
        raise ValueError(f"At least {cfg.min_rows} usable rows are required")
    classification = metadata.problem_type == "classification"
    classes = set(frame[target]) if classification else set()
    if classification and not 2 <= len(classes) <= 50:
        raise ValueError("Classification requires between 2 and 50 observed classes")
    if metadata.evaluation.positive_label is not None:
        if len(classes) != 2 or metadata.evaluation.positive_label not in classes:
            raise ValueError("positive_label must match one of the two observed binary labels")
    stratified = cfg.strategy == "stratified"
    try:
        remain, test = train_test_split(
            frame, test_size=cfg.test_fraction, random_state=cfg.seed,
            stratify=frame[target] if stratified else None,
        )
        # Use the realized size of the remaining partition to avoid double rounding.
        validation_size = int(np.ceil(len(frame) * cfg.validation_fraction))
        train, validation = train_test_split(
            remain, test_size=validation_size, random_state=cfg.seed,
            stratify=remain[target] if stratified else None,
        )
    except ValueError as exc:
        raise ValueError(f"Cannot split sample with the configured fractions and strategy: {exc}") from exc
    splits = dict(zip(SPLITS, (train, validation, test)))
    for name, split in splits.items():
        if len(split) < 2:
            raise ValueError(f"{name} split has fewer than two rows")
        if classification and set(split[target]) != classes:
            raise ValueError(f"{name} split lacks one or more classes. Adjust sample size or splitting.")
    return {name: split.reset_index(drop=True) for name, split in splits.items()}


def fit_features(train: pd.DataFrame, schema: FeatureSchema, metadata: Metadata) -> PreparedFeatures:
    cfg = metadata.preprocessing
    features = schema.normalize(train)
    missing = features.isna().mean()
    if invalid := missing[missing > cfg.max_feature_missing_fraction].index.tolist():
        raise ValueError(f"Training feature missingness exceeds the configured limit: {', '.join(invalid)}")
    transformers = []
    if schema.numeric:
        steps = [("impute", SimpleImputer(strategy=cfg.numeric_imputation))]
        if cfg.scale_numeric:
            steps.append(("scale", StandardScaler()))
        transformers.append(("numeric", Pipeline(steps), list(schema.numeric)))
    if schema.categorical:
        categorical = Pipeline([
            ("impute", SimpleImputer(strategy=cfg.categorical_imputation, fill_value="__missing__")),
            ("encode", OneHotEncoder(handle_unknown="ignore", max_categories=cfg.max_categories)),
        ])
        transformers.append(("categorical", categorical, list(schema.categorical)))
    transformer = ColumnTransformer(transformers, sparse_threshold=1.0)
    transformer.fit(features)
    labels = ()
    if metadata.problem_type == "classification":
        labels = tuple(sorted(train[metadata.target].unique()))
        positive = metadata.evaluation.positive_label
        if positive and labels[0] == positive:
            labels = (labels[1], labels[0])
    return PreparedFeatures(schema, transformer, labels)
