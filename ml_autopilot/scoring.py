"""Rank records with a trained classifier and a YAML policy."""

from pathlib import Path

import pandas as pd
from pydantic import Field
import yaml

from ml_autopilot.config import Column, Contract
from ml_autopilot.model import ModelBundle


class RankingConfig(Contract):
    id_column: Column
    positive_label: str = Field(min_length=1)
    top_n: int = Field(ge=1, strict=True)


def load_ranking_config(path: Path) -> RankingConfig:
    with path.open(encoding="utf-8") as stream:
        return RankingConfig.model_validate(yaml.safe_load(stream))


def rank_records(model: ModelBundle, records: pd.DataFrame, config: RankingConfig) -> pd.DataFrame:
    if config.positive_label not in model.fitted_features.labels:
        raise ValueError("Scoring label is missing from the model")
    if config.id_column in {"rank", "score"}:
        raise ValueError("ID column must differ from rank and score")
    names = list(model.fitted_features.schema.names)
    if missing := set([config.id_column, *names]) - set(records.columns):
        raise ValueError(f"Missing scoring columns: {', '.join(sorted(missing))}")
    identifiers = records[config.id_column]
    if identifiers.isna().any() or identifiers.duplicated().any():
        raise ValueError("Expected a unique, non-null ID for each record")

    features = records.loc[:, names]
    scores: list[float] = []
    for start in range(0, len(features), 1000):
        rows = features.iloc[start:start + 1000]
        rows = rows.astype(object).where(rows.notna(), None)
        predictions = model.predict(rows.to_dict(orient="records"))
        scores.extend(item["probabilities"][config.positive_label] for item in predictions)
    result = pd.DataFrame({config.id_column: identifiers.to_numpy(), "score": scores})
    result = result.sort_values(["score", config.id_column], ascending=[False, True])
    result = result.head(config.top_n).reset_index(drop=True)
    result.insert(0, "rank", range(1, len(result) + 1))
    return result
