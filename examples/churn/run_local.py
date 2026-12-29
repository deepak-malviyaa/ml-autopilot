"""Run a subscription churn pilot locally with synthetic customer records."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from ml_autopilot.config import load_metadata
from ml_autopilot.evaluation import gate, score
from ml_autopilot.model import ModelBundle
from ml_autopilot.preparation import FeatureSchema, fit_features, split_rows
from ml_autopilot.scoring import load_ranking_config, rank_records
from ml_autopilot.training import fit_model


def synthetic_customers(size: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    engagement = rng.normal(-1.5, 1.0, size)
    daily_login_probability = 1 / (1 + np.exp(-engagement))
    logins_by_day = rng.random((size, 30)) < daily_login_probability[:, None]
    logins = logins_by_day.sum(axis=1)
    days_inactive = np.where(logins > 0, logins_by_day[:, ::-1].argmax(axis=1), 30)
    tickets = rng.poisson(0.9, size)
    plans = rng.choice(["basic", "standard", "premium"], size, p=[0.45, 0.35, 0.20])

    # Features describe the previous month. This outcome describes the next month.
    risk = -2.8 + 0.20 * days_inactive + 1.15 * tickets + 0.60 * (plans == "basic") - 0.06 * logins
    cancellation_probability = 1 / (1 + np.exp(-risk))
    return pd.DataFrame({
        "logins_last_30d": logins,
        "days_since_last_login": days_inactive,
        "support_tickets_last_30d": tickets,
        "plan_type": plans,
        "cancelled_next_30d": np.where(rng.random(size) < cancellation_probability, "yes", "no"),
    })


def main() -> None:
    metadata = load_metadata(Path(__file__).with_name("metadata.yaml"))
    ranking = load_ranking_config(Path(__file__).with_name("scoring.yaml"))
    customers = synthetic_customers(metadata.source.max_rows, metadata.validation.seed)
    splits = split_rows(customers, metadata)
    schema = FeatureSchema(tuple(metadata.features.numeric or []), tuple(metadata.features.categorical or []))
    train = splits["train"]
    prepared = fit_features(train, schema, metadata)
    model = fit_model(metadata, prepared.transform(train), prepared.target(train[metadata.target]))

    validation = splits["validation"]
    validation_scores = score(
        metadata, model, prepared.transform(validation), prepared.target(validation[metadata.target]),
    )
    test = splits["test"]
    test_scores = score(metadata, model, prepared.transform(test), prepared.target(test[metadata.target]))
    inactivity_predictions = np.where(test["days_since_last_login"] >= 14, "yes", "no")
    inactivity_f1 = f1_score(
        test[metadata.target], inactivity_predictions, pos_label=prepared.labels[-1], zero_division=0,
    )
    decision = gate(metadata, validation_scores)
    weekly_list = []
    if decision["passed"]:
        current = synthetic_customers(size=500, seed=metadata.validation.seed + 1)
        current = current.drop(columns=[metadata.target])
        current.insert(0, "customer_id", [f"demo-{i:04}" for i in range(len(current))])
        weekly_list = rank_records(
            ModelBundle(prepared, model, metadata.training.algorithm),
            current,
            ranking,
        ).to_dict(orient="records")
    print(json.dumps({
        "use_case": metadata.use_case,
        "data": "synthetic",
        "rows": {name: len(split) for name, split in splits.items()},
        "validation_gate": decision,
        "test_metrics": test_scores,
        "test_f1_for_14_day_inactivity_rule": float(inactivity_f1),
        "weekly_list_size": len(weekly_list),
        "weekly_list_preview": weekly_list[:5],
    }, indent=2))


if __name__ == "__main__":
    main()
