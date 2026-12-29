from types import SimpleNamespace

import pandas as pd
import pytest

from ml_autopilot.scoring import load_ranking_config, rank_records


@pytest.mark.parametrize(
    "id_column,label,top_n",
    [("customer_id", "cancelled", 2), ("order_id", "late", 1)],
)
def test_yaml_ranks_different_use_cases(tmp_path, id_column, label, top_n):
    path = tmp_path / "scoring.yaml"
    path.write_text(f"id_column: {id_column}\npositive_label: {label}\ntop_n: {top_n}\n")
    config = load_ranking_config(path)
    model = SimpleNamespace(
        fitted_features=SimpleNamespace(labels=("other", label), schema=SimpleNamespace(names=("signal",))),
        predict=lambda rows: [{"probabilities": {label: row["signal"]}} for row in rows],
    )
    records = pd.DataFrame({id_column: ["B", "C", "A"], "signal": [0.8, 0.1, 0.8]})
    ranked = rank_records(model, records, config)
    assert ranked.columns.tolist() == ["rank", id_column, "score"]
    assert ranked[id_column].tolist() == ["A", "B"][:top_n]
    assert ranked["rank"].tolist() == list(range(1, top_n + 1))
