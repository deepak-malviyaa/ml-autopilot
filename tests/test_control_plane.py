from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from ml_autopilot import control_plane

CONTRACT = Path(__file__).resolve().parents[1] / "examples/churn/autopilot_churn.yaml"
AS_OF = date(2025, 7, 7)


def test_draft_shows_exact_override_without_changing_contract():
    before = CONTRACT.read_bytes()
    plan = control_plane.plan_weekly_scoring(CONTRACT, AS_OF, 80)
    assert plan["config_diff"] == {"intent.max_outreach_contacts": {"before": 100, "after": 80}}
    assert plan["effective_contract"]["intent"]["max_outreach_contacts"] == 80
    assert plan["status"] == "draft"
    assert plan["approval_required"] is True
    assert plan["estimated_total_cost_usd"] is None
    assert plan["plan_sha256"] == control_plane.plan_weekly_scoring(CONTRACT, AS_OF, 80)["plan_sha256"]
    assert plan["plan_sha256"] != control_plane.plan_weekly_scoring(CONTRACT, AS_OF, 81)["plan_sha256"]
    assert CONTRACT.read_bytes() == before


def test_policy_rejects_outreach_budget_and_dataset_overrides():
    source = control_plane.load_contract(CONTRACT)
    invalid = source.model_dump()
    invalid["intent"]["max_run_budget_usd"] = 500.01
    with pytest.raises(ValidationError, match="max_run_budget_usd"):
        control_plane.ScoringContract.model_validate(invalid)
    invalid = source.model_dump()
    invalid["gcp_bindings"]["scoring_output_table"] = "some_other_dataset.churn_scores"
    with pytest.raises(ValidationError, match="outside the allowlist"):
        control_plane.ScoringContract.model_validate(invalid)
    with pytest.raises(ValidationError, match="max_outreach_contacts"):
        control_plane.plan_weekly_scoring(CONTRACT, AS_OF, 150, preflight=True)


def test_feature_sql_cannot_read_outside_the_contract_directory(tmp_path):
    path = tmp_path / "contracts" / "contract.yaml"
    path.parent.mkdir()
    (tmp_path / "unreviewed.sql").write_text("SELECT * FROM __EVENT_TABLE__")
    bindings = control_plane.load_contract(CONTRACT).gcp_bindings.model_copy(
        update={"feature_sql_path": "../unreviewed.sql"}
    )
    with pytest.raises(ValueError, match="within the contract directory"):
        control_plane.feature_query(path, bindings)


def test_cloud_preflight_only_dry_runs_sql_and_pins_numeric_model_version(monkeypatch):
    bq = Mock()
    bq.query.return_value = SimpleNamespace(
        statement_type="SELECT",
        total_bytes_processed=4321,
        referenced_tables=[
            SimpleNamespace(project="your-gcp-project", dataset_id="churn_pilot", table_id="raw_subscription_events")
        ],
    )
    registry = Mock()
    registry.get_model.return_value = SimpleNamespace(version_id="4")
    monkeypatch.setattr(control_plane.bigquery, "Client", Mock(return_value=bq))
    monkeypatch.setattr(control_plane.vertex, "ModelServiceClient", Mock(return_value=registry))

    plan = control_plane.plan_weekly_scoring(CONTRACT, AS_OF, 80, preflight=True)
    request = bq.query.call_args
    assert request.kwargs["job_config"].dry_run is True
    assert request.kwargs["job_config"].query_parameters[0].value == AS_OF
    assert "your-gcp-project.churn_pilot.raw_subscription_events" in request.args[0]
    assert plan["model_version"].endswith("/models/churn_classifier@4")
    registry.get_model.assert_called_once_with(name=plan["model_alias"], timeout=30)
    assert plan["estimated_feature_bytes"] == 4321
    assert plan["status"] == "preflight_checked"


def test_non_select_preflight_does_not_resolve_model(monkeypatch):
    bq = Mock()
    bq.query.return_value = SimpleNamespace(statement_type="CREATE_TABLE", total_bytes_processed=10)
    registry = Mock()
    monkeypatch.setattr(control_plane.bigquery, "Client", Mock(return_value=bq))
    monkeypatch.setattr(control_plane.vertex, "ModelServiceClient", registry)
    with pytest.raises(ValueError, match="single SELECT"):
        control_plane.plan_weekly_scoring(CONTRACT, AS_OF, preflight=True)
    registry.assert_not_called()
