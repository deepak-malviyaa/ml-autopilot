"""Build read-only weekly scoring proposals from a reviewed YAML contract."""

from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from google.cloud import aiplatform_v1 as vertex, bigquery
from pydantic import Field, StringConstraints, model_validator

from ml_autopilot.artifacts import canonical_json, digest
from ml_autopilot.config import Contract, Identifier, Project, Slug

Table = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_]+\.[A-Za-z0-9_]+$")]
ContactCount = Annotated[int, Field(ge=1, le=100, strict=True)]
Budget = Annotated[Decimal, Field(gt=0, le=500, max_digits=5, decimal_places=2)]
EVENT_TABLE_TOKEN = "__EVENT_TABLE__"


class UseCase(Contract):
    use_case: Slug
    owner: str = Field(min_length=1, max_length=100)
    environment: Literal["pilot", "prod"]


class Intent(Contract):
    objective: Literal["predict_30d_cancellation"]
    schedule: Literal["weekly_monday"]
    max_outreach_contacts: ContactCount
    max_run_budget_usd: Budget


class Guardrails(Contract):
    hard_cap_contacts: ContactCount
    require_human_approval: Literal[True]
    allow_auto_retrain: Literal[False]
    allowed_bq_datasets: list[Identifier] = Field(min_length=1)
    max_feature_query_bytes: int = Field(ge=1, le=1_099_511_627_776, strict=True)


class Bindings(Contract):
    project_id: Project
    region: Annotated[str, StringConstraints(pattern=r"^[a-z]+(?:-[a-z0-9]+)+[0-9]$")]
    bigquery_location: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9-]+$")]
    feature_sql_path: str = Field(min_length=1)
    raw_events_table: Table
    scoring_input_table: Table
    scoring_output_table: Table
    audit_table: Table
    model_registry_id: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,63}$")]
    model_alias: Literal["prod"]


class ScoringContract(Contract):
    version: Literal[1]
    metadata: UseCase
    intent: Intent
    policy_guardrails: Guardrails
    gcp_bindings: Bindings

    @model_validator(mode="after")
    def respect_policy(self) -> Self:
        policy = self.policy_guardrails
        if self.intent.max_outreach_contacts > policy.hard_cap_contacts:
            raise ValueError("Outreach contact count exceeds the configured cap")
        bindings = self.gcp_bindings
        tables = {
            bindings.raw_events_table, bindings.scoring_input_table,
            bindings.scoring_output_table, bindings.audit_table,
        }
        if len(tables) != 4:
            raise ValueError("Raw, scoring input, scoring output and audit tables must be distinct")
        for table in tables:
            if table.split(".", 1)[0] not in policy.allowed_bq_datasets:
                raise ValueError(f"Dataset for {table} is outside the allowlist")
        return self


def load_contract(path: Path) -> ScoringContract:
    with path.open(encoding="utf-8") as stream:
        return ScoringContract.model_validate(yaml.safe_load(stream))


def feature_query(path: Path, bindings: Bindings) -> str:
    root = path.resolve().parent
    sql_path = (root / bindings.feature_sql_path).resolve()
    if Path(bindings.feature_sql_path).is_absolute() or not sql_path.is_relative_to(root):
        raise ValueError("Feature SQL must be a relative path within the contract directory")
    query = sql_path.read_text(encoding="utf-8")
    if query.count(EVENT_TABLE_TOKEN) != 1:
        raise ValueError(f"Feature SQL must contain exactly one {EVENT_TABLE_TOKEN} token")
    return query.replace(EVENT_TABLE_TOKEN, f"{bindings.project_id}.{bindings.raw_events_table}")


def plan_weekly_scoring(
    path: Path,
    as_of: date,
    requested_contacts: int | None = None,
    *,
    preflight: bool = False,
) -> dict[str, object]:
    contract = load_contract(path)
    snapshot = contract.model_dump(mode="json")
    effective = contract.model_dump()
    if requested_contacts is not None:
        effective["intent"]["max_outreach_contacts"] = requested_contacts
    validated = ScoringContract.model_validate(effective)
    bindings = validated.gcp_bindings
    sql = feature_query(path, bindings)
    model_alias = (
        f"projects/{bindings.project_id}/locations/{bindings.region}/models/"
        f"{bindings.model_registry_id}@{bindings.model_alias}"
    )
    plan: dict[str, object] = {
        "as_of_date": as_of.isoformat(),
        "config_diff": (
            {"intent.max_outreach_contacts": {
                "before": contract.intent.max_outreach_contacts,
                "after": validated.intent.max_outreach_contacts,
            }}
            if validated.intent.max_outreach_contacts != contract.intent.max_outreach_contacts else {}
        ),
        "contract_sha256": digest(canonical_json(snapshot)),
        "effective_contract": validated.model_dump(mode="json"),
        "feature_query_sha256": digest(sql.encode()),
        "model_alias": model_alias,
        "approval_required": True,
        "estimated_total_cost_usd": None,
        "status": "draft",
    }
    if preflight:
        plan.update(read_only_preflight(validated, as_of, sql, model_alias))
    return {**plan, "plan_sha256": digest(canonical_json(plan))}


def read_only_preflight(
    contract: ScoringContract, as_of: date, sql: str, model_alias: str,
) -> dict[str, object]:
    bindings = contract.gcp_bindings
    client = bigquery.Client(project=bindings.project_id)
    query = client.query(
        sql,
        location=bindings.bigquery_location,
        job_config=bigquery.QueryJobConfig(
            dry_run=True,
            use_query_cache=False,
            maximum_bytes_billed=contract.policy_guardrails.max_feature_query_bytes,
            query_parameters=[bigquery.ScalarQueryParameter("as_of_date", "DATE", as_of)],
        ),
    )
    estimate = query.total_bytes_processed
    if query.statement_type != "SELECT" or estimate is None:
        raise ValueError("Preflight requires a single SELECT with a byte estimate")
    expected_source = f"{bindings.project_id}.{bindings.raw_events_table}"
    referenced = {f"{ref.project}.{ref.dataset_id}.{ref.table_id}" for ref in query.referenced_tables or []}
    if referenced != {expected_source}:
        raise ValueError("Feature query must read only the bound raw events table")
    if estimate > contract.policy_guardrails.max_feature_query_bytes:
        raise ValueError("Feature query exceeds the configured byte cap")

    registry = vertex.ModelServiceClient(
        client_options={"api_endpoint": f"{bindings.region}-aiplatform.googleapis.com"},
    )
    model = registry.get_model(name=model_alias, timeout=30)
    if not model.version_id or not model.version_id.isascii() or not model.version_id.isdecimal():
        raise ValueError("Registry alias did not resolve to an exact model version")
    return {
        "estimated_feature_bytes": estimate,
        "model_version": f"{model_alias.rsplit('@', 1)[0]}@{model.version_id}",
        "status": "preflight_checked",
    }
