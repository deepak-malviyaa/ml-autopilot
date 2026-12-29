"""Inspect and extract a bounded, reproducibly ordered BigQuery table sample."""

import hashlib
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import pandas as pd
from google.cloud import bigquery

from ml_autopilot.config import Metadata

NUMERIC = {"FLOAT", "FLOAT64", "INTEGER", "INT64", "NUMERIC", "BIGNUMERIC"}
CATEGORICAL = {"STRING", "BOOLEAN", "BOOL"}
CLASS_TARGET = CATEGORICAL | {"INTEGER", "INT64"}
SAFE_COLUMN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,299}$")


@dataclass(frozen=True)
class TablePlan:
    table_id: str
    location: str
    row_count: int | None
    modified_at: datetime | None
    schema: list[dict[str, Any]]
    numeric: list[str]
    categorical: list[str]
    target: str

    @property
    def columns(self) -> list[str]:
        return [*self.numeric, *self.categorical, self.target]

    def describe(self) -> dict[str, Any]:
        return {
            "table": self.table_id,
            "location": self.location,
            "table_row_count": self.row_count,
            "table_modified_at": self.modified_at.isoformat() if self.modified_at else None,
            "schema": self.schema,
            "numeric_features": self.numeric,
            "categorical_features": self.categorical,
            "target": self.target,
        }


@dataclass(frozen=True)
class Extract:
    frame: pd.DataFrame
    version: str
    scan: dict[str, Any]


def inspect_table(client: bigquery.Client, metadata: Metadata) -> TablePlan:
    source = metadata.source
    dataset_id = f"{source.project or client.project}.{source.dataset}"
    dataset = client.get_dataset(dataset_id)
    table = client.get_table(f"{dataset_id}.{source.table}")
    if table.table_type != "TABLE" or table.external_data_configuration is not None:
        raise ValueError("source must be a native BigQuery table")
    if not dataset.location:
        raise ValueError("BigQuery dataset has no location")
    schema = {field.name: field for field in table.schema}
    config = metadata.features
    requested = [metadata.target, *config.exclude, *(config.numeric or []), *(config.categorical or [])]
    if missing := sorted(set(requested) - schema.keys()):
        raise ValueError(f"Columns absent from source schema: {', '.join(missing)}")

    def compatible(name: str, types: set[str]) -> bool:
        field = schema[name]
        return field.mode != "REPEATED" and field.field_type.upper() in types

    target_types = CLASS_TARGET if metadata.problem_type == "classification" else NUMERIC
    if not compatible(metadata.target, target_types):
        raise ValueError(f"Unsupported {metadata.problem_type} target type or mode")
    if config.numeric is None:
        blocked = {metadata.target, *config.exclude}
        candidates = [name for name in schema if name not in blocked and SAFE_COLUMN.fullmatch(name)]
        numeric = [name for name in candidates if compatible(name, NUMERIC)]
        categorical = [name for name in candidates if compatible(name, CATEGORICAL)]
    else:
        numeric, categorical = config.numeric, config.categorical or []
        for names, types in ((numeric, NUMERIC), (categorical, CATEGORICAL)):
            if incompatible := [name for name in names if not compatible(name, types)]:
                raise ValueError(f"Unsupported feature types or modes: {', '.join(incompatible)}")
    if not 1 <= len(numeric) + len(categorical) <= 100:
        raise ValueError("select between 1 and 100 supported features")
    return TablePlan(
        table_id=f"{dataset_id}.{source.table}",
        location=dataset.location,
        row_count=table.num_rows,
        modified_at=table.modified,
        schema=[field.to_api_repr() for field in schema.values()],
        numeric=numeric,
        categorical=categorical,
        target=metadata.target,
    )


def query_spec(plan: TablePlan, metadata: Metadata, *, dry_run: bool) -> tuple[str, bigquery.QueryJobConfig]:
    # Identifiers come from the validated metadata or the restricted schema names.
    quoted = [f"`{name}`" for name in plan.columns]
    projection = ", ".join(quoted)
    key = f"TO_JSON_STRING(STRUCT({projection}))"
    sql = (
        f"SELECT {projection} FROM `{plan.table_id}` "
        f"ORDER BY FARM_FINGERPRINT({key}), {key} LIMIT @row_limit"
    )
    return sql, bigquery.QueryJobConfig(
        dry_run=dry_run,
        use_legacy_sql=False,
        use_query_cache=False,
        maximum_bytes_billed=metadata.source.max_bytes_billed,
        query_parameters=[bigquery.ScalarQueryParameter("row_limit", "INT64", metadata.source.max_rows)],
    )


def estimate_bytes(client: bigquery.Client, plan: TablePlan, metadata: Metadata) -> int:
    sql, config = query_spec(plan, metadata, dry_run=True)
    job = client.query(sql, job_config=config, location=plan.location)
    estimate = job.total_bytes_processed
    if estimate is None:
        raise ValueError("BigQuery did not provide a dry-run byte estimate")
    if estimate > metadata.source.max_bytes_billed:
        raise ValueError(f"BigQuery dry-run estimate {estimate} exceeds the configured maximum")
    return estimate


def finite_number(value: Any) -> float | None:
    if value is None:
        return None
    result = float(value)
    if not math.isfinite(result) or abs(result) > 3.4028234663852886e38:
        raise ValueError("numerical data must be finite and within float32 range")
    return result


def extract_rows(client: bigquery.Client, plan: TablePlan, metadata: Metadata) -> Extract:
    estimate = estimate_bytes(client, plan, metadata)
    sql, config = query_spec(plan, metadata, dry_run=False)
    job = client.query(sql, job_config=config, location=plan.location)
    numeric = set(plan.numeric)
    if metadata.problem_type == "regression":
        numeric.add(plan.target)
    columns = plan.columns
    rows = []
    sample_hash = hashlib.sha256()
    sample_hash.update(json.dumps(columns).encode())
    bytes_seen = 0
    max_bytes = metadata.source.max_result_mib * 1024**2
    for row in job.result(page_size=256, max_results=metadata.source.max_rows):
        values = [
            finite_number(row[name]) if name in numeric else None if row[name] is None else str(row[name])
            for name in columns
        ]
        encoded = json.dumps(values, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        bytes_seen += len(encoded) + 1
        if bytes_seen > max_bytes:
            raise ValueError("Selected data exceeds max_result_mib. Reduce rows or selected columns.")
        sample_hash.update(encoded)
        sample_hash.update(b"\n")
        rows.append(values)
    return Extract(
        frame=pd.DataFrame.from_records(rows, columns=columns),
        version=sample_hash.hexdigest(),
        scan={
            "job_id": job.job_id,
            "estimated_bytes": estimate,
            "processed_bytes": job.total_bytes_processed,
            "billed_bytes": job.total_bytes_billed,
            "serialized_sample_bytes": bytes_seen,
        },
    )


def profile(frame: pd.DataFrame, plan: TablePlan, problem_type: str) -> dict[str, Any]:
    columns: dict[str, dict[str, Any]] = {}
    numeric = {*plan.numeric}
    if problem_type == "regression":
        numeric.add(plan.target)
    for name in plan.columns:
        present = frame[name].dropna()
        stats: dict[str, Any] = {
            "missing": len(frame) - len(present),
            "missing_fraction": float(frame[name].isna().mean()) if len(frame) else None,
            "distinct": int(present.nunique()),
        }
        if name in numeric and len(present):
            quantiles = present.astype(float).quantile([0, 0.25, 0.5, 0.75, 1])
            stats["quantiles"] = {str(index): float(value) for index, value in quantiles.items()}
            stats["mean"] = float(present.mean())
        elif name not in numeric:
            counts = present.value_counts().head(10)
            stats["top_levels"] = {str(label): int(count) for label, count in counts.items()}
        columns[name] = stats
    result: dict[str, Any] = {"sample_rows": len(frame), "columns": columns}
    if problem_type == "classification":
        counts = frame[plan.target].dropna().value_counts()
        result["class_imbalance"] = {
            "classes": len(counts),
            "minority_fraction": float(counts.min() / counts.sum()) if len(counts) else None,
            "top_class_counts": {str(label): int(count) for label, count in counts.head(50).items()},
        }
    return result
