# Run the churn pilot in Cloud Shell or ADK Web

The runnable pilot goes from synthetic raw events in BigQuery through Vertex training and registration, then to a reviewed scoring plan. The manual scoring step below completes the pilot by loading the approved model artifact, ranking current customers, and writing the list to BigQuery. It runs in Cloud Shell for the small synthetic dataset. Automated approval, Vertex Batch Prediction submission, and the audit writer are still pending.

## 1. Open the project in Cloud Shell

Copy or clone this repository into Cloud Shell and run the commands from its root. Use an approved billing-enabled pilot project. The [GCP setup guide](../../README.md#google-cloud-shell-setup) covers APIs, IAM, the workload service account, regional storage and Artifact Registry. Follow it through **Build and pin the image**. That sets the `AUTOPILOT_PROJECT`, `AUTOPILOT_REGION`, `AUTOPILOT_BUCKET`, `AUTOPILOT_SERVICE_ACCOUNT` and `AUTOPILOT_IMAGE` environment variables the training CLI needs.

In your activated Python virtual environment, install the agent and CLI:

~~~bash
python -m pip install -e '.[agent]'
~~~

## 2. Create raw events and feature tables

In BigQuery, use a dedicated practice dataset. Open [churn_pilot.sql](sql/churn_pilot.sql), replace every `YOUR_PROJECT.YOUR_DATASET` with your project and dataset, and run it yourself in the BigQuery SQL editor. It creates synthetic raw events, then derives two tables. It refreshes the derived tables when rerun.

- `features_subscription_churn_training` has 1,200 historical customers and the 30-day cancellation label.
- `features_subscription_churn_current` has 500 scoring customers. Later, scoring preflight and the manual scoring command use the separate weekly SQL against the **raw events** for the chosen cutoff.

## 3. Train and register a candidate

~~~bash
cp examples/churn/metadata.yaml examples/churn/metadata.pilot.yaml
~~~

Edit `metadata.pilot.yaml`. Set `source.project` and `source.dataset` to your BigQuery project and practice dataset, and set `source.table` to `features_subscription_churn_training`. Keep the target `cancelled_next_30d` and keep deployment disabled.

~~~bash
ml-autopilot validate examples/churn/metadata.pilot.yaml
ml-autopilot discover examples/churn/metadata.pilot.yaml
ml-autopilot preflight examples/churn/metadata.pilot.yaml
~~~

Once you have approval for a billable training run, submit it yourself:

~~~bash
RUN_ID="run-$(date -u +%Y%m%d%H%M%S)"
ml-autopilot submit examples/churn/metadata.pilot.yaml --run-id "$RUN_ID" --wait
printf 'Expected registry model ID if the gate passed: ml-%s\n' "$RUN_ID"
~~~

Open the run in **Vertex AI Pipelines** to review the evaluation and quality decision. If registration was skipped, review the gate result before proceeding. If the gate passed and you approve the candidate for the pilot, open that model in **Model Registry** and add the alias `prod` to the exact version you reviewed. Record the model ID, including the `ml-` prefix. [Google Cloud model version aliases](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/model-registry/model-alias#add_an_alias_to_a_model_version)

## 4. Preflight a scoring plan with CLI or ADK

~~~bash
cp examples/churn/autopilot_churn.yaml examples/churn/autopilot_churn.pilot.yaml
export AUTOPILOT_SCORING_CONTRACT="$PWD/examples/churn/autopilot_churn.pilot.yaml"
~~~

Edit the copy in place so the relative SQL path still works. Set `gcp_bindings.project_id`, `region`, and `bigquery_location` to match your resources. Replace the example dataset names in the table bindings and `allowed_bq_datasets`. Point `raw_events_table` at the raw table from Step 2. Put the output table in your practice dataset and use a **new, unused name** for this run. Set `model_registry_id` to the registered model ID and leave `model_alias: prod`. The automated scoring-input and audit tables are reserved bindings at this stage.

**CLI** gives you an offline draft and a read-only cloud check:

~~~bash
ml-autopilot scoring-plan "$AUTOPILOT_SCORING_CONTRACT" --as-of 2025-07-07 --contacts 80
ml-autopilot scoring-plan "$AUTOPILOT_SCORING_CONTRACT" --as-of 2025-07-07 --contacts 80 \
  --preflight > churn-plan.json
cat churn-plan.json
~~~

The July cutoff matches the fixed dates in the synthetic SQL. Expect the 100-to-80 change, estimated feature query bytes, a numeric model version, and a plan fingerprint. Preflight estimates the BigQuery scan. It does not estimate total run cost.

**ADK Web** lets you ask for the same check in chat. Enter a Gemini model ID approved and available in your project, and use the model’s location:

~~~bash
read -rp 'Approved Gemini model ID: ' AUTOPILOT_AGENT_MODEL
read -rp 'Location for that Gemini model: ' GOOGLE_CLOUD_LOCATION
export AUTOPILOT_AGENT_MODEL GOOGLE_CLOUD_LOCATION
export GOOGLE_GENAI_USE_VERTEXAI=true
export GOOGLE_CLOUD_PROJECT="$AUTOPILOT_PROJECT"
adk web --host 0.0.0.0 --port 8080 agents
~~~

In **Cloud Shell → Web Preview**, open port **8080**, select **churn_control**, and try:

> Propose churn scoring as of 2025-07-07 for 80 contacts. Show the config diff. Then do read-only preflight and show me the exact model version, estimated feature bytes, and plan fingerprint.

For terminal chat, replace `adk web …` with `adk run agents/churn_control`. Use the development UI through the Cloud Shell preview or bind to localhost for local use. Stop the server with Ctrl+C when finished. To use the manual scoring step, still save the deterministic CLI preflight output to `churn-plan.json`. [ADK CLI](https://adk-labs.github.io/adk-docs/api-reference/cli/#web) · [Cloud Shell Web Preview](https://docs.cloud.google.com/shell/docs/using-web-preview)

## 5. Manually score the synthetic cohort and save the ranking

This bridge runs inference in Cloud Shell using the existing shared scorer. It does not launch a managed Vertex batch job. It reads the currently approved alias again and compares the freshly computed plan fingerprint with your reviewed file before it queries rows or writes results. Use it only with model bundles produced by this project and stored in your controlled artifact bucket. Loading Joblib artifacts requires trust in their contents.

After you review the plan and approve the BigQuery read and write, run this from the repository root with the virtual environment active:

~~~bash
python - <<'PY'
import json
import os
from datetime import date
from pathlib import Path

import pandas as pd
from google.cloud import aiplatform_v1 as vertex, bigquery

from ml_autopilot.artifacts import GcsStore
from ml_autopilot.control_plane import load_contract, feature_query, plan_weekly_scoring
from ml_autopilot.model import MODEL_FILE, ModelBundle
from ml_autopilot.scoring import load_ranking_config, rank_records

path = Path(os.environ["AUTOPILOT_SCORING_CONTRACT"])
reviewed = json.loads(Path("churn-plan.json").read_text())
as_of = date.fromisoformat(reviewed["as_of_date"])
contacts = reviewed["effective_contract"]["intent"]["max_outreach_contacts"]
plan = plan_weekly_scoring(path, as_of, contacts, preflight=True)
if plan != reviewed:
    raise SystemExit("The scoring plan changed. Review a fresh preflight before running.")

contract = load_contract(path)
binding = contract.gcp_bindings
project = binding.project_id
client = bigquery.Client(project=project)
registry = vertex.ModelServiceClient(
    client_options={"api_endpoint": f"{binding.region}-aiplatform.googleapis.com"}
)
model = registry.get_model(name=plan["model_version"], timeout=30)
prefix = f"gs://{os.environ['AUTOPILOT_BUCKET']}/ml-autopilot/"
if not model.artifact_uri.startswith(prefix):
    raise SystemExit("Expected a trusted Autopilot model artifact in the pilot bucket.")
bundle = GcsStore(project).read_object(f"{model.artifact_uri.rstrip('/')}/{MODEL_FILE}")
if not isinstance(bundle, ModelBundle):
    raise SystemExit("Expected an Autopilot ModelBundle.")

rows = client.query(
    feature_query(path, binding),
    location=binding.bigquery_location,
    job_config=bigquery.QueryJobConfig(
        maximum_bytes_billed=contract.policy_guardrails.max_feature_query_bytes,
        query_parameters=[bigquery.ScalarQueryParameter("as_of_date", "DATE", as_of)],
    ),
).result()
if not 0 < rows.total_rows <= 10_000:
    raise SystemExit("Expected between 1 and 10,000 customer rows for the manual pilot.")

ranking = load_ranking_config(Path("examples/churn/scoring.yaml"))
ranking = type(ranking).model_validate({**ranking.model_dump(), "top_n": contacts})
ranked = rank_records(bundle, pd.DataFrame([dict(row) for row in rows]), ranking)
output = f"{project}.{binding.scoring_output_table}"
records = ranked.assign(as_of_date=as_of.isoformat(), model_version=plan["model_version"])
client.load_table_from_json(
    records.to_dict("records"),
    output,
    location=binding.bigquery_location,
    job_config=bigquery.LoadJobConfig(
        write_disposition="WRITE_EMPTY",
        schema=[
            bigquery.SchemaField("rank", "INTEGER"),
            bigquery.SchemaField(ranking.id_column, "STRING"),
            bigquery.SchemaField("score", "FLOAT"),
            bigquery.SchemaField("as_of_date", "DATE"),
            bigquery.SchemaField("model_version", "STRING"),
        ],
    ),
).result()
print(f"Wrote {len(records)} ranked customers to {output} using {plan['model_version']}.")
PY
~~~

Open the output table in BigQuery and sort by `rank`. It should have at most 80 rows and one exact model version. The manual bridge does not create an audit record or verify an aggregate cost estimate. Use the [cleanup instructions](../../README.md#resource-cleanup) when the pilot is over.

## Optional. Try a real-time prediction

If you also have approval for endpoint serving, use Vertex AI Model Registry to deploy the exact version you reviewed in Step 3 to a dedicated pilot endpoint. Then send a single request from Cloud Shell. The prediction container takes the four feature values directly. Online feature lookup is a separate integration.

~~~bash
cat > churn-request.json <<'JSON'
{"instances":[{"logins_last_30d":2,"days_since_last_login":15,"support_tickets_last_30d":2,"plan_type":"basic"}]}
JSON
gcloud ai endpoints predict "$ENDPOINT_ID" \
  --project="$AUTOPILOT_PROJECT" --region="$AUTOPILOT_REGION" \
  --json-request=churn-request.json
~~~

Set `ENDPOINT_ID` to the numeric ID of the provisioned endpoint. Expect a predicted label and probabilities for `yes` and `no`. Undeploy the model when you finish the pilot to stop serving replicas. [Vertex AI deployment guide](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/predictions/deploy-model-api)
