# Use case 1 — Subscription churn

The customer support team wants to find active subscribers who may cancel in the next 30 days. A risk score can help the team decide whom to contact first.

See the [single-agent control-plane guide](control-plane.md) to validate the weekly scoring contract and preview a proposed run.

Each record describes one active subscriber on a chosen date. The model sees behavior up to that date. The answer it learns to predict comes from the 30 days after it.

| Field | What it tells us |
| --- | --- |
| logins_last_30d | How often the customer logged in during the previous 30 days |
| days_since_last_login | How long it has been since the last login, capped at 30 days |
| support_tickets_last_30d | How often the customer contacted support during the previous 30 days |
| plan_type | The customer's plan on the chosen date |
| cancelled_next_30d | The answer the model learns to predict, recorded as yes or no |

## Run the first pilot

From the repository root, use the Python environment described in the [setup instructions](../../README.md#dependencies-and-local-verification).

~~~bash
python examples/churn/run_local.py
~~~

The pilot generates synthetic records and uses the existing ML Autopilot code to train and evaluate a model. [The settings file](metadata.yaml) selects the inputs, Logistic Regression and the example quality threshold. The report shows whether the model met that threshold and compares its F1 score with a simple rule that flags anyone who has been inactive for at least 14 days. F1 balances how many cancellations the model catches with how many of its flags are correct. Both scores use the same test customers.

For a real pilot, use an approved BigQuery table that follows this layout. Start with one observation per customer and a full 30 days of follow-up so each label is known. Update the table and field names in the settings file to match the approved table. Use the [discovery and preflight steps](../../README.md#configure-inspect-and-launch) to inspect it before training.

## Weekly scoring prototype

If the model passes the local quality gate, the demo scores 500 separate synthetic customer records and prints the first five rows of a ranked list of up to 100. The example capacity represents how many customers support can contact in a week. The scorer takes an already selected model, so a weekly score refresh can reuse a trained model.

The production integration will read eligible active customers from BigQuery, load the exact approved model version and write the ranked results to BigQuery. Those connections and the 30-day outcome check are pending.

[Scoring YAML](scoring.yaml) sets the record identifier, the outcome to rank by, and the maximum number of results. The shared scorer uses the input features stored with the model and returns the configured ID, rank and score.

## BigQuery pilot inputs

The synthetic [training history](data/churn_training_history.csv) has 1,200 customers with known cancellation outcomes. The [current customers file](data/churn_current_customers.csv) has 500 separate customers and the same four input features. The scoring cohort has no known cancellation outcomes at scoring time. Regenerate both with `python examples/churn/prepare_bigquery_data.py`.

Set `BQ_PROJECT` and `BQ_DATASET` to your approved project and existing dataset. Run from the repository root in Cloud Shell. Use a fresh table name for each file.

~~~bash
FEATURE_SCHEMA='customer_id:STRING,logins_last_30d:INTEGER,days_since_last_login:INTEGER,support_tickets_last_30d:INTEGER,plan_type:STRING'
bq load --source_format=CSV --skip_leading_rows=1 \
  "${BQ_PROJECT}:${BQ_DATASET}.churn_training_history" \
  examples/churn/data/churn_training_history.csv "${FEATURE_SCHEMA},cancelled_next_30d:STRING"
bq load --source_format=CSV --skip_leading_rows=1 \
  "${BQ_PROJECT}:${BQ_DATASET}.churn_current_customers" \
  examples/churn/data/churn_current_customers.csv "$FEATURE_SCHEMA"
~~~

Set `source.project`, `source.dataset`, and `source.table` in the training metadata to point to the loaded history table. The current customers table is the input for the upcoming batch scoring job.
