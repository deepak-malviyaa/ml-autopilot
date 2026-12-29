# Run the subscription churn data pilot

Open [churn_pilot.sql](churn_pilot.sql) in the BigQuery query editor. Replace every `YOUR_PROJECT.YOUR_DATASET` with your approved project and a dedicated practice dataset. Run the entire file as a GoogleSQL script. It creates the raw table if needed, merges synthetic events by event ID, and refreshes the two derived feature tables.

| Section | What to look for |
| --- | --- |
| 01 | The raw table records an event ID, customer, event type and time. A subscription start also records the plan. |
| 02 | Synthetic events for 1,700 test customers. Pick one customer ID and inspect its events in time order. |
| 03 | The same lookback calculation produces features for both snapshots using only earlier events. |
| 04 | The historical snapshot adds the known 30-day cancellation outcome. The current snapshot uses a separate scoring cohort and contains the input features. |
| 05 | The final result should report 1,200 training customers and 500 scoring customers. |

After the checks pass, set `source.project`, `source.dataset` and `source.table` in [the training YAML](../metadata.yaml). Use `features_subscription_churn_training` as the table, then run the discovery and preflight checks in the [Cloud Shell runbook](../../../README.md#configure-inspect-and-launch). The approved model can later score `features_subscription_churn_current`.

The SQL simulates past and current events at fixed practice dates. A live event producer, online feature publishing, scheduled BigQuery scoring and production monitoring are separate pieces of the architecture.
