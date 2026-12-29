-- GoogleSQL. Replace all YOUR_PROJECT.YOUR_DATASET occurrences before running.
-- Use a dedicated pilot dataset. This script refreshes the two derived feature tables.
DECLARE history_snapshot TIMESTAMP DEFAULT TIMESTAMP('2025-05-01T00:00:00Z');
DECLARE scoring_snapshot TIMESTAMP DEFAULT TIMESTAMP('2025-07-01T00:00:00Z');

-- 01. One row per event. Plan is recorded when the subscription starts.
CREATE TABLE IF NOT EXISTS `YOUR_PROJECT.YOUR_DATASET.raw_subscription_events` (
  event_id STRING NOT NULL,
  customer_id STRING NOT NULL,
  event_type STRING NOT NULL,
  event_timestamp TIMESTAMP NOT NULL,
  plan_type STRING
)
PARTITION BY DATE(event_timestamp)
CLUSTER BY customer_id;

-- 02. Simulate subscription starts, logins, support tickets and cancellations.
-- The stable event IDs let the same practice records be published again safely.
CREATE TEMP TABLE pilot_customers AS
SELECT
  FORMAT('pilot-%04d', customer_number) AS customer_id,
  IF(customer_number <= 1200, history_snapshot, scoring_snapshot) AS snapshot_timestamp,
  CASE MOD(customer_number, 3) WHEN 0 THEN 'basic' WHEN 1 THEN 'standard' ELSE 'premium' END AS plan_type,
  MOD(customer_number * 7, 17) AS login_count,
  MOD(customer_number * 11, 5) AS ticket_count,
  customer_number <= 1200 AS has_completed_outcome_window,
  MOD(customer_number * 29, 101) AS outcome_draw
FROM UNNEST(GENERATE_ARRAY(1, 1700)) AS customer_number;

MERGE `YOUR_PROJECT.YOUR_DATASET.raw_subscription_events` AS target
USING (
  SELECT
    CONCAT(customer_id, '-', event_type, '-', CAST(event_number AS STRING)) AS event_id,
    customer_id,
    event_type,
    TIMESTAMP_ADD(snapshot_timestamp, INTERVAL offset_days DAY) AS event_timestamp,
    IF(event_type = 'subscription_started', plan_type, NULL) AS plan_type
  FROM (
    SELECT customer_id, snapshot_timestamp, plan_type,
      'subscription_started' AS event_type, 0 AS event_number, -45 AS offset_days
    FROM pilot_customers
    UNION ALL
    SELECT customer_id, snapshot_timestamp, plan_type, 'login', n, -(1 + MOD(n * 7 + login_count, 30))
    FROM pilot_customers, UNNEST(GENERATE_ARRAY(1, login_count)) AS n
    UNION ALL
    SELECT customer_id, snapshot_timestamp, plan_type, 'support_ticket_opened', n, -(1 + n * 4)
    FROM pilot_customers, UNNEST(GENERATE_ARRAY(1, ticket_count)) AS n
    UNION ALL
    SELECT customer_id, snapshot_timestamp, plan_type, 'subscription_cancelled', 0, 1 + MOD(outcome_draw, 29)
    FROM pilot_customers
    WHERE has_completed_outcome_window
      AND outcome_draw < 12 + 2 * (16 - login_count) + 5 * ticket_count
  )
) AS source
ON target.event_id = source.event_id
WHEN NOT MATCHED THEN
  INSERT (event_id, customer_id, event_type, event_timestamp, plan_type)
  VALUES (source.event_id, source.customer_id, source.event_type, source.event_timestamp, source.plan_type);

-- 03. Use one feature calculation for both historical and scoring snapshots.
-- The lookback is [snapshot - 30 days, snapshot). Customer ID and timestamp
-- carry provenance. The training YAML selects only the four model inputs.
CREATE TEMP TABLE pilot_feature_snapshots AS
WITH features AS (
  SELECT
    cohort.customer_id,
    cohort.snapshot_timestamp AS feature_timestamp,
    cohort.has_completed_outcome_window,
    COUNTIF(
      events.event_type = 'login'
      AND events.event_timestamp >= TIMESTAMP_SUB(cohort.snapshot_timestamp, INTERVAL 30 DAY)
    ) AS logins_last_30d,
    MAX(IF(events.event_type = 'login', events.event_timestamp, NULL)) AS last_login,
    COUNTIF(
      events.event_type = 'support_ticket_opened'
      AND events.event_timestamp >= TIMESTAMP_SUB(cohort.snapshot_timestamp, INTERVAL 30 DAY)
    ) AS support_tickets_last_30d,
    ARRAY_AGG(
      IF(events.event_type = 'subscription_started', events.plan_type, NULL)
      IGNORE NULLS ORDER BY events.event_timestamp DESC LIMIT 1
    )[SAFE_OFFSET(0)] AS plan_type
  FROM pilot_customers AS cohort
  JOIN `YOUR_PROJECT.YOUR_DATASET.raw_subscription_events` AS events
    ON events.customer_id = cohort.customer_id
    AND events.event_timestamp < cohort.snapshot_timestamp
  GROUP BY cohort.customer_id, cohort.snapshot_timestamp, cohort.has_completed_outcome_window
  HAVING COUNTIF(events.event_type = 'subscription_started') > 0
    AND COUNTIF(events.event_type = 'subscription_cancelled') = 0
)
SELECT
  * EXCEPT (last_login),
  LEAST(30, COALESCE(TIMESTAMP_DIFF(feature_timestamp, last_login, DAY), 30)) AS days_since_last_login
FROM features;

-- 04. The historical table gets the label from the following 30 days.
CREATE OR REPLACE TABLE `YOUR_PROJECT.YOUR_DATASET.features_subscription_churn_training` AS
WITH cancellations AS (
  SELECT DISTINCT customer_id
  FROM `YOUR_PROJECT.YOUR_DATASET.raw_subscription_events`
  WHERE event_type = 'subscription_cancelled'
    AND event_timestamp >= history_snapshot
    AND event_timestamp < TIMESTAMP_ADD(history_snapshot, INTERVAL 30 DAY)
)
SELECT
  features.* EXCEPT (has_completed_outcome_window),
  IF(cancellations.customer_id IS NULL, 'no', 'yes') AS cancelled_next_30d
FROM pilot_feature_snapshots AS features
LEFT JOIN cancellations USING (customer_id)
WHERE has_completed_outcome_window;

CREATE OR REPLACE TABLE `YOUR_PROJECT.YOUR_DATASET.features_subscription_churn_current` AS
SELECT * EXCEPT (has_completed_outcome_window)
FROM pilot_feature_snapshots
WHERE NOT has_completed_outcome_window;

-- 05. Verify the data before pointing the training YAML at it.
ASSERT (
  SELECT COUNT(*) = 1200 AND COUNT(DISTINCT cancelled_next_30d) = 2
  FROM `YOUR_PROJECT.YOUR_DATASET.features_subscription_churn_training`
) AS 'Expected 1,200 historical records with both churn outcomes';
ASSERT (
  SELECT COUNT(*) = 500 AND COUNT(DISTINCT customer_id) = 500
  FROM `YOUR_PROJECT.YOUR_DATASET.features_subscription_churn_current`
) AS 'Expected 500 distinct customers to score';

SELECT 'training' AS cohort, COUNT(*) AS customers
FROM `YOUR_PROJECT.YOUR_DATASET.features_subscription_churn_training`
UNION ALL
SELECT 'current', COUNT(*)
FROM `YOUR_PROJECT.YOUR_DATASET.features_subscription_churn_current`;
