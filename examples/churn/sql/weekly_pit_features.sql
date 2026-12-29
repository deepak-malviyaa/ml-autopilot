-- Autopilot substitutes the validated event table and binds @as_of_date as DATE.
-- The cutoff is midnight UTC. Only events before that cutoff affect features.
WITH events AS (
  SELECT event_id, customer_id, event_type, event_timestamp, plan_type
  FROM `__EVENT_TABLE__`
  WHERE event_timestamp < TIMESTAMP(@as_of_date)
  QUALIFY ROW_NUMBER() OVER (
    PARTITION BY event_id
    ORDER BY event_timestamp DESC, customer_id, event_type, plan_type
  ) = 1
),
snapshots AS (
  SELECT
    customer_id,
    ARRAY_AGG(
      IF(event_type IN ('subscription_started', 'subscription_cancelled'), event_type, NULL)
      IGNORE NULLS ORDER BY event_timestamp DESC, event_id DESC LIMIT 1
    )[SAFE_OFFSET(0)] AS last_subscription_event,
    ARRAY_AGG(
      IF(event_type = 'subscription_started', plan_type, NULL)
      IGNORE NULLS ORDER BY event_timestamp DESC, event_id DESC LIMIT 1
    )[SAFE_OFFSET(0)] AS plan_type,
    MAX(IF(event_type = 'login', event_timestamp, NULL)) AS last_login,
    COUNTIF(
      event_type = 'login'
      AND event_timestamp >= TIMESTAMP_SUB(TIMESTAMP(@as_of_date), INTERVAL 30 DAY)
    ) AS logins_last_30d,
    COUNTIF(
      event_type = 'support_ticket_opened'
      AND event_timestamp >= TIMESTAMP_SUB(TIMESTAMP(@as_of_date), INTERVAL 30 DAY)
    ) AS support_tickets_last_30d
  FROM events
  GROUP BY customer_id
)
SELECT
  customer_id,
  TIMESTAMP(@as_of_date) AS feature_timestamp,
  logins_last_30d,
  LEAST(30, COALESCE(TIMESTAMP_DIFF(TIMESTAMP(@as_of_date), last_login, DAY), 30)) AS days_since_last_login,
  support_tickets_last_30d,
  plan_type
FROM snapshots
WHERE last_subscription_event = 'subscription_started'
