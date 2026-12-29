"""Generate reproducible synthetic inputs for the BigQuery churn pilot."""

from pathlib import Path

from run_local import synthetic_customers


def main() -> None:
    output = Path(__file__).with_name("data")
    output.mkdir(exist_ok=True)
    history = synthetic_customers(1200, seed=42)
    history.insert(0, "customer_id", [f"history-{i:04}" for i in range(len(history))])
    current = synthetic_customers(500, seed=43).drop(columns=["cancelled_next_30d"])
    current.insert(0, "customer_id", [f"current-{i:04}" for i in range(len(current))])
    history.to_csv(output / "churn_training_history.csv", index=False)
    current.to_csv(output / "churn_current_customers.csv", index=False)


if __name__ == "__main__":
    main()
