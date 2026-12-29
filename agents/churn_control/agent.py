"""Single ADK agent for the read-only churn scoring planning slice."""

import os
from datetime import date
from pathlib import Path

from google.adk.agents import Agent

from ml_autopilot.control_plane import load_contract, plan_weekly_scoring


def validate_scoring_contract() -> dict:
    """Validate the operator-managed churn scoring contract and return its settings."""
    contract = load_contract(Path(os.environ["AUTOPILOT_SCORING_CONTRACT"]))
    return contract.model_dump(mode="json")


def propose_weekly_scoring(as_of_date: str, requested_contacts: int | None = None) -> dict:
    """Propose a scoring plan for a YYYY-MM-DD cutoff without connecting to Google Cloud."""
    path = Path(os.environ["AUTOPILOT_SCORING_CONTRACT"])
    return plan_weekly_scoring(path, date.fromisoformat(as_of_date), requested_contacts)


def preflight_weekly_scoring(as_of_date: str, requested_contacts: int | None = None) -> dict:
    """Dry-run feature SQL and read the registered production model version for a YYYY-MM-DD cutoff."""
    path = Path(os.environ["AUTOPILOT_SCORING_CONTRACT"])
    return plan_weekly_scoring(path, date.fromisoformat(as_of_date), requested_contacts, preflight=True)


root_agent = Agent(
    name="churn_control",
    model=os.environ["AUTOPILOT_AGENT_MODEL"],
    description="Validate and prepare reviewable churn scoring proposals.",
    instruction=(
        "Use only the provided tools and the operator-managed contract. "
        "Ask for a YYYY-MM-DD cutoff if it is missing. Propose first; offer read-only preflight "
        "when requested. Report exact tool results, including changes, model version if resolved, "
        "estimated query bytes if available, and the plan fingerprint. "
        "The budget is a policy ceiling, not a cost estimate. "
        "All plans require human review. This build cannot approve, submit, train, rank or deploy."
    ),
    tools=[validate_scoring_contract, propose_weekly_scoring, preflight_weekly_scoring],
)
