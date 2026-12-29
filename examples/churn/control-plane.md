# Churn scoring control plane

One reviewed [scoring contract](autopilot_churn.yaml) sets business intent, limits, and GCP bindings. The CLI and the single ADK agent use the same planner. The separate [training YAML](metadata.yaml) still drives the training pipeline.

Follow the [end-to-end pilot runbook](runbook.md) to prepare data, register a model, open ADK Web, and write a ranked list with manual scoring.

## 1. Test an 80-contact request locally

~~~bash
ml-autopilot scoring-plan examples/churn/autopilot_churn.yaml --as-of 2025-07-07 --contacts 80
~~~

The draft shows the in-memory change from 100 to 80 and leaves the YAML file untouched. The cutoff is midnight UTC on the supplied date. The plan fingerprint covers the effective contract, feature SQL digest, cutoff, and any preflight evidence. A request for 150 contacts fails validation. USD 500 is the maximum configured policy ceiling. The aggregate cost estimate is pending.

## 2. Check the cloud resources

Keep a reviewed copy of the contract and its relative `sql/weekly_pit_features.sql` together. Set the real project, Vertex region, BigQuery location, approved dataset bindings, and Model Registry ID with its approved `prod` alias. Use ADC with permissions to dry-run the authorized feature query and read the model resource.

~~~bash
ml-autopilot scoring-plan /path/to/autopilot_churn.yaml --as-of 2025-07-07 --contacts 80 --preflight
~~~

Preflight reports estimated query bytes, resolves the alias to an exact model version, and fingerprints the updated plan. The operation reads the registry and performs a BigQuery dry run.

## 3. Try the single agent

~~~bash
python -m pip install -e '.[agent]'
export AUTOPILOT_SCORING_CONTRACT="/path/to/autopilot_churn.yaml"
export AUTOPILOT_AGENT_MODEL="$APPROVED_GEMINI_MODEL"
export GOOGLE_GENAI_USE_VERTEXAI=true
export GOOGLE_CLOUD_PROJECT="$GCP_PROJECT"
export GOOGLE_CLOUD_LOCATION="$GCP_REGION"
adk run agents/churn_control
~~~

Try “Propose churn scoring as of 2025-07-07 for 80 contacts.” The agent has three tools for validation, proposals, and read-only preflight. The operator chooses the contract path at startup. Start with the offline CLI to verify the rules without invoking Gemini.

The private Cloud Run entry point is in [Dockerfile.control-plane](../../Dockerfile.control-plane). Build it with `docker build -f Dockerfile.control-plane -t "$CONTROL_PLANE_IMAGE" .`. On Cloud Run, mount the contract and its SQL directory read-only, supply the same environment variables, restrict invokers with Cloud Run IAM, and use a dedicated identity with read-only planning privileges. This pilot assumes a trusted group of invokers. A multi-user release requires per-user authorization and durable approval state. [Google Cloud ADK deployment guide](https://docs.cloud.google.com/run/docs/ai/build-and-deploy-ai-agents/deploy-adk-agent)

## Execution still to implement

The execution slice will record an authenticated operator's approval of an exact fingerprint and recheck the plan before making cloud changes. Feature materialization, Vertex batch job submission and polling, ranked BigQuery output, aggregate cost checks, and the BigQuery audit log are pending.
