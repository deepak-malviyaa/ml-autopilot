# ML Autopilot

Phase 1 runs a metadata-driven tabular classification or regression workflow on Google Cloud Vertex AI. Supply an approved BigQuery table, a target column and a version 1 YAML or JSON configuration. A passing validation score registers the candidate in Model Registry. Deployment also requires an empty endpoint and explicit approval at submission.

Start with the [subscription churn pilot](examples/churn/README.md) for a local example with synthetic customer records.

## Implementation plan and repository layout

| Stage | Files | Responsibilities |
| --- | --- | --- |
| Define the contract and discover data | [config.py](ml_autopilot/config.py), [bigquery_source.py](ml_autopilot/bigquery_source.py), [classification.yaml](examples/classification.yaml) | Validate metadata and resource identifiers, inspect the schema and table location, estimate query bytes, and profile an approved sample. |
| Prepare and train | [preparation.py](ml_autopilot/preparation.py), [training.py](ml_autopilot/training.py), [evaluation.py](ml_autopilot/evaluation.py) | Split rows, fit preprocessing on training data, train through a common estimator interface, score the held-out partitions, and gate on validation. |
| Orchestrate and track | [pipeline.py](ml_autopilot/pipeline.py), [tasks.py](ml_autopilot/tasks.py), [vertex.py](ml_autopilot/vertex.py), [artifacts.py](ml_autopilot/artifacts.py) | Compile Kubeflow components, run Vertex Custom Training, track lineage and Experiments, register eligible models, and optionally deploy. |
| Submit and serve | [cli.py](ml_autopilot/cli.py), [model.py](ml_autopilot/model.py), [serving.py](ml_autopilot/serving.py), [Dockerfile](Dockerfile) | Provide Cloud Shell commands and serve raw-feature predictions with the fitted preprocessing. |
| Verify | [tests](tests), [pyproject.toml](pyproject.toml) | Pin direct dependencies and exercise contracts, model behavior, pipeline compilation, serving and mocked cloud integrations. |

The preparation and feature artifacts have stable manifests and separate split files. Additional trainers can consume the prepared training artifact through the same interface. This phase runs one CPU training job per pipeline run.

## Dependencies and local verification

Use Python 3.11 or newer with wheels available for the pinned dependencies. The provided Linux container uses Python 3.11. The project uses the Google Cloud Vertex AI, BigQuery and Cloud Storage SDKs, Kubeflow Pipelines, Pydantic, PyYAML, pandas, NumPy, SciPy, scikit-learn, XGBoost, joblib and threadpoolctl. The test extra includes pytest.

Run from the repository root in Cloud Shell or another Bash environment.

~~~bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[test]'
python -m pytest -q
ml-autopilot validate examples/classification.yaml
~~~

The local suite uses synthetic rows and mock cloud calls. It covers metadata validation, byte-capped query construction, split isolation, train-only preprocessing, supported estimators, metrics and gates, the compiled graph, artifact handoffs, and the local prediction HTTP contract. The suite passed on Windows and inside the locally built Linux image. Live IAM, data access, Custom Job, Model Registry and endpoint behavior require verification in the target project.

## Google Cloud Shell setup

Select a billing-enabled project with Vertex AI and a region that supports the selected machine types. Prepare a private, single-region Cloud Storage bucket and a Docker Artifact Registry repository in that region. Use an approved BigQuery table. Its location is discovered independently and passed to BigQuery.

~~~bash
read -rp 'Vertex project ID: ' AUTOPILOT_PROJECT
read -rp 'Vertex region: ' AUTOPILOT_REGION
read -rp 'Regional artifacts bucket name: ' AUTOPILOT_BUCKET
read -rp 'Dedicated workload service account email: ' AUTOPILOT_SERVICE_ACCOUNT
read -rp 'Regional Docker repository name: ' AUTOPILOT_REPO
export AUTOPILOT_PROJECT AUTOPILOT_REGION AUTOPILOT_BUCKET AUTOPILOT_SERVICE_ACCOUNT

gcloud auth application-default login
gcloud auth application-default set-quota-project "$AUTOPILOT_PROJECT"
~~~

An administrator can enable the APIs and provision missing resources with these commands.

~~~bash
gcloud services enable aiplatform.googleapis.com compute.googleapis.com \
  bigquery.googleapis.com storage.googleapis.com artifactregistry.googleapis.com \
  cloudbuild.googleapis.com iam.googleapis.com --project="$AUTOPILOT_PROJECT"

gcloud storage buckets create "gs://$AUTOPILOT_BUCKET" \
  --project="$AUTOPILOT_PROJECT" --location="$AUTOPILOT_REGION" \
  --uniform-bucket-level-access --public-access-prevention

gcloud artifacts repositories create "$AUTOPILOT_REPO" \
  --project="$AUTOPILOT_PROJECT" --location="$AUTOPILOT_REGION" --repository-format=docker
~~~

Grant access before building or submitting. Scope bucket, repository, service account, and dataset permissions to the named resources.

| Identity | Access |
| --- | --- |
| Submitter's ADC identity | Vertex AI User and BigQuery Job User in the workflow project, BigQuery Data Viewer on the approved dataset or table, Artifact Registry Reader on the repository, and permission to get the bucket and read/create run objects. Grant Service Account User on the workload identity and Service Usage Consumer on the ADC quota project. Include Cloud Build submission and source staging permissions if this identity builds the image. |
| Pipeline and Custom Job service account | Vertex AI User and BigQuery Job User in the workflow project, BigQuery Data Viewer on the approved dataset or table, access to get the bucket and read/write/delete its objects, and permission to act as the training service account. Because the same identity serves both workloads, grant Service Account User to the workload identity on its own service account resource. Bucket-level Storage Object Admin plus Storage Legacy Bucket Reader is one way to grant the required bucket and object permissions. |
| Cloud Build execution identity | Artifact Registry Writer on the Docker repository and access to the selected build source staging and logs destinations. |
| Vertex AI service identities | Standard same-project Vertex service agent permissions for image pulls and model artifacts. Preserve the platform-managed service agent roles. |

On a project's first pipeline run, Vertex may need to create its default metadata store. Confirm that the workload identity can create the store or have an administrator initialize it. [Configure a project for Vertex AI Pipelines](https://docs.cloud.google.com/vertex-ai/docs/pipelines/configure-project).

### Build and pin the image

Cloud Build uses the project's configured build identity. This command builds the application image and publishes it to Artifact Registry. Record the image digest for subsequent runs. [Build container images with Cloud Build](https://docs.cloud.google.com/build/docs/building/build-containers).

~~~bash
IMAGE_BASE="$AUTOPILOT_REGION-docker.pkg.dev/$AUTOPILOT_PROJECT/$AUTOPILOT_REPO/ml-autopilot"
IMAGE_TAG="$IMAGE_BASE:phase1-$(date -u +%Y%m%d%H%M%S)"
gcloud builds submit . --project="$AUTOPILOT_PROJECT" --region="$AUTOPILOT_REGION" --tag="$IMAGE_TAG"

IMAGE_DIGEST="$(gcloud artifacts docker images describe "$IMAGE_TAG" \
  --project="$AUTOPILOT_PROJECT" --format='value(image_summary.digest)')"
export AUTOPILOT_IMAGE="$IMAGE_BASE@$IMAGE_DIGEST"
ml-autopilot compile --output pipeline.yaml
~~~

### Configure, inspect and launch

~~~bash
cp examples/classification.yaml use-case.yaml
# Edit the approved dataset, table, target, feature lists and business settings.
ml-autopilot validate use-case.yaml
ml-autopilot discover use-case.yaml
ml-autopilot preflight use-case.yaml
~~~

Set both numeric and categorical lists to approve a specific projection. Omit both to infer scalar numeric features and scalar string or Boolean categories. Use exclusions for identifiers, sensitive columns and fields unavailable at inference time. Set source.project for a table in a different BigQuery project. Targets can be strings, integer labels or Booleans for classification, and numerical values for regression.

Discover and preflight perform metadata reads and a dry run. To include distributions, missingness and class frequencies, explicitly request a sample query. Preparation captures the same profile in the run dataset manifest.

~~~bash
ml-autopilot discover use-case.yaml --profile
~~~

The sample must be a native BigQuery table with 1–100 selected features. The query deterministically orders the projection, limits returned rows, estimates bytes first, and applies the same maximum-bytes-billed setting to the live query. The byte ceiling controls the scan even when a row limit returns only a fraction of the table. The JSON sample size limit bounds data staged in memory. Classification supports 2–50 observed classes and requires all classes in each split. Use random or stratified row splitting for independently sampled observations. The profile and run files can contain source data and label values. Restrict bucket access to approved identities and apply the project's retention policy.

For regression, select random splitting, choose Random Forest or XGBoost, and configure MAE, RMSE or R². The gate minimizes MAE and RMSE and maximizes the other supported metrics. For binary classification, set evaluation.positive_label to the string shown in discovery if you need a specific positive class. Otherwise the last sorted label is positive. Multiclass precision, recall, F1, ROC-AUC and PR-AUC use macro averaging, with one-vs-rest for the AUCs. PR-AUC is trapezoidal area under the precision–recall curve.

Submit an approved training run with a unique ID and retain that ID for status and cleanup.

~~~bash
RUN_ID="run-$(date -u +%Y%m%d%H%M%S)"
ml-autopilot submit use-case.yaml --run-id "$RUN_ID" --wait
~~~

Submission launches Vertex Pipeline tasks and a billable Custom Job. Omitting the wait flag returns after submission. Reusing the same run ID and inputs returns the existing pipeline. Start a different run with a new ID. The Custom Job uses one worker, a configurable validated machine type and thread count, and a server-side training timeout. Regional quota, capacity, pipeline components, storage, and endpoint operation are billed or limited independently. Cloud Billing budgets and alerts are monitoring controls. [Cloud Billing budgets](https://docs.cloud.google.com/billing/docs/how-to/budgets).

### Inspect outcomes and lineage

In Vertex AI Pipelines, open the run ID to see task states, Cloud Logging and ML Metadata lineage. In Experiments, open the configured use case and its run for the image digest, query/dataset and feature versions, resolved training parameters, validation and test metrics, artifact references, quality decision and execution status.

The GCS run prefix contains the submitted metadata, status, and pipeline artifacts. The raw and engineered dataset manifests identify the content version and the three split files. A rejected gate completes the pipeline with registration and deployment skipped. A passing gate registers the candidate under the model ID ml- followed by the run ID. Use the held-out test metrics for reporting. The validation metric alone decides promotion.

### Optional deployment and prediction

Reserve an empty, standard Vertex AI endpoint in the same project and region for this run. If your project needs a new endpoint, create one with the command below and record the numeric endpoint ID from the output.

~~~bash
gcloud ai endpoints create --project="$AUTOPILOT_PROJECT" \
  --region="$AUTOPILOT_REGION" --display-name=ml-autopilot
~~~

In the metadata set deployment.enabled to true and deployment.endpoint to the full resource name using your project ID, region and numeric endpoint ID. The pipeline uses the configured serving machine, one minimum replica, the configured maximum replicas, and routes all traffic on the reserved endpoint to its model.

~~~bash
read -rp 'Reserved endpoint ID: ' ENDPOINT_ID
RUN_ID="run-deploy-$(date -u +%Y%m%d%H%M%S)"
ml-autopilot preflight use-case.yaml --allow-deploy
ml-autopilot submit use-case.yaml --run-id "$RUN_ID" --allow-deploy --wait
~~~

For a successful deployment, construct a JSON file containing an instances array, with one object per row and keys matching the registered feature names exactly. Supply JSON numbers for numeric features, strings or Booleans for categorical features, and null for missing values. The container applies the registered imputer and encoder. Classifiers return a label and per-class probabilities. Regressors return a number per row.

~~~bash
gcloud ai endpoints predict "$ENDPOINT_ID" \
  --project="$AUTOPILOT_PROJECT" --region="$AUTOPILOT_REGION" \
  --json-request=request.json
~~~

## Resource cleanup

1. For a running pipeline, cancel it in the Vertex AI Pipelines console and wait for a terminal state. Run the reconciliation command below to update execution tracking and cancel any still-active Custom Job for the run if the exit handler was interrupted. To cancel a known orphan directly, use gcloud ai custom-jobs cancel with its ID, project and region.

   ~~~bash
   ml-autopilot reconcile --run-id "$RUN_ID"
   ~~~

2. If the model was deployed, use the endpoint description to find the deployed model ID. Undeploy it to stop its serving replicas. Delete the endpoint if this run owns it and it is no longer needed. [Vertex endpoint cleanup](https://docs.cloud.google.com/vertex-ai/docs/predictions/undeploy-model).

   ~~~bash
   gcloud ai endpoints describe "$ENDPOINT_ID" --project="$AUTOPILOT_PROJECT" --region="$AUTOPILOT_REGION"
   gcloud ai endpoints undeploy-model "$ENDPOINT_ID" --deployed-model-id="$DEPLOYED_MODEL_ID" \
     --project="$AUTOPILOT_PROJECT" --region="$AUTOPILOT_REGION"
   gcloud ai endpoints delete "$ENDPOINT_ID" --project="$AUTOPILOT_PROJECT" --region="$AUTOPILOT_REGION"
   ~~~

3. If a deploy task failed after acquiring an endpoint lock, inspect its Vertex deployment operation and endpoint. Once you have confirmed the operation has ended, remove the specific stale lock at gs://BUCKET/ml-autopilot/endpoint-locks/ENDPOINT_ID.json. The run records identify its owner. Keep subsequent deployments on that endpoint paused until the operation is resolved.

4. Delete the registry model and run objects only when the run is terminal, the model is undeployed and the artifacts may be removed under the approved retention policy. Removing the run prefix also removes the evidence files linked in Experiments and ML Metadata.

   ~~~bash
   gcloud ai models delete "ml-$RUN_ID" --project="$AUTOPILOT_PROJECT" --region="$AUTOPILOT_REGION"
   gcloud storage rm --recursive "gs://$AUTOPILOT_BUCKET/ml-autopilot/$RUN_ID/"
   ~~~

5. Retire unused image digests and Cloud Build staging objects separately after checking other runs and deployments that use them. Inspect the build details for the exact source staging bucket and object. The pipeline stores no named BigQuery scratch tables. BigQuery manages its temporary query results and the containers remove their local work directories on exit.
