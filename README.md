# genie-code-demo

A Databricks project containing two independent [Databricks Asset Bundles (DABs)](https://docs.databricks.com/dev-tools/bundles/) for streaming-media analytics. Both write into the `classic_hweaver_catalog` Unity Catalog.

| Bundle | Location | Purpose |
| --- | --- | --- |
| `genie-code-demo` | repo root | Content Engagement Stats ETL |
| `churn-prediction` | `churn-prediction-bundle/` | Daily churn prediction scoring |

## Project structure

```
├── databricks.yml                                  # Bundle 1: content engagement (config + inline job)
├── src/
│   └── content_engagement_stats_analysis.py        # Analysis notebook
└── churn-prediction-bundle/                         # Bundle 2: churn prediction
    ├── databricks.yml                              # Bundle config + dev/prod targets
    ├── resources/
    │   └── churn_inference_job.yml                 # Scheduled job definition
    └── src/
        └── churn_prediction_inference.py           # Inference notebook
```

Each bundle has its own `databricks.yml` and deploys independently — `cd` into the relevant directory before running `databricks bundle` commands.

---

## Bundle 1 — Content Engagement Stats ETL

Reads from two gold-layer tables, performs statistical analysis (z-scores, Pearson/Spearman correlations, percentile ranks, composite scoring) using NumPy and SciPy, and writes enriched results to `classic_hweaver_catalog.gold.content_engagement_stats`.

### Source tables
- `classic_hweaver_catalog.gold.content_roi_metrics`
- `classic_hweaver_catalog.gold.viewer_journey_funnel`

### Output table
- `classic_hweaver_catalog.gold.content_engagement_stats`

### Configuration
The job `content_engagement_stats_job` is defined inline in the root `databricks.yml`. No named targets are configured, so deploys use the bundle default.

### Deployment
Run from the repo root:

```bash
# Validate the bundle
databricks bundle validate

# Deploy to your target workspace
databricks bundle deploy

# Run the job
databricks bundle run content_engagement_stats_job
```

---

## Bundle 2 — Churn Prediction

Loads the latest trained LightGBM model from MLflow and scores all current subscribers for churn risk on a daily schedule.

### What it does
1. Loads the most recent MLflow run from experiment `/Users/haley.weaver@databricks.com/churn_prediction`, along with its stored `optimal_threshold`.
2. Builds a feature matrix from the silver tables (aggregating viewing sessions per user and one-hot encoding categoricals, aligned to the model's training features).
3. Scores every subscriber, producing `churn_probability`, a bucketed `churn_risk` (Low / Medium / High / Critical), and a binary `predicted_churn`.
4. Writes predictions plus metadata (`scored_at`, `model_run_id`, `threshold`) to the gold output table.

### Model
- `classic_hweaver_catalog.gold.churn_prediction` (loaded via MLflow — the most recent run is used; no explicit version/stage pinning)

### Source tables
- `classic_hweaver_catalog.silver.users`
- `classic_hweaver_catalog.silver.user_current_subscription`
- `classic_hweaver_catalog.silver.viewing_sessions`

### Output table
- `classic_hweaver_catalog.gold.churn_predictions`

### Job & schedule
The `daily_churn_scoring` job (`resources/churn_inference_job.yml`) runs daily at **06:00 UTC**, with failure email notifications, up to 1 retry, and a 30-minute timeout.

### Targets
| Target | Mode | Workspace root |
| --- | --- | --- |
| `dev` (default) | development | `/Users/haley.weaver@databricks.com/.bundle/${bundle.name}/${bundle.target}` |
| `prod` | production | `/Shared/.bundle/${bundle.name}/${bundle.target}` (runs as `haley.weaver@databricks.com`) |

### Deployment
Run from `churn-prediction-bundle/`:

```bash
cd churn-prediction-bundle

# Validate the bundle
databricks bundle validate

# Deploy (defaults to the dev target)
databricks bundle deploy

# Deploy to production
databricks bundle deploy -t prod

# Run the job on demand
databricks bundle run daily_churn_scoring
```
