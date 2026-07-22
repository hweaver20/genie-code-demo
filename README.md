# genie-code-demo

Databricks Churn Prediction scoring pipeline using LightGBM.

## Prerequisites

- **Databricks CLI** v0.220+: [install](https://docs.databricks.com/en/dev-tools/cli/install.html)
- **Python 3.10+** with `pip`
- **Databricks workspace access** with Unity Catalog enabled
- **Permissions:** catalog/schema read-write, MLflow model registry access
- **Environment setup:** Copy `databricks.yml.example` to `databricks.yml` (if present) and fill in workspace URL and token

## Churn Prediction Scoring

Self-contained DAB that loads the latest LightGBM model from MLflow and scores all current subscribers daily (6:00 UTC), writing predictions to `classic_hweaver_catalog.gold.churn_predictions`. Includes dev/prod targets, retries, timeout (30 min), and failure email notification.

**Run (dev):**
```bash
cd churn-prediction-bundle
databricks bundle validate
databricks bundle deploy -t dev
databricks bundle run -t dev churn_scoring_job
```

**Run (prod):**
```bash
databricks bundle deploy -t prod
databricks bundle run -t prod churn_scoring_job
```

## Troubleshooting

| Issue | Cause | Fix |
|-------|-------|-----|
| `DatabricksException: Invalid catalog` | Catalog path in bundle doesn't exist | Check `databricks.yml` `name` field matches workspace catalog |
| MLflow model not found | Model not yet registered | Register a LightGBM model to MLflow first |
