# genie-code-demo

Two independent Databricks Asset Bundles for a media/streaming analytics platform, both operating on `classic_hweaver_catalog`.

## Bundles

### 1. Content Engagement Stats (root bundle)

ETL pipeline that reads from two gold-layer tables, performs statistical analysis (z-scores, Pearson/Spearman correlations, percentile ranks, composite scoring) using NumPy and SciPy, and writes enriched results to `classic_hweaver_catalog.gold.content_engagement_stats`.

**Source tables**
- `classic_hweaver_catalog.silver.content_roi_metrics`
- `classic_hweaver_catalog.gold.viewer_journey_funnel`

**Output table**
- `classic_hweaver_catalog.gold.content_engagement_stats`

**Files**
```
├── databricks.yml                              # DAB bundle configuration & job definition
└── src/
    └── content_engagement_stats_analysis.py    # Analysis notebook
```

**Deployment**
```bash
databricks bundle validate
databricks bundle deploy
databricks bundle run content_engagement_stats_job
```

### 2. Churn Prediction (`churn-prediction-bundle/`)

Daily scoring job that loads the latest LightGBM churn model from MLflow, builds a feature matrix from silver-layer tables, scores all current subscribers, and writes churn risk predictions to `classic_hweaver_catalog.gold.churn_predictions`.

**Model**
- `classic_hweaver_catalog.gold.churn_prediction` (latest run loaded from the MLflow experiment `/Users/haley.weaver@databricks.com/churn_prediction`)

**Source tables**
- `classic_hweaver_catalog.silver.users`
- `classic_hweaver_catalog.silver.viewing_sessions`
- `classic_hweaver_catalog.silver.user_current_subscription`

**Output table**
- `classic_hweaver_catalog.gold.churn_predictions`

**Schedule**
- `daily_churn_scoring` job runs daily at 06:00 UTC, emails `haley.weaver@databricks.com` on failure, 1 retry, 30-minute timeout

**Files**
```
churn-prediction-bundle/
├── databricks.yml                                 # DAB bundle configuration (dev/prod targets)
├── resources/
│   └── churn_inference_job.yml                    # Job & schedule definition
└── src/
    └── churn_prediction_inference.py              # Scoring notebook
```

**Deployment**
```bash
cd churn-prediction-bundle
databricks bundle validate
databricks bundle deploy -t dev   # or -t prod
databricks bundle run daily_churn_scoring
```
