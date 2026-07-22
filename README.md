# genie-code-demo

Three independent Databricks components in a single repo. Each deploys and runs separately—choose the section that matches your use case.

| Component | Path | What it is |
|-----------|------|-----------|
| Content Engagement Stats ETL | `databricks.yml`, `src/` | DAB pipeline: statistical analysis (z-scores, correlations) over gold tables |
| Churn Prediction scoring | `churn-prediction-bundle/` | DAB job: daily LightGBM model scoring to predict subscriber churn |
| Smart-router LLM demo | `router-app/`, `omnigent/`, `src/router.py` | Databricks App + Omnigent agent routing by task complexity (cost vs. capability) |

---

## Prerequisites

Before running any component:

- **Databricks CLI** v0.220+: [install](https://docs.databricks.com/en/dev-tools/cli/install.html)
- **Python 3.10+** with `pip`
- **Databricks workspace access** with Unity Catalog enabled
- **Permissions:** catalog/schema read-write (all components); MLflow model registry access (churn & router); app deployment permission (router)
- **Environment setup:** Copy `databricks.yml.example` to `databricks.yml` (if present) and fill in workspace URL and token

---

## 1. Content Engagement Stats ETL

DAB pipeline that reads from two gold-layer tables, computes statistical enrichment (z-scores, Pearson/Spearman correlations, percentile ranks, composite scores) using NumPy and SciPy, and writes results to a gold statistics table.

**Requirements:**
- DBR 14.3+
- `numpy`, `scipy` (installed on cluster automatically via DAB dependencies)
- Source tables: `classic_hweaver_catalog.gold.content_roi_metrics`, `classic_hweaver_catalog.gold.viewer_journey_funnel`
- Output table: `classic_hweaver_catalog.gold.content_engagement_stats`

**Run:**
```bash
databricks bundle validate
databricks bundle deploy
databricks bundle run content_engagement_stats_job
```

---

## 2. Churn Prediction Scoring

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

---

## 3. Smart-Router LLM Demo

Implements the "cheap model for routine work, strong model for hard problems" pattern. Routes each request by task complexity to the appropriate serving endpoint, ahead of native cost-aware routing in Unity AI Gateway.

**Architecture:**
- `src/router.py` — routing logic (classifies request complexity, returns serving endpoint name)
- `router-app/` — Databricks App exposing an OpenAI-compatible `POST /chat/completions` endpoint that routes and forwards to workspace serving layer
- `omnigent/` — custom Omnigent agent definition

**Run:**
```bash
# Start the Databricks App
databricks app deploy router-app/

# Point Omnigent at the app (see omnigent/README.md for setup)
```

**Talk track & architecture:** See [omnigent/README.md](omnigent/README.md)

**Known sync point:** `src/router.py` (source of truth for routing logic) and `router-app/router.py` (app-side) are kept in sync manually. Before editing the routing logic, ensure both files are updated—test end-to-end after changes.

---

## Project Layout

```
├── databricks.yml                 # Component 1: ETL bundle config
├── src/
│   ├── content_engagement_stats_analysis.py   # Component 1: notebook
│   └── router.py                              # Component 3: routing logic (source of truth)
├── churn-prediction-bundle/       # Component 2: self-contained bundle
├── router-app/                    # Component 3: Databricks App
│   └── router.py                              # Component 3: app-side routing (keep in sync)
└── omnigent/                      # Component 3: Omnigent agent definition
    └── README.md                              # Architecture, open items, talk track
```

---

## Troubleshooting

| Issue | Cause | Fix |
|-------|-------|-----|
| `DatabricksException: Invalid catalog` | Catalog path in bundle doesn't exist | Check `databricks.yml` `name` field matches workspace catalog |
| MLflow model not found | Churn component hasn't registered a model | Register a dummy LightGBM model to MLflow first (`churn-prediction-bundle/setup.py`) |
| App routing returns 404 | Serving endpoint not deployed | Deploy serving endpoints to workspace before calling the app |

---

## Questions?

- **Component 1:** Check `src/content_engagement_stats_analysis.py` docstring
- **Component 2:** See `churn-prediction-bundle/README.md` (if present)
- **Component 3:** Read [omnigent/README.md](omnigent/README.md) for architecture, open items, and customer talk track
