# genie-code-demo

Two independent Databricks components in a single repo. Each deploys and runs separately—choose the section that matches your use case.

| Component | Path | What it is |
|-----------|------|-----------|
| Churn Prediction scoring | `churn-prediction-bundle/` | DAB job: daily LightGBM model scoring to predict subscriber churn |
| Smart-router LLM demo | `router-app/`, `omnigent/` | Databricks App + Omnigent agent routing by task complexity (cost vs. capability) |

---

## Prerequisites

Before running any component:

- **Databricks CLI** v0.220+: [install](https://docs.databricks.com/en/dev-tools/cli/install.html)
- **Python 3.10+** with `pip`
- **Databricks workspace access** with Unity Catalog enabled
- **Permissions:** catalog/schema read-write (all components); MLflow model registry access (churn & router); app deployment permission (router)
- **Environment setup:** Copy `databricks.yml.example` to `databricks.yml` (if present) and fill in workspace URL and token

---

## 1. Churn Prediction Scoring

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

## 2. Smart-Router LLM Demo

Implements the "cheap model for routine work, strong model for hard problems" pattern. Routes each request by task complexity to the appropriate serving endpoint, ahead of native cost-aware routing in Unity AI Gateway.

**Architecture:**
- `router-app/` — Databricks App exposing an OpenAI-compatible `POST /chat/completions` endpoint that routes and forwards to workspace serving layer
- `omnigent/` — custom Omnigent agent definition

**Run:**
```bash
# Start the Databricks App
databricks app deploy router-app/

# Point Omnigent at the app (see omnigent/README.md for setup)
```

**Talk track & architecture:** See [omnigent/README.md](omnigent/README.md)

---

## Project Layout

```
├── churn-prediction-bundle/       # Component 1: self-contained bundle
├── router-app/                    # Component 2: Databricks App
└── omnigent/                      # Component 2: Omnigent agent definition
    └── README.md                  # Architecture, open items, talk track
```

---

## Troubleshooting

| Issue | Cause | Fix |
|-------|-------|-----|
| `DatabricksException: Invalid catalog` | Catalog path in bundle doesn't exist | Check `databricks.yml` `name` field matches workspace catalog |
| MLflow model not found | Churn component hasn't registered a model | Register a dummy LightGBM model to MLflow first |
| App routing returns 404 | Serving endpoint not deployed | Deploy serving endpoints to workspace before calling the app |

---

## Questions?

- **Component 1:** See `churn-prediction-bundle/README.md` (if present)
- **Component 2:** Read [omnigent/README.md](omnigent/README.md) for architecture, open items, and customer talk track
