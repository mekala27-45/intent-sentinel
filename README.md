<div align="center">

# 🛡️ IntentSentinel

**Predict online purchase intent from a browsing session — and stand guard over model drift once it's in production.**

[![CI](https://github.com/mekala27-45/intent-sentinel/actions/workflows/ci.yml/badge.svg)](https://github.com/mekala27-45/intent-sentinel/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Typed: mypy strict](https://img.shields.io/badge/typed-mypy%20strict-2a6db2.svg)](http://mypy-lang.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

### ▶️ [**Live demo — Hugging Face Spaces**](https://huggingface.co/spaces/mekalaajayk/intent-sentinel)

</div>

> **The wow:** a real end-to-end ML system where the interesting result isn't the accuracy — it's that the model **measurably degrades from 0.96 to 0.84 ROC-AUC** when the holiday season arrives, and the built-in drift monitor **explains why** (a 14× jump in the `SpecialDay` distribution). Training, tracking, serving, and monitoring, all reproducible with one command.

---

## The problem

An online store wants to know, **mid-session**, how likely a visitor is to purchase — so it can prioritize live-chat, offers, or retargeting budget. That's a classic imbalanced tabular classification problem (~15.5% of sessions convert). The *hard* part isn't fitting a model once; it's knowing when that model has quietly gone stale in production. IntentSentinel does both.

## What makes it production-grade (not a notebook)

- **Honest temporal evaluation.** The model trains on Feb–Sep traffic and is judged on **Oct–Dec traffic it has never seen** — the same way a deployed model actually ages. No random-split leakage, no inflated numbers.
- **Drift detection from scratch.** Population Stability Index + two-sample Kolmogorov–Smirnov, implemented and unit-tested in ~80 lines — auditable, not a black box.
- **A quality gate that can fail the build.** Training exits non-zero if held-out ROC-AUC drops below the configured floor, so CI never green-lights a broken model.
- **Experiment tracking + registry.** Every run is logged to MLflow (params, metrics, model) and registered to the model registry (SQLite backend).
- **Typed, tested, containerized.** `mypy --strict`, `ruff`, `black`, 18 tests, a multi-stage Dockerfile, and green CI.

## Architecture

```mermaid
flowchart LR
    A[UCI dataset<br/>SHA-256 verified] --> B[Temporal split<br/>train / val / prod]
    B --> C[FeaturePreparer<br/>impute + freeze categoricals]
    C --> D[LightGBM<br/>early stopping]
    D --> E{Quality gate<br/>ROC-AUC ≥ 0.88}
    E -- pass --> F[MLflow<br/>track + register]
    E -- pass --> G[(artifacts/<br/>model.joblib)]
    G --> H[FastAPI service<br/>/predict /health /metrics]
    B --> I[Drift monitor<br/>PSI + KS]
    I --> J[drift_report.json<br/>ALERT / stable]
    H --> K[Prometheus metrics<br/>+ structured logs]
```

## Results — real, measured numbers

Trained on the [UCI Online Shoppers Purchasing Intention dataset](https://archive.ics.uci.edu/dataset/468) (12,330 sessions). Split: **5,644 train / 1,412 validation / 5,274 production** (holiday months held out). LightGBM, decision threshold **0.68** tuned for F1 on validation.

| Metric | Validation (Feb–Sep) | Production (Oct–Dec, unseen) |
|---|---:|---:|
| **ROC-AUC** | **0.960** | **0.844** |
| PR-AUC | 0.789 | 0.668 |
| F1 | 0.729 | 0.569 |
| Precision | 0.716 | 0.707 |
| Recall | 0.742 | 0.476 |
| Brier score | 0.057 | 0.112 |

**The ~0.12 ROC-AUC drop is the point.** It's not a bug — it's real temporal drift, and the monitor pinpoints the cause:

| Feature | PSI (train → production) | Status |
|---|---:|---|
| `SpecialDay` | **1.40** | 🔴 ALERT |
| `TrafficType` | **0.71** | 🔴 ALERT |
| 14 other features | < 0.10 | 🟢 stable |

`SpecialDay` (proximity to a special date) and `TrafficType` (acquisition channel) shift massively going into the holidays — exactly the features you'd expect to move, and a concrete, defensible reason to schedule a retrain. *(PSI convention: <0.10 stable, 0.10–0.25 moderate, >0.25 significant.)*

## Quickstart

No Python on your machine? **Everything runs in Docker.**

```bash
# 1. Train (downloads + verifies data, logs to MLflow, writes artifacts/) and
#    generate the drift report — one command:
docker compose run --rm pipeline

# 2. Serve the API + MLflow UI:
docker compose up api mlflow
#   API      -> http://localhost:8000/docs   (interactive Swagger UI)
#   MLflow   -> http://localhost:5000        (runs, metrics, registered model)
```

With Python 3.12 installed you can instead use the Makefile:

```bash
make setup      # install deps + package
make all        # data -> train -> drift -> test
make serve      # uvicorn on :8000
```

### Predict

```bash
curl -s http://localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "Administrative": 2, "Administrative_Duration": 80.0,
  "Informational": 0, "Informational_Duration": 0.0,
  "ProductRelated": 31, "ProductRelated_Duration": 1200.5,
  "BounceRates": 0.01, "ExitRates": 0.03, "PageValues": 12.4, "SpecialDay": 0.0,
  "OperatingSystems": 2, "Browser": 2, "Region": 1, "TrafficType": 3,
  "VisitorType": "Returning_Visitor", "Weekend": false
}'
```

Real, verified responses from the running service:

| Session | Response |
|---|---|
| High-intent (above, `PageValues=12.4`) | `{"purchase_probability": 0.796, "will_purchase": true, "threshold": 0.68, ...}` |
| Low-intent bounce (`ProductRelated=1, BounceRates=0.2`) | `{"purchase_probability": 0.016, "will_purchase": false, ...}` |

Prometheus metrics (request counts, latency histogram, live prediction-score distribution) are exposed at `/metrics`.

> **Live demo:** the container is deploy-ready for Hugging Face Spaces / Render / Fly.io — a live URL is one `docker push` away once a host token is configured (see the deployment note in the repo's release checklist).

## Project layout

```
src/intent_sentinel/
  config.py            typed config (pydantic) + env settings
  logging_setup.py     structured JSON logging (structlog)
  data/                download+checksum, temporal split
  features/            FeaturePreparer (sklearn transformer)
  models/              training orchestrator + evaluation/threshold
  monitoring/          PSI + KS drift detection (from scratch)
  serving/             FastAPI app, predictor, request/response schemas
tests/                 18 unit + integration tests (offline, synthetic)
```

## Tech stack

Python 3.12 · LightGBM · scikit-learn · MLflow · FastAPI · Pydantic v2 · structlog · Prometheus · pytest · Docker · GitHub Actions

## Documentation

- **[ARCHITECTURE.md](ARCHITECTURE.md)** — design decisions and the tradeoffs behind them.
- **[INTERVIEW.md](INTERVIEW.md)** — talking points, the hardest problem, and what I'd do with more time.

## Data & license

Sakar, C.O., Polat, S.O., Katircioglu, M. et al. *"Online Shoppers Purchasing Intention Dataset."* UCI Machine Learning Repository, 2018. CC BY 4.0. The loader pins the file's SHA-256 so every clone trains on identical bytes.

Code is released under the [MIT License](LICENSE).
