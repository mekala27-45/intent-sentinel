# Architecture & Design Decisions

This document explains *how* IntentSentinel is built and, more importantly, *why* — the tradeoffs a senior engineer should be able to defend.

## System overview

IntentSentinel is a single Python package (`src/intent_sentinel`) with a strict separation between **offline** concerns (data → split → train → evaluate → track) and **online** concerns (load model → serve predictions → emit metrics). A third axis, **monitoring**, compares the offline training distribution against the online/production distribution.

```
data ─► split ─► features ─► model ─► evaluate ─► MLflow + artifacts
                                                        │
                                              serving (FastAPI) ─► /predict /metrics
                                                        │
                              monitoring (PSI + KS) ─► drift_report.json
```

Every stage is a small, independently testable module with typed inputs and outputs. Configuration is centralized in `config/config.yaml` and validated into a typed `AppConfig` (pydantic) at load time, so a malformed config fails fast with a clear error rather than deep inside training.

## Key decisions

### 1. Temporal split instead of a random split
**Decision:** train on Feb–Sep, validate on a stratified 20% of that pool, and hold out **Oct–Dec entirely** as "production" traffic.

**Why:** a random split leaks the future into the past. A model evaluated on a random slice looks better than it will ever be in deployment, because the evaluation set is drawn from the same time period (and thus the same promotions, traffic mix, and seasonality) as training. Splitting by time reproduces the real deployment condition — *the world moves on after you ship* — and it's exactly what makes the drift story real: production ROC-AUC is **0.844 vs 0.960** on validation, a gap you would never see with a random split.

**Tradeoff:** fewer training rows and a harder-looking number. That honesty is the feature, not a bug — it's the number the candidate can defend.

### 2. `Month` is excluded from the feature set
`Month` *defines* the split. If it were also a feature, the model could learn "December ⇒ different base rate" and partially memorize the split boundary, muddying both the metrics and the drift analysis. It's used for partitioning only.

### 3. LightGBM over a deep net
Tabular data with ~12k rows and mixed numeric/categorical columns is the home turf of gradient-boosted trees: strong accuracy, native categorical handling, native missing-value handling, millisecond inference on CPU, and no GPU required. A neural network here would be more code, slower, and no more accurate. Depth-for-depth's-sake would be the wrong call.

### 4. `FeaturePreparer` returns a DataFrame, not an ndarray
A standard `ColumnTransformer` emits a bare NumPy array, which throws away the pandas `category` dtype LightGBM uses for native categorical splits. Instead, `FeaturePreparer` (a small `BaseEstimator`/`TransformerMixin`) **freezes category levels at `fit` time** and re-applies them at `transform` time. Unseen levels at inference (a browser or traffic type not in training) become `NaN`, which LightGBM treats as missing — so the serving path **never crashes on novel input**. The whole thing is one `sklearn` Pipeline, so training and serving apply identical preprocessing by construction.

### 5. Drift detection implemented from scratch
PSI and the two-sample KS test are ~80 lines with `numpy`/`scipy`. Pulling in a drift framework would add a heavy dependency and hide the math. Implementing it directly keeps the dependency surface small, makes the thresholds explicit and auditable, and — candidly — is far more defensible in an interview than "I called `.run()` on a library."

- **PSI** uses **reference-quantile bin edges** so bins stay populated on skewed features (e.g., `PageValues`), with an epsilon floor to avoid `log(0)`.
- **KS** adds a distribution-shape signal and a p-value for numeric features.
- Categorical drift uses a level-frequency PSI over the union of levels.

### 6. Threshold is tuned once, then frozen
The model's *ranking* quality (ROC-AUC, PR-AUC) is threshold-free. The *operating point* (precision/recall/F1) depends on a threshold, which is tuned for F1 on validation (**0.68**) and then frozen — production metrics are reported at the same operating point the API actually serves. Reporting F1 at an oracle threshold you couldn't know in production would be dishonest.

### 7. A quality gate that fails the build
`run_training` raises (and the CLI exits non-zero) if validation ROC-AUC drops below `evaluation.min_roc_auc` (0.88). This turns "the model silently got worse" into a red build — the MLOps version of a failing test.

### 8. MLflow with a SQLite backend
The **model registry** requires a database-backed store; a pure file store can't register models. SQLite gives a zero-infrastructure backend that still exercises the real registry API (`intent-sentinel` is registered and versioned), and registration is wrapped defensively so a registry hiccup degrades to a plain logged model rather than failing training.

### 9. Fail-safe serving
The API loads the model once at startup. If no model is present it **still starts** and returns `503` from `/predict` while `/health` reports `model_loaded: false`. A fresh deployment is observable and degrades gracefully instead of crash-looping.

## Observability

- **Structured logs** (`structlog`) — JSON in production, pretty console locally. Every stage emits a typed event (`split.done`, `train.metrics`, `drift.report`, `api.predict`).
- **Prometheus metrics** at `/metrics` — request counter by outcome, a latency histogram, and a **histogram of predicted probabilities**. That last one is a cheap online drift signal: if the score distribution shifts, you see it without labels.

## Testing strategy

18 tests, all offline (synthetic data mirroring the real schema), so CI needs no network:
- **Unit:** checksum/caching, temporal split invariants, feature preparation (imputation, frozen categories, unseen-level handling), metrics ranges, threshold tuning, PSI/KS behavior.
- **Integration:** a full `run_training` on synthetic data (asserts artifacts + gate), and the FastAPI app via `TestClient` (health, predict, 503-without-model, 422-on-invalid-input).

## Reproducibility

Pinned dependencies, a SHA-256-verified dataset, fixed seeds, a multi-stage Dockerfile (native `aarch64` and `amd64`), and a one-command `docker compose run --rm pipeline`. A stranger reproduces the exact numbers in this repo.

## What this deliberately does *not* do

- No online/streaming feature store — batch scoring per request is right for this problem's scale.
- No automated retraining trigger — the drift report is the signal; wiring it to a scheduler is the obvious next step (see [INTERVIEW.md](INTERVIEW.md)).
- No distributed training — 12k rows train in seconds on one core.
