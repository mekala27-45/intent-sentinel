# Interview Prep — IntentSentinel

Your cheat sheet for defending this project in a technical screen. Every number here is measured, not invented.

## The 30-second pitch

> "IntentSentinel predicts whether an e-commerce session will convert, but the point of the project is *operating* the model, not just training it. I evaluate it the honest way — train on early-year traffic, test on the holiday season it's never seen — and it drops from **0.96 to 0.84 ROC-AUC**. Then a from-scratch drift monitor explains the drop: two features, `SpecialDay` and `TrafficType`, shift hard going into the holidays (PSI 1.40 and 0.71). So it's an end-to-end system: reproducible training, MLflow tracking and registry, a FastAPI service with Prometheus metrics, and drift detection — all containerized with green CI."

## The headline numbers (know these cold)

| | Validation (Feb–Sep) | Production (Oct–Dec, unseen) |
|---|---:|---:|
| ROC-AUC | 0.960 | 0.844 |
| PR-AUC | 0.789 | 0.668 |
| F1 @ 0.68 | 0.729 | 0.569 |

- Dataset: UCI Online Shoppers, 12,330 sessions, **15.5%** positive.
- Split: 5,644 train / 1,412 val / 5,274 production.
- Drift: `SpecialDay` PSI **1.40**, `TrafficType` PSI **0.71**; 14/16 features stable.

## The hardest problem I solved

**Making training and serving apply *identical* preprocessing, while keeping LightGBM's native categorical handling — and never crashing on unseen categories in production.**

A normal `ColumnTransformer` returns a NumPy array and discards the pandas `category` dtype that LightGBM needs for categorical splits. My `FeaturePreparer` keeps a DataFrame and **freezes the category levels at fit time**. At inference, a category the model never saw (say, a new browser version) maps to `NaN`, which LightGBM handles as missing — so a novel value degrades gracefully instead of throwing. Because preprocessing and the model live in one `sklearn` Pipeline, the training path and the serving path are provably the same code. This is the classic training/serving-skew bug, designed out by construction.

## Tradeoffs I'd defend

- **Temporal split over random split.** I *chose* the worse-looking number because it's the true one. A random split would have reported ~0.96 everywhere and hidden the drift — which is the whole point of the project.
- **LightGBM over a neural net.** For 12k rows of tabular data, GBMs win on accuracy, latency, and simplicity. Reaching for deep learning here would signal I optimize for résumé keywords over the problem.
- **From-scratch PSI/KS over a drift library.** Smaller dependency surface, explicit thresholds, and I can derive the PSI formula on a whiteboard.
- **SQLite MLflow backend.** Enough to exercise the real registry API with zero infra; I'd swap in Postgres + S3 artifact store for a team.
- **Threshold frozen from validation.** Reporting F1 at a threshold I couldn't know in production would be cheating; 0.68 is what the API actually serves.

## Questions I expect, and my answers

**"Why is recall so much lower in production (0.74 → 0.48)?"**
The score distribution shifts under drift, so the fixed 0.68 threshold — tuned on the calmer training period — becomes conservative during the holidays. That's *exactly* the signal to retrain or recalibrate the threshold on recent data. The drift report is what tells me to do it.

**"Is 0.84 production ROC-AUC good?"**
It's honest. Ranking is still strong; the degradation is the finding, not a failure. The system's value is that it *quantifies and explains* the degradation instead of hiding it.

**"How would you detect drift without labels in real time?"**
I already emit a Prometheus histogram of predicted probabilities at `/metrics`. A shift in that distribution is a label-free early warning. PSI on incoming features is the batch complement.

**"How do you know your metrics are real?"**
`docker compose run --rm pipeline` reproduces them from a SHA-256-pinned dataset with fixed seeds. The numbers in the README come straight out of `artifacts/metadata.json`.

**"What breaks at 100× the traffic?"**
Per-request scoring is fine to a few k RPS on CPU (millisecond inference). Beyond that: batch/micro-batch requests, add a model cache, and move drift computation to a scheduled job over logged features rather than on the request path.

## What I'd do with more time

1. **Close the loop:** trigger a retrain automatically when the drift report flips to ALERT (schedule the pipeline via GitHub Actions/Airflow, gated by the quality gate).
2. **Threshold recalibration** on a rolling recent window instead of a frozen value.
3. **SHAP explanations** on `/predict` so a business user sees *why* a session scored high.
4. **A small Streamlit dashboard** visualizing PSI per feature over time.
5. **Postgres + S3** MLflow backend and a champion/challenger promotion flow in the registry.
6. **Calibration:** the Brier score is decent (0.057 val), but I'd add isotonic calibration and reliability curves if downstream systems consume the probability directly.

## Two-minute whiteboard: how PSI works

For a feature, bin the reference (training) values by quantiles. For each bin `i`, compute the reference proportion `e_i` and the current proportion `a_i`. Then

```
PSI = Σ_i (a_i − e_i) · ln(a_i / e_i)
```

Each term is large when a bin's mass moved a lot *and* moved proportionally. Convention: <0.10 stable, 0.10–0.25 moderate, >0.25 significant. `SpecialDay` scores 1.40 because holiday proximity is near-zero for most of the year and spikes in Q4 — the mass relocates almost entirely.
