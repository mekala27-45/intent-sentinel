from __future__ import annotations

import numpy as np

from intent_sentinel.models.evaluate import compute_metrics, tune_threshold


def test_compute_metrics_ranges() -> None:
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=500)
    # Proba correlated with the label so AUC is clearly > 0.5.
    y_proba = np.clip(y_true * 0.6 + rng.random(500) * 0.4, 0, 1)
    m = compute_metrics(y_true, y_proba, threshold=0.5)
    assert 0.0 <= m["roc_auc"] <= 1.0
    assert m["roc_auc"] > 0.7
    assert set(m) >= {"roc_auc", "pr_auc", "brier", "precision", "recall", "f1"}


def test_tune_threshold_beats_default_on_imbalance() -> None:
    # Heavily imbalanced: a naive 0.5 threshold yields F1=0; tuning must do better.
    y_true = np.array([0] * 90 + [1] * 10)
    y_proba = np.concatenate([np.full(90, 0.2), np.full(10, 0.45)])
    thr = tune_threshold(y_true, y_proba, "f1")
    assert thr <= 0.45
    tuned_pred = (y_proba >= thr).astype(int)
    assert tuned_pred.sum() > 0  # actually predicts positives
