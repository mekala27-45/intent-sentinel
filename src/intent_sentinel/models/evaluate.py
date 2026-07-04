"""Metrics and decision-threshold selection.

We separate the *ranking* quality of the model (ROC-AUC, PR-AUC — threshold-free)
from its *operating point* (precision/recall/F1 at a chosen threshold). The
threshold is tuned once on validation and then frozen, so production numbers are
reported at the same operating point the API actually uses.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

FloatArray = NDArray[np.float64]


def compute_metrics(
    y_true: NDArray[np.int_], y_proba: FloatArray, threshold: float
) -> dict[str, float]:
    """Return threshold-free and operating-point metrics as a flat dict."""
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "brier": float(brier_score_loss(y_true, y_proba)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold": float(threshold),
        "positive_rate": float(y_pred.mean()),
    }


def tune_threshold(y_true: NDArray[np.int_], y_proba: FloatArray, metric: str = "f1") -> float:
    """Sweep candidate thresholds and return the one maximizing ``metric``.

    Only F1 is supported today; the ``metric`` arg keeps the call site honest
    and the extension point obvious.
    """
    if metric != "f1":
        raise ValueError(f"Unsupported threshold metric: {metric!r}")
    candidates = np.unique(np.round(y_proba, 3))
    if candidates.size > 512:
        candidates = np.quantile(y_proba, np.linspace(0.01, 0.99, 512))
    best_threshold, best_score = 0.5, -1.0
    for thr in candidates:
        score = f1_score(y_true, (y_proba >= thr).astype(int), zero_division=0)
        if score > best_score:
            best_threshold, best_score = float(thr), float(score)
    return best_threshold
