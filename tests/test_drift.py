from __future__ import annotations

import numpy as np
import pandas as pd

from intent_sentinel.config import AppConfig
from intent_sentinel.monitoring.drift import compute_drift_report, population_stability_index


def test_psi_zero_for_identical_distribution() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=5000)
    assert population_stability_index(x, x.copy()) < 0.01


def test_psi_flags_large_shift() -> None:
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    cur = rng.normal(3, 1, 5000)  # mean shifted by 3 sigma
    assert population_stability_index(ref, cur) > 0.25


def test_drift_report_structure_and_status(sample_df: pd.DataFrame, tiny_config: AppConfig) -> None:
    ref = sample_df.copy()
    cur = sample_df.copy()
    cur["PageValues"] = cur["PageValues"] + 50  # force a significant shift
    report = compute_drift_report(ref, cur, tiny_config)

    assert report["overall_status"] in {"stable", "moderate", "alert"}
    assert report["overall_status"] == "alert"
    features = {f["feature"]: f for f in report["features"]}  # type: ignore[index]
    assert features["PageValues"]["status"] == "alert"
    assert set(report["counts_by_status"]) == {"stable", "moderate", "alert"}  # type: ignore[arg-type]
