"""Data-drift detection from scratch: PSI + two-sample KS.

Population Stability Index (PSI) quantifies how much a feature's distribution has
moved between a reference window (training) and a current window (production):

    PSI = Σ (actual%% - expected%%) * ln(actual%% / expected%%)

Industry rule of thumb: <0.10 stable, 0.10-0.25 moderate, >0.25 significant.
For numeric features we also report the Kolmogorov-Smirnov statistic and its
p-value. Implementing these directly (rather than importing a drift framework)
keeps the dependency surface small and the maths auditable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import ks_2samp

from intent_sentinel.config import AppConfig, get_config
from intent_sentinel.logging_setup import get_logger

log = get_logger(__name__)

_EPS = 1e-6


def population_stability_index(
    expected: NDArray[np.float64], actual: NDArray[np.float64], bins: int = 10
) -> float:
    """PSI between a reference (``expected``) and current (``actual``) sample.

    Bin edges come from quantiles of the reference distribution, so bins are
    populated even for skewed features. A small epsilon avoids div-by-zero and
    log(0) when a bin is empty in one window.
    """
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if edges.size < 2:  # degenerate/constant feature
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf

    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)
    exp_pct = np.clip(exp_counts / max(exp_counts.sum(), 1), _EPS, None)
    act_pct = np.clip(act_counts / max(act_counts.sum(), 1), _EPS, None)

    psi = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return float(psi)


def _psi_categorical(expected: pd.Series, actual: pd.Series) -> float:
    exp_pct = expected.astype("object").value_counts(normalize=True)
    act_pct = actual.astype("object").value_counts(normalize=True)
    levels = exp_pct.index.union(act_pct.index)
    e = np.clip(exp_pct.reindex(levels, fill_value=0.0).to_numpy(), _EPS, None)
    a = np.clip(act_pct.reindex(levels, fill_value=0.0).to_numpy(), _EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


@dataclass
class FeatureDrift:
    feature: str
    kind: str  # "numeric" | "categorical"
    psi: float
    ks_stat: float | None
    ks_pvalue: float | None
    status: str  # "stable" | "moderate" | "alert"


def _status(psi: float, warn: float, alert: float) -> str:
    if psi >= alert:
        return "alert"
    if psi >= warn:
        return "moderate"
    return "stable"


def compute_drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    config: AppConfig | None = None,
) -> dict[str, object]:
    """Per-feature drift between a reference and current DataFrame.

    Returns a JSON-serialisable dict with per-feature stats and an overall
    verdict (the worst per-feature status), plus counts by status.
    """
    config = config or get_config()
    warn, alert, bins = config.drift.psi_warn, config.drift.psi_alert, config.drift.psi_bins

    results: list[FeatureDrift] = []
    for col in config.features.numeric:
        exp = pd.to_numeric(reference[col], errors="coerce").dropna().to_numpy(dtype=float)
        act = pd.to_numeric(current[col], errors="coerce").dropna().to_numpy(dtype=float)
        psi = population_stability_index(exp, act, bins=bins)
        ks = ks_2samp(exp, act) if exp.size and act.size else None
        results.append(
            FeatureDrift(
                feature=col,
                kind="numeric",
                psi=psi,
                ks_stat=float(ks.statistic) if ks else None,
                ks_pvalue=float(ks.pvalue) if ks else None,
                status=_status(psi, warn, alert),
            )
        )
    for col in config.features.categorical:
        psi = _psi_categorical(reference[col], current[col])
        results.append(
            FeatureDrift(
                feature=col,
                kind="categorical",
                psi=psi,
                ks_stat=None,
                ks_pvalue=None,
                status=_status(psi, warn, alert),
            )
        )

    order = {"alert": 2, "moderate": 1, "stable": 0}
    overall = max((r.status for r in results), key=lambda s: order[s], default="stable")
    by_status = {
        s: sum(1 for r in results if r.status == s) for s in ("stable", "moderate", "alert")
    }

    report = {
        "n_reference": int(len(reference)),
        "n_current": int(len(current)),
        "overall_status": overall,
        "counts_by_status": by_status,
        "thresholds": {"warn": warn, "alert": alert},
        "features": [asdict(r) for r in sorted(results, key=lambda r: r.psi, reverse=True)],
    }
    log.info("drift.report", overall=overall, **by_status)
    return report
