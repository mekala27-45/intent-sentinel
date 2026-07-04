"""Shared fixtures. Synthetic data mirrors the real schema so tests run offline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from intent_sentinel.config import AppConfig, get_config

RNG_SEED = 7
_TRAIN_MONTHS = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep"]
_PROD_MONTHS = ["Oct", "Nov", "Dec"]
_VISITOR = ["Returning_Visitor", "New_Visitor", "Other"]


def _make_dataset(n: int, rng: np.random.Generator) -> pd.DataFrame:
    page_values = rng.exponential(scale=6.0, size=n)
    product_related = rng.poisson(lam=18, size=n)
    bounce = rng.beta(1.2, 30, size=n)
    exit_rates = bounce + rng.beta(1.2, 30, size=n)
    months = rng.choice(_TRAIN_MONTHS + _PROD_MONTHS, size=n)

    # Real signal: purchase likelihood rises with PageValues & product views.
    logit = -2.6 + 0.16 * page_values + 0.02 * product_related - 8.0 * bounce
    prob = 1.0 / (1.0 + np.exp(-logit))
    revenue = rng.random(n) < prob

    return pd.DataFrame(
        {
            "Administrative": rng.poisson(2, n),
            "Administrative_Duration": rng.exponential(60, n),
            "Informational": rng.poisson(0.5, n),
            "Informational_Duration": rng.exponential(20, n),
            "ProductRelated": product_related,
            "ProductRelated_Duration": product_related * rng.exponential(40, n),
            "BounceRates": bounce,
            "ExitRates": np.clip(exit_rates, 0, 1),
            "PageValues": page_values,
            "SpecialDay": rng.choice([0.0, 0.2, 0.4, 0.6, 0.8, 1.0], n),
            "Month": months,
            "OperatingSystems": rng.integers(1, 5, n),
            "Browser": rng.integers(1, 6, n),
            "Region": rng.integers(1, 10, n),
            "TrafficType": rng.integers(1, 7, n),
            "VisitorType": rng.choice(_VISITOR, n),
            "Weekend": rng.random(n) < 0.25,
            "Revenue": revenue,
        }
    )


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """~1500 synthetic sessions with a learnable purchase signal."""
    rng = np.random.default_rng(RNG_SEED)
    return _make_dataset(1500, rng)


@pytest.fixture
def tiny_config() -> AppConfig:
    """Real config with a smaller/faster model and a relaxed gate for tests."""
    base = get_config()
    params = {**base.model.params, "n_estimators": 80, "learning_rate": 0.1}
    return base.model_copy(
        update={
            "model": base.model.model_copy(update={"params": params, "early_stopping_rounds": 20}),
            "evaluation": base.evaluation.model_copy(update={"min_roc_auc": 0.55}),
        }
    )
