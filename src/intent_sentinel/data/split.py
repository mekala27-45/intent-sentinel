"""Temporal train / validation / production split.

We deliberately split by calendar month rather than randomly. Early-year traffic
becomes the training pool; the holiday season (Oct-Dec) is held out as unseen
"production" traffic. This mirrors how a model actually ages in deployment and
gives the drift monitor a *real* distribution shift to detect.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from intent_sentinel.config import AppConfig, get_config
from intent_sentinel.logging_setup import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class SplitData:
    """The three labelled partitions produced by :func:`temporal_split`."""

    train: pd.DataFrame
    validation: pd.DataFrame
    production: pd.DataFrame

    def summary(self) -> dict[str, int]:
        return {
            "train": len(self.train),
            "validation": len(self.validation),
            "production": len(self.production),
        }


def temporal_split(df: pd.DataFrame, config: AppConfig | None = None) -> SplitData:
    """Split ``df`` into train / validation / production partitions.

    Raises ``ValueError`` if either the training or production month set is empty
    after filtering (guards against a silently useless split).
    """
    config = config or get_config()
    months = df["Month"]
    train_pool = df[months.isin(config.split.train_months)].reset_index(drop=True)
    production = df[months.isin(config.split.production_months)].reset_index(drop=True)

    if train_pool.empty or production.empty:
        raise ValueError(
            "Temporal split produced an empty partition. "
            f"train_pool={len(train_pool)}, production={len(production)}. "
            "Check split.train_months / split.production_months against the data."
        )

    target = config.data.target
    train, validation = train_test_split(
        train_pool,
        test_size=config.split.validation_fraction,
        random_state=config.split.random_state,
        stratify=train_pool[target],
    )
    split = SplitData(
        train=train.reset_index(drop=True),
        validation=validation.reset_index(drop=True),
        production=production,
    )
    log.info("split.done", **split.summary())
    return split
