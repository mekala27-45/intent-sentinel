from __future__ import annotations

import pandas as pd
import pytest

from intent_sentinel.config import AppConfig
from intent_sentinel.data.split import temporal_split


def test_temporal_split_partitions(sample_df: pd.DataFrame, tiny_config: AppConfig) -> None:
    split = temporal_split(sample_df, tiny_config)
    # Every production row is in a production month; no train month leaks in.
    assert set(split.production["Month"]).issubset(set(tiny_config.split.production_months))
    assert set(split.train["Month"]).issubset(set(tiny_config.split.train_months))
    assert set(split.validation["Month"]).issubset(set(tiny_config.split.train_months))
    total = len(split.train) + len(split.validation) + len(split.production)
    assert total == len(sample_df)


def test_empty_partition_raises(sample_df: pd.DataFrame, tiny_config: AppConfig) -> None:
    bad = tiny_config.model_copy(
        update={"split": tiny_config.split.model_copy(update={"production_months": ["Jan"]})}
    )
    with pytest.raises(ValueError, match="empty partition"):
        temporal_split(sample_df, bad)
