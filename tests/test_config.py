from __future__ import annotations

from intent_sentinel.config import get_config, load_config


def test_config_loads_and_validates() -> None:
    config = load_config()
    assert config.data.target == "Revenue"
    assert config.split.train_months and config.split.production_months
    # train and production months must not overlap (no leakage of the split).
    assert not set(config.split.train_months) & set(config.split.production_months)


def test_feature_columns_exclude_month() -> None:
    config = get_config()
    assert "Month" not in config.features.all_columns
    assert len(config.features.all_columns) == len(config.features.numeric) + len(
        config.features.categorical
    )
