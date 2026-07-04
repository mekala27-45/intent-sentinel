from __future__ import annotations

import numpy as np
import pandas as pd

from intent_sentinel.config import get_config
from intent_sentinel.features.pipeline import build_feature_preparer


def test_preparer_imputes_numeric_and_freezes_categories(sample_df: pd.DataFrame) -> None:
    features = get_config().features
    prep = build_feature_preparer(features)
    prep.fit(sample_df)

    test = sample_df.head(5).copy()
    test.loc[test.index[0], "PageValues"] = np.nan  # introduce a missing value
    out = prep.transform(test)

    assert list(out.columns) == features.all_columns
    assert not out["PageValues"].isna().any()  # imputed
    for col in features.categorical:
        assert isinstance(out[col].dtype, pd.CategoricalDtype)


def test_unseen_category_maps_to_nan(sample_df: pd.DataFrame) -> None:
    features = get_config().features
    prep = build_feature_preparer(features).fit(sample_df)

    row = sample_df.head(1).copy()
    row["VisitorType"] = "A_Brand_New_Visitor_Type"
    out = prep.transform(row)
    # Unseen level -> NaN category (LightGBM treats as missing, never crashes).
    assert out["VisitorType"].isna().all()
