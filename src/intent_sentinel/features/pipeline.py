"""Feature preparation as a scikit-learn transformer.

``FeaturePreparer`` returns a DataFrame (not a bare ndarray) so that LightGBM can
consume categorical columns natively via the pandas ``category`` dtype. Category
levels are frozen at ``fit`` time; unseen levels at inference become NaN, which
LightGBM handles as "missing" — so the serving path never crashes on a browser
or traffic type it has not seen before.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from intent_sentinel.config import FeaturesConfig


class FeaturePreparer(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """Impute numeric NaNs (median) and cast categoricals to a frozen dtype."""

    def __init__(self, numeric: list[str], categorical: list[str]) -> None:
        self.numeric = numeric
        self.categorical = categorical

    def fit(self, X: pd.DataFrame, y: Any = None) -> FeaturePreparer:
        self.medians_: dict[str, float] = {
            col: float(pd.to_numeric(X[col], errors="coerce").median()) for col in self.numeric
        }
        self.categories_: dict[str, list[Any]] = {
            col: sorted(X[col].astype("object").dropna().unique().tolist())
            for col in self.categorical
        }
        self.feature_names_: list[str] = [*self.numeric, *self.categorical]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)
        for col in self.numeric:
            out[col] = pd.to_numeric(X[col], errors="coerce").fillna(self.medians_[col])
        for col in self.categorical:
            out[col] = pd.Categorical(X[col].astype("object"), categories=self.categories_[col])
        return out[self.feature_names_]

    def get_feature_names_out(self, input_features: Any = None) -> list[str]:
        return list(self.feature_names_)


def build_feature_preparer(features: FeaturesConfig) -> FeaturePreparer:
    return FeaturePreparer(numeric=features.numeric, categorical=features.categorical)
