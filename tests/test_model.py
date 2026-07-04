from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from intent_sentinel.config import AppConfig, Settings
from intent_sentinel.models.train import run_training
from intent_sentinel.serving.predictor import load_predictor

pytestmark = pytest.mark.integration

_EXAMPLE = {
    "Administrative": 2,
    "Administrative_Duration": 80.0,
    "Informational": 0,
    "Informational_Duration": 0.0,
    "ProductRelated": 31,
    "ProductRelated_Duration": 1200.5,
    "BounceRates": 0.01,
    "ExitRates": 0.03,
    "PageValues": 12.4,
    "SpecialDay": 0.0,
    "OperatingSystems": 2,
    "Browser": 2,
    "Region": 1,
    "TrafficType": 3,
    "VisitorType": "Returning_Visitor",
    "Weekend": False,
}


def test_full_training_pipeline(
    sample_df: pd.DataFrame, tiny_config: AppConfig, tmp_path: Path
) -> None:
    config = tiny_config.model_copy(
        update={
            "serving": tiny_config.serving.model_copy(
                update={"model_uri": str(tmp_path / "model.joblib")}
            )
        }
    )
    settings = Settings(mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")

    result = run_training(config=config, settings=settings, df=sample_df, enforce_gate=True)

    assert result.model_path.exists()
    assert result.metadata_path.exists()
    assert 0.55 < result.validation_metrics["roc_auc"] <= 1.0
    assert result.production_metrics["roc_auc"] > 0.5
    assert result.feature_importance  # non-empty importance map

    predictor = load_predictor(config)
    proba, decision = predictor.predict(_EXAMPLE)
    assert 0.0 <= proba <= 1.0
    assert isinstance(decision, bool)


def test_gate_raises_on_impossible_bar(sample_df: pd.DataFrame, tiny_config: AppConfig) -> None:
    impossible = tiny_config.model_copy(
        update={"evaluation": tiny_config.evaluation.model_copy(update={"min_roc_auc": 0.999})}
    )
    with pytest.raises(RuntimeError, match="Quality gate failed"):
        run_training(config=impossible, df=sample_df, enforce_gate=True)
