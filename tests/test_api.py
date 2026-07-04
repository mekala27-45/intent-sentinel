from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from intent_sentinel.config import AppConfig
from intent_sentinel.data.split import temporal_split
from intent_sentinel.models.train import _fit_pipeline
from intent_sentinel.serving.api import create_app
from intent_sentinel.serving.predictor import Predictor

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


def _fitted_predictor(df: pd.DataFrame, config: AppConfig) -> Predictor:
    split = temporal_split(df, config)
    pipeline, _ = _fit_pipeline(config, split)
    return Predictor(
        pipeline=pipeline,
        threshold=0.5,
        version="test-0",
        feature_columns=config.features.all_columns,
    )


# NOTE: TestClient without a `with` block deliberately does not fire lifespan,
# so the predictor we set on app.state is the one used by the handlers.


def test_health_and_predict(sample_df: pd.DataFrame, tiny_config: AppConfig) -> None:
    app = create_app()
    app.state.predictor = _fitted_predictor(sample_df, tiny_config)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is True

    resp = client.post("/predict", json=_EXAMPLE)
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["purchase_probability"] <= 1.0
    assert isinstance(body["will_purchase"], bool)
    assert body["model_version"] == "test-0"

    info = client.get("/model/info")
    assert info.status_code == 200
    assert info.json()["threshold"] == 0.5

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert b"intent_predict_requests_total" in metrics.content


def test_predict_returns_503_without_model() -> None:
    app = create_app()
    client = TestClient(app)
    assert client.post("/predict", json=_EXAMPLE).status_code == 503
    assert client.get("/health").json()["model_loaded"] is False


def test_predict_rejects_invalid_payload(sample_df: pd.DataFrame, tiny_config: AppConfig) -> None:
    app = create_app()
    app.state.predictor = _fitted_predictor(sample_df, tiny_config)
    client = TestClient(app)
    bad = {**_EXAMPLE, "BounceRates": 5.0}  # violates le=1 constraint
    assert client.post("/predict", json=bad).status_code == 422
