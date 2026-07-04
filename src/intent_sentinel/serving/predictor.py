"""In-memory model wrapper used by the API.

Loads the persisted sklearn Pipeline + metadata and turns a validated request
into a probability and a thresholded decision. Kept separate from the FastAPI
wiring so it can be unit-tested without an HTTP layer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from intent_sentinel.config import PROJECT_ROOT, AppConfig, get_config
from intent_sentinel.logging_setup import get_logger

log = get_logger(__name__)


@dataclass
class Predictor:
    pipeline: Pipeline
    threshold: float
    version: str
    feature_columns: list[str]

    def predict_proba(self, features: dict[str, Any]) -> float:
        frame = pd.DataFrame([features])[self.feature_columns]
        return float(self.pipeline.predict_proba(frame)[:, 1][0])

    def predict(self, features: dict[str, Any]) -> tuple[float, bool]:
        proba = self.predict_proba(features)
        return proba, proba >= self.threshold


def _resolve(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_predictor(config: AppConfig | None = None) -> Predictor:
    """Load the trained pipeline + metadata from disk.

    Raises ``FileNotFoundError`` if the model has not been trained yet — the API
    turns that into a 503 so an un-trained deployment fails safe.
    """
    config = config or get_config()
    model_path = _resolve(config.serving.model_uri)
    if not model_path.exists():
        raise FileNotFoundError(
            f"No model at {model_path}. Run training first (`make train` / docker-train)."
        )
    pipeline: Pipeline = joblib.load(model_path)

    threshold = config.serving.default_threshold
    version = "unknown"
    metadata_path = model_path.parent / "metadata.json"
    if metadata_path.exists():
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        threshold = float(meta.get("decision_threshold", threshold))
        version = str(meta.get("version", version))

    log.info("predictor.loaded", version=version, threshold=threshold)
    return Predictor(
        pipeline=pipeline,
        threshold=threshold,
        version=version,
        feature_columns=config.features.all_columns,
    )
