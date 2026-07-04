"""Training orchestrator: data -> split -> fit -> evaluate -> log -> persist.

Runs the whole vertical slice with one command and produces three things:
  * ``artifacts/model.joblib``      the fitted end-to-end sklearn Pipeline
  * ``artifacts/metadata.json``     metrics, threshold, data checksum, version
  * an MLflow run (params, metrics, model) registered to the model registry

A quality gate fails the process (non-zero exit) if held-out ROC-AUC regresses
below ``evaluation.min_roc_auc`` — so CI never green-lights a broken model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from intent_sentinel.config import PROJECT_ROOT, AppConfig, Settings, get_config, get_settings
from intent_sentinel.data.loader import load_raw
from intent_sentinel.data.split import SplitData, temporal_split
from intent_sentinel.features.pipeline import build_feature_preparer
from intent_sentinel.logging_setup import configure_logging, get_logger
from intent_sentinel.models.evaluate import compute_metrics, tune_threshold

log = get_logger(__name__)


@dataclass
class TrainingResult:
    threshold: float
    validation_metrics: dict[str, float]
    production_metrics: dict[str, float]
    model_path: Path
    metadata_path: Path
    run_id: str | None
    version: str
    feature_importance: dict[str, float] = field(default_factory=dict)


def _build_classifier(config: AppConfig) -> lgb.LGBMClassifier:
    params: dict[str, Any] = {
        **config.model.params,
        "scale_pos_weight": config.model.scale_pos_weight,
    }
    return lgb.LGBMClassifier(**params)


def _resolve(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _fit_pipeline(config: AppConfig, split: SplitData) -> tuple[Pipeline, dict[str, float]]:
    target = config.data.target
    feature_cols = config.features.all_columns

    preparer = build_feature_preparer(config.features)
    preparer.fit(split.train[feature_cols])

    x_train = preparer.transform(split.train[feature_cols])
    x_val = preparer.transform(split.validation[feature_cols])
    y_train = split.train[target].astype(int).to_numpy()
    y_val = split.validation[target].astype(int).to_numpy()

    clf = _build_classifier(config)
    clf.fit(
        x_train,
        y_train,
        eval_set=[(x_val, y_val)],
        eval_metric="auc",
        callbacks=[
            lgb.early_stopping(config.model.early_stopping_rounds, verbose=False),
            lgb.log_evaluation(0),
        ],
    )

    importance = dict(
        sorted(
            zip(feature_cols, (float(v) for v in clf.feature_importances_), strict=True),
            key=lambda kv: kv[1],
            reverse=True,
        )
    )
    pipeline = Pipeline([("prep", preparer), ("clf", clf)])
    return pipeline, importance


def run_training(
    config: AppConfig | None = None,
    settings: Settings | None = None,
    *,
    df: pd.DataFrame | None = None,
    enforce_gate: bool = True,
) -> TrainingResult:
    """Execute the full training pipeline and persist artifacts + MLflow run.

    ``df`` lets callers (e.g. tests) inject data and skip the network download.
    """
    config = config or get_config()
    settings = settings or get_settings()
    target = config.data.target
    feature_cols = config.features.all_columns

    df = load_raw(config) if df is None else df
    split = temporal_split(df, config)
    pipeline, importance = _fit_pipeline(config, split)

    # Probabilities for the positive class on validation & production windows.
    val_proba = pipeline.predict_proba(split.validation[feature_cols])[:, 1].astype(np.float64)
    prod_proba = pipeline.predict_proba(split.production[feature_cols])[:, 1].astype(np.float64)
    y_val = split.validation[target].astype(int).to_numpy()
    y_prod = split.production[target].astype(int).to_numpy()

    threshold = tune_threshold(y_val, val_proba, config.evaluation.optimize_threshold_for)
    val_metrics = compute_metrics(y_val, val_proba, threshold)
    prod_metrics = compute_metrics(y_prod, prod_proba, threshold)
    log.info("train.metrics", validation=val_metrics, production=prod_metrics)

    if enforce_gate and val_metrics["roc_auc"] < config.evaluation.min_roc_auc:
        raise RuntimeError(
            f"Quality gate failed: validation ROC-AUC {val_metrics['roc_auc']:.4f} "
            f"< required {config.evaluation.min_roc_auc}"
        )

    version = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id = _log_to_mlflow(config, settings, pipeline, threshold, val_metrics, prod_metrics)

    model_path, metadata_path = _persist_artifacts(
        config, pipeline, threshold, val_metrics, prod_metrics, importance, version, run_id
    )
    return TrainingResult(
        threshold=threshold,
        validation_metrics=val_metrics,
        production_metrics=prod_metrics,
        model_path=model_path,
        metadata_path=metadata_path,
        run_id=run_id,
        version=version,
        feature_importance=importance,
    )


def _log_to_mlflow(
    config: AppConfig,
    settings: Settings,
    pipeline: Pipeline,
    threshold: float,
    val_metrics: dict[str, float],
    prod_metrics: dict[str, float],
) -> str | None:
    """Log params/metrics/model to MLflow. Registry is best-effort."""
    try:
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment(config.mlflow.experiment_name)
        with mlflow.start_run() as run:
            mlflow.log_params({f"model__{k}": v for k, v in config.model.params.items()})
            mlflow.log_param("scale_pos_weight", config.model.scale_pos_weight)
            mlflow.log_param("decision_threshold", threshold)
            mlflow.log_param("data_sha256", config.data.sha256)
            mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})
            mlflow.log_metrics({f"prod_{k}": v for k, v in prod_metrics.items()})
            try:
                mlflow.sklearn.log_model(
                    pipeline,
                    artifact_path="model",
                    registered_model_name=config.mlflow.model_name,
                )
            except Exception as exc:
                # Model registry needs a DB backend; degrade to a plain logged model.
                log.warning("mlflow.register_skipped", reason=str(exc))
                mlflow.sklearn.log_model(pipeline, artifact_path="model")
            return str(run.info.run_id)
    except Exception as exc:
        log.warning("mlflow.logging_failed", reason=str(exc))
        return None


def _persist_artifacts(
    config: AppConfig,
    pipeline: Pipeline,
    threshold: float,
    val_metrics: dict[str, float],
    prod_metrics: dict[str, float],
    importance: dict[str, float],
    version: str,
    run_id: str | None,
) -> tuple[Path, Path]:
    model_path = _resolve(config.serving.model_uri)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    metadata = {
        "version": version,
        "mlflow_run_id": run_id,
        "created_at": datetime.now(UTC).isoformat(),
        "data_sha256": config.data.sha256,
        "decision_threshold": threshold,
        "features": {
            "numeric": config.features.numeric,
            "categorical": config.features.categorical,
        },
        "metrics": {"validation": val_metrics, "production": prod_metrics},
        "feature_importance": importance,
    }
    metadata_path = model_path.parent / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    log.info("artifacts.saved", model=str(model_path), metadata=str(metadata_path))
    return model_path, metadata_path


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    try:
        result = run_training()
    except RuntimeError as exc:
        log.error("train.gate_failed", reason=str(exc))
        raise SystemExit(1) from exc
    log.info(
        "train.done",
        version=result.version,
        val_roc_auc=result.validation_metrics["roc_auc"],
        prod_roc_auc=result.production_metrics["roc_auc"],
    )


if __name__ == "__main__":
    main()
