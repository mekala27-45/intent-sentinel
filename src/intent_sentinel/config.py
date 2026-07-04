"""Typed configuration loaded from ``config/config.yaml`` with env-var overrides.

The YAML file is the structured source of truth (data, model, drift settings).
Runtime knobs that differ per environment (log level, tracking URI, decision
threshold) are read from environment variables via :class:`Settings`.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


class DataConfig(BaseModel):
    url: str
    sha256: str
    raw_path: str
    target: str


class SplitConfig(BaseModel):
    train_months: list[str]
    production_months: list[str]
    validation_fraction: float
    random_state: int


class FeaturesConfig(BaseModel):
    numeric: list[str]
    categorical: list[str]

    @property
    def all_columns(self) -> list[str]:
        return [*self.numeric, *self.categorical]


class ModelConfig(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    params: dict[str, Any]
    early_stopping_rounds: int
    scale_pos_weight: float


class EvaluationConfig(BaseModel):
    optimize_threshold_for: str
    min_roc_auc: float


class DriftConfig(BaseModel):
    psi_warn: float
    psi_alert: float
    psi_bins: int
    report_path: str


class MlflowConfig(BaseModel):
    experiment_name: str
    model_name: str


class ServingConfig(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    default_threshold: float
    model_uri: str


class AppConfig(BaseModel):
    """The full parsed ``config.yaml``."""

    model_config = ConfigDict(protected_namespaces=())

    data: DataConfig
    split: SplitConfig
    features: FeaturesConfig
    model: ModelConfig
    evaluation: EvaluationConfig
    drift: DriftConfig
    mlflow: MlflowConfig
    serving: ServingConfig


class Settings(BaseSettings):
    """Environment-driven runtime settings (see ``.env.example``)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
        populate_by_name=True,
        protected_namespaces=(),
    )

    log_level: str = Field(default="INFO", alias="INTENT_LOG_LEVEL")
    log_format: str = Field(default="json", alias="INTENT_LOG_FORMAT")
    decision_threshold: float = Field(default=0.5, alias="INTENT_DECISION_THRESHOLD")
    model_name: str = Field(default="intent-sentinel", alias="INTENT_MODEL_NAME")
    # sqlite backend so the MLflow *model registry* works (a pure file store
    # does not support registered models).
    mlflow_tracking_uri: str = Field(default="sqlite:///mlflow.db", alias="MLFLOW_TRACKING_URI")


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> AppConfig:
    """Parse and validate ``config.yaml`` into a typed :class:`AppConfig`."""
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return AppConfig.model_validate(raw)


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    """Cached access to the default config."""
    return load_config()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached access to environment settings."""
    return Settings()
