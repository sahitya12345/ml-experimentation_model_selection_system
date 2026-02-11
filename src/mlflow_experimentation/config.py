"""Configuration management via Pydantic Settings and YAML.

Settings are loaded in two layers:
1. YAML config file (``configs/default.yaml``)
2. Environment variable overrides (prefix ``MLFLOW_``, nested via ``__``)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class RegistryConfig(BaseModel):
    """Model registry configuration (alias-based, not deprecated stages)."""

    enabled: bool = True
    model_name: str = "telco-churn"
    stage: str = "Staging"


class ProjectConfig(BaseModel):
    experiment_name: str = "telco-churn"
    run_name_template: str = "{model_name}|seed={seed}|features={feature_set}"
    tracking_uri: str = "sqlite:///mlflow.db"
    artifact_root: str = "./mlruns"
    registry: RegistryConfig = Field(default_factory=RegistryConfig)


class DataConfig(BaseModel):
    path: str = "data/Telco-Customer-Churn.csv"
    download_url: str = ""
    target_column: str = "Churn"
    id_column: str = "customerID"
    test_size: float = 0.2
    random_seeds: list[int] = Field(default_factory=lambda: [42])
    feature_set: str = "engineered"
    drop_columns: list[str] = Field(default_factory=list)


class ModelConfig(BaseModel):
    enabled: bool = True
    params: dict[str, Any] = Field(default_factory=dict)


class ModelsConfig(BaseModel):
    logistic_regression: ModelConfig = Field(default_factory=ModelConfig)
    random_forest: ModelConfig = Field(default_factory=ModelConfig)
    xgboost: ModelConfig = Field(default_factory=ModelConfig)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MLFLOW_", env_nested_delimiter="__")

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)


def load_settings(config_path: Path | None) -> Settings:
    """Load settings from YAML file, then apply environment overrides."""
    data: dict[str, Any] = {}
    if config_path is not None and config_path.exists():
        data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}

    settings_from_file = Settings(**data)
    env_settings = Settings()
    overrides = env_settings.model_dump(exclude_defaults=True, exclude_none=True)
    return settings_from_file.model_copy(update=overrides)
