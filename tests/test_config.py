"""Tests for configuration loading."""

from __future__ import annotations

import tempfile
from pathlib import Path

from mlflow_experimentation.config import load_settings


def test_load_default_settings() -> None:
    """Settings should have sensible defaults when no file is provided."""
    settings = load_settings(None)
    assert settings.project.experiment_name == "telco-churn"
    assert settings.data.target_column == "Churn"
    assert len(settings.data.random_seeds) >= 1


def test_load_from_yaml() -> None:
    """Settings should load from a YAML file."""
    yaml_content = """
project:
  experiment_name: "test-experiment"
data:
  test_size: 0.3
  random_seeds: [1, 2, 3]
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write(yaml_content)
        f.flush()
        settings = load_settings(Path(f.name))

    assert settings.project.experiment_name == "test-experiment"
    assert settings.data.test_size == 0.3
    assert settings.data.random_seeds == [1, 2, 3]


def test_missing_config_file_uses_defaults() -> None:
    """A nonexistent config path should fall back to defaults."""
    settings = load_settings(Path("nonexistent.yaml"))
    assert settings.project.experiment_name == "telco-churn"
