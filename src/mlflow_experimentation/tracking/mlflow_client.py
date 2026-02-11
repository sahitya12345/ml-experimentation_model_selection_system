"""MLflow tracking and model registry integration."""

from __future__ import annotations

import time
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient


def _artifact_uri(artifact_root: str) -> str:
    """Convert a local path to a file URI if not already a URI."""
    if "://" in artifact_root:
        return artifact_root
    return Path(artifact_root).resolve().as_uri()


def setup_mlflow(
    experiment_name: str,
    tracking_uri: str | None,
    artifact_root: str | None = None,
) -> None:
    """Configure MLflow tracking URI, registry URI, and experiment."""
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_registry_uri(tracking_uri)
    if artifact_root:
        existing = mlflow.get_experiment_by_name(experiment_name)
        if existing is None:
            mlflow.create_experiment(
                experiment_name, artifact_location=_artifact_uri(artifact_root)
            )
    mlflow.set_experiment(experiment_name)


def register_best_model(model_uri: str, model_name: str, stage: str) -> str:
    """Register a model version and assign an alias (e.g. 'Staging')."""
    result = mlflow.register_model(model_uri, model_name)

    client = MlflowClient()
    for _ in range(10):
        model_version = client.get_model_version(model_name, result.version)
        if model_version.status == "READY":
            break
        time.sleep(1)

    if stage:
        client.set_registered_model_alias(
            name=model_name,
            alias=stage,
            version=result.version,
        )
    return result.version
