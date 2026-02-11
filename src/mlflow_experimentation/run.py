"""Main entry point: orchestrates data loading, training, evaluation, and MLflow tracking.

Trains each enabled model across all configured seeds, logs individual runs and
per-model summary statistics, then registers the best model by F1.
"""

from __future__ import annotations

import argparse
import random
import tempfile
import warnings
from collections import defaultdict
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from mlflow_experimentation.config import load_settings
from mlflow_experimentation.data import load_dataset, standardize_types, validate_schema
from mlflow_experimentation.evaluation import (
    compute_metrics,
    save_confusion_matrix,
    save_feature_importance,
    save_precision_recall_curve,
    save_threshold_sweep,
)
from mlflow_experimentation.features import apply_feature_engineering
from mlflow_experimentation.logging import setup_logging
from mlflow_experimentation.models import create_model
from mlflow_experimentation.tracking import register_best_model, setup_mlflow
from mlflow_experimentation.training import build_pipeline, split_dataset

# Suppress the cloudpickle FutureWarning from MLflow's model serialization.
# This is a known MLflow advisory, not a runtime issue.
warnings.filterwarnings("ignore", message=".*pickle.*cloudpickle.*skops.*", category=FutureWarning)


METRIC_NAMES = ("accuracy", "precision", "recall", "f1")


def set_global_seed(seed: int) -> None:
    """Set Python and NumPy random seeds for deterministic behavior."""
    random.seed(seed)
    np.random.seed(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ML experimentation pipeline.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    return parser.parse_args()


def _get_probabilities(pipeline, x_valid: pd.DataFrame) -> np.ndarray | None:
    """Attempt to get predicted probabilities for the positive class."""
    if hasattr(pipeline, "predict_proba"):
        proba = pipeline.predict_proba(x_valid)
        return proba[:, 1] if proba.ndim == 2 else proba
    return None


def _log_seed_run(
    settings,
    model_name: str,
    model_config: dict,
    seed: int,
    split,
    pipeline,
    preds,
    metrics: dict[str, float],
    checksum: str,
    df: pd.DataFrame,
) -> tuple[str, str]:
    """Log a single seed run to MLflow. Returns (run_id, model_uri)."""
    run_name = settings.project.run_name_template.format(
        model_name=model_name,
        seed=seed,
        feature_set=settings.data.feature_set,
    )

    with mlflow.start_run(run_name=run_name) as active_run:
        num_features = split.x_train.select_dtypes(include=["number"]).columns
        cat_features = [col for col in split.x_train.columns if col not in num_features]

        mlflow.log_param("model_name", model_name)
        mlflow.log_param("feature_set", settings.data.feature_set)
        mlflow.log_param("seed", seed)
        mlflow.log_param("test_size", settings.data.test_size)
        mlflow.log_param("dataset_sha256", checksum)
        mlflow.log_param("n_rows", len(df))
        mlflow.log_param("n_features", split.x_train.shape[1])
        mlflow.log_param("n_numeric_features", len(num_features))
        mlflow.log_param("n_categorical_features", len(cat_features))
        mlflow.log_params(model_config["params"])
        mlflow.log_metrics(metrics)

        missing_report = (
            df.isna()
            .sum()
            .reset_index()
            .rename(columns={"index": "column", 0: "missing_count"})
        )
        missing_report["missing_rate"] = missing_report["missing_count"] / len(df)

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)

            missing_path = temp_path / "missing_values.csv"
            missing_report.to_csv(missing_path, index=False)
            mlflow.log_artifact(str(missing_path), artifact_path="data")

            cm_path = save_confusion_matrix(
                split.y_valid, preds, temp_path / "confusion_matrix.png"
            )
            mlflow.log_artifact(str(cm_path), artifact_path="evaluation")

            importance_paths = save_feature_importance(
                pipeline, temp_path / "feature_importance"
            )
            if importance_paths:
                for path in importance_paths:
                    mlflow.log_artifact(str(path), artifact_path="evaluation")

            # Probability-based plots (PR curve, threshold sweep)
            y_proba = _get_probabilities(pipeline, split.x_valid)
            if y_proba is not None:
                pr_path = save_precision_recall_curve(
                    split.y_valid, y_proba, temp_path / "precision_recall_curve.png"
                )
                mlflow.log_artifact(str(pr_path), artifact_path="evaluation")

                sweep_paths = save_threshold_sweep(
                    split.y_valid, y_proba, temp_path / "threshold_sweep"
                )
                for path in sweep_paths:
                    mlflow.log_artifact(str(path), artifact_path="evaluation")

        model_info = mlflow.sklearn.log_model(pipeline, name="model")

        return active_run.info.run_id, model_info.model_uri


def _log_summary_run(
    settings,
    model_name: str,
    model_config: dict,
    seed_metrics: list[dict[str, float]],
    checksum: str,
) -> None:
    """Log a summary run aggregating metrics across all seeds."""
    run_name = (
        f"[summary] {model_name}|seeds={len(seed_metrics)}|"
        f"features={settings.data.feature_set}"
    )

    with mlflow.start_run(run_name=run_name):
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("feature_set", settings.data.feature_set)
        mlflow.log_param("n_seeds", len(seed_metrics))
        mlflow.log_param("seeds", str(settings.data.random_seeds))
        mlflow.log_param("dataset_sha256", checksum)
        mlflow.log_param("run_type", "summary")
        mlflow.log_params(model_config["params"])

        for metric_name in METRIC_NAMES:
            values = [m[metric_name] for m in seed_metrics]
            mlflow.log_metric(f"{metric_name}_mean", float(np.mean(values)))
            mlflow.log_metric(f"{metric_name}_std", float(np.std(values)))
            mlflow.log_metric(f"{metric_name}_min", float(np.min(values)))
            mlflow.log_metric(f"{metric_name}_max", float(np.max(values)))

        # Log per-seed detail as an artifact
        detail_df = pd.DataFrame(seed_metrics)
        detail_df.insert(0, "seed", settings.data.random_seeds[: len(seed_metrics)])
        with tempfile.TemporaryDirectory() as temp_dir:
            detail_path = Path(temp_dir) / "per_seed_metrics.csv"
            detail_df.to_csv(detail_path, index=False)
            mlflow.log_artifact(str(detail_path), artifact_path="summary")


def main() -> None:
    """Run the full experimentation pipeline."""
    args = parse_args()
    settings = load_settings(Path(args.config))
    logger = setup_logging()

    setup_mlflow(
        experiment_name=settings.project.experiment_name,
        tracking_uri=settings.project.tracking_uri,
        artifact_root=settings.project.artifact_root,
    )

    data_path = Path(settings.data.path)
    df, checksum = load_dataset(data_path, settings.data.download_url)
    df = standardize_types(df)
    validate_schema(df)

    if settings.data.id_column in df.columns:
        df = df.drop(columns=[settings.data.id_column])
    if settings.data.drop_columns:
        df = df.drop(columns=settings.data.drop_columns, errors="ignore")

    df = apply_feature_engineering(df, settings.data.feature_set)

    target_col = settings.data.target_column
    y = df[target_col].map({"Yes": 1, "No": 0})
    if y.isna().any():
        raise ValueError("Target column contains unexpected values.")
    y = y.astype(int)
    x = df.drop(columns=[target_col])

    best_run = {"run_id": None, "model_uri": None, "f1": -1.0, "model_name": ""}
    # model_name -> list of per-seed metric dicts
    model_seed_metrics: dict[str, list[dict[str, float]]] = defaultdict(list)

    for seed in settings.data.random_seeds:
        set_global_seed(seed)
        split = split_dataset(
            x, y, test_size=settings.data.test_size, random_state=seed
        )

        for model_name, model_config in settings.models.model_dump().items():
            if not model_config["enabled"]:
                continue

            model = create_model(model_name, model_config["params"], seed)
            pipeline = build_pipeline(model, split.x_train)
            pipeline.fit(split.x_train, split.y_train)
            preds = pipeline.predict(split.x_valid)
            metrics = compute_metrics(split.y_valid, preds)

            run_id, model_uri = _log_seed_run(
                settings, model_name, model_config, seed,
                split, pipeline, preds, metrics, checksum, df,
            )

            model_seed_metrics[model_name].append(metrics)

            if metrics["f1"] > best_run["f1"]:
                best_run = {
                    "run_id": run_id,
                    "model_uri": model_uri,
                    "f1": metrics["f1"],
                    "model_name": model_name,
                }

            logger.info(
                "Run complete: model=%s seed=%s f1=%.4f run_id=%s",
                model_name, seed, metrics["f1"], run_id,
            )

    # Log summary runs (one per model) with aggregated stats across seeds
    logger.info("--- Multi-seed summary ---")
    for model_name, seed_metrics in model_seed_metrics.items():
        model_config = settings.models.model_dump()[model_name]
        _log_summary_run(settings, model_name, model_config, seed_metrics, checksum)

        f1_values = [m["f1"] for m in seed_metrics]
        recall_values = [m["recall"] for m in seed_metrics]
        logger.info(
            "  %s: F1=%.4f +/- %.4f  Recall=%.4f +/- %.4f  (n=%d seeds)",
            model_name,
            np.mean(f1_values), np.std(f1_values),
            np.mean(recall_values), np.std(recall_values),
            len(seed_metrics),
        )

    # Register best model
    if settings.project.registry.enabled and best_run["model_uri"]:
        version = register_best_model(
            model_uri=best_run["model_uri"],
            model_name=settings.project.registry.model_name,
            stage=settings.project.registry.stage,
        )
        logger.info(
            "Registered best model: %s (model=%s, f1=%.4f) version=%s alias=%s",
            settings.project.registry.model_name,
            best_run["model_name"],
            best_run["f1"],
            version,
            settings.project.registry.stage,
        )


if __name__ == "__main__":
    main()
