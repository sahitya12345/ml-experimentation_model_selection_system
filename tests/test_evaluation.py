"""Tests for evaluation metrics."""

from __future__ import annotations

import numpy as np

from mlflow_experimentation.evaluation import compute_metrics


def test_perfect_predictions() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1])
    metrics = compute_metrics(y_true, y_pred)
    assert metrics["accuracy"] == 1.0
    assert metrics["f1"] == 1.0


def test_all_wrong_predictions() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([1, 1, 0, 0])
    metrics = compute_metrics(y_true, y_pred)
    assert metrics["accuracy"] == 0.0
    assert metrics["recall"] == 0.0


def test_metrics_are_floats() -> None:
    y_true = np.array([0, 1, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 0, 1])
    metrics = compute_metrics(y_true, y_pred)
    for key in ("accuracy", "precision", "recall", "f1"):
        assert isinstance(metrics[key], float)
        assert 0.0 <= metrics[key] <= 1.0
