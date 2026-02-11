"""Tests for precision-recall curve and threshold sweep plots."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from mlflow_experimentation.evaluation import save_precision_recall_curve, save_threshold_sweep


def test_precision_recall_curve_generates_png() -> None:
    y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    y_proba = np.array([0.1, 0.3, 0.7, 0.9, 0.2, 0.6, 0.4, 0.8])
    with tempfile.TemporaryDirectory() as td:
        output = save_precision_recall_curve(y_true, y_proba, Path(td) / "pr.png")
        assert output.exists()
        assert output.stat().st_size > 0


def test_threshold_sweep_generates_csv_and_png() -> None:
    y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    y_proba = np.array([0.1, 0.3, 0.7, 0.9, 0.2, 0.6, 0.4, 0.8])
    with tempfile.TemporaryDirectory() as td:
        paths = save_threshold_sweep(y_true, y_proba, Path(td) / "sweep")
        assert len(paths) == 2
        csv_path = [p for p in paths if p.suffix == ".csv"][0]
        png_path = [p for p in paths if p.suffix == ".png"][0]
        assert csv_path.exists()
        assert png_path.exists()
        # CSV should have headers: threshold, precision, recall, f1
        import pandas as pd
        df = pd.read_csv(csv_path)
        assert set(df.columns) == {"threshold", "precision", "recall", "f1"}
        assert len(df) > 10  # many thresholds swept
