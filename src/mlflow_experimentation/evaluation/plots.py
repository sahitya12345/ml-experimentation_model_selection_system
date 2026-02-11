"""Plot generation for confusion matrices, feature importance, PR curves, and threshold sweeps."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

plt.switch_backend("Agg")  # non-GUI backend; avoids tkinter "main thread" errors on Windows


def save_confusion_matrix(y_true, y_pred, output_path: Path) -> Path:
    """Render and save a confusion matrix plot as PNG."""
    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax, colorbar=False)
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_feature_importance(
    pipeline,
    output_dir: Path,
    top_n: int = 20,
) -> tuple[Path, Path] | None:
    """Extract feature importances from a fitted pipeline and save as CSV + PNG."""
    model = pipeline.named_steps.get("model")
    preprocessor = pipeline.named_steps.get("preprocess")

    if model is None or preprocessor is None:
        return None

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_).ravel()
    else:
        return None

    try:
        feature_names = preprocessor.get_feature_names_out()
    except AttributeError:
        feature_names = [f"feature_{idx}" for idx in range(len(importances))]

    importance_frame = pd.DataFrame(
        {"feature": feature_names, "importance": importances}
    ).sort_values("importance", ascending=False)

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "feature_importance.csv"
    plot_path = output_dir / "feature_importance.png"
    importance_frame.to_csv(csv_path, index=False)

    plot_data = importance_frame.head(top_n)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(plot_data["feature"][::-1], plot_data["importance"][::-1])
    ax.set_title("Top Feature Importances")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    return csv_path, plot_path


def save_precision_recall_curve(y_true, y_proba, output_path: Path) -> Path:
    """Plot and save a precision-recall curve with Average Precision annotated."""
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    ap = average_precision_score(y_true, y_proba)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, linewidth=2, color="#2196F3")
    ax.fill_between(recall, precision, alpha=0.15, color="#2196F3")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curve (AP = {ap:.3f})")
    ax.set_xlim([0.0, 1.05])
    ax.set_ylim([0.0, 1.05])
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_threshold_sweep(
    y_true, y_proba, output_dir: Path
) -> list[Path]:
    """Sweep decision thresholds and save a plot + CSV of precision/recall/F1 vs threshold.

    Returns a list of paths (CSV and PNG) for artifact logging.
    """
    thresholds = np.arange(0.05, 0.96, 0.01)
    records = []
    for t in thresholds:
        y_pred_t = (y_proba >= t).astype(int)
        prec = precision_score(y_true, y_pred_t, zero_division=0)
        rec = recall_score(y_true, y_pred_t, zero_division=0)
        f1 = f1_score(y_true, y_pred_t, zero_division=0)
        records.append(
            {
                "threshold": round(float(t), 3),
                "precision": prec,
                "recall": rec,
                "f1": f1,
            }
        )

    sweep_df = pd.DataFrame(records)

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "threshold_sweep.csv"
    plot_path = output_dir / "threshold_sweep.png"
    sweep_df.to_csv(csv_path, index=False)

    # Find optimal threshold (max F1)
    best_idx = sweep_df["f1"].idxmax()
    best_t = sweep_df.loc[best_idx, "threshold"]
    best_f1 = sweep_df.loc[best_idx, "f1"]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        sweep_df["threshold"],
        sweep_df["precision"],
        label="Precision",
        linewidth=2,
        color="#4CAF50",
    )
    ax.plot(
        sweep_df["threshold"],
        sweep_df["recall"],
        label="Recall",
        linewidth=2,
        color="#FF9800",
    )
    ax.plot(
        sweep_df["threshold"],
        sweep_df["f1"],
        label="F1",
        linewidth=2,
        color="#2196F3",
    )
    ax.axvline(
        x=best_t,
        linestyle="--",
        color="#9E9E9E",
        alpha=0.7,
        label=f"Best F1={best_f1:.3f} @ t={best_t:.2f}",
    )
    ax.axvline(
        x=0.5,
        linestyle=":",
        color="#E91E63",
        alpha=0.5,
        label="Default (t=0.50)",
    )
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.set_title("Threshold Sweep: Precision / Recall / F1")
    ax.set_xlim([0.05, 0.95])
    ax.set_ylim([0.0, 1.05])
    ax.legend(loc="center left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    return [csv_path, plot_path]
