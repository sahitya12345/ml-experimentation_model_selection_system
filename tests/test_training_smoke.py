from __future__ import annotations

from mlflow_experimentation.data import standardize_types
from mlflow_experimentation.evaluation import compute_metrics
from mlflow_experimentation.features import apply_feature_engineering
from mlflow_experimentation.models import create_model
from mlflow_experimentation.training import build_pipeline, split_dataset

from tests.sample_data import sample_dataframe


def test_training_pipeline_engineered() -> None:
    df = standardize_types(sample_dataframe())
    df = apply_feature_engineering(df, "engineered")
    y = df["Churn"].map({"Yes": 1, "No": 0}).astype(int)
    x = df.drop(columns=["Churn", "customerID"])

    split = split_dataset(x, y, test_size=0.2, random_state=42)
    model = create_model("logistic_regression", {"max_iter": 200, "class_weight": "balanced"}, 42)
    pipeline = build_pipeline(model, split.x_train)
    pipeline.fit(split.x_train, split.y_train)
    preds = pipeline.predict(split.x_valid)
    metrics = compute_metrics(split.y_valid, preds)

    assert len(preds) == len(split.y_valid)
    assert 0.0 <= metrics["f1"] <= 1.0


def test_training_pipeline_raw() -> None:
    df = standardize_types(sample_dataframe())
    df = apply_feature_engineering(df, "raw")
    y = df["Churn"].map({"Yes": 1, "No": 0}).astype(int)
    x = df.drop(columns=["Churn", "customerID"])

    split = split_dataset(x, y, test_size=0.2, random_state=42)
    model = create_model("random_forest", {"n_estimators": 10, "class_weight": "balanced"}, 42)
    pipeline = build_pipeline(model, split.x_train)
    pipeline.fit(split.x_train, split.y_train)
    preds = pipeline.predict(split.x_valid)
    metrics = compute_metrics(split.y_valid, preds)

    assert len(preds) == len(split.y_valid)
    assert 0.0 <= metrics["f1"] <= 1.0


def test_xgboost_with_scale_pos_weight() -> None:
    df = standardize_types(sample_dataframe())
    df = apply_feature_engineering(df, "engineered")
    y = df["Churn"].map({"Yes": 1, "No": 0}).astype(int)
    x = df.drop(columns=["Churn", "customerID"])

    split = split_dataset(x, y, test_size=0.2, random_state=42)
    model = create_model("xgboost", {"n_estimators": 10, "scale_pos_weight": 2.77}, 42)
    pipeline = build_pipeline(model, split.x_train)
    pipeline.fit(split.x_train, split.y_train)
    preds = pipeline.predict(split.x_valid)
    metrics = compute_metrics(split.y_valid, preds)

    assert len(preds) == len(split.y_valid)
    assert 0.0 <= metrics["f1"] <= 1.0
