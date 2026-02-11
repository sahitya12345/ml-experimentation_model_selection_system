"""Edge-case tests for data validation and model factory."""

from __future__ import annotations

import pandas as pd
import pytest

from mlflow_experimentation.data import standardize_types, validate_schema
from mlflow_experimentation.features import apply_feature_engineering
from mlflow_experimentation.models import create_model

from tests.sample_data import sample_dataframe


class TestSchemaValidation:
    """Tests for schema validation edge cases."""

    def test_missing_column_raises(self) -> None:
        df = sample_dataframe().drop(columns=["tenure"])
        with pytest.raises(ValueError, match="missing required columns"):
            validate_schema(df)

    def test_extra_columns_are_ignored(self) -> None:
        df = sample_dataframe()
        df["extra_col"] = 999
        df = standardize_types(df)
        validate_schema(df)  # should not raise

    def test_blank_total_charges_coerced(self) -> None:
        df = sample_dataframe()
        df.loc[0, "TotalCharges"] = " "
        result = standardize_types(df)
        assert pd.isna(result.loc[0, "TotalCharges"])

    def test_empty_string_total_charges_coerced(self) -> None:
        df = sample_dataframe()
        df.loc[0, "TotalCharges"] = ""
        result = standardize_types(df)
        assert pd.isna(result.loc[0, "TotalCharges"])


class TestFeatureEngineering:
    """Tests for feature engineering edge cases."""

    def test_raw_features_returns_copy(self) -> None:
        df = sample_dataframe()
        result = apply_feature_engineering(df, "raw")
        assert list(result.columns) == list(df.columns)
        # Verify it's a copy, not the same object
        assert result is not df

    def test_unknown_feature_set_returns_copy(self) -> None:
        df = sample_dataframe()
        result = apply_feature_engineering(df, "nonexistent")
        assert list(result.columns) == list(df.columns)

    def test_engineered_preserves_original_columns(self) -> None:
        df = sample_dataframe()
        original_cols = set(df.columns)
        result = apply_feature_engineering(df, "engineered")
        assert original_cols.issubset(set(result.columns))


class TestModelFactory:
    """Tests for model factory edge cases."""

    def test_unknown_model_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown model"):
            create_model("unknown_model", {}, 42)

    def test_logistic_regression_accepts_class_weight(self) -> None:
        model = create_model(
            "logistic_regression",
            {"max_iter": 100, "class_weight": "balanced"},
            42,
        )
        assert model.class_weight == "balanced"

    def test_random_forest_accepts_class_weight(self) -> None:
        model = create_model("random_forest", {"n_estimators": 10, "class_weight": "balanced"}, 42)
        assert model.class_weight == "balanced"

    def test_xgboost_accepts_scale_pos_weight(self) -> None:
        model = create_model("xgboost", {"n_estimators": 10, "scale_pos_weight": 2.77}, 42)
        assert model.get_params()["scale_pos_weight"] == 2.77

    def test_seeds_are_deterministic(self) -> None:
        m1 = create_model("logistic_regression", {"max_iter": 100}, 42)
        m2 = create_model("logistic_regression", {"max_iter": 100}, 42)
        assert m1.random_state == m2.random_state == 42
