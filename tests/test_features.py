from __future__ import annotations

from mlflow_experimentation.features import apply_feature_engineering

from tests.sample_data import sample_dataframe


def test_feature_engineering_adds_columns() -> None:
    df = sample_dataframe()
    engineered = apply_feature_engineering(df, "engineered")
    expected_columns = {
        "tenure_years",
        "tenure_bucket",
        "has_internet_service",
        "has_phone_service",
        "has_multiple_lines",
        "has_streaming",
        "has_security_support",
        "is_month_to_month",
        "auto_pay",
        "high_monthly_charges",
    }
    assert expected_columns.issubset(set(engineered.columns))
