from __future__ import annotations

from mlflow_experimentation.data import standardize_types, validate_schema

from tests.sample_data import sample_dataframe


def test_schema_validation_passes() -> None:
    df = sample_dataframe()
    df = standardize_types(df)
    validate_schema(df)
