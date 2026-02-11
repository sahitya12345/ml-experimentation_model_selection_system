"""Training utilities: deterministic splitting and sklearn pipeline construction."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass(frozen=True)
class SplitData:
    x_train: pd.DataFrame
    x_valid: pd.DataFrame
    y_train: pd.Series
    y_valid: pd.Series


def split_dataset(
    features: pd.DataFrame,
    target: pd.Series,
    test_size: float,
    random_state: int,
) -> SplitData:
    """Stratified train/test split with a fixed random state for reproducibility."""
    x_train, x_valid, y_train, y_valid = train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )
    return SplitData(x_train=x_train, x_valid=x_valid, y_train=y_train, y_valid=y_valid)


def build_pipeline(model, features: pd.DataFrame) -> Pipeline:
    """Build a preprocessing + model pipeline from a feature DataFrame."""
    numeric_cols = features.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [col for col in features.columns if col not in numeric_cols]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )

    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])
