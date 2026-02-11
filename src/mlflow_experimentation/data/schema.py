"""Schema validation and type coercion for the Telco Customer Churn dataset."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
}


def standardize_types(frame: pd.DataFrame) -> pd.DataFrame:
    """Coerce columns to correct dtypes and handle known dirty values."""
    df = frame.copy()
    df["TotalCharges"] = (
        df["TotalCharges"]
        .replace(" ", np.nan)
        .replace("", np.nan)
        .astype("float64", errors="ignore")
    )
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce")
    df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce").fillna(0)
    df["SeniorCitizen"] = df["SeniorCitizen"].astype("int64")
    return df


def validate_schema(frame: pd.DataFrame, required: Iterable[str] = REQUIRED_COLUMNS) -> None:
    """Raise ValueError if any required columns are missing."""
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {sorted(missing)}")
