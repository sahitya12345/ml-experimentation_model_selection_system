"""Feature engineering for the Telco Customer Churn dataset.

Adds tenure-based, service-usage, billing, and contract features.
When ``feature_set`` is not ``"engineered"``, returns raw features unchanged.
"""

from __future__ import annotations

import pandas as pd


def apply_feature_engineering(frame: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    """Apply domain-specific feature engineering if ``feature_set == 'engineered'``."""
    if feature_set.lower() != "engineered":
        return frame.copy()

    df = frame.copy()
    df["tenure_years"] = df["tenure"] / 12.0
    df["tenure_bucket"] = pd.cut(
        df["tenure"],
        bins=[-0.01, 12, 24, 36, 48, 60, 72],
        labels=["0-12", "12-24", "24-36", "36-48", "48-60", "60-72"],
    )

    df["has_internet_service"] = (df["InternetService"] != "No").astype(int)
    df["has_phone_service"] = (df["PhoneService"] == "Yes").astype(int)
    df["has_multiple_lines"] = (df["MultipleLines"] == "Yes").astype(int)
    df["has_streaming"] = (
        (df["StreamingTV"] == "Yes") | (df["StreamingMovies"] == "Yes")
    ).astype(int)
    df["has_security_support"] = (
        (df["OnlineSecurity"] == "Yes") | (df["TechSupport"] == "Yes")
    ).astype(int)
    df["is_month_to_month"] = (df["Contract"] == "Month-to-month").astype(int)
    df["auto_pay"] = df["PaymentMethod"].isin(
        ["Bank transfer (automatic)", "Credit card (automatic)"]
    ).astype(int)

    median_charge = df["MonthlyCharges"].median()
    df["high_monthly_charges"] = (df["MonthlyCharges"] >= median_charge).astype(int)

    return df
