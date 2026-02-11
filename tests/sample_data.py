from __future__ import annotations

import pandas as pd


def sample_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customerID": [f"id_{idx}" for idx in range(10)],
            "gender": ["Female", "Male"] * 5,
            "SeniorCitizen": [0, 1] * 5,
            "Partner": ["Yes", "No"] * 5,
            "Dependents": ["No", "Yes"] * 5,
            "tenure": [1, 12, 24, 36, 48, 60, 6, 18, 30, 42],
            "PhoneService": ["Yes", "No"] * 5,
            "MultipleLines": ["No", "Yes"] * 5,
            "InternetService": ["DSL", "Fiber optic"] * 5,
            "OnlineSecurity": ["Yes", "No"] * 5,
            "OnlineBackup": ["No", "Yes"] * 5,
            "DeviceProtection": ["Yes", "No"] * 5,
            "TechSupport": ["No", "Yes"] * 5,
            "StreamingTV": ["No", "Yes"] * 5,
            "StreamingMovies": ["Yes", "No"] * 5,
            "Contract": ["Month-to-month", "Two year"] * 5,
            "PaperlessBilling": ["Yes", "No"] * 5,
            "PaymentMethod": [
                "Electronic check",
                "Bank transfer (automatic)",
            ]
            * 5,
            "MonthlyCharges": [
                29.85,
                56.95,
                53.85,
                42.3,
                70.7,
                99.65,
                25.0,
                65.0,
                80.2,
                54.3,
            ],
            "TotalCharges": [
                "29.85",
                "188.95",
                "108.15",
                "151.65",
                "343.4",
                "800.6",
                "150.0",
                "250.0",
                "900.2",
                "500.1",
            ],
            "Churn": ["No", "Yes"] * 5,
        }
    )
