"""Model factory: instantiate sklearn-compatible classifiers by name."""

from __future__ import annotations

from typing import Any

from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier


def create_model(model_name: str, params: dict[str, Any], random_state: int) -> ClassifierMixin:
    """Create a classifier instance from a config-driven name and parameters.

    Supported models: ``logistic_regression``, ``random_forest``, ``xgboost``.
    """
    name = model_name.lower()
    if name == "logistic_regression":
        return LogisticRegression(random_state=random_state, **params)
    if name == "random_forest":
        defaults = {"random_state": random_state, "n_jobs": -1}
        defaults.update(params)
        return RandomForestClassifier(**defaults)
    if name == "xgboost":
        defaults = {
            "random_state": random_state,
            "n_jobs": -1,
            "eval_metric": "logloss",
        }
        defaults.update(params)
        return XGBClassifier(**defaults)

    raise ValueError(f"Unknown model: {model_name}")
