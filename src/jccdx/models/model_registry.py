"""
Model registry and factory for JCCD-X classifiers.
Handles model instantiation with standardized parameters and class imbalance support.
"""

import os
from typing import Any, Dict, Optional
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
import xgboost as xgb

class ModelRegistry:
    """Registry and Factory for JCCD-X classifiers."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    def get_model(self, name: str, pos_weight: float = 1.0, **params) -> Any:
        """Factory method to get a model by name with consistent parameters."""
        if name == "xgboost":
            return xgb.XGBClassifier(
                random_state=self.random_state,
                scale_pos_weight=pos_weight,
                eval_metric="logloss",
                **params
            )
        elif name == "logistic_regression":
            return LogisticRegression(
                random_state=self.random_state,
                class_weight="balanced",
                max_iter=1000,
                **params
            )
        elif name == "random_forest":
            return RandomForestClassifier(
                random_state=self.random_state,
                class_weight="balanced",
                **params
            )
        elif name == "decision_tree":
            return DecisionTreeClassifier(
                random_state=self.random_state,
                class_weight="balanced",
                **params
            )
        elif name == "knn":
            return KNeighborsClassifier(**params)
        else:
            raise ValueError(f"Unknown model: {name}")

    def save_model(self, obj: Any, path: str):
        """Save a model or scaler to disk."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(obj, path)

    def load_model(self, path: str) -> Any:
        """Load a model or scaler from disk."""
        return joblib.load(path)
