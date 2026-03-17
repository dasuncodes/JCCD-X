"""
Centralized registry for machine learning models used in Type-3 clone detection.

Models:
- XGBoost (Primary model for JCCD-X)
- Logistic Regression (Baseline)
- Decision Tree (Baseline)
- Random Forest (Ensemble comparison)
- K-Nearest Neighbors (Instance-based comparison)
"""

from typing import Any, Dict, List, Optional

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

try:
    import xgboost as xgb

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


class ModelRegistry:
    """Registry for managing and creating ML models."""

    # Only these 5 models are used in JCCD-X
    VALID_MODELS = [
        "xgboost",
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "knn",
    ]

    def __init__(self, random_state: int = 42, n_jobs: int = -1):
        self.random_state = random_state
        self.n_jobs = n_jobs

        # Default model configurations for the 5 models
        self.configs = {
            "xgboost": {
                "max_depth": 10,
                "learning_rate": 0.1,
                "n_estimators": 200,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "random_state": random_state,
                "n_jobs": n_jobs,
                "eval_metric": "logloss",
                "tree_method": "hist",
            },
            "random_forest": {
                "n_estimators": 100,
                "max_depth": None,
                "random_state": random_state,
                "n_jobs": n_jobs,
            },
            "decision_tree": {"max_depth": None, "random_state": random_state},
            "logistic_regression": {"max_iter": 1000, "random_state": random_state},
            "knn": {"n_neighbors": 5, "weights": "distance", "n_jobs": n_jobs},
        }

    def get_model(self, model_name: str, **kwargs) -> Any:
        """Create and return a model instance."""
        if model_name not in self.VALID_MODELS:
            raise ValueError(
                f"Unknown model type: {model_name}. "
                f"Valid models are: {self.VALID_MODELS}"
            )

        params = self.configs.get(model_name, {}).copy()
        params.update(kwargs)

        if model_name == "xgboost":
            if not XGBOOST_AVAILABLE:
                raise ImportError(
                    "XGBoost is not available. Install with: pip install xgboost"
                )
            return xgb.XGBClassifier(**params)

        elif model_name == "random_forest":
            return RandomForestClassifier(**params)

        elif model_name == "decision_tree":
            return DecisionTreeClassifier(**params)

        elif model_name == "logistic_regression":
            return LogisticRegression(**params)

        elif model_name == "knn":
            return KNeighborsClassifier(**params)

        else:
            raise ValueError(f"Unknown model type: {model_name}")

    def list_available_models(self) -> List[str]:
        """List names of models supported by the registry."""
        models = list(self.configs.keys())
        if not XGBOOST_AVAILABLE:
            models.remove("xgboost")
        return models
