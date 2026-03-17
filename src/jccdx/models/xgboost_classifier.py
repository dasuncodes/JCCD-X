"""
Hyperparameter tuning logic for XGBoost using Scikit-learn's RandomizedSearchCV.
Optimizes the primary classifier for JCCD-X.
"""

from typing import Any, Dict, Optional
import numpy as np
from sklearn.model_selection import RandomizedSearchCV
import xgboost as xgb


class XGBoostTuner:
    """Handles randomized search for optimal XGBoost hyperparameters."""

    def __init__(self, n_iter: int = 20, cv: int = 3, random_state: int = 42):
        self.n_iter = n_iter
        self.cv = cv
        self.random_state = random_state

    def tune(self, X: np.ndarray, y: np.ndarray, pos_weight: float = 1.0) -> Dict[str, Any]:
        """
        Run randomized search CV to find best parameters.
        
        Args:
            X: Features
            y: Labels
            pos_weight: scale_pos_weight for imbalance

        Returns:
            Dict of best parameters.
        """
        clf = xgb.XGBClassifier(
            eval_metric="logloss",
            tree_method="hist",
            random_state=self.random_state,
            scale_pos_weight=pos_weight
        )

        param_dist = {
            "max_depth": [3, 4, 5, 6],  # Shallower trees for better generalization
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "n_estimators": [100, 200, 300, 500],
            "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
            "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
            "min_child_weight": [1, 3, 5, 7],
            "gamma": [0, 0.1, 0.5, 1.0, 2.0, 5.0],
            "reg_alpha": [0, 0.01, 0.1, 1.0],
            "reg_lambda": [0, 0.1, 1.0, 5.0, 10.0]
        }

        search = RandomizedSearchCV(
            clf,
            param_distributions=param_dist,
            n_iter=self.n_iter,
            scoring="f1",
            cv=self.cv,
            verbose=0,
            random_state=self.random_state,
            n_jobs=-1
        )

        search.fit(X, y)
        return search.best_params_
