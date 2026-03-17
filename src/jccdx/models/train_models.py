"""
Training orchestrator with 5-fold Stratified Cross Validation.
Handles multi-model comparison and final model training.
"""

import time
import os
import joblib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score
)

from .model_registry import ModelRegistry
from .xgboost_classifier import XGBoostTuner


class Trainer:
    """Handles training, cross-validation, and model persistence."""

    def __init__(self, random_state: int = 42, n_folds: int = 5, 
                 classification_threshold: float = 0.5,
                 pos_weight_multiplier: float = 1.0):
        self.random_state = random_state
        self.n_folds = n_folds
        self.classification_threshold = classification_threshold
        self.pos_weight_multiplier = pos_weight_multiplier
        self.registry = ModelRegistry(random_state=random_state)
        self.scaler = StandardScaler()

    def train_with_cv(self, X: np.ndarray, y: np.ndarray, 
                     model_name: str, tuner: Optional[XGBoostTuner] = None) -> Dict[str, Any]:
        """Run Stratified K-Fold CV and return results."""
        skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
        
        # Calculate pos_weight for class imbalance
        pos_count = np.sum(y == 1)
        neg_count = np.sum(y == 0)
        pos_weight = (neg_count / max(pos_count, 1)) * self.pos_weight_multiplier

        fold_metrics = []
        best_params = None

        if model_name == "xgboost" and tuner:
            print(f"Tuning XGBoost hyperparameters with {tuner.n_iter} iterations...")
            best_params = tuner.tune(X, y, pos_weight=pos_weight)
            print(f"Best params found: {best_params}")

        for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # Local scaling
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Get model with optional best params
            params = best_params if best_params else {}
            model = self.registry.get_model(model_name, pos_weight=pos_weight, **params)
            
            start_time = time.time()
            model.fit(X_train_scaled, y_train)
            train_time = time.time() - start_time
            
            y_proba = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, "predict_proba") else None
            
            if y_proba is not None:
                y_pred = (y_proba >= self.classification_threshold).astype(int)
            else:
                y_pred = model.predict(X_test_scaled)
            
            metrics = {
                "fold": fold,
                "accuracy": accuracy_score(y_test, y_pred),
                "precision": precision_score(y_test, y_pred, zero_division=0),
                "recall": recall_score(y_test, y_pred, zero_division=0),
                "f1": f1_score(y_test, y_pred, zero_division=0),
                "train_time": train_time,
                "y_true": y_test.tolist(),
                "y_proba": y_proba.tolist() if y_proba is not None else None
            }
            
            if y_proba is not None:
                metrics["roc_auc"] = roc_auc_score(y_test, y_proba)
                metrics["pr_auc"] = average_precision_score(y_test, y_proba)
            
            fold_metrics.append(metrics)
            
        # Aggregate results
        df_metrics = pd.DataFrame(fold_metrics)
        
        # Collect all predictions for plotting if available
        all_y_true = []
        all_y_proba = []
        for f in fold_metrics:
            if "y_true" in f and "y_proba" in f:
                all_y_true.extend(f["y_true"])
                all_y_proba.extend(f["y_proba"])

        summary = {
            "model": model_name,
            "mean": df_metrics.select_dtypes(include=[np.number]).mean().to_dict(),
            "std": df_metrics.select_dtypes(include=[np.number]).std().to_dict(),
            "folds": fold_metrics,
            "best_params": best_params,
            "y_true": np.array(all_y_true) if all_y_true else None,
            "y_proba": np.array(all_y_proba) if all_y_proba else None
        }
        
        return summary

    def train_final_model(self, X: np.ndarray, y: np.ndarray, model_name: str, 
                         output_path: str, params: Optional[Dict] = None) -> Any:
        """Train model on full dataset and save to disk."""
        X_scaled = self.scaler.fit_transform(X)
        
        # Calculate pos_weight for class imbalance
        pos_count = np.sum(y == 1)
        neg_count = np.sum(y == 0)
        pos_weight = (neg_count / max(pos_count, 1)) * self.pos_weight_multiplier

        model = self.registry.get_model(model_name, pos_weight=pos_weight, **(params or {}))
        model.fit(X_scaled, y)
        
        # Save model and scaler
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        joblib.dump({"model": model, "scaler": self.scaler}, output_path)
        
        return model
