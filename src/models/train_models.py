"""
Training logic with Stratified 10-Fold Cross Validation.
"""

import time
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

class Trainer:
    """Handles training and evaluation using 10-fold CV."""

    def __init__(self, random_state: int = 42, n_splits: int = 10):
        self.random_state = random_state
        self.n_splits = n_splits
        self.registry = ModelRegistry(random_state=random_state)
        self.scaler = StandardScaler()

    def train_with_cv(self, X: np.ndarray, y: np.ndarray, model_name: str) -> Dict[str, Any]:
        """Run Stratified K-Fold Cross Validation for a given model."""
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        
        fold_metrics = []
        
        for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # Scale
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Model
            model = self.registry.get_model(model_name)
            
            start_time = time.time()
            model.fit(X_train_scaled, y_train)
            train_time = time.time() - start_time
            
            y_pred = model.predict(X_test_scaled)
            y_proba = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, "predict_proba") else None
            
            metrics = {
                "fold": fold,
                "accuracy": accuracy_score(y_test, y_pred),
                "precision": precision_score(y_test, y_pred, zero_division=0),
                "recall": recall_score(y_test, y_pred, zero_division=0),
                "f1": f1_score(y_test, y_pred, zero_division=0),
                "train_time": train_time
            }
            
            if y_proba is not None:
                metrics["roc_auc"] = roc_auc_score(y_test, y_proba)
                metrics["pr_auc"] = average_precision_score(y_test, y_proba)
                
            fold_metrics.append(metrics)
            
        # Aggregate results
        df_metrics = pd.DataFrame(fold_metrics)
        summary = {
            "model": model_name,
            "mean": df_metrics.mean().to_dict(),
            "std": df_metrics.std().to_dict(),
            "folds": fold_metrics
        }
        
        return summary

    def compare_models(self, X: np.ndarray, y: np.ndarray, models: List[str]) -> List[Dict]:
        """Compare multiple models and return aggregated results."""
        results = []
        for model in models:
            print(f"Running 10-fold CV for {model}...")
            res = self.train_with_cv(X, y, model)
            results.append(res)
        return results
