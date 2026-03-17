"""
Model comparison experiment runner for JCCD-X.
Trains multiple classifiers and compares them against the primary XGBoost model.
"""

import logging
import os
from typing import Any, Dict
import pandas as pd

from ..utils.config import ExperimentConfig
from ..models.train_models import Trainer
from ..models.xgboost_classifier import XGBoostTuner
from ..evaluation.metrics import paired_ttest


class ModelComparisonExperiment:
    """Compares the primary XGBoost model against standard baselines."""

    def __init__(self, config: ExperimentConfig, logger: logging.Logger):
        self.config = config
        self.logger = logger
        self.trainer = Trainer(
            random_state=config.random_state, 
            n_folds=config.n_folds,
            classification_threshold=config.classification_threshold,
            pos_weight_multiplier=config.pos_weight_multiplier
        )

    def run(self, df_train: pd.DataFrame) -> Dict[str, Any]:
        """Run comparison across all 5 models."""
        self.logger.info("Starting Model Comparison Experiment...")
        
        metadata = ["label", "pair_id", "id1", "id2", "code1", "code2"]
        
        # Feature Group Exclusion Logic
        feature_cols = [c for c in df_train.columns if c not in metadata]
        if self.config.excluded_feature_groups:
            from ..features.feature_groups import FEATURE_GROUPS
            to_remove = []
            for group in self.config.excluded_feature_groups:
                if group in FEATURE_GROUPS:
                    to_remove.extend(FEATURE_GROUPS[group])
            
            feature_cols = [c for c in feature_cols if c not in to_remove]
            self.logger.info(f"Excluded feature groups: {self.config.excluded_feature_groups}. Remaining features: {len(feature_cols)}")

        X = df_train[feature_cols].values
        y = df_train["label"].values

        models = ["xgboost", "logistic_regression", "random_forest", "decision_tree", "knn"]
        all_results = {}
        comparison_rows = []

        # 1. XGBoost with Tuning
        tuner = XGBoostTuner(n_iter=self.config.xgb_n_iter, cv=self.config.xgb_cv_folds, 
                             random_state=self.config.random_state)
        xgb_summary = self.trainer.train_with_cv(X, y, "xgboost", tuner=tuner)
        all_results["xgboost"] = xgb_summary
        
        # 2. Run Baselines
        for m in models[1:]:
            self.logger.info(f"Running 5-fold CV for {m}...")
            res = self.trainer.train_with_cv(X, y, m)
            all_results[m] = res
            
            # Paired t-test vs XGBoost
            xgb_f1s = [f["f1"] for f in xgb_summary["folds"]]
            m_f1s = [f["f1"] for f in res["folds"]]
            t_stat, p_val = paired_ttest(xgb_f1s, m_f1s)
            
            row = {
                "model": m,
                "precision": res["mean"]["precision"],
                "recall": res["mean"]["recall"],
                "f1": res["mean"]["f1"],
                "accuracy": res["mean"]["accuracy"],
                "roc_auc": res["mean"].get("roc_auc", 0.0),
                "t_stat_vs_xgb": t_stat,
                "p_val_vs_xgb": p_val
            }
            comparison_rows.append(row)

        # Add XGBoost row
        comparison_rows.insert(0, {
            "model": "xgboost (primary)",
            "precision": xgb_summary["mean"]["precision"],
            "recall": xgb_summary["mean"]["recall"],
            "f1": xgb_summary["mean"]["f1"],
            "accuracy": xgb_summary["mean"]["accuracy"],
            "roc_auc": xgb_summary["mean"].get("roc_auc", 0.0),
            "t_stat_vs_xgb": 0.0,
            "p_val_vs_xgb": 1.0
        })

        # Save to CSV
        output_path = os.path.join(self.config.metrics_dir, "model_comparison.csv")
        df_comparison = pd.DataFrame(comparison_rows)
        df_comparison.to_csv(output_path, index=False)
        self.logger.info(f"Comparison metrics saved to {output_path}")

        return all_results
