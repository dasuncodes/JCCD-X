"""
Ablation study runner for JCCD-X.
Implements feature group ablation using the unified Trainer.
"""

import logging
import os
from typing import Any, Dict, List
import pandas as pd

from ..utils.config import ExperimentConfig
from ..models.train_models import Trainer
from ..features.feature_groups import FEATURE_GROUPS
from ..evaluation.visualization import plot_ablation_results


class AblationRunner:
    """Executes various ablation experiments to justify architecture components."""

    def __init__(self, config: ExperimentConfig, logger: logging.Logger):
        self.config = config
        self.logger = logger
        self.trainer = Trainer(
            random_state=config.random_state, 
            n_folds=config.n_folds,
            classification_threshold=config.classification_threshold,
            pos_weight_multiplier=config.pos_weight_multiplier
        )

    def run_all(self, df_train: pd.DataFrame):
        """Run feature group ablation suite."""
        self.logger.info("Starting Ablation Studies...")
        
        results = []
        
        # Baseline (Full System)
        self.logger.info("  Ablation: Full System (Baseline)")
        baseline_res = self.trainer.train_with_cv(
            self._get_X(df_train), df_train["label"].values, "xgboost"
        )
        results.append({"experiment": "Full System", "f1_score": baseline_res["mean"]["f1"]})
        
        # Remove each group
        for group_name, features_to_remove in FEATURE_GROUPS.items():
            self.logger.info(f"  Ablation: Removing {group_name} features")
            X_ablated = self._get_X(df_train, remove_list=features_to_remove)
            res = self.trainer.train_with_cv(X_ablated, df_train["label"].values, "xgboost")
            results.append({
                "experiment": f"No {group_name.capitalize()}", 
                "f1_score": res["mean"]["f1"]
            })

        # Save results
        summary_path = os.path.join(self.config.metrics_dir, "ablation_results.csv")
        df_summary = pd.DataFrame(results)
        df_summary.to_csv(summary_path, index=False)
        self.logger.info(f"Ablation results saved to {summary_path}")

        # Plot
        plot_ablation_results(
            summary_path, 
            os.path.join(self.config.plots_dir, "ablation_performance.png")
        )

    def _get_X(self, df: pd.DataFrame, remove_list: List[str] = None) -> Any:
        """Helper to get feature matrix, optionally excluding some."""
        metadata = ["label", "pair_id", "id1", "id2", "code1", "code2"]
        cols = [c for c in df.columns if c not in metadata]
        
        # Also respect config's global exclusion list
        if self.config.excluded_feature_groups:
            from ..features.feature_groups import FEATURE_GROUPS as FG
            to_exclude = []
            for g in self.config.excluded_feature_groups:
                if g in FG:
                    to_exclude.extend(FG[g])
            cols = [c for c in cols if c not in to_exclude]

        if remove_list:
            cols = [c for c in cols if c not in remove_list]
        return df[cols].values
