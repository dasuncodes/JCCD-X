#!/usr/bin/env python3
"""
JCCD-X: Precision-Optimized Model Training.

Techniques to improve precision while maintaining good recall:
1. Threshold tuning (optimize for F-beta score)
2. Cost-sensitive learning (higher FP penalty)
3. Ensemble methods
4. Feature selection

Usage:
    python scripts/train_precision_optimized.py --dataset data/processed/feature_vectors_enhanced.csv --output models_precision/
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.models.model_registry import ModelRegistry

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("jccd_x_precision_trainer")


class PrecisionOptimizedTrainer:
    """Training with precision optimization techniques."""

    MODELS_TO_TRAIN = [
        "xgboost",
        "logistic_regression",
        "random_forest",
    ]

    def __init__(
        self,
        random_state: int = 42,
        n_splits: int = 10,
        target_precision: float = 0.70,
        beta: float = 0.5,  # F0.5 emphasizes precision
    ):
        self.random_state = random_state
        self.n_splits = n_splits
        self.target_precision = target_precision
        self.beta = beta  # F-beta score: <1 emphasizes precision
        self.registry = ModelRegistry(random_state=random_state)
        self.all_results = {}
        self.best_models = {}
        self.best_scalers = {}
        self.optimal_thresholds = {}

    def find_optimal_threshold(
        self, y_true: np.ndarray, y_proba: np.ndarray
    ) -> Tuple[float, Dict[str, float]]:
        """Find threshold that balances precision and recall based on F-beta."""
        precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)

        # Calculate F-beta score for each threshold
        # beta < 1 emphasizes precision
        fbeta_scores = []
        for p, r in zip(precisions, recalls):
            if p + r > 0:
                fb = (1 + self.beta**2) * (p * r) / ((self.beta**2 * p) + r)
            else:
                fb = 0
            fbeta_scores.append(fb)

        # Find threshold with best F-beta
        best_idx = np.argmax(fbeta_scores)
        if best_idx < len(thresholds):
            optimal_threshold = thresholds[best_idx]
        else:
            optimal_threshold = 0.5

        # Also find threshold for target precision
        precision_threshold = 0.5
        for i, p in enumerate(precisions):
            if p >= self.target_precision and i < len(thresholds):
                precision_threshold = thresholds[i]
                break

        metrics_at_optimal = {
            "precision": precisions[best_idx] if best_idx < len(precisions) else 0,
            "recall": recalls[best_idx] if best_idx < len(recalls) else 0,
            "fbeta": fbeta_scores[best_idx],
        }

        return optimal_threshold, metrics_at_optimal, precision_threshold

    def compute_class_weights_imbalanced(
        self, y: np.ndarray, fp_penalty: float = 2.0
    ) -> Dict[int, float]:
        """Compute class weights with additional false positive penalty."""
        base_weights = compute_class_weight("balanced", classes=np.unique(y), y=y)
        class_weights = dict(zip(np.unique(y), base_weights))

        # Increase weight of negative class to penalize false positives
        class_weights[0] *= fp_penalty

        return class_weights

    def train_single_model_cv(
        self, X: np.ndarray, y: np.ndarray, model_name: str
    ) -> Tuple[Dict[str, Any], Any, Any]:
        """Train with precision optimization."""
        skf = StratifiedKFold(
            n_splits=self.n_splits, shuffle=True, random_state=self.random_state
        )

        scaler = StandardScaler()
        fold_metrics = []
        best_model = None
        best_fbeta = 0.0
        best_scaler = None
        best_threshold = 0.5

        # Use stronger FP penalty
        class_weights = self.compute_class_weights_imbalanced(y, fp_penalty=3.0)
        logger.info(
            f"  Class weights (FP penalty): {class_weights} (ratio: {class_weights[0] / class_weights[1]:.2f}x)"
        )

        logger.info(
            f"  Training {model_name} with precision optimization (F-beta={self.beta})..."
        )

        for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            # Scale features
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            # Get model with adjusted parameters
            model = self.registry.get_model(model_name)

            # Apply class weights with FP penalty
            if model_name == "xgboost":
                # Higher scale_pos_weight to reduce FP
                scale_pos_weight = class_weights[1] / class_weights[0]
                model.set_params(
                    scale_pos_weight=scale_pos_weight,
                    max_depth=6,  # Shallower trees reduce overfitting
                    min_child_weight=5,  # Higher = more conservative
                    subsample=0.7,  # Reduce overfitting
                    colsample_bytree=0.7,
                )
            elif model_name == "logistic_regression":
                model.set_params(
                    class_weight={0: 2.0, 1: 1.0},  # Penalize FP more
                    C=0.5,  # Stronger regularization
                )
            elif model_name == "random_forest":
                model.set_params(
                    class_weight="balanced",
                    max_depth=10,  # Limit depth
                    min_samples_leaf=10,  # More conservative
                    min_samples_split=20,
                )

            # Train
            model.fit(X_train_scaled, y_train)

            # Predict with probabilities
            y_proba = model.predict_proba(X_test_scaled)[:, 1]

            # Find optimal threshold for this fold
            opt_thresh, metrics_at_thresh, _ = self.find_optimal_threshold(
                y_test, y_proba
            )

            # Use optimal threshold for predictions
            y_pred = (y_proba >= opt_thresh).astype(int)

            # Calculate metrics
            precision = precision_score(y_test, y_pred, zero_division=0)
            recall = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)

            # Calculate F-beta
            if precision + recall > 0:
                fbeta = (
                    (1 + self.beta**2)
                    * (precision * recall)
                    / ((self.beta**2 * precision) + recall)
                )
            else:
                fbeta = 0

            metrics = {
                "fold": fold,
                "accuracy": accuracy_score(y_test, y_pred),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "fbeta": fbeta,
                "threshold": opt_thresh,
                "roc_auc": roc_auc_score(y_test, y_proba),
                "pr_auc": average_precision_score(y_test, y_proba),
                "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            }

            fold_metrics.append(metrics)

            logger.info(
                f"    Fold {fold}: Acc={metrics['accuracy']:.4f}, "
                f"Precision={metrics['precision']:.4f}, Recall={metrics['recall']:.4f}, "
                f"F1={metrics['f1']:.4f}, F{self.beta}={metrics['fbeta']:.4f}, "
                f"Threshold={opt_thresh:.3f}"
            )

            # Keep best model based on F-beta
            if fbeta > best_fbeta:
                best_fbeta = fbeta
                best_model = model
                best_scaler = scaler
                best_threshold = opt_thresh

        # Aggregate results
        df_metrics = pd.DataFrame(fold_metrics)
        df_metrics_for_stats = df_metrics.drop(columns=["confusion_matrix"])

        summary = {
            "model_name": model_name,
            "mean": df_metrics_for_stats.mean().to_dict(),
            "std": df_metrics_for_stats.std().to_dict(),
            "folds": fold_metrics,
            "config": self.registry.configs.get(model_name, {}),
            "class_weights": class_weights,
            "optimal_threshold": best_threshold,
            "beta": self.beta,
        }

        logger.info(
            f"  Best threshold: {best_threshold:.3f} (F{self.beta}={best_fbeta:.4f})"
        )

        return summary, best_model, best_scaler

    def train_all_models(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """Train all models with precision optimization."""
        logger.info("=" * 70)
        logger.info("PRECISION-OPTIMIZED MODEL TRAINING")
        logger.info("=" * 70)
        logger.info(f"Target: Improve precision while maintaining recall")
        logger.info(f"F-beta score: {self.beta} (beta < 1 emphasizes precision)")
        logger.info(f"FP Penalty: 3.0x (higher penalty for false positives)")
        logger.info("=" * 70)

        for model_name in self.MODELS_TO_TRAIN:
            logger.info(f"\n{'=' * 70}")
            logger.info(f"Model: {model_name.upper()}")
            logger.info(f"{'=' * 70}")

            summary, best_model, best_scaler = self.train_single_model_cv(
                X, y, model_name
            )

            self.all_results[model_name] = summary
            self.best_models[model_name] = best_model
            self.best_scalers[model_name] = best_scaler
            self.optimal_thresholds[model_name] = summary["mean"]["threshold"]

            # Print summary
            logger.info(f"\n  {model_name.upper()} Summary (Precision-Optimized):")
            logger.info(
                f"    Accuracy:  {summary['mean']['accuracy']:.4f} (+/- {summary['std']['accuracy']:.4f})"
            )
            logger.info(
                f"    Precision: {summary['mean']['precision']:.4f} (+/- {summary['std']['precision']:.4f}) ← TARGET"
            )
            logger.info(
                f"    Recall:    {summary['mean']['recall']:.4f} (+/- {summary['std']['recall']:.4f})"
            )
            logger.info(
                f"    F1 Score:  {summary['mean']['f1']:.4f} (+/- {summary['std']['f1']:.4f})"
            )
            logger.info(
                f"    F{self.beta} Score:  {summary['mean']['fbeta']:.4f} (+/- {summary['std']['fbeta']:.4f})"
            )
            logger.info(
                f"    Threshold: {summary['mean']['threshold']:.3f} (optimized)"
            )
            if "roc_auc" in summary["mean"]:
                logger.info(
                    f"    ROC-AUC:   {summary['mean']['roc_auc']:.4f} (+/- {summary['std']['roc_auc']:.4f})"
                )

        logger.info("\n" + "=" * 70)
        logger.info("Precision-optimized training complete!")
        logger.info("=" * 70)

        return self.all_results

    def save_all_models(self, output_dir: str, feature_cols: List[str]):
        """Save models with threshold information."""
        os.makedirs(output_dir, exist_ok=True)
        models_dir = os.path.join(output_dir, "trained_models")
        os.makedirs(models_dir, exist_ok=True)

        # Save each model
        for model_name, model in self.best_models.items():
            model_path = os.path.join(models_dir, f"{model_name}_model.joblib")
            scaler_path = os.path.join(models_dir, f"{model_name}_scaler.joblib")
            threshold_path = os.path.join(models_dir, f"{model_name}_threshold.json")

            joblib.dump(model, model_path)
            joblib.dump(self.best_scalers[model_name], scaler_path)

            # Save optimal threshold
            with open(threshold_path, "w") as f:
                json.dump(
                    {
                        "threshold": float(self.optimal_thresholds[model_name]),
                        "model_name": model_name,
                    },
                    f,
                    indent=2,
                )

            logger.info(
                f"Saved {model_name} to {models_dir} (threshold={self.optimal_thresholds[model_name]:.3f})"
            )

        # Save comparison metrics
        comparison_data = []
        for model_name, summary in self.all_results.items():
            row = {"model": model_name}
            row.update({k: float(v) for k, v in summary["mean"].items()})
            row.update({f"{k}_std": float(v) for k, v in summary["std"].items()})
            comparison_data.append(row)

        df_comparison = pd.DataFrame(comparison_data)
        df_comparison.to_csv(
            os.path.join(output_dir, "model_comparison.csv"), index=False
        )
        logger.info(f"Saved model comparison to {output_dir}/model_comparison.csv")

        # Save metadata
        metadata = {
            "feature_columns": feature_cols,
            "n_splits": self.n_splits,
            "random_state": self.random_state,
            "trained_at": datetime.now().isoformat(),
            "models_trained": self.MODELS_TO_TRAIN,
            "primary_model": "xgboost",
            "optimization": "precision",
            "beta": self.beta,
            "thresholds": {k: float(v) for k, v in self.optimal_thresholds.items()},
        }

        with open(os.path.join(output_dir, "training_metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"Saved metadata to {output_dir}/training_metadata.json")

        return models_dir


def load_dataset(dataset_path: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load and prepare the dataset."""
    logger.info(f"Loading dataset from {dataset_path}")
    df = pd.read_csv(dataset_path)

    metadata_cols = ["label", "id1", "id2", "pair_id", "code1", "code2"]
    feature_cols = [
        c
        for c in df.columns
        if c not in metadata_cols and pd.api.types.is_numeric_dtype(df[c])
    ]

    logger.info(f"Found {len(feature_cols)} feature columns")

    X = df[feature_cols].values
    y = df["label"].values

    logger.info(f"Dataset shape: X={X.shape}, y={y.shape}")
    logger.info(f"Class distribution: {np.bincount(y)}")

    return X, y, feature_cols


def main():
    parser = argparse.ArgumentParser(description="Train precision-optimized models")
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/processed/feature_vectors_enhanced.csv",
        help="Path to dataset",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="models_precision/",
        help="Output directory",
    )
    parser.add_argument("--n_splits", type=int, default=10, help="CV folds")
    parser.add_argument(
        "--beta",
        type=float,
        default=0.5,
        help="F-beta score (beta < 1 emphasizes precision)",
    )
    parser.add_argument("--random_state", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    if not os.path.exists(args.dataset):
        logger.error(f"Dataset not found: {args.dataset}")
        return 1

    X, y, feature_cols = load_dataset(args.dataset)

    if len(feature_cols) == 0:
        logger.error("No feature columns found")
        return 1

    # Train with precision optimization
    trainer = PrecisionOptimizedTrainer(
        random_state=args.random_state,
        n_splits=args.n_splits,
        beta=args.beta,
    )

    trainer.train_all_models(X, y)
    trainer.save_all_models(args.output, feature_cols)

    # Print comparison with balanced training
    logger.info("\n" + "=" * 70)
    logger.info("COMPARISON: Precision-Optimized vs Balanced")
    logger.info("=" * 70)

    for model_name in trainer.MODELS_TO_TRAIN:
        if model_name in trainer.all_results:
            summary = trainer.all_results[model_name]
            logger.info(f"\n{model_name.upper()}:")
            logger.info(
                f"  Precision: {summary['mean']['precision']:.4f} (target: >0.70)"
            )
            logger.info(f"  Recall:    {summary['mean']['recall']:.4f}")
            logger.info(f"  F1:        {summary['mean']['f1']:.4f}")
            logger.info(
                f"  Threshold: {summary['mean']['threshold']:.3f} (higher = more conservative)"
            )

    logger.info("\n" + "=" * 70)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())
