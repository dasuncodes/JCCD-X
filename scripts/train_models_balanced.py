#!/usr/bin/env python3
"""
JCCD-X: Multi-Model Training with Class Imbalance Handling.

Trains all 5 models with techniques to handle class imbalance:
- Class weights (balanced)
- Scale_pos_weight for XGBoost
- Stratified sampling

Usage:
    python scripts/train_models_balanced.py --dataset data/processed/feature_vectors_enhanced.csv --output models/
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
logger = logging.getLogger("jccd_x_balanced_trainer")


class BalancedModelTrainer:
    """Handles training with class imbalance handling."""

    MODELS_TO_TRAIN = [
        "xgboost",
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "knn",
    ]

    def __init__(self, random_state: int = 42, n_splits: int = 10):
        self.random_state = random_state
        self.n_splits = n_splits
        self.registry = ModelRegistry(random_state=random_state)
        self.all_results = {}
        self.best_models = {}
        self.best_scalers = {}
        self.class_weights = None

    def compute_class_weights(self, y: np.ndarray) -> Dict[int, float]:
        """Compute balanced class weights."""
        classes = np.unique(y)
        weights = compute_class_weight("balanced", classes=classes, y=y)
        return dict(zip(classes, weights))

    def train_single_model_cv(
        self, X: np.ndarray, y: np.ndarray, model_name: str
    ) -> Tuple[Dict[str, Any], Any, Any]:
        """Train a single model with class weights and cross-validation."""
        skf = StratifiedKFold(
            n_splits=self.n_splits, shuffle=True, random_state=self.random_state
        )

        scaler = StandardScaler()
        fold_metrics = []
        best_model = None
        best_f1 = 0.0
        best_scaler = None

        # Compute class weights once
        class_weights = self.compute_class_weights(y)
        logger.info(
            f"  Class weights: {class_weights} (ratio: {class_weights[0] / class_weights[1]:.2f}x)"
        )

        logger.info(
            f"  Training {model_name} with {self.n_splits}-fold CV (balanced)..."
        )

        for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            # Scale features
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            # Get model with class weights
            model = self.registry.get_model(model_name)

            # Apply class weights based on model type
            if model_name == "xgboost":
                # XGBoost: use scale_pos_weight
                scale_pos_weight = class_weights[1] / class_weights[0]
                model.set_params(scale_pos_weight=scale_pos_weight)
            elif model_name in [
                "logistic_regression",
                "random_forest",
                "decision_tree",
            ]:
                # sklearn models: use 'balanced' class_weight
                model.set_params(class_weight="balanced")
            # KNN doesn't support class weights directly

            # Train
            model.fit(X_train_scaled, y_train)

            # Predict
            y_pred = model.predict(X_test_scaled)
            y_proba = (
                model.predict_proba(X_test_scaled)[:, 1]
                if hasattr(model, "predict_proba")
                else None
            )

            # Calculate metrics
            metrics = {
                "fold": fold,
                "accuracy": accuracy_score(y_test, y_pred),
                "precision": precision_score(y_test, y_pred, zero_division=0),
                "recall": recall_score(y_test, y_pred, zero_division=0),
                "f1": f1_score(y_test, y_pred, zero_division=0),
                "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            }

            if y_proba is not None:
                metrics["roc_auc"] = roc_auc_score(y_test, y_proba)
                metrics["pr_auc"] = average_precision_score(y_test, y_proba)

            fold_metrics.append(metrics)

            logger.info(
                f"    Fold {fold}: Acc={metrics['accuracy']:.4f}, "
                f"F1={metrics['f1']:.4f}, Precision={metrics['precision']:.4f}, "
                f"Recall={metrics['recall']:.4f}, ROC-AUC={metrics.get('roc_auc', 'N/A')}"
            )

            # Keep best model based on F1
            if metrics["f1"] > best_f1:
                best_f1 = metrics["f1"]
                best_model = model
                best_scaler = scaler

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
        }

        # Print classification report for last fold
        logger.info(f"  Classification Report (Fold {fold}):")
        report = classification_report(
            y_test, y_pred, target_names=["Non-Clone", "Clone"], output_dict=True
        )
        for class_name, class_metrics in report.items():
            if isinstance(class_metrics, dict):
                logger.info(
                    f"    {class_name}: P={class_metrics.get('precision', 0):.3f}, "
                    f"R={class_metrics.get('recall', 0):.3f}, F1={class_metrics.get('f1-support', 0):.3f}"
                )

        return summary, best_model, best_scaler

    def train_all_models(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """Train all models and store results."""
        logger.info("=" * 70)
        logger.info(f"Training {len(self.MODELS_TO_TRAIN)} models with CLASS BALANCING")
        logger.info("=" * 70)

        # Compute global class weights
        self.class_weights = self.compute_class_weights(y)
        logger.info(f"\nDataset class distribution:")
        logger.info(
            f"  Non-clones (0): {np.sum(y == 0):,} ({np.mean(y == 0) * 100:.1f}%)"
        )
        logger.info(
            f"  Clones (1):     {np.sum(y == 1):,} ({np.mean(y == 1) * 100:.1f}%)"
        )
        logger.info(f"  Imbalance ratio: {np.sum(y == 0) / np.sum(y == 1):.2f}x")
        logger.info(f"  Class weights: {self.class_weights}\n")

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

            # Print summary
            logger.info(f"\n  {model_name.upper()} Summary (Balanced):")
            logger.info(
                f"    Accuracy:  {summary['mean']['accuracy']:.4f} (+/- {summary['std']['accuracy']:.4f})"
            )
            logger.info(
                f"    Precision: {summary['mean']['precision']:.4f} (+/- {summary['std']['precision']:.4f})"
            )
            logger.info(
                f"    Recall:    {summary['mean']['recall']:.4f} (+/- {summary['std']['recall']:.4f})"
            )
            logger.info(
                f"    F1 Score:  {summary['mean']['f1']:.4f} (+/- {summary['std']['f1']:.4f})"
            )
            if "roc_auc" in summary["mean"]:
                logger.info(
                    f"    ROC-AUC:   {summary['mean']['roc_auc']:.4f} (+/- {summary['std']['roc_auc']:.4f})"
                )

        logger.info("\n" + "=" * 70)
        logger.info("All models trained with class balancing!")
        logger.info("=" * 70)

        return self.all_results

    def save_all_models(self, output_dir: str, feature_cols: List[str]):
        """Save all trained models and metadata."""
        os.makedirs(output_dir, exist_ok=True)
        models_dir = os.path.join(output_dir, "trained_models")
        os.makedirs(models_dir, exist_ok=True)

        # Save each model
        for model_name, model in self.best_models.items():
            model_path = os.path.join(models_dir, f"{model_name}_model.joblib")
            scaler_path = os.path.join(models_dir, f"{model_name}_scaler.joblib")

            joblib.dump(model, model_path)
            joblib.dump(self.best_scalers[model_name], scaler_path)

            logger.info(f"Saved {model_name} to {models_dir}")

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

        # Save detailed metrics as JSON
        metrics_json = {}
        for model_name, summary in self.all_results.items():
            metrics_json[model_name] = {
                "mean": {k: float(v) for k, v in summary["mean"].items()},
                "std": {k: float(v) for k, v in summary["std"].items()},
                "config": summary["config"],
                "class_weights": summary["class_weights"],
            }
            # Add average confusion matrix
            fold_cms = [np.array(f["confusion_matrix"]) for f in summary["folds"]]
            avg_cm = np.mean(fold_cms, axis=0)
            metrics_json[model_name]["avg_confusion_matrix"] = avg_cm.tolist()

        with open(os.path.join(output_dir, "detailed_metrics.json"), "w") as f:
            json.dump(metrics_json, f, indent=2)
        logger.info(f"Saved detailed metrics to {output_dir}/detailed_metrics.json")

        # Save metadata
        metadata = {
            "feature_columns": feature_cols,
            "n_splits": self.n_splits,
            "random_state": self.random_state,
            "trained_at": datetime.now().isoformat(),
            "models_trained": self.MODELS_TO_TRAIN,
            "primary_model": "xgboost",
            "class_balancing": True,
            "class_weights": self.class_weights,
        }

        with open(os.path.join(output_dir, "training_metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"Saved metadata to {output_dir}/training_metadata.json")

        return models_dir

    def get_best_model(self) -> str:
        """Get the best performing model based on mean F1 score."""
        best_model = max(
            self.all_results.keys(), key=lambda m: self.all_results[m]["mean"]["f1"]
        )
        return best_model

    def generate_comparison_report(self, output_dir: str):
        """Generate a text-based comparison report."""
        report_path = os.path.join(output_dir, "comparison_report.txt")

        with open(report_path, "w") as f:
            f.write("=" * 70 + "\n")
            f.write("JCCD-X MODEL COMPARISON REPORT (WITH CLASS BALANCING)\n")
            f.write("=" * 70 + "\n\n")

            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Cross-Validation: {self.n_splits}-fold\n")
            f.write(f"Random State: {self.random_state}\n")
            f.write(f"Class Balancing: Enabled (balanced class weights)\n")
            f.write(f"Class Weights: {self.class_weights}\n\n")

            f.write("-" * 70 + "\n")
            f.write("MODEL PERFORMANCE COMPARISON\n")
            f.write("-" * 70 + "\n\n")

            # Sort by F1 score
            sorted_models = sorted(
                self.all_results.keys(),
                key=lambda m: self.all_results[m]["mean"]["f1"],
                reverse=True,
            )

            # Header
            f.write(
                f"{'Rank':<6}{'Model':<25}{'Accuracy':<12}{'Precision':<12}{'Recall':<12}{'F1 Score':<12}{'ROC-AUC':<12}\n"
            )
            f.write("-" * 70 + "\n")

            for rank, model_name in enumerate(sorted_models, 1):
                summary = self.all_results[model_name]
                mean = summary["mean"]
                std = summary["std"]

                marker = " ★" if model_name == "xgboost" else ""
                f.write(
                    f"{rank:<6}{model_name.upper() + marker:<25}"
                    f"{mean['accuracy']:.4f} (+/-{std['accuracy']:.3f})  "
                    f"{mean['precision']:.4f} (+/-{std['precision']:.3f})  "
                    f"{mean['recall']:.4f} (+/-{std['recall']:.3f})  "
                    f"{mean['f1']:.4f} (+/-{std['f1']:.3f})  "
                    f"{mean.get('roc_auc', 'N/A')!s:<12}\n"
                )

            f.write("\n" + "-" * 70 + "\n")
            f.write("CONFUSION MATRICES (Average across folds)\n")
            f.write("-" * 70 + "\n\n")

            for model_name in self.MODELS_TO_TRAIN:
                summary = self.all_results[model_name]
                fold_cms = [np.array(f["confusion_matrix"]) for f in summary["folds"]]
                avg_cm = np.mean(fold_cms, axis=0)

                f.write(f"{model_name.upper()}:\n")
                f.write(f"  [[TN={avg_cm[0, 0]:.1f}, FP={avg_cm[0, 1]:.1f}]\n")
                f.write(f"   [FN={avg_cm[1, 0]:.1f}, TP={avg_cm[1, 1]:.1f}]]\n\n")

            f.write("=" * 70 + "\n")
            f.write("★ = Primary model used in JCCD-X pipeline\n")
            f.write("TN=True Negative, FP=False Positive\n")
            f.write("FN=False Negative, TP=True Positive\n")
            f.write("=" * 70 + "\n")

        logger.info(f"Saved comparison report to {report_path}")


def load_dataset(dataset_path: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load and prepare the dataset."""
    logger.info(f"Loading dataset from {dataset_path}")
    df = pd.read_csv(dataset_path)

    # Identify feature columns (exclude metadata)
    metadata_cols = ["label", "id1", "id2", "pair_id", "code1", "code2"]
    feature_cols = [
        c
        for c in df.columns
        if c not in metadata_cols and pd.api.types.is_numeric_dtype(df[c])
    ]

    logger.info(f"Found {len(feature_cols)} feature columns: {feature_cols}")

    X = df[feature_cols].values
    y = df["label"].values

    logger.info(f"Dataset shape: X={X.shape}, y={y.shape}")
    logger.info(f"Class distribution: {np.bincount(y)}")

    return X, y, feature_cols


def main():
    parser = argparse.ArgumentParser(
        description="Train all models for JCCD-X with class balancing"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/processed/feature_vectors_enhanced.csv",
        help="Path to training dataset CSV (must have pre-computed features)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="models/",
        help="Output directory for trained models",
    )
    parser.add_argument("--n_splits", type=int, default=10, help="Number of CV folds")
    parser.add_argument(
        "--random_state", type=int, default=42, help="Random seed for reproducibility"
    )
    args = parser.parse_args()

    # Check if dataset exists
    if not os.path.exists(args.dataset):
        logger.error(f"Dataset not found: {args.dataset}")
        logger.error("")
        logger.error("Please use a dataset with pre-computed features:")
        logger.error("  - data/processed/feature_vectors_enhanced.csv (recommended)")
        logger.error("  - data/processed/feature_vectors_50k.csv")
        logger.error("  - data/processed/feature_vectors_10k.csv")
        return 1

    # Load data
    X, y, feature_cols = load_dataset(args.dataset)

    # Check if features exist
    if len(feature_cols) == 0:
        logger.error(f"No feature columns found in {args.dataset}")
        logger.error("Dataset must have pre-computed similarity features.")
        return 1

    # Train all models with class balancing
    trainer = BalancedModelTrainer(
        random_state=args.random_state, n_splits=args.n_splits
    )

    trainer.train_all_models(X, y)

    # Save models and metrics
    trainer.save_all_models(args.output, feature_cols)

    # Generate comparison report
    trainer.generate_comparison_report(args.output)

    # Print final summary
    best_model = trainer.get_best_model()
    logger.info("\n" + "=" * 70)
    logger.info("TRAINING COMPLETE (WITH CLASS BALANCING)")
    logger.info("=" * 70)
    logger.info(f"Best performing model: {best_model.upper()}")
    logger.info(
        f"Primary model (XGBoost) F1: {trainer.all_results['xgboost']['mean']['f1']:.4f}"
    )
    logger.info(f"Models saved to: {args.output}/trained_models/")
    logger.info(f"Comparison report: {args.output}/comparison_report.txt")
    logger.info("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())
