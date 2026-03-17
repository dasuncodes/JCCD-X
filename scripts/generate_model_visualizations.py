#!/usr/bin/env python3
"""
JCCD-X: Model Comparison Visualization Generator.

Generates comprehensive visualizations comparing all trained models:
- Confusion matrices for all models
- ROC curves comparison
- Precision-Recall curves comparison
- Metric bar charts
- Feature importance (for tree-based models)

Usage:
    python scripts/generate_model_visualizations.py --models-dir models/trained_models/ --output results/visualizations/
"""

import argparse
import json
import logging
import os
import sys
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    auc,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("jccd_x_viz")


class ModelComparisonVisualizer:
    """Generates comprehensive visualizations for model comparison."""

    MODEL_NAMES = {
        "xgboost": "XGBoost (Primary)",
        "logistic_regression": "Logistic Regression",
        "decision_tree": "Decision Tree",
        "random_forest": "Random Forest",
        "knn": "K-Nearest Neighbors",
    }

    MODEL_COLORS = {
        "xgboost": "#2E86AB",
        "logistic_regression": "#A23B72",
        "decision_tree": "#F18F01",
        "random_forest": "#C73E1D",
        "knn": "#6A994E",
    }

    def __init__(self, output_dir: str, dpi: int = 300):
        self.output_dir = output_dir
        self.dpi = dpi
        os.makedirs(output_dir, exist_ok=True)

        # Set style
        plt.style.use("seaborn-v0_8-whitegrid")
        sns.set_palette("husl")

    def load_models_and_data(
        self, models_dir: str, dataset_path: str
    ) -> Tuple[Dict, Dict, np.ndarray, np.ndarray, List[str]]:
        """Load trained models and test data."""
        logger.info(f"Loading models from {models_dir}")

        models = {}
        scalers = {}

        for model_name in self.MODEL_NAMES.keys():
            model_path = os.path.join(models_dir, f"{model_name}_model.joblib")
            scaler_path = os.path.join(models_dir, f"{model_name}_scaler.joblib")

            if os.path.exists(model_path):
                models[model_name] = joblib.load(model_path)
                scalers[model_name] = joblib.load(scaler_path)
                logger.info(f"  Loaded {model_name}")
            else:
                logger.warning(f"  Model {model_name} not found at {model_path}")

        # Load dataset
        logger.info(f"Loading dataset from {dataset_path}")
        df = pd.read_csv(dataset_path)

        metadata_cols = ["label", "id1", "id2", "pair_id", "code1", "code2"]
        feature_cols = [
            c
            for c in df.columns
            if c not in metadata_cols and pd.api.types.is_numeric_dtype(df[c])
        ]

        X = df[feature_cols].values
        y = df["label"].values

        logger.info(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")

        return models, scalers, X, y, feature_cols

    def plot_all_confusion_matrices(
        self, models: Dict, scalers: Dict, X: np.ndarray, y: np.ndarray
    ):
        """Plot confusion matrices for all models."""
        logger.info("Generating confusion matrices...")

        fig, axes = plt.subplots(2, 3, figsize=(20, 16))
        axes = axes.flatten()

        # Hide the last subplot (we have 5 models)
        axes[-1].axis("off")

        for idx, (model_name, model) in enumerate(models.items()):
            scaler = scalers[model_name]
            X_scaled = scaler.transform(X)

            y_pred = model.predict(X_scaled)
            cm = confusion_matrix(y, y_pred)

            ax = axes[idx]
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=["Non-Clone", "Clone"],
                yticklabels=["Non-Clone", "Clone"],
                ax=ax,
                cbar_kws={"label": "Count"},
            )

            display_name = self.MODEL_NAMES.get(model_name, model_name)
            if model_name == "xgboost":
                display_name += " ★"

            # Calculate accuracy
            acc = np.trace(cm) / np.sum(cm)
            ax.set_title(
                f"{display_name}\nAccuracy: {acc:.4f}", fontsize=12, fontweight="bold"
            )
            ax.set_xlabel("Predicted Label", fontsize=10)
            ax.set_ylabel("True Label", fontsize=10)

        plt.suptitle(
            "Confusion Matrices Comparison - All Models",
            fontsize=16,
            fontweight="bold",
            y=0.995,
        )
        plt.tight_layout()

        output_path = os.path.join(self.output_dir, "confusion_matrices_all_models.png")
        plt.savefig(output_path, dpi=self.dpi, bbox_inches="tight")
        plt.close()

        logger.info(f"  Saved: {output_path}")

        # Also save individual confusion matrices
        for model_name, model in models.items():
            self.plot_single_confusion_matrix(
                model, scalers[model_name], X, y, model_name
            )

    def plot_single_confusion_matrix(self, model, scaler, X, y, model_name: str):
        """Plot individual confusion matrix for a model."""
        X_scaled = scaler.transform(X)
        y_pred = model.predict(X_scaled)
        cm = confusion_matrix(y, y_pred)

        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Non-Clone", "Clone"],
            yticklabels=["Non-Clone", "Clone"],
            cbar_kws={"label": "Count"},
        )

        display_name = self.MODEL_NAMES.get(model_name, model_name)
        if model_name == "xgboost":
            display_name += " (Primary Model)"

        acc = np.trace(cm) / np.sum(cm)
        plt.title(
            f"{display_name}\nAccuracy: {acc:.4f}", fontsize=14, fontweight="bold"
        )
        plt.xlabel("Predicted Label", fontsize=12)
        plt.ylabel("True Label", fontsize=12)
        plt.tight_layout()

        output_path = os.path.join(
            self.output_dir, f"confusion_matrix_{model_name}.png"
        )
        plt.savefig(output_path, dpi=self.dpi, bbox_inches="tight")
        plt.close()

        logger.info(f"  Saved: {output_path}")

    def plot_roc_curves_comparison(
        self, models: Dict, scalers: Dict, X: np.ndarray, y: np.ndarray
    ):
        """Plot ROC curves for all models on the same chart."""
        logger.info("Generating ROC curves comparison...")

        plt.figure(figsize=(12, 10))

        for model_name, model in models.items():
            scaler = scalers[model_name]
            X_scaled = scaler.transform(X)

            y_proba = model.predict_proba(X_scaled)[:, 1]
            fpr, tpr, _ = roc_curve(y, y_proba)
            roc_auc = auc(fpr, tpr)

            color = self.MODEL_COLORS.get(model_name, None)
            display_name = self.MODEL_NAMES.get(model_name, model_name)
            if model_name == "xgboost":
                display_name += " ★"

            plt.plot(
                fpr,
                tpr,
                color=color,
                lw=2,
                label=f"{display_name} (AUC = {roc_auc:.4f})",
            )

        plt.plot(
            [0, 1],
            [0, 1],
            color="navy",
            lw=2,
            linestyle="--",
            label="Random Classifier",
        )
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate", fontsize=12)
        plt.ylabel("True Positive Rate", fontsize=12)
        plt.title("ROC Curves Comparison - All Models", fontsize=14, fontweight="bold")
        plt.legend(loc="lower right", fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        output_path = os.path.join(self.output_dir, "roc_curves_comparison.png")
        plt.savefig(output_path, dpi=self.dpi, bbox_inches="tight")
        plt.close()

        logger.info(f"  Saved: {output_path}")

    def plot_pr_curves_comparison(
        self, models: Dict, scalers: Dict, X: np.ndarray, y: np.ndarray
    ):
        """Plot Precision-Recall curves for all models."""
        logger.info("Generating Precision-Recall curves comparison...")

        plt.figure(figsize=(12, 10))

        for model_name, model in models.items():
            scaler = scalers[model_name]
            X_scaled = scaler.transform(X)

            y_proba = model.predict_proba(X_scaled)[:, 1]
            precision, recall, _ = precision_recall_curve(y, y_proba)
            pr_auc = auc(recall, precision)

            color = self.MODEL_COLORS.get(model_name, None)
            display_name = self.MODEL_NAMES.get(model_name, model_name)
            if model_name == "xgboost":
                display_name += " ★"

            plt.plot(
                recall,
                precision,
                color=color,
                lw=2,
                label=f"{display_name} (AUC = {pr_auc:.4f})",
            )

        plt.xlabel("Recall", fontsize=12)
        plt.ylabel("Precision", fontsize=12)
        plt.title(
            "Precision-Recall Curves Comparison - All Models",
            fontsize=14,
            fontweight="bold",
        )
        plt.legend(loc="lower left", fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        output_path = os.path.join(self.output_dir, "pr_curves_comparison.png")
        plt.savefig(output_path, dpi=self.dpi, bbox_inches="tight")
        plt.close()

        logger.info(f"  Saved: {output_path}")

    def plot_metrics_comparison(self, metrics_df: pd.DataFrame):
        """Plot bar charts comparing metrics across models."""
        logger.info("Generating metrics comparison charts...")

        metrics_to_plot = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]

        for metric in metrics_to_plot:
            if metric not in metrics_df.columns:
                continue

            plt.figure(figsize=(14, 8))

            # Sort by metric value
            sorted_df = metrics_df.sort_values(metric, ascending=True)

            colors = [self.MODEL_COLORS.get(m, "#333333") for m in sorted_df["model"]]

            bars = plt.barh(range(len(sorted_df)), sorted_df[metric], color=colors)

            # Add value labels
            for i, (idx, row) in enumerate(sorted_df.iterrows()):
                plt.text(
                    row[metric] + 0.01,
                    i,
                    f"{row[metric]:.4f}",
                    va="center",
                    fontsize=10,
                )

            # Highlight primary model
            for i, model in enumerate(sorted_df["model"]):
                if model == "xgboost":
                    plt.gca().add_patch(
                        plt.Rectangle(
                            (-0.5, i - 0.4),
                            len(sorted_df) + 0.5,
                            0.8,
                            fill=True,
                            alpha=0.1,
                            color="#2E86AB",
                            label="Primary Model",
                        )
                    )

            plt.yticks(
                range(len(sorted_df)),
                [self.MODEL_NAMES.get(m, m) for m in sorted_df["model"]],
            )
            plt.xlabel("Score", fontsize=12)
            plt.title(
                f"Model Comparison - {metric.title()}", fontsize=14, fontweight="bold"
            )
            plt.xlim(0, 1.05)
            plt.grid(True, alpha=0.3, axis="x")
            plt.tight_layout()

            output_path = os.path.join(
                self.output_dir, f"metric_comparison_{metric}.png"
            )
            plt.savefig(output_path, dpi=self.dpi, bbox_inches="tight")
            plt.close()

            logger.info(f"  Saved: {output_path}")

    def plot_feature_importance(self, models: Dict, feature_cols: List[str]):
        """Plot feature importance for tree-based models."""
        logger.info("Generating feature importance plots...")

        tree_models = ["xgboost", "random_forest", "decision_tree"]

        for model_name in tree_models:
            if model_name not in models:
                continue

            model = models[model_name]

            if hasattr(model, "feature_importances_"):
                importances = model.feature_importances_

                # Sort by importance
                indices = np.argsort(importances)[::-1]
                sorted_importances = importances[indices]
                sorted_features = [feature_cols[i] for i in indices]

                # Plot top 15 features
                n_features = min(15, len(sorted_features))

                plt.figure(figsize=(14, 10))
                plt.barh(
                    range(n_features),
                    sorted_importances[:n_features][::-1],
                    color=self.MODEL_COLORS.get(model_name, "#333333"),
                )
                plt.yticks(range(n_features), sorted_features[:n_features])
                plt.xlabel("Importance Score", fontsize=12)

                display_name = self.MODEL_NAMES.get(model_name, model_name)
                plt.title(
                    f"Feature Importance - {display_name}",
                    fontsize=14,
                    fontweight="bold",
                )
                plt.grid(True, alpha=0.3, axis="x")
                plt.tight_layout()

                output_path = os.path.join(
                    self.output_dir, f"feature_importance_{model_name}.png"
                )
                plt.savefig(output_path, dpi=self.dpi, bbox_inches="tight")
                plt.close()

                logger.info(f"  Saved: {output_path}")

    def generate_all_visualizations(
        self, models_dir: str, dataset_path: str, metrics_path: str = None
    ):
        """Generate all visualizations."""
        # Load models and data
        models, scalers, X, y, feature_cols = self.load_models_and_data(
            models_dir, dataset_path
        )

        if not models:
            logger.error("No models found. Exiting.")
            return

        # Generate visualizations
        self.plot_all_confusion_matrices(models, scalers, X, y)
        self.plot_roc_curves_comparison(models, scalers, X, y)
        self.plot_pr_curves_comparison(models, scalers, X, y)
        self.plot_feature_importance(models, feature_cols)

        # Load and plot metrics comparison
        if metrics_path and os.path.exists(metrics_path):
            logger.info(f"Loading metrics from {metrics_path}")
            metrics_df = pd.read_csv(metrics_path)
            self.plot_metrics_comparison(metrics_df)

        logger.info("\n" + "=" * 60)
        logger.info("All visualizations generated successfully!")
        logger.info(f"Output directory: {self.output_dir}")
        logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Generate model comparison visualizations"
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default="models/trained_models/",
        help="Directory containing trained models",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/processed/type3_vs_others.csv",
        help="Path to dataset for evaluation",
    )
    parser.add_argument(
        "--metrics",
        type=str,
        default="models/model_comparison.csv",
        help="Path to model comparison CSV",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/visualizations/",
        help="Output directory for visualizations",
    )
    parser.add_argument("--dpi", type=int, default=300, help="DPI for saved figures")
    args = parser.parse_args()

    visualizer = ModelComparisonVisualizer(args.output, dpi=args.dpi)
    visualizer.generate_all_visualizations(args.models_dir, args.dataset, args.metrics)

    return 0


if __name__ == "__main__":
    sys.exit(main())
