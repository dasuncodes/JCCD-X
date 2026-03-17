"""
Visualization module for JCCD-X research results.
Generates 300 DPI, paper-ready plots using Seaborn and Matplotlib.
"""

import os
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)


def set_style():
    """Set global plotting style for the research paper."""
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["savefig.dpi"] = 300


def plot_combined_roc_curves(
    model_results: Dict[str, Tuple[np.ndarray, np.ndarray]], output_path: str
):
    """Plot overlaid ROC curves for multiple models."""
    plt.figure(figsize=(8, 6))
    for name, (y_true, y_proba) in model_results.items():
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        plt.plot(fpr, tpr, label=f"{name}")

    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (ROC) Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_model_comparison(csv_path: str, output_path: str):
    """Generate bar chart comparing all classifiers."""
    df = pd.read_csv(csv_path)
    # Melt for seaborn
    df_melt = df.melt(
        id_vars=["model"],
        value_vars=["precision", "recall", "f1"],
        var_name="Metric",
        value_name="Score",
    )

    plt.figure(figsize=(10, 6))
    sns.barplot(data=df_melt, x="model", y="Score", hue="Metric")
    plt.title("Performance Comparison Across Classifiers")
    plt.ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_feature_importance_xgboost(
    model: Any, feature_names: List[str], output_path: str
):
    """Plot XGBoost GAIN-based feature importance."""
    import xgboost as xgb

    importance = model.feature_importances_
    df = pd.DataFrame({"feature": feature_names, "importance": importance})
    df = df.sort_values("importance", ascending=False).head(15)

    plt.figure(figsize=(10, 8))
    sns.barplot(
        data=df,
        x="importance",
        y="feature",
        hue="feature",
        palette="viridis",
        legend=False,
    )
    plt.title("Top 15 Feature Importances (XGBoost Gain)")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_shap_summary(
    model: Any, X: np.ndarray, feature_names: List[str], output_path: str
):
    """Generate SHAP summary plot."""
    import shap

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X, feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_ablation_results(csv_path: str, output_path: str):
    """Visualization of ablation study findings."""
    df = pd.read_csv(csv_path)
    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=df,
        x="experiment",
        y="f1_score",
        hue="experiment",
        palette="Reds_r",
        legend=False,
    )
    plt.title("Ablation Study: Impact on F1 Score")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_runtime_comparison(csv_path: str, output_path: str):
    """Compare LSH-optimized vs Brute Force runtimes."""
    df = pd.read_csv(csv_path)
    plt.figure(figsize=(8, 6))
    sns.barplot(
        data=df,
        x="method",
        y="runtime_seconds",
        hue="method",
        palette="Blues_d",
        legend=False,
    )
    plt.title("LSH Optimization Speedup Analysis")
    plt.ylabel("Execution Time (seconds)")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_shap_summary(
    shap_values: np.ndarray,
    feature_names: List[str],
    X: np.ndarray,
    title: str = "SHAP Summary Plot",
    output_path: Optional[str] = None,
    max_display: int = 15,
) -> Optional[Any]:
    """
    Plot SHAP summary plot (beeswarm-style).

    Args:
        shap_values: SHAP values (n_samples, n_features)
        feature_names: Names of features
        X: Feature matrix (for coloring)
        title: Plot title
        output_path: Path to save figure
        max_display: Maximum features to display

    Returns:
        Matplotlib figure or None if SHAP not installed
    """
    try:
        import shap as shap_lib
    except ImportError:
        print("SHAP not installed. Skipping SHAP visualization.")
        return None

    # Calculate mean absolute SHAP values
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    indices = np.argsort(mean_abs_shap)[::-1][:max_display]

    sorted_features = [feature_names[i] for i in indices]
    sorted_shap = shap_values[:, indices]
    sorted_X = X[:, indices]

    fig, ax = plt.subplots(figsize=(10, 8))

    # Create scatter plot
    y_pos = np.arange(len(sorted_features))

    scatter = ax.scatter(
        sorted_shap.mean(axis=0),
        y_pos,
        c=sorted_X.mean(axis=0),
        cmap="RdBu",
        alpha=0.6,
        s=100,
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(sorted_features)
    ax.axvline(x=0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("SHAP Value (impact on model output)")
    ax.set_title(title)

    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Feature Value")

    fig.tight_layout()

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

    return fig
