"""
Evaluation layer for JCCD-X.
"""

from .metrics import compute_binary_metrics, paired_ttest
from .visualization import set_style, plot_combined_roc_curves, plot_model_comparison

__all__ = [
    "compute_binary_metrics",
    "paired_ttest",
    "set_style",
    "plot_combined_roc_curves",
    "plot_model_comparison"
]
