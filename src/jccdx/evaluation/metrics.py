"""
Evaluation metrics for JCCD-X.
Supports binary classification metrics and statistical significance testing.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import scipy.stats as stats
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score
)

def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                           y_proba: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Compute core metrics for clone detection."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    
    if y_proba is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
        metrics["pr_auc"] = average_precision_score(y_true, y_proba)
        
    return metrics

def paired_ttest(results_a: List[float], results_b: List[float]) -> Tuple[float, float]:
    """Perform a paired t-test between two sets of CV results (e.g., F1 scores)."""
    t_stat, p_val = stats.ttest_rel(results_a, results_b)
    return float(t_stat), float(p_val)

def compute_type_metrics(df_results: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Compute accuracy per clone type (Type-1, Type-2, Type-3)."""
    # Logic to filter by ground truth type if available in df
    # For now, a placeholder for the full pipeline
    return {}
