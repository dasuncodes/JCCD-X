"""
Evaluation metrics for hybrid clone detection.
"""

from typing import Dict, List, Optional
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

def compute_multi_class_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    """
    Compute metrics for multi-class evaluation:
    Type-1, Type-2, Type-3, Non-clone.
    """
    cm = confusion_matrix(y_true, y_pred, labels=[1, 2, 3, 0])
    
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average='macro', zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average='macro', zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average='macro', zero_division=0),
        "confusion_matrix": cm.tolist()
    }
    
    # Per-class metrics
    for i, label in enumerate(["Type-1", "Type-2", "Type-3", "Non-clone"]):
        # Map label names to class IDs: Type-1=1, Type-2=2, Type-3=3, Non-clone=0
        class_id = [1, 2, 3, 0][i]
        metrics[f"{label}_precision"] = precision_score(y_true == class_id, y_pred == class_id, zero_division=0)
        metrics[f"{label}_recall"] = recall_score(y_true == class_id, y_pred == class_id, zero_division=0)
        metrics[f"{label}_f1"] = f1_score(y_true == class_id, y_pred == class_id, zero_division=0)
        
    return metrics

def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    """
    Compute binary metrics: Clone vs Non-Clone.
    Clones are classes 1, 2, 3. Non-clones are class 0.
    """
    y_true_binary = (y_true > 0).astype(int)
    y_pred_binary = (y_pred > 0).astype(int)
    
    return {
        "accuracy": accuracy_score(y_true_binary, y_pred_binary),
        "precision": precision_score(y_true_binary, y_pred_binary, zero_division=0),
        "recall": recall_score(y_true_binary, y_pred_binary, zero_division=0),
        "f1": f1_score(y_true_binary, y_pred_binary, zero_division=0)
    }
