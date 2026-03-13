from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
import time

class DetectionEvaluator:
    def __init__(self):
        self.total_pairs_evaluated = 0
        self.candidate_pairs_passed = 0
        self.start_time = 0
        
    def start_timer(self):
        self.start_time = time.time()
        
    def get_execution_time(self) -> float:
        return time.time() - self.start_time
        
    def record_lsh_filtration(self, total_comparisons: int, candidates_generated: int):
        """
        Records candidate reduction statistics from LSH.
        """
        self.total_pairs_evaluated += total_comparisons
        self.candidate_pairs_passed += candidates_generated
        
    def get_candidate_reduction_ratio(self) -> float:
        if self.total_pairs_evaluated == 0:
            return 0.0
        reduced = self.total_pairs_evaluated - self.candidate_pairs_passed
        return (reduced / self.total_pairs_evaluated) * 100.0

    def evaluate_classification(self, y_true: list[int], y_pred: list[int]):
        """
        Calculates Standard IR and Robustness metrics.
        Returns a dictionary mapping metric names to values.
        """
        p = precision_score(y_true, y_pred, zero_division=0)
        r = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        
        # Calculate robust confusion matrix metrics
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
        
        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        return {
            "Accuracy": accuracy,
            "Precision": p,
            "Recall": r,
            "F1-Score": f1,
            "FPR": fpr,
            "FNR": fnr,
            "Specificity": specificity,
            "ConfusionMatrix": cm.tolist()
        }
