"""
Cross-Validation Utilities
Handles stratified 5-fold cross-validation for model evaluation.
"""

from sklearn.model_selection import StratifiedKFold

class CrossValidator:
    def stratified_kfold(self, X, y, n_splits=5, random_state=42):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        return skf.split(X, y)
