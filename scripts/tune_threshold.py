#!/usr/bin/env python3
"""
JCCD-X: Threshold Tuning Script.

Tests different classification thresholds to find the optimal balance
between precision and recall for your use case.

Usage:
    poetry run python scripts/tune_threshold.py \
        --model models/trained_models/xgboost_model.joblib \
        --scaler models/trained_models/xgboost_scaler.joblib \
        --dataset data/processed/feature_vectors_enhanced.csv
"""

import argparse
import json
import os
import sys

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

print("=" * 70)
print("JCCD-X: Threshold Tuning")
print("=" * 70)

# Load arguments
parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, required=True, help="Path to trained model")
parser.add_argument("--scaler", type=str, required=True, help="Path to scaler")
parser.add_argument("--dataset", type=str, required=True, help="Path to dataset")
parser.add_argument("--test-size", type=float, default=0.2, help="Test set size")
args = parser.parse_args()

# Load model and data
print(f"\nLoading model from {args.model}...")
model = joblib.load(args.model)
scaler = joblib.load(args.scaler)

print(f"Loading dataset from {args.dataset}...")
df = pd.read_csv(args.dataset)

# Prepare data
feature_cols = [
    c
    for c in df.columns
    if c not in ["label", "id1", "id2", "pair_id", "code1", "code2"]
]
X = df[feature_cols].values
y = df["label"].values

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=args.test_size, random_state=42, stratify=y
)

# Scale and predict
X_test_scaled = scaler.transform(X_test)
y_proba = model.predict_proba(X_test_scaled)[:, 1]

print(f"\nTest set: {len(y_test):,} samples")
print(
    f"Class distribution: Non-clones={np.sum(y_test == 0):,}, Clones={np.sum(y_test == 1):,}"
)
print(f"Imbalance ratio: {np.sum(y_test == 0) / np.sum(y_test == 1):.2f}x")

# Test different thresholds
print("\n" + "=" * 70)
print("THRESHOLD ANALYSIS")
print("=" * 70)

thresholds = np.arange(0.5, 0.91, 0.05)
results = []

print(
    f"\n{'Threshold':<12}{'Precision':<12}{'Recall':<12}{'F1':<12}{'F0.5':<12}{'TP':<8}{'FP':<8}{'FN':<8}"
)
print("-" * 90)

for thresh in thresholds:
    y_pred = (y_proba >= thresh).astype(int)

    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    # F0.5 emphasizes precision
    if precision + recall > 0:
        f05 = (1 + 0.5**2) * (precision * recall) / ((0.5**2 * precision) + recall)
    else:
        f05 = 0

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    results.append(
        {
            "threshold": thresh,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "f05": f05,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        }
    )

    print(
        f"{thresh:<12.3f}{precision:<12.4f}{recall:<12.4f}{f1:<12.4f}{f05:<12.4f}{tp:<8}{fp:<8}{fn:<8}"
    )

# Find optimal thresholds
print("\n" + "=" * 70)
print("RECOMMENDATIONS")
print("=" * 70)

results_df = pd.DataFrame(results)

# Best F1
best_f1_idx = results_df["f1"].idxmax()
best_f1 = results_df.loc[best_f1_idx]
print(f"\n1. Best F1 Score (Balanced):")
print(f"   Threshold: {best_f1['threshold']:.3f}")
print(f"   Precision: {best_f1['precision']:.4f}")
print(f"   Recall:    {best_f1['recall']:.4f}")
print(f"   F1:        {best_f1['f1']:.4f}")
print(f"   FP:        {best_f1['fp']:.0f}, FN: {best_f1['fn']:.0f}")

# Best F0.5 (Precision-focused)
best_f05_idx = results_df["f05"].idxmax()
best_f05 = results_df.loc[best_f05_idx]
print(f"\n2. Best F0.5 Score (Precision-Focused):")
print(f"   Threshold: {best_f05['threshold']:.3f}")
print(f"   Precision: {best_f05['precision']:.4f}")
print(f"   Recall:    {best_f05['recall']:.4f}")
print(f"   F1:        {best_f05['f1']:.4f}")
print(f"   FP:        {best_f05['fp']:.0f}, FN: {best_f05['fn']:.0f}")

# High precision (>= 70%)
high_prec = results_df[results_df["precision"] >= 0.70]
if len(high_prec) > 0:
    best_high_prec = high_prec.loc[high_prec["f1"].idxmax()]
    print(f"\n3. High Precision (>= 70%):")
    print(f"   Threshold: {best_high_prec['threshold']:.3f}")
    print(f"   Precision: {best_high_prec['precision']:.4f}")
    print(f"   Recall:    {best_high_prec['recall']:.4f}")
    print(f"   F1:        {best_high_prec['f1']:.4f}")
    print(f"   FP:        {best_high_prec['fp']:.0f}, FN: {best_high_prec['fn']:.0f}")
else:
    print(f"\n3. High Precision (>= 70%): Not achievable with this model")

# Balanced precision-recall (closest to equal)
results_df["pr_diff"] = abs(results_df["precision"] - results_df["recall"])
best_balanced = results_df.loc[results_df["pr_diff"].idxmin()]
print(f"\n4. Balanced Precision-Recall:")
print(f"   Threshold: {best_balanced['threshold']:.3f}")
print(f"   Precision: {best_balanced['precision']:.4f}")
print(f"   Recall:    {best_balanced['recall']:.4f}")
print(f"   F1:        {best_balanced['f1']:.4f}")
print(f"   FP:        {best_balanced['fp']:.0f}, FN: {best_balanced['fn']:.0f}")

# Save results
output_file = "threshold_analysis_results.json"
results_df.to_json(output_file, orient="records", indent=2)
print(f"\n" + "=" * 70)
print(f"Full results saved to: {output_file}")
print("=" * 70)

# Usage example
print("\n" + "=" * 70)
print("USAGE EXAMPLE")
print("=" * 70)
print(f"""
# In your code, use the recommended threshold:

import joblib
import numpy as np

# Load model
model = joblib.load('{args.model}')
scaler = joblib.load('{args.scaler}')

# Predict
X_scaled = scaler.transform(X_test)
y_proba = model.predict_proba(X_scaled)[:, 1]

# Use recommended threshold (choose one):
threshold_f1 = {best_f1["threshold"]:.3f}    # Best F1
threshold_f05 = {best_f05["threshold"]:.3f}  # Best F0.5 (precision-focused)
threshold_bal = {best_balanced["threshold"]:.3f}  # Balanced P-R

y_pred = (y_proba >= threshold_f1).astype(int)
""")

print("=" * 70)
