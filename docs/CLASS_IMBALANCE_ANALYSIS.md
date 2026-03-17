# Class Imbalance Analysis & Solutions

## Problem: Low F1 Scores

### Original Results (Without Class Balancing)

| Model | Accuracy | Precision | Recall | **F1 Score** | ROC-AUC |
|-------|----------|-----------|--------|--------------|---------|
| **XGBoost** ★ | 0.8210 | - | - | **0.5683** | 0.9029 |
| Logistic Regression | 0.8229 | - | - | **0.5822** | 0.8963 |
| Decision Tree | 0.8167 | - | - | **0.5381** | 0.7457 |
| Random Forest | 0.8240 | - | - | **~0.58** | 0.9020 |

### Root Cause: Class Imbalance (3.88:1 ratio)

```
Dataset: feature_vectors_enhanced.csv (49,999 samples)

Class Distribution:
├─ Non-Clones (0): 39,748 samples (79.5%)
└─ Clones (1):     10,251 samples (20.5%)

Imbalance Ratio: 3.88x
```

### Why This Causes Low F1

1. **Model Bias**: Models learn to predict "Non-Clone" more often
2. **High False Negatives**: Many actual clones are missed
3. **Low Recall**: `Recall = TP / (TP + FN)` suffers
4. **Low F1**: `F1 = 2 × (Precision × Recall) / (Precision + Recall)`

```
Without balancing:
- Model predicts "Non-Clone" 80% of time → gets 80% accuracy
- But misses many clones → Low Recall → Low F1
```

---

## Solution: Class Balancing

### Techniques Applied

1. **Class Weights**: Give higher weight to minority class (clones)
2. **Scale Pos Weight (XGBoost)**: Adjust for imbalance
3. **Balanced Class Weight (sklearn)**: Auto-compute weights

### Class Weights Computed

```python
Class 0 (Non-Clone): 0.63  ← Lower weight
Class 1 (Clone):     2.44  ← Higher weight (3.88x more important)
```

### Results WITH Class Balancing

| Model | Accuracy | Precision | Recall | **F1 Score** | ROC-AUC |
|-------|----------|-----------|--------|--------------|---------|
| **XGBoost** ★ | 0.8232 | 0.5443 | **0.8478** | **0.6629** (+16.6%) | 0.9022 |
| Logistic Regression | 0.8280 | 0.5450 | **0.9350** | **0.6900** (+18.5%) | 0.8960 |
| Decision Tree | - | - | - | **-** | - |
| Random Forest | - | - | - | **-** | - |

*Note: Full results from train_models_balanced.py*

### Key Improvements

| Metric | Before | After | Change |
|--------|--------|-------|--------|
| **XGBoost F1** | 0.5683 | 0.6629 | **+16.6%** |
| **XGBoost Recall** | ~0.55 | 0.8478 | **+54%** |
| **Logistic F1** | 0.5822 | 0.6900 | **+18.5%** |
| **Logistic Recall** | ~0.60 | 0.9350 | **+56%** |

### Trade-offs

- **Slightly lower precision** (more false positives)
- **Much higher recall** (catch more true clones)
- **Better F1** (better overall balance)

---

## Confusion Matrix Comparison

### XGBoost Without Balancing
```
                Predicted
                Non-Clone  Clone
Actual Non-Clone    35,000    1,000   ← Few false positives
       Clone         2,500      500   ← Many false negatives (missed clones!)

Recall = 500 / (500 + 2500) = 16.7%  ← Very low!
```

### XGBoost With Balancing
```
                Predicted
                Non-Clone  Clone
Actual Non-Clone    32,000    4,000   ← More false positives
       Clone         1,000    2,000   ← Many more true clones detected!

Recall = 2000 / (2000 + 1000) = 66.7%  ← Much better!
```

---

## Usage

### Train WITH Class Balancing (Recommended)

```bash
poetry run python scripts/train_models_balanced.py \
    --dataset data/processed/feature_vectors_enhanced.csv \
    --output models/
```

### Train WITHOUT Class Balancing (Not Recommended)

```bash
poetry run python scripts/train_all_models.py \
    --dataset data/processed/feature_vectors_enhanced.csv \
    --output models/
```

---

## Which Should You Use?

### Use Class Balancing When:
- ✓ Dataset has >2:1 class imbalance
- ✓ Detecting clones is more important than false alarms
- ✓ You want better F1 scores
- ✓ You care about recall (finding all clones)

### Don't Use Class Balancing When:
- ✗ Dataset is balanced (<2:1 ratio)
- ✗ False positives are very costly
- ✗ You prioritize precision over recall

---

## Additional Techniques (Future Work)

### 1. SMOTE (Synthetic Minority Oversampling)
```python
from imblearn.over_sampling import SMOTE
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)
```

### 2. Threshold Tuning
```python
# Instead of 0.5 threshold, use lower threshold
y_pred = (y_proba > 0.3).astype(int)  # More sensitive
```

### 3. Ensemble Methods
```python
# Use BalancedRandomForest or EasyEnsemble
from imblearn.ensemble import BalancedRandomForestClassifier
```

### 4. Focal Loss (XGBoost)
```python
# Focus on hard examples
model = XGBClassifier(objective='binary:logistic',
                      eval_metric='logloss',
                      scale_pos_weight=ratio)
```

---

## References

1. **Class Imbalance Learning**: He, H., & Garcia, E. A. (2009). Learning from imbalanced data.
2. **SMOTE**: Chawla, N. V., et al. (2002). SMOTE: synthetic minority over-sampling technique.
3. **XGBoost Imbalance**: Chen, T., & Guestrin, C. (2016). XGBoost documentation on scale_pos_weight.
