# JCCD-X Quick Start Guide

## Prerequisites

```bash
# Install dependencies
poetry install --no-root
```

## Quick Start

### Option 1: Run Complete Pipeline (Recommended)

```bash
# Train models + Generate visualizations + Run experiments
./scripts/run_pipeline.sh
```

### Option 2: Step-by-Step

#### Step 1: Train All Models
```bash
# Uses feature_vectors_enhanced.csv by default (49,999 samples, 19 features)
poetry run python scripts/train_all_models.py

# Or specify dataset
poetry run python scripts/train_all_models.py \
    --dataset data/processed/feature_vectors_enhanced.csv \
    --output models/
```

#### Step 2: Generate Visualizations
```bash
poetry run python scripts/generate_model_visualizations.py \
    --models-dir models/trained_models/ \
    --dataset data/processed/feature_vectors_enhanced.csv \
    --output results/visualizations/
```

#### Step 3: Run Experiments
```bash
poetry run python run_experiment.py \
    --experiment full_system \
    --output_dir experiments/
```

## Available Datasets

| Dataset | Size | Features | Use Case |
|---------|------|----------|----------|
| `feature_vectors_enhanced.csv` | 50K samples | 19 features | **Recommended for training** |
| `feature_vectors_50k.csv` | 50K samples | 6 features | Quick testing |
| `feature_vectors_10k.csv` | 10K samples | 6 features | Fast prototyping |
| `type3_vs_others.csv` | 525K samples | Raw code | Generate features first |

## Generate Features from Raw Dataset

If you have raw code data (like `type3_vs_others.csv`):

```bash
# Generate 19 features for the full dataset
poetry run python scripts/prepare_dataset_enhanced.py \
    --input data/processed/type3_vs_others.csv \
    --output data/processed/feature_vectors_full.csv \
    --workers 4
```

## Verify Pipeline

```bash
# Check all 8 pipeline steps are working
poetry run python scripts/verify_pipeline.py
```

## Output Structure

```
models/
├── trained_models/       # 5 trained models + scalers
├── model_comparison.csv  # Performance comparison
├── detailed_metrics.json # Detailed metrics
└── comparison_report.txt # Text summary

results/visualizations/   # 17 visualization plots
experiments/             # Ablation study results
```

## Models

| Model | Role |
|-------|------|
| **XGBoost** ★ | Primary classifier |
| Logistic Regression | Baseline |
| Decision Tree | Baseline |
| Random Forest | Ensemble comparison |
| KNN | Instance-based comparison |

## Pipeline Steps

1. **Preprocessing** - Remove comments, normalize whitespace
2. **CST Parsing** - Generate Concrete Syntax Trees
3. **Token Abstraction** - Replace literals with placeholders
4. **Shingling** - Generate k-gram features
5. **MinHash** - Create compact signatures
6. **LSH** - Reduce candidate pairs
7. **Feature Extraction** - Compute 19 similarity features
8. **ML Classification** - XGBoost clone detection

## Troubleshooting

### "Found array with 0 feature(s)"
Use a dataset with pre-computed features:
```bash
poetry run python scripts/train_all_models.py \
    --dataset data/processed/feature_vectors_enhanced.csv
```

### "Dataset not found"
Check available datasets:
```bash
ls -lh data/processed/*.csv
```

### Generate missing features
```bash
poetry run python scripts/prepare_dataset_enhanced.py \
    --input data/processed/type3_vs_others.csv \
    --output data/processed/feature_vectors_full.csv \
    --workers 4
```

## Performance

| Dataset | Training Time | Memory |
|---------|--------------|--------|
| 10K samples | ~1 minute | 500MB |
| 50K samples | ~5 minutes | 2GB |
| 500K samples | ~30 minutes | 8GB |

*Times vary based on CPU cores*

## Next Steps

After training:
1. Review `models/comparison_report.txt` for model performance
2. Check `results/visualizations/` for comparison plots
3. Review `experiments/` for ablation study results
4. Use trained models for clone detection in your codebase
