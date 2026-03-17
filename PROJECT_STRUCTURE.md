# JCCD-X Project Structure

## Directory Layout

```
jccd-x/
│
├── 📄 README.md                          # Main documentation
├── 📄 PIPELINE_DOCUMENTATION.md          # Detailed pipeline guide
├── 📄 QUICKSTART.md                      # Quick reference
├── 📄 pyproject.toml                     # Dependencies & project config
├── 📄 poetry.lock                        # Locked dependencies
├── 📄 run_experiment.py                  # Main experiment runner
│
├── 📁 scripts/                           # Utility scripts
│   ├── 📄 prepare_dataset.py             # Feature extraction (19 features)
│   ├── 📄 train_models_balanced.py       # Train 5 models with class balancing
│   ├── 📄 train_precision_optimized.py   # Precision-focused training
│   ├── 📄 generate_model_visualizations.py # Comparison plots
│   ├── 📄 tune_threshold.py              # Threshold optimization
│   ├── 📄 verify_pipeline.py             # Pipeline verification
│   ├── 📄 run_pipeline.sh                # Complete pipeline runner
│   └── 📄 generate_synthetic_dataset.py  # Synthetic data generation
│
├── 📁 src/                               # Source code
│   │
│   ├── 📁 pipeline/                      # Core detection logic
│   │   ├── 📄 preprocessing.py           # Code normalization
│   │   ├── 📄 cst_parser.py              # Concrete Syntax Tree parsing
│   │   ├── 📄 token_abstraction.py       # Literal abstraction
│   │   ├── 📄 shingling.py               # K-shingle generation
│   │   ├── 📄 minhash.py                 # MinHash signatures
│   │   ├── 📄 lsh.py                     # Locality Sensitive Hashing
│   │   ├── 📄 similarity_features.py     # 19 similarity features
│   │   ├── 📄 tokenizer.py               # Code tokenization
│   │   └── 📄 hybrid_detector.py         # Multi-stage detection
│   │
│   ├── 📁 models/                        # Machine learning
│   │   ├── 📄 model_registry.py          # Model management (5 models)
│   │   └── 📄 train_models.py            # Training utilities
│   │
│   ├── 📁 evaluation/                    # Metrics & visualization
│   │   ├── 📄 metrics.py                 # Evaluation metrics
│   │   └── 📄 plots.py                   # Plotting utilities
│   │
│   └── 📁 experiments/                   # Ablation studies
│       └── 📄 ablation_runner.py         # 5 ablation experiments
│
├── 📁 data/                              # Datasets
│   ├── 📁 raw/                           # Raw code data
│   └── 📁 processed/                     # Pre-computed features
│       ├── 📄 feature_vectors_enhanced.csv   # 49,999 samples, 19 features
│       ├── 📄 feature_vectors_50k.csv        # 50,000 samples, 6 features
│       ├── 📄 feature_vectors_10k.csv        # 10,000 samples, 6 features
│       └── 📄 type3_vs_others.csv            # Raw dataset (525K samples)
│
├── 📁 models/                            # Trained models (generated)
│   ├── 📁 trained_models/                # Model files (.joblib)
│   ├── 📄 model_comparison.csv           # Performance comparison
│   ├── 📄 detailed_metrics.json          # Detailed metrics
│   ├── 📄 comparison_report.txt          # Text summary
│   └── 📄 training_metadata.json         # Training config
│
├── 📁 results/                           # Visualizations (generated)
│   └── 📁 visualizations/                # Comparison plots
│       ├── 📄 confusion_matrices_all_models.png
│       ├── 📄 confusion_matrix_xgboost.png
│       ├── 📄 roc_curves_comparison.png
│       ├── 📄 pr_curves_comparison.png
│       └── 📄 ... (17 total plots)
│
├── 📁 experiments/                       # Ablation results (generated)
│   ├── 📁 full_system/                   # Baseline results
│   ├── 📁 no_cst/                        # No structural features
│   ├── 📁 no_lsh/                        # No LSH candidate reduction
│   ├── 📁 no_ml/                         # No ML classifier
│   └── 📁 feature_ablation/              # Feature group ablation
│
└── 📁 docs/                              # Additional documentation
    ├── 📄 CLASS_IMBALANCE_ANALYSIS.md    # Class imbalance solutions
    ├── 📄 IMPROVING_PRECISION.md         # Precision improvement
    └── 📄 PRECISION_SOLUTION_FINAL.md    # Final recommendations
```

## Script Categories

### Dataset Preparation (1 script)
| Script | Purpose | When to Use |
|--------|---------|-------------|
| `prepare_dataset.py` | Extract 19 features from raw code | When you have raw code data |

### Model Training (2 scripts)
| Script | Purpose | When to Use |
|--------|---------|-------------|
| `train_models_balanced.py` | Train 5 models with class balancing | **Default choice** |
| `train_precision_optimized.py` | Precision-focused training | When precision is critical |

### Evaluation & Visualization (2 scripts)
| Script | Purpose | When to Use |
|--------|---------|-------------|
| `generate_model_visualizations.py` | Generate comparison plots | After training |
| `tune_threshold.py` | Find optimal classification threshold | To improve precision/recall |

### Pipeline & Utilities (3 scripts)
| Script | Purpose | When to Use |
|--------|---------|-------------|
| `run_pipeline.sh` | Run complete pipeline | **Start here** |
| `verify_pipeline.py` | Verify all 8 pipeline steps | Troubleshooting |
| `generate_synthetic_dataset.py` | Generate synthetic test data | Testing/demo |

## Pipeline Steps (8 Total)

```
1. Preprocessing        → src/pipeline/preprocessing.py
2. CST Generation       → src/pipeline/cst_parser.py
3. Token Abstraction    → src/pipeline/token_abstraction.py
4. Shingling           → src/pipeline/shingling.py
5. MinHash             → src/pipeline/minhash.py
6. LSH                 → src/pipeline/lsh.py
7. Feature Extraction  → src/pipeline/similarity_features.py
8. ML Classification   → src/models/model_registry.py + src/pipeline/hybrid_detector.py
```

## Key Files

### Entry Points
- `run_experiment.py` - Main experiment runner
- `scripts/run_pipeline.sh` - Complete pipeline runner

### Core Logic
- `src/pipeline/hybrid_detector.py` - Multi-stage detection orchestration
- `src/models/model_registry.py` - Model management
- `src/experiments/ablation_runner.py` - Ablation studies

### Configuration
- `pyproject.toml` - Dependencies and project settings

## Data Flow

```
Raw Code (data/raw/)
    ↓
[Preprocessing]
    ↓
[CST Parsing]
    ↓
[Token Abstraction]
    ↓
[Shingling + MinHash + LSH]
    ↓
[Feature Extraction] → 19 features
    ↓
Processed Dataset (data/processed/)
    ↓
[Model Training] → 5 trained models
    ↓
[Evaluation] → Metrics + Visualizations
    ↓
Results (models/, results/, experiments/)
```

## Removed/Deprecated Scripts

The following scripts were removed during refactoring:

- ❌ `prepare_dataset_simple.py` - Replaced by `prepare_dataset.py`
- ❌ `prepare_dataset_fast.py` - Replaced by `prepare_dataset.py`
- ❌ `prepare_dataset_enhanced.py` - Renamed to `prepare_dataset.py`
- ❌ `train_xgboost.py` - Replaced by `train_models_balanced.py`
- ❌ `train_all_models.py` - Replaced by `train_models_balanced.py`

## Version History

- **v2.0** (Current) - Refactored, class balancing, 19 features
- **v1.0** - Initial release, 6 features, no class balancing
