# Code Clone Detection Research

Lightweight, reproducible scaffold for research into Java code clone detection.

Quick start

1. Install Python 3.12 (system, pyenv, or conda).
2. Install Poetry (optional) or use a virtualenv and pip with `requirements.txt`.
3. From project root:
   - `poetry install` (if using Poetry)
   - or `python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
4. Run `python scripts/test_environment.py` to verify key imports.

Project layout

See generated structure in this repository. This scaffold follows reproducibility best practices: pinned `requirements.txt`, `environment.yml` for conda, and a `pyproject.toml` for Poetry-managed installs.

JCCD-X Research Pipeline

This repository implements a modular, reproducible code clone detection pipeline for research purposes.

## Usage

1. Install dependencies:
  poetry install

2. Run the full experiment:
  python run_pipeline.py --experiment full

## Project Structure

src/jccdx/
   pipeline/         # Pipeline stages (normalization, CST, etc.)
   features/         # Feature extraction logic
   models/           # Model training and registry
   evaluation/       # Metrics, visualization, runtime, SHAP, stats
   experiments/      # Experiment orchestration (full, ablation, comparison)
   utils/            # Utilities (config, logging, dataset, export)

datasets/            # Main datasets
outputs/             # Models, plots, metrics, experiments

## Methodology

Strictly follows:
- Source code normalization
- CST generation (Tree-Sitter)
- Token abstraction
- Shingling
- MinHash
- LSH candidate reduction
- Similarity feature extraction
- ML classification (XGBoost, etc.)

## Experiments
- Full pipeline
- Ablation studies
- Model comparison
- Runtime analysis

## Outputs
- Classification metrics
- Clone detection metrics (Type-1, Type-2, Type-3)
- Efficiency metrics (candidate reduction, runtime)
- Visualizations (confusion matrices, ROC, PR, SHAP, ablation, runtime)
- CSV tables for paper

## Reproducibility
- All results generated with a single command
- Modular, clean, and well-documented code
### Preparing the dataset

1. Place the raw dataset file (CSV/TSV/JSONL) in `data/raw/` (or point to an existing file in `dataset/`).
2. Run:

```bash
poetry run python scripts/prepare_dataset.py \
  --input data/raw/dataset.csv \
  --output data/processed/binary_clone_pairs.jsonl
```

3. The output will be written to `data/processed/binary_clone_pairs.jsonl`.

For more detailed setup and verification commands, see the repository instructions.
