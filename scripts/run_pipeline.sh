#!/bin/bash
# JCCD-X: Complete Clone Detection Pipeline
#
# This script runs the complete JCCD-X pipeline:
# 1. Train all 5 ML models with class balancing
# 2. Generate comparison visualizations
# 3. Run ablation studies
#
# Usage:
#   ./scripts/run_pipeline.sh [dataset] [output_dir]
#
# Examples:
#   ./scripts/run_pipeline.sh
#   ./scripts/run_pipeline.sh data/processed/feature_vectors_enhanced.csv experiments/

set -e

echo "======================================================================"
echo "JCCD-X: Hybrid Code Clone Detection Pipeline"
echo "======================================================================"
echo ""

# Configuration
DATASET="${1:-data/processed/feature_vectors_enhanced.csv}"
OUTPUT_DIR="${2:-experiments}"

echo "Configuration:"
echo "  Dataset: $DATASET"
echo "  Output Directory: $OUTPUT_DIR"
echo ""

# Check if dataset exists
if [ ! -f "$DATASET" ]; then
    echo "ERROR: Dataset not found: $DATASET"
    echo ""
    echo "Available datasets:"
    ls -lh data/processed/*.csv 2>/dev/null || echo "  No datasets found in data/processed/"
    echo ""
    echo "To prepare dataset:"
    echo "  poetry run python scripts/prepare_dataset.py --input data/processed/type3_vs_others.csv --output data/processed/feature_vectors_full.csv --workers 4"
    exit 1
fi

# ==============================================================================
# Step 1: Train All Models (with Class Balancing)
# ==============================================================================
echo "======================================================================"
echo "Step 1: Training All 5 Models (WITH CLASS BALANCING)"
echo "======================================================================"
echo "  Models:"
echo "    - XGBoost (Primary)"
echo "    - Logistic Regression (Baseline)"
echo "    - Decision Tree (Baseline)"
echo "    - Random Forest (Ensemble)"
echo "    - K-Nearest Neighbors (Instance-based)"
echo "  Technique: Balanced class weights"
echo "======================================================================"
echo ""

poetry run python scripts/train_models_balanced.py \
    --dataset "$DATASET" \
    --output models/ \
    --n_splits 10 \
    --random_state 42

echo ""

# ==============================================================================
# Step 2: Generate Model Comparison Visualizations
# ==============================================================================
echo "======================================================================"
echo "Step 2: Generating Model Comparison Visualizations"
echo "======================================================================"
echo ""

poetry run python scripts/generate_model_visualizations.py \
    --models-dir models/trained_models/ \
    --dataset "$DATASET" \
    --metrics models/model_comparison.csv \
    --output results/visualizations/ \
    --dpi 300

echo ""

# ==============================================================================
# Step 3: Run Ablation Studies (using XGBoost)
# ==============================================================================
echo "======================================================================"
echo "Step 3: Running Ablation Studies (XGBoost)"
echo "======================================================================"
echo ""

poetry run python run_experiment.py \
    --experiment full_system \
    --output_dir "$OUTPUT_DIR" \
    --dataset "$DATASET"

echo ""

# ==============================================================================
# Summary
# ==============================================================================
echo "======================================================================"
echo "Pipeline Completed Successfully!"
echo "======================================================================"
echo ""
echo "Output Summary:"
echo "  Trained Models:     models/trained_models/"
echo "  Model Comparison:   models/model_comparison.csv"
echo "  Visualizations:     results/visualizations/"
echo "  Experiment Results: $OUTPUT_DIR/"
echo ""
echo "Key Files:"
echo "  - models/comparison_report.txt (Model performance summary)"
echo "  - models/detailed_metrics.json (Detailed metrics per model)"
echo "  - $OUTPUT_DIR/experiment.log (Experiment log)"
echo ""
echo "Next Steps:"
echo "  1. Review model comparison: cat models/comparison_report.txt"
echo "  2. Check visualizations: ls results/visualizations/"
echo "  3. Review ablation results: ls $OUTPUT_DIR/"
echo ""
echo "To tune classification threshold:"
echo "  poetry run python scripts/tune_threshold.py --model models/trained_models/xgboost_model.joblib --scaler models/trained_models/xgboost_scaler.joblib --dataset $DATASET"
echo ""
echo "======================================================================"
