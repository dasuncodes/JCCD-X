#!/usr/bin/env python3
"""
JCCD-X: Main Experiment Runner.

Executes the complete experimental suite including:
- Model training (XGBoost + 4 baselines with class balancing)
- 5 ablation studies
- Model comparison and evaluation

Usage:
    poetry run python run_experiment.py --experiment full_system --output_dir experiments/
"""

import argparse
import logging
import os
import sys
from datetime import datetime

import pandas as pd

from src.evaluation.metrics import compute_binary_metrics, compute_multi_class_metrics
from src.pipeline.hybrid_detector import HybridDetector


def setup_logging(output_dir: str) -> logging.Logger:
    """Setup logging configuration."""
    os.makedirs(output_dir, exist_ok=True)
    log_file = os.path.join(output_dir, "experiment.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)],
    )
    return logging.getLogger("jccd_x")


def run_ablation_studies(
    df_train: pd.DataFrame,
    df_eval: pd.DataFrame,
    output_dir: str,
    logger: logging.Logger,
) -> bool:
    """Run all 5 ablation studies using XGBoost."""
    logger.info("=" * 70)
    logger.info("ABLATION STUDIES (XGBoost)")
    logger.info("=" * 70)

    try:
        from src.experiments.ablation_runner import AblationRunner

        runner = AblationRunner(random_state=42)

        # Experiment 1: Full System (baseline)
        logger.info("\n[Exp 1] Full System (Baseline)")
        runner.run_experiment_1_full(df_train, df_eval, output_dir)

        # Experiment 2: No CST (Structural Representation)
        logger.info("\n[Exp 2] No CST (Structural Features Removed)")
        runner.run_experiment_2_no_cst(df_train, output_dir)

        # Experiment 3: No LSH (Candidate Reduction)
        logger.info("\n[Exp 3] No LSH (Brute Force Matching)")
        sample_fragments = [
            {"id": str(i), "code": f"public void method{i}() {{}}"} for i in range(10)
        ]
        runner.run_experiment_3_no_lsh(sample_fragments, output_dir)

        # Experiment 4: No ML (Only Type-1 and Type-2)
        logger.info("\n[Exp 4] No ML (Traditional Detection Only)")
        runner.run_experiment_4_no_ml(sample_fragments, output_dir)

        # Experiment 5: Feature Ablation
        logger.info("\n[Exp 5] Feature Ablation (Remove Feature Groups)")
        runner.run_experiment_5_feature_ablation(df_train, output_dir)

        logger.info("\n" + "=" * 70)
        logger.info("Ablation studies completed successfully!")
        logger.info("=" * 70)
        return True

    except Exception as e:
        logger.error(f"Ablation studies failed: {e}")
        import traceback

        logger.error(traceback.format_exc())
        return False


def generate_comparison_summary(output_dir: str, logger: logging.Logger):
    """Generate a summary of model comparison results."""
    logger.info("=" * 70)
    logger.info("MODEL COMPARISON SUMMARY")
    logger.info("=" * 70)

    models_dir = os.path.join(output_dir, "models")
    metrics_path = os.path.join(models_dir, "model_comparison.csv")

    if not os.path.exists(metrics_path):
        logger.warning("Model comparison metrics not found. Skipping summary.")
        return

    # Read and display comparison
    df = pd.read_csv(metrics_path)
    df_sorted = df.sort_values("f1", ascending=False)

    logger.info("\n" + "=" * 70)
    logger.info("MODEL PERFORMANCE COMPARISON")
    logger.info("=" * 70)

    for idx, row in df_sorted.iterrows():
        marker = " ★" if row["model"] == "xgboost" else ""
        logger.info(f"\n{row['model'].upper()}{marker}:")
        logger.info(
            f"  Accuracy:  {row['accuracy']:.4f} (+/- {row.get('accuracy_std', 0):.4f})"
        )
        logger.info(
            f"  Precision: {row['precision']:.4f} (+/- {row.get('precision_std', 0):.4f})"
        )
        logger.info(
            f"  Recall:    {row['recall']:.4f} (+/- {row.get('recall_std', 0):.4f})"
        )
        logger.info(f"  F1 Score:  {row['f1']:.4f} (+/- {row.get('f1_std', 0):.4f})")
        if "roc_auc" in row:
            logger.info(
                f"  ROC-AUC:   {row['roc_auc']:.4f} (+/- {row.get('roc_auc_std', 0):.4f})"
            )

    logger.info("\n" + "=" * 70)
    logger.info("★ = Primary model (XGBoost) used in JCCD-X pipeline")
    logger.info("=" * 70)

    # Save formatted summary
    summary_path = os.path.join(output_dir, "model_comparison_summary.txt")
    with open(summary_path, "w") as f:
        f.write("JCCD-X Model Comparison Summary\n")
        f.write("=" * 70 + "\n\n")
        f.write(df_sorted.to_string(index=False))
        f.write("\n\n★ = Primary model (XGBoost)\n")

    logger.info(f"Summary saved to: {summary_path}")


def run_full_experiment_suite(args, logger: logging.Logger) -> bool:
    """Execute the full experimental suite."""
    logger.info("\n" + "=" * 70)
    logger.info("JCCD-X FULL EXPERIMENTAL SUITE")
    logger.info("=" * 70)

    # Load dataset
    train_path = args.dataset
    logger.info(f"\nLoading training data from {train_path}")

    if not os.path.exists(train_path):
        logger.error(f"Dataset not found: {train_path}")
        return False

    df_train = pd.read_csv(train_path)
    eval_path = "data/processed/full_dataset.csv"
    df_eval = pd.read_csv(eval_path) if os.path.exists(eval_path) else None

    # Feature Selection
    metadata_cols = ["label", "id1", "id2", "pair_id", "code1", "code2"]
    feature_cols = [
        c
        for c in df_train.columns
        if c not in metadata_cols and pd.api.types.is_numeric_dtype(df_train[c])
    ]

    logger.info(f"Found {len(feature_cols)} numeric features")
    logger.info(f"Features: {feature_cols}")

    # Run ablation studies
    if not run_ablation_studies(df_train, df_eval, args.output_dir, logger):
        return False

    # Generate comparison summary
    generate_comparison_summary(args.output_dir, logger)

    logger.info("\n" + "=" * 70)
    logger.info("ALL EXPERIMENTS COMPLETED SUCCESSFULLY!")
    logger.info("=" * 70)
    logger.info(f"\nResults saved to: {args.output_dir}")
    logger.info("\nOutput structure:")
    logger.info(f"  {args.output_dir}/")
    logger.info(f"  ├── models/                 (Trained models & comparison)")
    logger.info(f"  ├── visualizations/         (Model comparison plots)")
    logger.info(f"  ├── full_system/            (Ablation: Baseline)")
    logger.info(f"  ├── no_cst/                 (Ablation: No structural features)")
    logger.info(f"  ├── no_lsh/                 (Ablation: No candidate reduction)")
    logger.info(f"  ├── no_ml/                  (Ablation: No ML classifier)")
    logger.info(f"  └── feature_ablation/       (Ablation: Feature groups)")
    logger.info("=" * 70)

    return True


def main():
    parser = argparse.ArgumentParser(description="JCCD-X Experiment Runner")
    parser.add_argument(
        "--experiment",
        type=str,
        default="full_system",
        help="Type of experiment to run",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="experiments",
        help="Output directory",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/processed/feature_vectors_enhanced.csv",
        help="Path to training dataset (must have pre-computed features)",
    )
    args = parser.parse_args()

    # Create timestamped subfolder
    args.output_dir = os.path.join(
        args.output_dir, datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    logger = setup_logging(args.output_dir)

    if args.experiment == "full_system":
        success = run_full_experiment_suite(args, logger)
        sys.exit(0 if success else 1)
    else:
        logger.error(f"Unknown experiment: {args.experiment}")
        sys.exit(1)


if __name__ == "__main__":
    main()
