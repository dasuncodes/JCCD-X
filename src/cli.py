#!/usr/bin/env python3
"""
Command-line interface for JCCD-X clone detection.

Usage:
    # Type-1/Type-2 detection
    python -m src.cli detect --source <path> --output <path> [options]

    # External clone detector integration
    python -m src.cli external --source <path> --output <dir> [options]

    # Type-3 feature engineering
    python -m src.cli features --input <csv> --output <csv>

    # Type-3 cross-validation (k-fold)
    python -m src.cli crossval --features <csv> --output <dir> [options]

    # Type-3 model training
    python -m src.cli train --features <csv> --output <dir>

    # Type-3 prediction
    python -m src.cli predict --model <path> --input <csv> --output <csv>
"""

import argparse
import os
import sys


def cmd_detect(args):
    """Run Type-1/Type-2 detection."""
    from .pipeline import CloneDetectionConfig, run_clone_detection

    config = CloneDetectionConfig(
        type1_threshold=args.type1_threshold,
        type2_threshold=args.type2_threshold,
        minhash_num_perm=args.minhash_perm,
        lsh_bands=args.lsh_bands,
        n_jobs=args.jobs,
    )

    result = run_clone_detection(
        source_folder=args.source,
        output_dir=args.output,
        detect_type1=args.type1,
        detect_type2=args.type2,
        config=config,
        n_jobs=args.jobs,
    )

    if not args.quiet:
        print("\n" + "=" * 60)
        print("CLONE DETECTION SUMMARY")
        print("=" * 60)
        print(f"Files processed: {result.num_files}")
        print(f"Fragments extracted: {result.num_fragments}")
        print(f"Type-1 clone classes: {result.type1_classes}")
        print(f"Type-2 clone classes: {result.type2_classes}")
        print(f"Results saved to: {args.output}")
        print("=" * 60)

    return 0


def cmd_external(args):
    """Run external clone detector and parse results."""
    from .external import (
        CloneXMLParser,
        parse_and_save,
        run_clone_detector,
    )

    # Run external detector
    xml_path = run_clone_detector(
        source_dir=args.source,
        output_dir=args.output,
        min_lines=args.min_lines,
        max_gap=args.max_gap,
        threshold=args.threshold,
        language=args.language,
        tool_path=args.tool_path,
    )

    # Parse XML and save to CSV
    csv_path = os.path.join(args.output, "nicad_pairs.csv")
    parse_and_save(xml_path, csv_path)

    # Print statistics
    parser = CloneXMLParser(xml_path)
    parser.parse()
    parser.print_statistics()

    print(f"\nClone pairs saved to: {csv_path}")

    return 0


def cmd_features(args):
    """Build feature dataset for Type-3 detection."""
    from .features import build_feature_dataset

    df = build_feature_dataset(
        input_path=args.input,
        output_path=args.output,
        normalize=not args.no_normalize,
        show_progress=not args.quiet,
    )

    print(f"\nFeature dataset saved to {args.output}")
    print(f"Total samples: {len(df)}")
    print(f"Type-3 clones: {len(df[df['label'] == 1])}")
    print(f"Non-Type-3: {len(df[df['label'] == 0])}")

    return 0


def cmd_train(args):
    """Train final Type-3 classifier on full dataset."""
    from .ml import train_final_model

    # Parse model params
    model_params = {}
    if args.max_depth:
        model_params["max_depth"] = args.max_depth
    if args.learning_rate:
        model_params["learning_rate"] = args.learning_rate
    if args.n_estimators:
        model_params["n_estimators"] = args.n_estimators

    result = train_final_model(
        feature_path=args.features,
        output_dir=args.output,
        model_type=args.model_type,
        model_params=model_params if model_params else None,
        model_name="type3_detector",
        test_size=args.test_size,
        random_state=args.random_state,
    )

    return 0


def cmd_crossval(args):
    """Run K-Fold cross-validation for Type-3 detection."""
    from .ml import run_kfold_cv

    # Parse model params
    model_params = {}
    if args.max_depth:
        model_params["max_depth"] = args.max_depth
    if args.learning_rate:
        model_params["learning_rate"] = args.learning_rate
    if args.n_estimators:
        model_params["n_estimators"] = args.n_estimators

    results = run_kfold_cv(
        feature_path=args.features,
        output_dir=args.output,
        n_splits=args.n_splits,
        model_type=args.model_type,
        model_params=model_params if model_params else None,
        random_state=args.random_state,
    )

    # Print paper-ready summary
    print("\n" + "=" * 60)
    print("PAPER-READY SUMMARY (Report these values)")
    print("=" * 60)
    print(f"Model: {args.model_type}")
    print(f"Cross-Validation: {args.n_splits}-fold stratified")
    print()
    print(f"{'Metric':<15} {'Mean':<12} {'Std':<12}")
    print("-" * 40)
    for metric in ["precision", "recall", "f1_score", "roc_auc"]:
        mean_val = results.mean_metrics.get(metric, 0)
        std_val = results.std_metrics.get(metric, 0)
        print(f"{metric:<15} {mean_val:<12.4f} {std_val:<12.4f}")
    print("=" * 60)

    return 0


def cmd_predict(args):
    """Predict Type-3 clones using trained model."""
    import pandas as pd

    from .pipeline import load_type3_detector

    detector = load_type3_detector(
        model_path=args.model,
        scaler_path=args.scaler,
        threshold=args.threshold,
    )

    df = pd.read_csv(args.input)
    result_df = detector.predict_dataframe(
        df,
        code1_col=args.code1_col,
        code2_col=args.code2_col,
        show_progress=not args.quiet,
    )

    result_df.to_csv(args.output, index=False)

    # Print summary
    total = len(result_df)
    clones = len(result_df[result_df["is_type3_clone"] == True])

    print(f"\n" + "=" * 60)
    print("TYPE-3 PREDICTION SUMMARY")
    print("=" * 60)
    print(f"Total pairs: {total}")
    print(f"Predicted Type-3 clones: {clones} ({clones / total * 100:.1f}%)")
    print(f"Results saved to: {args.output}")
    print("=" * 60)

    return 0


def main():
    parser = argparse.ArgumentParser(
        description="JCCD-X: Java Code Clone Detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Detect command (Type-1/Type-2)
    detect_parser = subparsers.add_parser("detect", help="Run Type-1/Type-2 detection")
    detect_parser.add_argument("--source", "-s", required=True, help="Source directory")
    detect_parser.add_argument("--output", "-o", required=True, help="Output directory")
    detect_parser.add_argument(
        "--type1/--no-type1", default=True, help="Enable Type-1 detection"
    )
    detect_parser.add_argument(
        "--type2/--no-type2", default=True, help="Enable Type-2 detection"
    )
    detect_parser.add_argument(
        "--type1-threshold", type=float, default=1.0, help="Type-1 threshold"
    )
    detect_parser.add_argument(
        "--type2-threshold", type=float, default=1.0, help="Type-2 threshold"
    )
    detect_parser.add_argument(
        "--minhash-perm", type=int, default=128, help="MinHash permutations"
    )
    detect_parser.add_argument("--lsh-bands", type=int, default=16, help="LSH bands")
    detect_parser.add_argument(
        "--jobs", "-j", type=int, default=-1, help="Parallel jobs"
    )
    detect_parser.add_argument(
        "--quiet", "-q", action="store_true", help="Suppress output"
    )
    detect_parser.set_defaults(func=cmd_detect)

    # External clone detector command
    external_parser = subparsers.add_parser(
        "external", help="Run external clone detector and parse results"
    )
    external_parser.add_argument(
        "--source", "-s", required=True, help="Source code directory"
    )
    external_parser.add_argument(
        "--output", "-o", required=True, help="Output directory"
    )
    external_parser.add_argument(
        "--tool-path",
        default="nicad",
        help="Path to clone detector tool (default: nicad)",
    )
    external_parser.add_argument(
        "--language", default="java", help="Source language (default: java)"
    )
    external_parser.add_argument(
        "--min-lines", type=int, default=5, help="Minimum clone lines (default: 5)"
    )
    external_parser.add_argument(
        "--max-gap", type=int, default=5, help="Maximum gap between lines (default: 5)"
    )
    external_parser.add_argument(
        "--threshold",
        type=float,
        default=0.70,
        help="Similarity threshold (default: 0.70)",
    )
    external_parser.set_defaults(func=cmd_external)

    # Features command (Type-3 feature engineering)
    features_parser = subparsers.add_parser(
        "features", help="Build features for Type-3 detection"
    )
    features_parser.add_argument(
        "--input", "-i", required=True, help="Input CSV (type3_vs_others.csv)"
    )
    features_parser.add_argument(
        "--output", "-o", required=True, help="Output CSV (feature_vectors.csv)"
    )
    features_parser.add_argument(
        "--no-normalize", action="store_true", help="Skip code normalization"
    )
    features_parser.add_argument(
        "--quiet", "-q", action="store_true", help="Suppress output"
    )
    features_parser.set_defaults(func=cmd_features)

    # Train command (Type-3 model training)
    train_parser = subparsers.add_parser("train", help="Train Type-3 classifier")
    train_parser.add_argument(
        "--features", "-f", required=True, help="Feature dataset CSV"
    )
    train_parser.add_argument(
        "--output", "-o", required=True, help="Output directory for models"
    )
    train_parser.add_argument(
        "--model-type",
        choices=["xgboost", "gradient_boosting"],
        default="xgboost",
        help="Model type (default: xgboost)",
    )
    train_parser.add_argument(
        "--max-depth", type=int, default=10, help="Max tree depth"
    )
    train_parser.add_argument(
        "--learning-rate", type=float, default=0.1, help="Learning rate"
    )
    train_parser.add_argument(
        "--n-estimators", type=int, default=200, help="Number of estimators"
    )
    train_parser.add_argument(
        "--test-size",
        type=float,
        default=0.0,
        help="Test set fraction (0 for full training)",
    )
    train_parser.add_argument(
        "--random-state", type=int, default=42, help="Random seed"
    )
    train_parser.set_defaults(func=cmd_train)

    # Cross-validation command (Type-3 k-fold CV)
    crossval_parser = subparsers.add_parser(
        "crossval", help="K-Fold cross-validation for Type-3 detection"
    )
    crossval_parser.add_argument(
        "--features", "-f", required=True, help="Feature dataset CSV"
    )
    crossval_parser.add_argument(
        "--output", "-o", required=True, help="Output directory for results"
    )
    crossval_parser.add_argument(
        "--n-splits", "-k", type=int, default=5, help="Number of folds (default: 5)"
    )
    crossval_parser.add_argument(
        "--model-type",
        choices=["xgboost", "gradient_boosting"],
        default="xgboost",
        help="Model type (default: xgboost)",
    )
    crossval_parser.add_argument(
        "--max-depth", type=int, default=10, help="Max tree depth"
    )
    crossval_parser.add_argument(
        "--learning-rate", type=float, default=0.1, help="Learning rate"
    )
    crossval_parser.add_argument(
        "--n-estimators", type=int, default=200, help="Number of estimators"
    )
    crossval_parser.add_argument(
        "--random-state", type=int, default=42, help="Random seed"
    )
    crossval_parser.set_defaults(func=cmd_crossval)

    # Predict command (Type-3 prediction)
    predict_parser = subparsers.add_parser("predict", help="Predict Type-3 clones")
    predict_parser.add_argument(
        "--model", "-m", required=True, help="Trained model file"
    )
    predict_parser.add_argument("--scaler", "-s", help="Scaler file (optional)")
    predict_parser.add_argument(
        "--input", "-i", required=True, help="Input CSV with code pairs"
    )
    predict_parser.add_argument(
        "--output", "-o", required=True, help="Output CSV with predictions"
    )
    predict_parser.add_argument(
        "--code1-col", default="code1", help="First code column name"
    )
    predict_parser.add_argument(
        "--code2-col", default="code2", help="Second code column name"
    )
    predict_parser.add_argument(
        "--threshold", type=float, default=0.5, help="Classification threshold"
    )
    predict_parser.add_argument(
        "--quiet", "-q", action="store_true", help="Suppress output"
    )
    predict_parser.set_defaults(func=cmd_predict)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return 1

    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
