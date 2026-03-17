#!/usr/bin/env python3
"""
JCCD-X Pipeline Verification Script.

Verifies that all 8 pipeline steps are properly implemented and integrated:
1. Source Code Preprocessing and Normalization
2. Concrete Syntax Tree (CST) Generation
3. Token Abstraction and Structural Representation
4. Shingling-Based Feature Representation
5. MinHash Signature Generation
6. Locality Sensitive Hashing for Candidate Reduction
7. Feature Extraction (19 feature types)
8. Machine Learning-Based Clone Classification

Usage:
    python scripts/verify_pipeline.py
"""

import importlib
import os
import sys

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)


def check_module_import(module_path: str, module_name: str) -> bool:
    """Check if a module can be imported."""
    try:
        importlib.import_module(module_path)
        print(f"  ✓ {module_name}: {module_path}")
        return True
    except ImportError as e:
        print(f"  ✗ {module_name}: {module_path} - {e}")
        return False


def verify_pipeline_steps():
    """Verify all 8 pipeline steps."""
    print("=" * 70)
    print("JCCD-X PIPELINE VERIFICATION")
    print("=" * 70)

    results = {
        "step_1": False,
        "step_2": False,
        "step_3": False,
        "step_4": False,
        "step_5": False,
        "step_6": False,
        "step_7": False,
        "step_8": False,
    }

    # =========================================================================
    # Step 1: Source Code Preprocessing and Normalization
    # =========================================================================
    print("\n[Step 1] Source Code Preprocessing and Normalization")
    print("-" * 70)
    try:
        from src.pipeline.preprocessing import (
            normalize_source,
            normalize_whitespace,
            remove_comments,
            rename_identifiers,
        )

        # Test functionality
        test_code = """
        public class Test {
            // This is a comment
            public void method() {
                String x = "hello";
                int y = 42;
            }
        }
        """

        normalized = normalize_source(test_code)
        renamed = rename_identifiers(normalized)

        print(f"  ✓ Module: src.pipeline.preprocessing")
        print(
            f"  ✓ Functions: normalize_source, normalize_whitespace, remove_comments, rename_identifiers"
        )
        print(
            f"  ✓ Test: Input {len(test_code)} chars → Normalized {len(normalized)} chars"
        )
        results["step_1"] = True

    except Exception as e:
        print(f"  ✗ Failed: {e}")

    # =========================================================================
    # Step 2: Concrete Syntax Tree (CST) Generation
    # =========================================================================
    print("\n[Step 2] Concrete Syntax Tree (CST) Generation")
    print("-" * 70)
    try:
        from src.pipeline.cst_parser import CST, CSTNode, CSTParser

        # Test functionality
        test_code = "public class Test { void method() { if (true) { } } }"
        parser = CSTParser()
        cst = parser.parse(test_code)

        print(f"  ✓ Module: src.pipeline.cst_parser")
        print(f"  ✓ Classes: CSTParser, CST, CSTNode")
        print(
            f"  ✓ Test: Parsed code → CST depth={cst.root.get_depth()}, nodes={cst.root.count_nodes()}"
        )
        results["step_2"] = True

    except Exception as e:
        print(f"  ✗ Failed: {e}")

    # =========================================================================
    # Step 3: Token Abstraction and Structural Representation
    # =========================================================================
    print("\n[Step 3] Token Abstraction and Structural Representation")
    print("-" * 70)
    try:
        from src.pipeline.token_abstraction import abstract_tokens
        from src.pipeline.tokenizer import CodeTokenizer, TokenType

        # Test functionality
        test_code = 'String x = "hello"; int y = 42;'
        abstracted = abstract_tokens(test_code)

        tokenizer = CodeTokenizer()
        tokens = tokenizer.tokenize(test_code)

        print(f"  ✓ Module: src.pipeline.token_abstraction, src.pipeline.tokenizer")
        print(f"  ✓ Functions: abstract_tokens, CodeTokenizer")
        print(f"  ✓ Test: Abstracted literals → {abstracted}")
        print(f"  ✓ Test: Tokenized → {len(tokens)} tokens")
        results["step_3"] = True

    except Exception as e:
        print(f"  ✗ Failed: {e}")

    # =========================================================================
    # Step 4: Shingling-Based Feature Representation
    # =========================================================================
    print("\n[Step 4] Shingling-Based Feature Representation")
    print("-" * 70)
    try:
        from src.pipeline.shingling import (
            generate_shingle_set,
            generate_shingles,
            tokenize_simple,
        )

        # Test functionality
        test_code = "public void method() { return true; }"
        tokens = tokenize_simple(test_code)
        shingles = generate_shingles(tokens, k=5)
        shingle_set = generate_shingle_set(tokens, k=5)

        print(f"  ✓ Module: src.pipeline.shingling")
        print(
            f"  ✓ Functions: tokenize_simple, generate_shingles, generate_shingle_set"
        )
        print(
            f"  ✓ Test: {len(tokens)} tokens → {len(shingles)} shingles → {len(shingle_set)} unique shingles"
        )
        results["step_4"] = True

    except Exception as e:
        print(f"  ✗ Failed: {e}")

    # =========================================================================
    # Step 5: MinHash Signature Generation
    # =========================================================================
    print("\n[Step 5] MinHash Signature Generation")
    print("-" * 70)
    try:
        from src.pipeline.minhash import MinHasher, estimate_jaccard

        # Test functionality
        shingles = {("a", "b", "c"), ("b", "c", "d"), ("c", "d", "e")}
        minhasher = MinHasher(num_hashes=128)
        signature = minhasher.compute_signature(shingles)

        shingles2 = {("a", "b", "c"), ("b", "c", "d"), ("x", "y", "z")}
        signature2 = minhasher.compute_signature(shingles2)
        jaccard_est = estimate_jaccard(signature, signature2)

        print(f"  ✓ Module: src.pipeline.minhash")
        print(f"  ✓ Classes: MinHasher")
        print(f"  ✓ Functions: estimate_jaccard")
        print(
            f"  ✓ Test: Signature length={len(signature)}, Jaccard estimate={jaccard_est:.3f}"
        )
        results["step_5"] = True

    except Exception as e:
        print(f"  ✗ Failed: {e}")

    # =========================================================================
    # Step 6: Locality Sensitive Hashing for Candidate Reduction
    # =========================================================================
    print("\n[Step 6] Locality Sensitive Hashing for Candidate Reduction")
    print("-" * 70)
    try:
        from src.pipeline.lsh import LSH, find_all_candidates

        # Test functionality
        lsh = LSH(num_bands=20, rows_per_band=5)

        minhasher = MinHasher(num_hashes=128)
        sig1 = minhasher.compute_signature({("a", "b", "c")})
        sig2 = minhasher.compute_signature({("a", "b", "c"), ("d", "e", "f")})

        lsh.add_signature("doc1", sig1)
        lsh.add_signature("doc2", sig2)

        candidates = lsh.query_candidates(sig1)
        all_pairs = find_all_candidates(lsh)

        print(f"  ✓ Module: src.pipeline.lsh")
        print(f"  ✓ Classes: LSH")
        print(f"  ✓ Functions: find_all_candidates")
        print(
            f"  ✓ Test: Added 2 docs, Found {len(candidates)} candidates, {len(all_pairs)} pairs"
        )
        results["step_6"] = True

    except Exception as e:
        print(f"  ✗ Failed: {e}")

    # =========================================================================
    # Step 7: Feature Extraction (19 Feature Types)
    # =========================================================================
    print("\n[Step 7] Feature Extraction (19 Feature Types)")
    print("-" * 70)
    try:
        from src.pipeline.similarity_features import compute_similarity_features

        # Test functionality
        code1 = "public void method() { if (true) { return 1; } }"
        code2 = "public void method() { if (false) { return 0; } }"

        features = compute_similarity_features(code1, code2)

        expected_features = [
            # String similarity (7)
            "lev_distance",
            "lev_ratio",
            "norm_lev_distance",
            "jaro",
            "jaro_winkler",
            "dice",
            "jaccard",
            # Token-level (6)
            "token_overlap",
            "identifier_similarity",
            "literal_similarity",
            "token_count_ratio",
            "identifier_overlap",
            "literal_overlap",
            # Structural (4)
            "ast_node_similarity",
            "ast_depth_diff_norm",
            "subtree_similarity",
            "statement_similarity",
            # Size/complexity (2)
            "line_count_ratio",
            "cyclomatic_diff_norm",
        ]

        missing = [f for f in expected_features if f not in features]

        print(f"  ✓ Module: src.pipeline.similarity_features")
        print(f"  ✓ Function: compute_similarity_features")
        print(f"  ✓ Features computed: {len(features)}")

        if missing:
            print(f"  ✗ Missing features: {missing}")
        else:
            print(f"  ✓ All 19 features present")

        # Feature categories
        print(f"\n  Feature Categories:")
        print(f"    - String similarity: 7 features")
        print(f"    - Token-level: 6 features")
        print(f"    - Structural (CST): 4 features")
        print(f"    - Size/complexity: 2 features")

        results["step_7"] = len(missing) == 0

    except Exception as e:
        print(f"  ✗ Failed: {e}")

    # =========================================================================
    # Step 8: Machine Learning-Based Clone Classification
    # =========================================================================
    print("\n[Step 8] Machine Learning-Based Clone Classification")
    print("-" * 70)
    try:
        from src.models.model_registry import ModelRegistry
        from src.pipeline.hybrid_detector import HybridDetector

        # Test model registry
        registry = ModelRegistry()
        models = registry.list_available_models()

        # Test hybrid detector
        detector = HybridDetector()

        test_fragments = [
            {"id": "1", "code": "public void test() { if (true) { return 1; } }"},
            {"id": "2", "code": "public void test() { if (false) { return 0; } }"},
            {"id": "3", "code": "public void other() { return 5; }"},
        ]

        print(f"  ✓ Module: src.models.model_registry, src.pipeline.hybrid_detector")
        print(f"  ✓ Classes: ModelRegistry, HybridDetector")
        print(f"  ✓ Available models: {models}")
        print(f"  ✓ Test: HybridDetector initialized")

        # Verify XGBoost is primary
        if "xgboost" in models:
            print(f"  ✓ Primary model (XGBoost) available")
        else:
            print(f"  ✗ Primary model (XGBoost) NOT available")

        results["step_8"] = True

    except Exception as e:
        print(f"  ✗ Failed: {e}")

    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "=" * 70)
    print("VERIFICATION SUMMARY")
    print("=" * 70)

    step_names = {
        "step_1": "Source Code Preprocessing and Normalization",
        "step_2": "Concrete Syntax Tree (CST) Generation",
        "step_3": "Token Abstraction and Structural Representation",
        "step_4": "Shingling-Based Feature Representation",
        "step_5": "MinHash Signature Generation",
        "step_6": "Locality Sensitive Hashing for Candidate Reduction",
        "step_7": "Feature Extraction (19 Feature Types)",
        "step_8": "Machine Learning-Based Clone Classification",
    }

    passed = sum(1 for v in results.values() if v)
    total = len(results)

    for step_id, passed_flag in results.items():
        status = "✓ PASS" if passed_flag else "✗ FAIL"
        print(f"  {status}: {step_names[step_id]}")

    print("\n" + "-" * 70)
    print(f"Total: {passed}/{total} steps verified")

    if passed == total:
        print("\n✓ ALL PIPELINE STEPS VERIFIED SUCCESSFULLY!")
    else:
        print(f"\n✗ {total - passed} step(s) failed verification")

    print("=" * 70)

    return passed == total


def verify_dataset_features():
    """Verify the dataset has all 19 features."""
    print("\n" + "=" * 70)
    print("DATASET FEATURE VERIFICATION")
    print("=" * 70)

    try:
        import pandas as pd

        dataset_path = "data/processed/feature_vectors_enhanced.csv"

        if not os.path.exists(dataset_path):
            print(f"  ✗ Dataset not found: {dataset_path}")
            return False

        df = pd.read_csv(dataset_path)

        expected_features = [
            "lev_distance",
            "lev_ratio",
            "norm_lev_distance",
            "jaro",
            "jaro_winkler",
            "dice",
            "jaccard",
            "token_overlap",
            "identifier_similarity",
            "literal_similarity",
            "token_count_ratio",
            "identifier_overlap",
            "literal_overlap",
            "ast_node_similarity",
            "ast_depth_diff_norm",
            "subtree_similarity",
            "statement_similarity",
            "line_count_ratio",
            "cyclomatic_diff_norm",
        ]

        actual_features = [
            c
            for c in df.columns
            if c not in ["label", "id1", "id2", "pair_id", "code1", "code2"]
        ]

        missing = [f for f in expected_features if f not in actual_features]

        print(f"\n  Dataset: {dataset_path}")
        print(f"  Total rows: {len(df):,}")
        print(f"  Expected features: {len(expected_features)}")
        print(f"  Actual features: {len(actual_features)}")

        if missing:
            print(f"  ✗ Missing features: {missing}")
            return False
        else:
            print(f"  ✓ All 19 features present")

        # Show label distribution
        if "label" in df.columns:
            print(f"\n  Label distribution:")
            for label, count in df["label"].value_counts().items():
                print(f"    - Class {label}: {count:,} ({count / len(df) * 100:.1f}%)")

        return True

    except Exception as e:
        print(f"  ✗ Failed: {e}")
        return False


if __name__ == "__main__":
    pipeline_ok = verify_pipeline_steps()
    dataset_ok = verify_dataset_features()

    print("\n" + "=" * 70)
    print("FINAL RESULT")
    print("=" * 70)

    if pipeline_ok and dataset_ok:
        print("\n✓ FULL PIPELINE VERIFIED AND READY FOR EXPERIMENTS!")
        print("\nNext steps:")
        print("  1. Train models: poetry run python scripts/train_all_models.py")
        print("  2. Run experiments: poetry run python run_experiment.py")
        print("  3. Or run full pipeline: ./scripts/run_pipeline.sh")
        sys.exit(0)
    else:
        print("\n✗ PIPELINE VERIFICATION FAILED")
        print("Please fix the issues above before running experiments.")
        sys.exit(1)
