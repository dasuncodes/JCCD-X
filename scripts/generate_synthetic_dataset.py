#!/usr/bin/env python3
"""
Synthetic dataset generator for testing the JCCD-X experimental pipeline.

Generates a realistic dataset with code fragment pairs and labels for
Type-3 clone detection evaluation.
"""

import argparse
import os
import random
from typing import List, Tuple

import numpy as np
import pandas as pd

# Sample Java code templates for generating synthetic code clones
CODE_TEMPLATES = [
    # Loop patterns
    """
    public int sumArray(int[] arr) {{
        int sum = 0;
        for (int i = 0; i < arr.length; i++) {{
            sum += arr[i];
        }}
        return sum;
    }}
    """,
    """
    public int findMax(int[] arr) {{
        int max = arr[0];
        for (int i = 1; i < arr.length; i++) {{
            if (arr[i] > max) {{
                max = arr[i];
            }}
        }}
        return max;
    }}
    """,
    # Conditional patterns
    """
    public boolean isPositive(int n) {{
        if (n > 0) {{
            return true;
        }} else {{
            return false;
        }}
    }}
    """,
    """
    public int absoluteValue(int n) {{
        if (n < 0) {{
            return -n;
        }} else {{
            return n;
        }}
    }}
    """,
    # Array manipulation
    """
    public void reverseArray(int[] arr) {{
        int left = 0, right = arr.length - 1;
        while (left < right) {{
            int temp = arr[left];
            arr[left] = arr[right];
            arr[right] = temp;
            left++;
            right--;
        }}
    }}
    """,
    # String processing
    """
    public String toUpperCase(String str) {{
        char[] chars = str.toCharArray();
        for (int i = 0; i < chars.length; i++) {{
            if (chars[i] >= 'a' && chars[i] <= 'z') {{
                chars[i] = (char)(chars[i] - 32);
            }}
        }}
        return new String(chars);
    }}
    """,
    # Mathematical operations
    """
    public int factorial(int n) {{
        int result = 1;
        for (int i = 2; i <= n; i++) {{
            result *= i;
        }}
        return result;
    }}
    """,
    """
    public int fibonacci(int n) {{
        if (n <= 1) return n;
        int a = 0, b = 1;
        for (int i = 2; i <= n; i++) {{
            int temp = a + b;
            a = b;
            b = temp;
        }}
        return b;
    }}
    """,
    # Search patterns
    """
    public int linearSearch(int[] arr, int target) {{
        for (int i = 0; i < arr.length; i++) {{
            if (arr[i] == target) {{
                return i;
            }}
        }}
        return -1;
    }}
    """,
    # Validation patterns
    """
    public boolean isValidEmail(String email) {{
        if (email == null || email.isEmpty()) {{
            return false;
        }}
        if (!email.contains("@")) {{
            return false;
        }}
        return email.contains(".");
    }}
    """,
]

# Variable name variations for Type-2 clones
VAR_MAPPINGS = [
    {"arr": "array", "sum": "total", "i": "idx", "max": "maximum"},
    {"n": "num", "result": "res", "i": "j", "temp": "t"},
    {"str": "string", "chars": "characters", "i": "index"},
    {"email": "mail", "target": "value", "left": "start", "right": "end"},
]


def introduce_variations(code: str, var_mapping: dict) -> str:
    """Introduce variable name variations to create Type-2 clones."""
    result = code
    for old, new in var_mapping.items():
        result = result.replace(old, new)
    return result


def introduce_modifications(code: str, modification_level: float = 0.1) -> str:
    """
    Introduce small modifications to create Type-3 clones.

    Args:
        code: Original code.
        modification_level: Fraction of statements to modify.

    Returns:
        Modified code.
    """
    lines = code.split("\n")
    modified_lines = []

    for line in lines:
        if random.random() < modification_level and line.strip():
            # Add whitespace variation
            if random.random() < 0.5:
                line = " " + line
            # Change operator style
            if "i++" in line and random.random() < 0.3:
                line = line.replace("i++", "i = i + 1")
            if "+= 1" in line and random.random() < 0.3:
                line = line.replace("+= 1", "= 1 +")

        modified_lines.append(line)

    return "\n".join(modified_lines)


def compute_synthetic_features(
    code1: str,
    code2: str,
    is_clone: bool,
    clone_type: int = 3,
) -> dict:
    """
    Compute synthetic similarity features for a code pair.

    Args:
        code1: First code fragment.
        code2: Second code fragment.
        is_clone: Whether this is a clone pair.
        clone_type: Type of clone (1, 2, or 3).

    Returns:
        Dictionary of feature values.
    """
    if not is_clone:
        # Non-clone pairs have low similarity
        base_similarity = random.uniform(0.1, 0.4)
    else:
        # Clone pairs have high similarity based on type
        if clone_type == 1:
            base_similarity = random.uniform(0.95, 1.0)
        elif clone_type == 2:
            base_similarity = random.uniform(0.85, 0.98)
        else:  # Type 3
            base_similarity = random.uniform(0.70, 0.90)

    # Add noise to individual features
    noise = random.uniform(-0.05, 0.05)

    lev_distance = int((1 - base_similarity) * max(len(code1), len(code2)))
    lev_ratio = min(1.0, max(0.0, base_similarity + noise))
    jaro = min(1.0, max(0.0, base_similarity + noise * 1.5))
    jaro_winkler = min(1.0, max(0.0, base_similarity + noise * 2 + 0.05))
    dice = min(1.0, max(0.0, base_similarity + noise * 1.2))
    jaccard = min(1.0, max(0.0, base_similarity + noise * 1.3))

    return {
        "lev_distance": max(0, lev_distance),
        "lev_ratio": lev_ratio,
        "jaro": jaro,
        "jaro_winkler": jaro_winkler,
        "dice": dice,
        "jaccard": jaccard,
    }


def generate_synthetic_dataset(
    n_samples: int = 1000,
    clone_ratio: float = 0.5,
    type1_ratio: float = 0.2,
    type2_ratio: float = 0.3,
    type3_ratio: float = 0.5,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Generate synthetic dataset for Type-3 clone detection.

    Args:
        n_samples: Total number of sample pairs.
        clone_ratio: Fraction of pairs that are clones.
        type1_ratio: Fraction of clones that are Type-1.
        type2_ratio: Fraction of clones that are Type-2.
        type3_ratio: Fraction of clones that are Type-3.
        random_seed: Random seed for reproducibility.

    Returns:
        DataFrame with code pairs and features.
    """
    random.seed(random_seed)
    np.random.seed(random_seed)

    n_clones = int(n_samples * clone_ratio)
    n_non_clones = n_samples - n_clones

    n_type1 = int(n_clones * type1_ratio)
    n_type2 = int(n_clones * type2_ratio)
    n_type3 = n_clones - n_type1 - n_type2

    data = []
    pair_id = 0

    # Generate Type-1 clones (exact matches)
    for _ in range(n_type1):
        template = random.choice(CODE_TEMPLATES)
        code1 = template.strip()
        code2 = template.strip()  # Exact copy

        features = compute_synthetic_features(code1, code2, is_clone=True, clone_type=1)

        data.append(
            {
                "pair_id": pair_id,
                "id1": f"type1_func_{pair_id}a",
                "id2": f"type1_func_{pair_id}b",
                "code1": code1,
                "code2": code2,
                "label": 1,  # Clone (Type-3 in binary classification)
                "clone_type": 1,
                **features,
            }
        )
        pair_id += 1

    # Generate Type-2 clones (renamed variables)
    for _ in range(n_type2):
        template = random.choice(CODE_TEMPLATES)
        code1 = template.strip()
        var_map = random.choice(VAR_MAPPINGS)
        code2 = introduce_variations(template.strip(), var_map)

        features = compute_synthetic_features(code1, code2, is_clone=True, clone_type=2)

        data.append(
            {
                "pair_id": pair_id,
                "id1": f"type2_func_{pair_id}a",
                "id2": f"type2_func_{pair_id}b",
                "code1": code1,
                "code2": code2,
                "label": 1,
                "clone_type": 2,
                **features,
            }
        )
        pair_id += 1

    # Generate Type-3 clones (modified statements)
    for _ in range(n_type3):
        template = random.choice(CODE_TEMPLATES)
        code1 = template.strip()
        code2 = introduce_modifications(template.strip(), modification_level=0.15)

        features = compute_synthetic_features(code1, code2, is_clone=True, clone_type=3)

        data.append(
            {
                "pair_id": pair_id,
                "id1": f"type3_func_{pair_id}a",
                "id2": f"type3_func_{pair_id}b",
                "code1": code1,
                "code2": code2,
                "label": 1,
                "clone_type": 3,
                **features,
            }
        )
        pair_id += 1

    # Generate non-clones (different code)
    for _ in range(n_non_clones):
        template1 = random.choice(CODE_TEMPLATES)
        template2 = random.choice(CODE_TEMPLATES)

        # Ensure different templates
        while template2 == template1 and len(CODE_TEMPLATES) > 1:
            template2 = random.choice(CODE_TEMPLATES)

        code1 = template1.strip()
        code2 = template2.strip()

        features = compute_synthetic_features(code1, code2, is_clone=False)

        data.append(
            {
                "pair_id": pair_id,
                "id1": f"nonclone_func_{pair_id}a",
                "id2": f"nonclone_func_{pair_id}b",
                "code1": code1,
                "code2": code2,
                "label": 0,
                "clone_type": 0,
                **features,
            }
        )
        pair_id += 1

    # Shuffle the dataset
    random.shuffle(data)

    # Reassign pair_ids after shuffle
    for i, item in enumerate(data):
        item["pair_id"] = i

    df = pd.DataFrame(data)

    return df


def save_datasets(
    df: pd.DataFrame,
    output_dir: str,
):
    """
    Save datasets to CSV files.

    Args:
        df: Generated DataFrame.
        output_dir: Output directory.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Save full dataset with code
    full_path = os.path.join(output_dir, "type3_vs_others.csv")
    df.to_csv(full_path, index=False)
    print(f"Full dataset saved: {full_path} ({len(df)} samples)")

    # Save feature-only dataset (without code for faster loading)
    feature_cols = [
        "pair_id",
        "id1",
        "id2",
        "lev_distance",
        "lev_ratio",
        "jaro",
        "jaro_winkler",
        "dice",
        "jaccard",
        "label",
    ]

    feature_df = df[feature_cols]
    feature_path = os.path.join(output_dir, "feature_vectors.csv")
    feature_df.to_csv(feature_path, index=False)
    print(f"Feature dataset saved: {feature_path} ({len(feature_df)} samples)")

    # Print statistics
    print("\n" + "=" * 60)
    print("DATASET STATISTICS")
    print("=" * 60)
    print(f"Total samples: {len(df)}")
    print(f"Clone pairs (label=1): {len(df[df['label'] == 1])}")
    print(f"Non-clone pairs (label=0): {len(df[df['label'] == 0])}")
    print(f"Clone ratio: {len(df[df['label'] == 1]) / len(df):.2%}")

    if "clone_type" in df.columns:
        print("\nClone type distribution:")
        for ct in sorted(df["clone_type"].unique()):
            if ct > 0:
                count = len(df[df["clone_type"] == ct])
                print(f"  Type-{ct}: {count} ({count / len(df):.2%})")

    print("\nFeature statistics:")
    feature_names = [
        "lev_distance",
        "lev_ratio",
        "jaro",
        "jaro_winkler",
        "dice",
        "jaccard",
    ]
    for feat in feature_names:
        mean_val = df[feat].mean()
        std_val = df[feat].std()
        print(f"  {feat}: {mean_val:.4f} ± {std_val:.4f}")

    print("=" * 60)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Generate synthetic dataset for JCCD-X testing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate default dataset (1000 samples)
  python scripts/generate_synthetic_dataset.py --output data/processed/

  # Generate larger dataset (10000 samples)
  python scripts/generate_synthetic_dataset.py --samples 10000 --output data/processed/

  # Generate with custom clone ratio
  python scripts/generate_synthetic_dataset.py --samples 5000 --clone-ratio 0.6 --output data/processed/
        """,
    )

    parser.add_argument(
        "--output",
        "-o",
        default="data/processed",
        help="Output directory for generated datasets",
    )
    parser.add_argument(
        "--samples",
        "-n",
        type=int,
        default=1000,
        help="Number of samples to generate (default: 1000)",
    )
    parser.add_argument(
        "--clone-ratio",
        type=float,
        default=0.5,
        help="Ratio of clone pairs (default: 0.5)",
    )
    parser.add_argument(
        "--type1-ratio",
        type=float,
        default=0.2,
        help="Ratio of Type-1 clones among clones (default: 0.2)",
    )
    parser.add_argument(
        "--type2-ratio",
        type=float,
        default=0.3,
        help="Ratio of Type-2 clones among clones (default: 0.3)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("JCCD-X: Synthetic Dataset Generator")
    print("=" * 60)
    print(f"Generating {args.samples} samples...")
    print(f"Clone ratio: {args.clone_ratio:.0%}")
    print(f"Random seed: {args.seed}")
    print()

    # Generate dataset
    df = generate_synthetic_dataset(
        n_samples=args.samples,
        clone_ratio=args.clone_ratio,
        type1_ratio=args.type1_ratio,
        type2_ratio=args.type2_ratio,
        random_seed=args.seed,
    )

    # Save datasets
    save_datasets(df, args.output)

    print("\nDataset generation completed successfully!")
    print(f"Output directory: {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
