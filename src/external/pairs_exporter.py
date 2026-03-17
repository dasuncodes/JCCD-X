"""
Export detected clone pairs to various formats.
Supports CSV, JSON, and JSONL output formats.
"""

import csv
import json
import os
from typing import Any, Dict, List, Optional

import pandas as pd


class ClonePairsExporter:
    """
    Export clone pairs to different file formats.
    """

    def __init__(self, pairs: List[Dict[str, Any]]):
        """
        Initialize exporter.

        Args:
            pairs: List of clone pair dictionaries.
        """
        self.pairs = pairs

    def to_csv(
        self,
        output_path: str,
        columns: Optional[List[str]] = None,
    ):
        """
        Export to CSV format.

        Args:
            output_path: Path to output CSV file.
            columns: Columns to include (None for all).
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        if columns is None:
            columns = [
                "pair_id",
                "clone_class",
                "file1",
                "start_line1",
                "end_line1",
                "file2",
                "start_line2",
                "end_line2",
                "similarity",
            ]

        df = pd.DataFrame(self.pairs)
        available_cols = [c for c in columns if c in df.columns]
        df[available_cols].to_csv(output_path, index=False)

        print(f"Exported {len(self.pairs)} pairs to {output_path}")

    def to_json(self, output_path: str, indent: int = 2):
        """
        Export to JSON format.

        Args:
            output_path: Path to output JSON file.
            indent: JSON indentation level.
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.pairs, f, indent=indent)

        print(f"Exported {len(self.pairs)} pairs to {output_path}")

    def to_jsonl(self, output_path: str):
        """
        Export to JSONL format (one JSON object per line).

        Args:
            output_path: Path to output JSONL file.
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            for pair in self.pairs:
                f.write(json.dumps(pair) + "\n")

        print(f"Exported {len(self.pairs)} pairs to {output_path}")

    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert to pandas DataFrame.

        Returns:
            DataFrame with clone pairs.
        """
        return pd.DataFrame(self.pairs)


def export_pairs(
    pairs: List[Dict[str, Any]],
    output_path: str,
    format: str = "csv",
) -> str:
    """
    Convenience function to export clone pairs.

    Args:
        pairs: List of clone pair dictionaries.
        output_path: Path to output file.
        format: Output format ('csv', 'json', 'jsonl').

    Returns:
        Path to output file.
    """
    exporter = ClonePairsExporter(pairs)

    if format == "csv":
        exporter.to_csv(output_path)
    elif format == "json":
        exporter.to_json(output_path)
    elif format == "jsonl":
        exporter.to_jsonl(output_path)
    else:
        raise ValueError(f"Unknown format: {format}")

    return output_path


def create_pairs_dataframe(pairs: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Create DataFrame from clone pairs.

    Args:
        pairs: List of clone pair dictionaries.

    Returns:
        DataFrame with clone pairs.
    """
    return pd.DataFrame(pairs)


def load_pairs_csv(input_path: str) -> pd.DataFrame:
    """
    Load clone pairs from CSV file.

    Args:
        input_path: Path to CSV file.

    Returns:
        DataFrame with clone pairs.
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"CSV file not found: {input_path}")

    return pd.read_csv(input_path)


def filter_pairs(
    pairs: List[Dict[str, Any]],
    min_similarity: float = 0.0,
    max_similarity: float = 1.0,
    files: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Filter clone pairs by criteria.

    Args:
        pairs: List of clone pairs.
        min_similarity: Minimum similarity threshold.
        max_similarity: Maximum similarity threshold.
        files: Filter by specific files.

    Returns:
        Filtered list of clone pairs.
    """
    filtered = []

    for pair in pairs:
        # Similarity filter
        sim = pair.get("similarity", 1.0)
        if sim < min_similarity or sim > max_similarity:
            continue

        # File filter
        if files:
            file1 = pair.get("file1", "")
            file2 = pair.get("file2", "")
            if file1 not in files and file2 not in files:
                continue

        filtered.append(pair)

    return filtered


def merge_pairs(
    pairs1: List[Dict[str, Any]],
    pairs2: List[Dict[str, Any]],
    deduplicate: bool = True,
) -> List[Dict[str, Any]]:
    """
    Merge two lists of clone pairs.

    Args:
        pairs1: First list of pairs.
        pairs2: Second list of pairs.
        deduplicate: Remove duplicate pairs.

    Returns:
        Merged list of clone pairs.
    """
    merged = pairs1 + pairs2

    if deduplicate:
        seen = set()
        unique = []

        for pair in merged:
            # Create unique key from file/line info
            key = (
                pair.get("file1", ""),
                pair.get("start_line1", 0),
                pair.get("end_line1", 0),
                pair.get("file2", ""),
                pair.get("start_line2", 0),
                pair.get("end_line2", 0),
            )

            if key not in seen:
                seen.add(key)
                unique.append(pair)

        return unique

    return merged
