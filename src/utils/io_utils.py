"""
I/O utilities for the clone detection pipeline.
"""

import json
import os
from typing import Any, Dict, Iterator, List

import pandas as pd
from tqdm import tqdm


def read_java_files(folder: str, file_filter: str = ".java") -> Iterator[tuple]:
    """
    Read Java files from a folder.

    Args:
        folder: Path to the folder containing Java files.
        file_filter: File extension filter.

    Yields:
        Tuple of (file_name, file_content).
    """
    for file_name in os.listdir(folder):
        if file_name.endswith(file_filter):
            file_path = os.path.join(folder, file_name)
            with open(file_path, "r", encoding="utf-8") as f:
                yield file_name, f.read()


def write_jsonl(data: List[Dict[str, Any]], output_path: str, desc: str = "Writing"):
    """
    Write data to JSONL format.

    Args:
        data: List of dictionaries to write.
        output_path: Path to output file.
        desc: Description for progress bar.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for item in tqdm(data, desc=desc):
            f.write(json.dumps(item) + "\n")


def read_jsonl(input_path: str) -> List[Dict[str, Any]]:
    """
    Read JSONL file.

    Args:
        input_path: Path to input file.

    Returns:
        List of dictionaries.
    """
    data = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data


def save_fragments(fragments: List[Dict[str, Any]], output_path: str):
    """Save fragments to JSONL."""
    write_jsonl(fragments, output_path, desc="Saving fragments")


def load_fragments(input_path: str) -> List[Dict[str, Any]]:
    """Load fragments from JSONL."""
    return read_jsonl(input_path)


def save_clone_pairs(
    clone_pairs: List[Dict[str, Any]],
    output_path: str,
    desc: str = "Saving clone pairs",
):
    """Save clone pairs to JSONL."""
    write_jsonl(clone_pairs, output_path, desc=desc)


def load_clone_pairs(input_path: str) -> List[Dict[str, Any]]:
    """Load clone pairs from JSONL."""
    return read_jsonl(input_path)


def save_clone_classes(clone_classes: List[List[int]], output_path: str):
    """Save clone classes to JSON."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"clone_classes": clone_classes}, f, indent=2)


def load_clone_classes(input_path: str) -> List[List[int]]:
    """Load clone classes from JSON."""
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["clone_classes"]


def save_results_csv(results: List[Dict[str, Any]], output_path: str):
    """Save results to CSV."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False)


def load_results_csv(input_path: str) -> pd.DataFrame:
    """Load results from CSV."""
    return pd.read_csv(input_path)
