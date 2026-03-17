"""
Configuration settings for the clone detection pipeline.
"""

import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class CloneDetectionConfig:
    """Configuration for clone detection pipeline."""

    # Paths
    base_dir: str = ""
    raw_data_dir: str = "data/raw"
    processed_data_dir: str = "data/processed"
    experiments_dir: str = "experiments"

    # Fragment extraction
    fragment_types: tuple = ("method_declaration", "constructor_declaration")

    # MinHash parameters
    minhash_num_perm: int = 128
    lsh_threshold: float = 0.8
    lsh_bands: int = 16
    lsh_rows: int = 8  # num_perm / bands

    # Similarity thresholds
    type1_threshold: float = 1.0
    type2_threshold: float = 1.0
    type3_threshold: float = 0.8

    # Parallel processing
    n_jobs: int = -1  # -1 means all CPUs

    # Output
    save_fragments: bool = True
    save_clone_pairs: bool = True
    save_clone_classes: bool = True

    def __post_init__(self):
        if self.base_dir:
            self.raw_data_dir = os.path.join(self.base_dir, self.raw_data_dir)
            self.processed_data_dir = os.path.join(
                self.base_dir, self.processed_data_dir
            )
            self.experiments_dir = os.path.join(self.base_dir, self.experiments_dir)
