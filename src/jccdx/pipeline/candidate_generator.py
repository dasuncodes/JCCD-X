"""
Orchestrator for candidate generation using LSH and MinHash.
Measures timing and reduction metrics automatically.
"""

import time
from typing import Any, Dict, List, Optional, Set, Tuple

from .lsh import LSH, find_all_candidates
from .minhash import MinHasher
from .normalization import normalize_source
from .shingling import generate_shingle_set, tokenize_simple
from .token_abstraction import abstract_tokens


class CandidateGenerator:
    """
    Wraps the MinHash + LSH process to generate candidate pairs from raw code.
    Provides metrics for paper (Reduction Ratio, Throughput).
    """

    def __init__(self, num_hashes: int = 128, num_bands: int = 20, 
                 rows_per_band: int = 5, seed: int = 42):
        self.minhasher = MinHasher(num_hashes=num_hashes, seed=seed)
        self.lsh = LSH(num_bands=num_bands, rows_per_band=rows_per_band)
        
        # Runtime metrics
        self.runtime_seconds = 0.0
        self.total_fragments = 0
        self.total_possible_pairs = 0
        self.candidate_pairs_count = 0
        self.reduction_ratio = 0.0

    def generate(self, fragments: List[Dict[str, Any]]) -> Set[Tuple[str, str]]:
        """
        Generate candidate pairs from a list of code fragments.
        
        Args:
            fragments: List of dicts with 'id' and 'code'

        Returns:
            Set of candidate (id1, id2) tuples.
        """
        start_time = time.time()
        self.total_fragments = len(fragments)
        self.total_possible_pairs = (self.total_fragments * (self.total_fragments - 1)) // 2
        
        # 1. Signature generation
        signatures = {}
        for f in fragments:
            # We use abstract tokens for candidate generation as per paper
            norm = normalize_source(f["code"])
            abstract = abstract_tokens(norm)
            tokens = tokenize_simple(abstract)
            shingles = generate_shingle_set(tokens)
            sig = self.minhasher.compute_signature(shingles)
            signatures[f["id"]] = sig
            self.lsh.add_signature(f["id"], sig)

        # 2. Candidate retrieval
        candidate_pairs = find_all_candidates(self.lsh)
        self.candidate_pairs_count = len(candidate_pairs)
        
        # 3. Compute metrics
        self.runtime_seconds = time.time() - start_time
        if self.total_possible_pairs > 0:
            self.reduction_ratio = 1.0 - (self.candidate_pairs_count / self.total_possible_pairs)
        else:
            self.reduction_ratio = 1.0

        return candidate_pairs

    def get_metrics(self) -> Dict[str, Any]:
        """Return a dictionary of performance metrics."""
        return {
            "total_fragments": self.total_fragments,
            "total_possible_pairs": self.total_possible_pairs,
            "candidate_pairs_count": self.candidate_pairs_count,
            "reduction_ratio": self.reduction_ratio,
            "runtime_seconds": self.runtime_seconds,
            "throughput_fragments_per_sec": self.total_fragments / max(self.runtime_seconds, 0.001)
        }
