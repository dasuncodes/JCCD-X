"""
Locality Sensitive Hashing (LSH) for candidate pair reduction.
"""

from collections import defaultdict
from typing import Dict, List, Set, Tuple


class LSH:
    """
    LSH for finding candidate pairs with high Jaccard similarity.
    Divides MinHash signatures into bands and hashes each band.
    """

    def __init__(self, num_bands: int = 20, rows_per_band: int = 5):
        self.num_bands = num_bands
        self.rows_per_band = rows_per_band
        # Each band has its own hash bucket
        self.buckets: List[Dict[Tuple[int, ...], Set[str]]] = [
            defaultdict(set) for _ in range(num_bands)
        ]

    def add_signature(self, doc_id: str, signature: List[int]):
        """
        Add a document signature to LSH buckets.
        """
        if len(signature) < self.num_bands * self.rows_per_band:
            raise ValueError("Signature length too short for configured LSH bands/rows")

        for b in range(self.num_bands):
            start = b * self.rows_per_band
            end = start + self.rows_per_band
            band_chunk = tuple(signature[start:end])
            self.buckets[b][band_chunk].add(doc_id)

    def query_candidates(self, signature: List[int]) -> Set[str]:
        """
        Find candidate document IDs that share at least one band bucket.
        """
        candidates = set()
        for b in range(self.num_bands):
            start = b * self.rows_per_band
            end = start + self.rows_per_band
            band_chunk = tuple(signature[start:end])
            if band_chunk in self.buckets[b]:
                candidates.update(self.buckets[b][band_chunk])
        return candidates


def find_all_candidates(lsh: LSH) -> Set[Tuple[str, str]]:
    """
    Find all pairs of document IDs that are candidates for comparison.
    """
    candidate_pairs = set()
    for band_buckets in lsh.buckets:
        for bucket_docs in band_buckets.values():
            if len(bucket_docs) > 1:
                docs = sorted(list(bucket_docs))
                for i in range(len(docs)):
                    for j in range(i + 1, len(docs)):
                        candidate_pairs.add((docs[i], docs[j]))
    return candidate_pairs
