"""
MinHash signature generation for shingle sets.
"""

import hashlib
import struct
from typing import List, Set, Tuple

class MinHasher:
    """
    Generates MinHash signatures for shingle sets.
    MinHash allows efficient estimation of Jaccard similarity.
    """

    def __init__(self, num_hashes: int = 128, seed: int = 42):
        self.num_hashes = num_hashes
        self.seed = seed
        # Generate random parameters for hash functions: (a * x + b) % c
        # We can also use a simpler approach: hash(shingle + salt)
        self.salts = [str(i + seed).encode() for i in range(num_hashes)]

    def compute_signature(self, shingles: Set[Tuple[str, ...]]) -> List[int]:
        """
        Compute MinHash signature for a set of shingles.
        """
        signature = [float('inf')] * self.num_hashes
        
        if not shingles:
            return [0] * self.num_hashes

        for shingle in shingles:
            shingle_str = str(shingle).encode()
            for i in range(self.num_hashes):
                # Using MD5 for stable and fast hashing
                h = hashlib.md5(shingle_str + self.salts[i]).digest()
                # Convert first 8 bytes to an integer
                val = struct.unpack('<Q', h[:8])[0]
                if val < signature[i]:
                    signature[i] = val
                    
        return signature

def estimate_jaccard(sig1: List[int], sig2: List[int]) -> float:
    """
    Estimate Jaccard similarity from MinHash signatures.
    """
    if len(sig1) != len(sig2):
        raise ValueError("Signatures must have the same length")
    
    matches = sum(1 for i in range(len(sig1)) if sig1[i] == sig2[i])
    return matches / len(sig1)
