"""
Hybrid Clone Detection Detector.
Implements the multi-stage logic:
1. Type-1: Identical normalized source hashes.
2. Type-2: Identical abstract token sequences.
3. Type-3: ML classification on remaining candidates.
"""

import hashlib
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd

from .preprocessing import normalize_source, rename_identifiers
from .token_abstraction import abstract_tokens
from .shingling import generate_shingle_set, tokenize_simple
from .minhash import MinHasher
from .lsh import LSH, find_all_candidates
from .similarity_features import compute_similarity_features
from .cst_parser import CSTParser

class HybridDetector:
    """Orchestrates the hybrid clone detection pipeline."""

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.cst_parser = CSTParser()
        self.minhasher = MinHasher(
            num_hashes=self.config.get("minhash_num_perm", 128),
            seed=self.config.get("random_state", 42)
        )
        self.lsh = LSH(
            num_bands=self.config.get("lsh_bands", 20),
            rows_per_band=self.config.get("lsh_rows", 5)
        )

    def detect_clones(self, code_fragments: List[Dict[str, Any]], model: Optional[Any] = None, scaler: Optional[Any] = None) -> List[Dict[str, Any]]:
        """
        Step-by-step detection:
        1. Preprocess & Hash (Type-1)
        2. Abstract & Hash (Type-2)
        3. Shingle, MinHash, LSH -> Similarity -> ML (Type-3)
        """
        results = []
        
        # 1. Preprocessing and Type-1/Type-2 data prep
        processed_data = {}
        for f in code_fragments:
            f_id = f["id"]
            raw_code = f["code"]
            
            # Type-1 prep
            norm_code = normalize_source(raw_code)
            t1_hash = hashlib.md5(norm_code.encode()).hexdigest()
            
            # Type-2 prep
            t2_code = rename_identifiers(norm_code)
            t2_hash = hashlib.md5(t2_code.encode()).hexdigest()
            
            # Type-3 prep
            a_code = abstract_tokens(norm_code)
            shingles = generate_shingle_set(tokenize_simple(a_code))
            minhash_sig = self.minhasher.compute_signature(shingles)
            
            processed_data[f_id] = {
                "norm_code": norm_code,
                "t1_hash": t1_hash,
                "t2_code": t2_code,
                "t2_hash": t2_hash,
                "a_code": a_code,
                "minhash": minhash_sig,
                "cst": None # Lazy loaded
            }
            
            # Add to LSH
            self.lsh.add_signature(f_id, minhash_sig)

        # 2. Candidate Generation via LSH
        candidate_pairs = find_all_candidates(self.lsh)
        
        # 3. Multi-stage Classification
        for id1, id2 in candidate_pairs:
            p1 = processed_data[id1]
            p2 = processed_data[id2]
            
            # Stage 1: Type-1
            if p1["t1_hash"] == p2["t1_hash"]:
                results.append({"id1": id1, "id2": id2, "type": "Type-1", "label": 1})
                continue
                
            # Stage 2: Type-2
            if p1["t2_hash"] == p2["t2_hash"]:
                results.append({"id1": id1, "id2": id2, "type": "Type-2", "label": 1})
                continue
            
            # Stage 3: Type-3 ML
            # Extract features
            if p1["cst"] is None: p1["cst"] = self.cst_parser.parse(p1["norm_code"])
            if p2["cst"] is None: p2["cst"] = self.cst_parser.parse(p2["norm_code"])
            
            features = compute_similarity_features(
                p1["norm_code"], p2["norm_code"], 
                p1["cst"], p2["cst"]
            )
            
            if model:
                feat_array = np.array([list(features.values())])
                if scaler:
                    feat_array = scaler.transform(feat_array)
                
                is_clone = model.predict(feat_array)[0]
                if is_clone:
                    results.append({"id1": id1, "id2": id2, "type": "Type-3", "label": 1, "features": features})
                else:
                    results.append({"id1": id1, "id2": id2, "type": "Non-clone", "label": 0, "features": features})
            else:
                # Without ML, Type-3 are missed
                results.append({"id1": id1, "id2": id2, "type": "Non-clone", "label": 0, "features": features})
                
        return results
