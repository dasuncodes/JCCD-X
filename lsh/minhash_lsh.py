import hashlib

class MinHashLSH:
    def __init__(self, num_perm=128, num_bands=16, shingle_size=3):
        """
        Initializes the MinHash LSH model.
        num_perm: number of hash permutations ($n$)
        num_bands: number of bands ($b$)
        shingle_size: length of overlapping sequence k-shingles.
        
        Note: num_perm must be divisible by num_bands.
        Rows per band ($r$) = num_perm / num_bands
        """
        assert num_perm % num_bands == 0, "num_perm must be divisible by num_bands"
        self.num_perm = num_perm
        self.num_bands = num_bands
        self.rows_per_band = num_perm // num_bands 
        self.shingle_size = shingle_size
        
        # We simulate multiple hash functions by salting strings and hashing.
        self.salts = [str(i).encode('utf-8') for i in range(num_perm)]

    def _get_shingles(self, token_sequence: list[str]) -> set[str]:
        """Convert a sequence of tokens into a set of k-shingles."""
        shingles = set()
        if len(token_sequence) < self.shingle_size:
            # If smaller than shingle size, just return the whole sequence as one shingle.
            shingles.add("_".join(token_sequence))
            return shingles
            
        for i in range(len(token_sequence) - self.shingle_size + 1):
            shingle = "_".join(token_sequence[i:i + self.shingle_size])
            shingles.add(shingle)
        return shingles

    def compute_signature(self, token_sequence: list[str]) -> list[int]:
        """
        Computes the MinHash signature array for a given token sequence.
        Returns a list of integer hash values.
        """
        shingles = self._get_shingles(token_sequence)
        
        # Initialize signature with max possible integer
        signature = [float('inf')] * self.num_perm
        
        for shingle in shingles:
            shingle_encoded = shingle.encode('utf-8')
            for i in range(self.num_perm):
                # Simple permutation simulation via SHA-1 + salt
                h = hashlib.sha1(shingle_encoded + self.salts[i]).hexdigest()
                h_int = int(h, 16)
                if h_int < signature[i]:
                    signature[i] = h_int
                    
        return signature

    def are_candidates(self, sig1: list[int], sig2: list[int]) -> bool:
        """
        Determines if two signatures are a candidate pair according to LSH configuration.
        Requires at least one matching band.
        """
        if len(sig1) != self.num_perm or len(sig2) != self.num_perm:
            raise ValueError("Signatures must have length equal to num_perm.")
            
        for b in range(self.num_bands):
            start = b * self.rows_per_band
            end = start + self.rows_per_band
            # If the complete band (all rows in it) perfectly matches, they are candidates.
            if sig1[start:end] == sig2[start:end]:
                return True
                
        return False
