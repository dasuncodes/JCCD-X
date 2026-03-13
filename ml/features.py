import Levenshtein

def get_lcs_similarity(list1: list[str], list2: list[str]) -> float:
    """
    Calculates Longest Common Subsequence (LCS) similarity between two lists of normalized strings.
    Used for the deterministic NiCad-Based Engine (Type-1/Type-2 clones).
    Returns ratio from 0.0 to 1.0.
    """
    m, n = len(list1), len(list2)
    if m == 0 or n == 0:
        return 0.0
        
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if list1[i-1] == list2[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
                
    lcs_len = dp[m][n]
    return (2.0 * lcs_len) / (m + n)

def extract_toma_features(seq1: list[str], seq2: list[str]) -> list[float]:
    """
    Extracts the 6-dimensional feature vector for ToMa-based ML Engine from token abstractions.
    Metrics:
    0: Levenshtein Distance
    1: Levenshtein Ratio
    2: Jaro-Winkler
    3: Jaro Similarity
    4: Dice Coefficient
    5: Jaccard Index
    """
    # Join the abstraction sequences into strings for distance metrics
    s1 = " ".join(seq1)
    s2 = " ".join(seq2)
    
    # 0. Levenshtein Distance (Normalized)
    # distance is normalized by max length for ML stability
    max_len = max(len(s1), len(s2), 1)
    lev_dist = Levenshtein.distance(s1, s2) / max_len
    
    # 1. Levenshtein Ratio
    lev_ratio = Levenshtein.ratio(s1, s2)
    
    # 2. Jaro-Winkler
    jaro_winkler = Levenshtein.jaro_winkler(s1, s2)
    
    # 3. Jaro Similarity
    jaro_sim = Levenshtein.jaro(s1, s2)
    
    # Set based metrics
    set1, set2 = set(seq1), set(seq2)
    intersect = len(set1.intersection(set2))
    union = len(set1.union(set2))
    
    # 4. Dice Coefficient
    dice = (2.0 * intersect) / (len(set1) + len(set2)) if (len(set1) + len(set2)) > 0 else 0.0
    
    # 5. Jaccard Index
    jaccard = intersect / union if union > 0 else 0.0
    
    return [lev_dist, lev_ratio, jaro_winkler, jaro_sim, dice, jaccard]
