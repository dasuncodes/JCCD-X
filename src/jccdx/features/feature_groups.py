"""
Feature groups for JCCD-X ablation studies.
Categorizes 19 similarity metrics into 4 logical groups.
"""

FEATURE_GROUPS = {
    "string": [
        "lev_distance", "lev_ratio", "norm_lev_distance", 
        "jaro", "jaro_winkler", "dice", "jaccard"
    ],
    "token": [
        "token_overlap", "identifier_similarity", "literal_similarity", 
        "token_count_ratio", "identifier_overlap", "literal_overlap"
    ],
    "structural": [
        "ast_node_similarity", "ast_depth_diff_norm", 
        "subtree_similarity", "statement_similarity"
    ],
    "complexity": [
        "line_count_ratio", "cyclomatic_diff_norm"
    ],
}

ALL_FEATURES = [f for group in FEATURE_GROUPS.values() for f in group]
FEATURE_NAMES = ALL_FEATURES  # Alias for compatibility
