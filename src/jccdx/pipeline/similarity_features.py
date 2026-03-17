"""
Similarity feature computation for Type-3 clone detection.
Computes 19 similarity metrics across 4 categories.
Migrated and updated from src/features/similarity_features.py.
"""

import re
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from .cst_parser import CST, CSTNode
from .tokenizer import CodeTokenizer, TokenType


def levenshtein_distance(s1: str, s2: str) -> int:
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]


def levenshtein_ratio(s1: str, s2: str) -> float:
    if not s1 and not s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    distance = levenshtein_distance(s1, s2)
    max_len = max(len(s1), len(s2))
    return 1.0 - (distance / max_len)


def jaro_similarity(s1: str, s2: str) -> float:
    if not s1 and not s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    len1, len2 = len(s1), len(s2)
    match_distance = max(len1, len2) // 2 - 1
    if match_distance < 0:
        match_distance = 0
    s1_matches, s2_matches = [False] * len1, [False] * len2
    matches, transpositions = 0, 0
    for i in range(len1):
        start, end = max(0, i - match_distance), min(i + match_distance + 1, len2)
        for j in range(start, end):
            if s2_matches[j] or s1[i] != s2[j]:
                continue
            s1_matches[i] = s2_matches[j] = True
            matches += 1
            break
    if matches == 0:
        return 0.0
    k = 0
    for i in range(len1):
        if not s1_matches[i]:
            continue
        while not s2_matches[k]:
            k += 1
        if s1[i] != s2[k]:
            transpositions += 1
        k += 1
    transpositions //= 2
    return (
        matches / len1 + matches / len2 + (matches - transpositions) / matches
    ) / 3.0


def jaro_winkler_similarity(
    s1: str, s2: str, prefix_weight: float = 0.1, max_prefix_len: int = 4
) -> float:
    jaro_sim = jaro_similarity(s1, s2)
    prefix_len = 0
    for i in range(min(len(s1), len(s2), max_prefix_len)):
        if s1[i] == s2[i]:
            prefix_len += 1
        else:
            break
    return jaro_sim + (prefix_len * prefix_weight * (1 - jaro_sim))


def dice_coefficient(set1: Set[Any], set2: Set[Any]) -> float:
    if not set1 and not set2:
        return 1.0
    if not set1 or not set2:
        return 0.0
    return 2 * len(set1 & set2) / (len(set1) + len(set2))


def jaccard_similarity(set1: Set[Any], set2: Set[Any]) -> float:
    if not set1 and not set2:
        return 1.0
    if not set1 or not set2:
        return 0.0
    return len(set1 & set2) / len(set1 | set2)


def overlap_ratio(set1: Set[Any], set2: Set[Any]) -> float:
    if not set1 and not set2:
        return 1.0
    if not set1 or not set2:
        return 0.0
    return len(set1 & set2) / min(len(set1), len(set2))


def compute_cyclomatic_complexity(code: str) -> int:
    branch_keywords = ["if", "for", "while", "case", "catch", "&&", "||", "?"]
    tokens = re.findall(r"\w+|&&|\|\||\?", code)
    complexity = 1
    for t in tokens:
        if t in branch_keywords:
            complexity += 1
    return complexity


def compute_similarity_features(
    code1: str, code2: str, cst1: Optional[CST] = None, cst2: Optional[CST] = None
) -> Dict[str, float]:
    tokenizer = CodeTokenizer()
    tokens1, tokens2 = tokenizer.tokenize(code1), tokenizer.tokenize(code2)
    val1, val2 = [t.value for t in tokens1], [t.value for t in tokens2]
    set1, set2 = set(val1), set(val2)
    ids1 = set(t.value for t in tokens1 if t.token_type == TokenType.IDENTIFIER)
    ids2 = set(t.value for t in tokens2 if t.token_type == TokenType.IDENTIFIER)
    lits1 = set(t.value for t in tokens1 if t.token_type == TokenType.LITERAL)
    lits2 = set(t.value for t in tokens2 if t.token_type == TokenType.LITERAL)

    lev_dist = levenshtein_distance(code1, code2)
    max_len = max(len(code1), len(code2), 1)

    features = {
        "lev_distance": float(lev_dist),
        "lev_ratio": levenshtein_ratio(code1, code2),
        "norm_lev_distance": lev_dist / max_len,
        "jaro": jaro_similarity(code1, code2),
        "jaro_winkler": jaro_winkler_similarity(code1, code2),
        "dice": dice_coefficient(set1, set2),
        "jaccard": jaccard_similarity(set1, set2),
    }

    features.update(
        {
            "token_overlap": overlap_ratio(set1, set2),
            "identifier_similarity": dice_coefficient(ids1, ids2),
            "literal_similarity": dice_coefficient(lits1, lits2),
            "token_count_ratio": min(len(tokens1), len(tokens2))
            / max(len(tokens1), len(tokens2), 1),
            "identifier_overlap": overlap_ratio(ids1, ids2),
            "literal_overlap": overlap_ratio(lits1, lits2),
        }
    )

    if cst1 and cst2:
        types1 = [node.node_type for node in _walk_cst(cst1.root)]
        types2 = [node.node_type for node in _walk_cst(cst2.root)]
        node_sim = dice_coefficient(set(types1), set(types2))
        depth1, depth2 = cst1.root.get_depth(), cst2.root.get_depth()
        depth_diff_norm = abs(depth1 - depth2) / max(depth1, depth2, 1)
        subtree_sim = (
            1.0
            if cst1.get_structural_signature() == cst2.get_structural_signature()
            else 0.5
        )  # Simplified
        stmt_types = {
            "if_statement",
            "for_statement",
            "while_statement",
            "do_statement",
            "switch_statement",
            "try_statement",
        }
        stmts1 = set(
            node.node_type
            for node in _walk_cst(cst1.root)
            if node.node_type in stmt_types
        )
        stmts2 = set(
            node.node_type
            for node in _walk_cst(cst2.root)
            if node.node_type in stmt_types
        )

        features.update(
            {
                "ast_node_similarity": node_sim,
                "ast_depth_diff_norm": depth_diff_norm,
                "subtree_similarity": subtree_sim,
                "statement_similarity": dice_coefficient(stmts1, stmts2),
            }
        )
    else:
        features.update(
            {
                "ast_node_similarity": 0.0,
                "ast_depth_diff_norm": 0.0,
                "subtree_similarity": 0.0,
                "statement_similarity": 0.0,
            }
        )

    comp1, comp2 = (
        compute_cyclomatic_complexity(code1),
        compute_cyclomatic_complexity(code2),
    )
    features.update(
        {
            "line_count_ratio": min(len(code1.splitlines()), len(code2.splitlines()))
            / max(len(code1.splitlines()), len(code2.splitlines()), 1),
            "cyclomatic_diff_norm": abs(comp1 - comp2) / max(comp1, comp2, 1),
        }
    )
    return features


def _walk_cst(node: CSTNode) -> List[CSTNode]:
    nodes = [node]
    for child in node.children:
        nodes.extend(_walk_cst(child))
    for child in node.children: nodes.extend(_walk_cst(child))
    return nodes
