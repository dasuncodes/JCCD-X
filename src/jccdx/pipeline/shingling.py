"""
Shingling-based feature representation.
"""

from typing import List, Set, Tuple


def tokenize_simple(code: str) -> List[str]:
    """
    Simple whitespace-based tokenization after normalization.
    """
    return code.split()


def generate_shingles(tokens: List[str], k: int = 5) -> List[Tuple[str, ...]]:
    """
    Generate k-shingles from tokens.
    """
    if len(tokens) < k:
        return [tuple(tokens)] if tokens else []

    return [tuple(tokens[i : i + k]) for i in range(len(tokens) - k + 1)]


def generate_shingle_set(tokens: List[str], k: int = 5) -> Set[Tuple[str, ...]]:
    """
    Generate a set of unique k-shingles.
    """
    return set(generate_shingles(tokens, k))
