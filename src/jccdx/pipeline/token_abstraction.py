"""
Token abstraction for Type-3 clone detection.
"""

import re


def abstract_tokens(code: str) -> str:
    """
    Replaces literals with placeholders to focus on structure.
    - String literals -> <STR>
    - Numeric literals -> <NUM>
    - Character literals -> <CHAR>
    """
    # Replace string literals
    code = re.sub(r'"[^"\\]*(?:\\.[^"\\]*)*"', "<STR>", code)

    # Replace character literals
    code = re.sub(r"'[^'\\]*(?:\\.[^'\\]*)*'", "<CHAR>", code)

    # Replace numeric literals
    code = re.sub(
        r"\b\d+[lL]?\b|\b\d*\.\d+([fFdD]|\b)|\b\d+\.\d*([fFdD]|\b)", "<NUM>", code
    )

    return code
