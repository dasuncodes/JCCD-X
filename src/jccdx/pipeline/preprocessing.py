"""
Preprocessing logic for Java source code normalization.
Includes comment removal, whitespace normalization, and identifier renaming.
"""

import re
from typing import Dict, List, Tuple

# Java keywords that should NOT be renamed (from existing src/normalization/rename_identifiers.py)
JAVA_KEYWORDS = {
    "abstract",
    "assert",
    "boolean",
    "break",
    "byte",
    "case",
    "catch",
    "char",
    "class",
    "const",
    "continue",
    "default",
    "do",
    "double",
    "else",
    "enum",
    "extends",
    "final",
    "finally",
    "float",
    "for",
    "goto",
    "if",
    "implements",
    "import",
    "instanceof",
    "int",
    "interface",
    "long",
    "native",
    "new",
    "package",
    "private",
    "protected",
    "public",
    "return",
    "short",
    "static",
    "strictfp",
    "super",
    "switch",
    "synchronized",
    "this",
    "throw",
    "throws",
    "transient",
    "try",
    "void",
    "volatile",
    "while",
    "true",
    "false",
    "null",
}

JAVA_PRIMITIVES = {
    "boolean",
    "byte",
    "char",
    "double",
    "float",
    "int",
    "long",
    "short",
}


def remove_comments(code: str) -> str:
    """
    Remove single-line and multi-line comments from Java code.
    Preserves patterns inside string and character literals.
    """
    result = []
    i = 0
    in_string = False
    in_char = False
    escape = False

    while i < len(code):
        if escape:
            result.append(code[i])
            escape = False
            i += 1
            continue

        if code[i] == "\\":
            result.append(code[i])
            escape = True
            i += 1
            continue

        if code[i] == '"' and not in_char:
            in_string = not in_string
            result.append(code[i])
            i += 1
            continue

        if code[i] == "'" and not in_string:
            in_char = not in_char
            result.append(code[i])
            i += 1
            continue

        if not in_string and not in_char:
            if code[i : i + 2] == "//":
                while i < len(code) and code[i] != "\n":
                    i += 1
                continue
            if code[i : i + 2] == "/*":
                i += 2
                while i < len(code) - 1 and code[i : i + 2] != "*/":
                    i += 1
                i += 2
                continue

        result.append(code[i])
        i += 1

    return "".join(result)


def normalize_whitespace(code: str) -> str:
    """
    Standardize whitespace: remove trailing/leading and replace multi-spaces with single space.
    """
    # Replace all whitespace sequences (including newlines) with a single space
    code = re.sub(r"\s+", " ", code)
    return code.strip()


def normalize_source(code: str) -> str:
    """
    Full normalization for Type-1 detection:
    Remove comments and normalize whitespace.
    """
    code = remove_comments(code)
    return normalize_whitespace(code)


def rename_identifiers(code: str, prefix: str = "VAR") -> str:
    """
    Consistently rename identifiers to placeholders while preserving keywords.
    Important for Type-2 detection.
    """
    identifier_map: Dict[str, str] = {}
    counter = 1

    def replace_identifier(match):
        nonlocal counter
        token = match.group()

        if token in JAVA_KEYWORDS or token in JAVA_PRIMITIVES:
            return token

        if token not in identifier_map:
            identifier_map[token] = f"{prefix}{counter}"
            counter += 1

        return identifier_map[token]

    # Replace identifiers while preserving surrounding structure
    return re.sub(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", replace_identifier, code)
