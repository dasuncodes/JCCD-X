"""
Tokenization for Java code.
Converts source code into typed tokens for feature extraction.
Migrated from src/preprocessing/tokenize.py.
"""

import re
from dataclasses import dataclass
from enum import Enum
from typing import List, Set, Tuple


class TokenType(Enum):
    """Types of tokens in Java code."""

    KEYWORD = "KEYWORD"
    IDENTIFIER = "IDENTIFIER"
    LITERAL = "LITERAL"
    OPERATOR = "OPERATOR"
    DELIMITER = "DELIMITER"
    UNKNOWN = "UNKNOWN"


# Java keywords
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

# Java operators
JAVA_OPERATORS = {
    "==",
    "!=",
    "<=",
    ">=",
    "&&",
    "||",
    "<<",
    ">>",
    ">>>",
    "+=",
    "-=",
    "*=",
    "/=",
    "%=",
    "&=",
    "|=",
    "^=",
    "++",
    "--",
    "->",
    "::",
    "+",
    "-",
    "*",
    "/",
    "%",
    "=",
    "<",
    ">",
    "!",
    "&",
    "|",
    "^",
    "~",
    "?",
    ":",
    "@",
}

# Java delimiters
JAVA_DELIMITERS = {
    "(",
    ")",
    "{",
    "}",
    "[",
    "]",
    ";",
    ",",
    ".",
    "...",
}


@dataclass
class Token:
    """Represents a single token."""

    value: str
    token_type: TokenType


class CodeTokenizer:
    """Tokenize Java code into typed tokens."""

    def __init__(self):
        self.pattern = re.compile(
            r'"[^"\\]*(?:\\.[^"\\]*)*"'  # String literals
            r"|'[\\']'"  # Char literals
            r"|//.*"  # Single-line comments
            r"|/\*.*?\*/"  # Multi-line comments
            r"|\d+\.\d+[fFdD]?"  # Float/double literals
            r"|\d+[lL]?"  # Integer/long literals
            r"|==|!=|<=|>=|&&|\|\||<<|>>|>>>|\+=|-=|\*=|/=|%=|&=|\|=|\^=|\+\+|--|->|::"
            r"|[+\-*/%=<>!&|^~?:;,\[\](){}\.@]"  # Single-char operators/delimiters
            r"|[A-Za-z_][A-Za-z0-9_]*"  # Identifiers/keywords
            r"|\s+"  # Whitespace
        )

    def tokenize(self, code: str) -> List[Token]:
        tokens = []
        for match in self.pattern.finditer(code):
            value = match.group()
            if value.isspace():
                continue
            if value.startswith("//") or value.startswith("/*"):
                continue
            token_type = self._classify_token(value)
            tokens.append(Token(value=value, token_type=token_type))
        return tokens

    def _classify_token(self, value: str) -> TokenType:
        if value in JAVA_KEYWORDS:
            return TokenType.KEYWORD
        if (
            (value.startswith('"') and value.endswith('"'))
            or (value.startswith("'") and value.endswith("'"))
            or re.match(r"\d", value)
        ):
            return TokenType.LITERAL
        if value in JAVA_OPERATORS:
            return TokenType.OPERATOR
        if value in JAVA_DELIMITERS:
            return TokenType.DELIMITER
        if re.match(r"[A-Za-z_][A-Za-z0-9_]*", value):
            return TokenType.IDENTIFIER
        return TokenType.UNKNOWN
