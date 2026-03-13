import re

def pretty_print_java(source_code: str) -> str:
    """
    Implements NiCad-style pretty-printing for Java source code.
    1. Removes all comments (single-line and multi-line).
    2. Normalizes spacing and redundant empty lines.
    3. Trims whitespace.
    """
    # Remove multi-line comments
    code = re.sub(r'/\*.*?\*/', '', source_code, flags=re.DOTALL)
    # Remove single-line comments
    code = re.sub(r'//.*', '', code)
    
    # Normalize spacing: replace multiple spaces/tabs with a single space
    code = re.sub(r'[ \t]+', ' ', code)
    
    # Remove empty lines and trim each line
    lines = [line.strip() for line in code.split('\n')]
    lines = [line for line in lines if line]
    
    return '\n'.join(lines)

def get_normalized_lines(source_code: str) -> list[str]:
    """
    Returns a list of normalized lines for Type-1 and Type-2 comparison.
    """
    normalized_code = pretty_print_java(source_code)
    return normalized_code.split('\n')
