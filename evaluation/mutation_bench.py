# Note: True mutation benchmarking typically requires a framework like MuJava or major compiler injections.
# This is a simulation framework to create the mutations conceptually described in the paper.

import random
import re

def mutate_mCW_A(source_code: str) -> str:
    """Simulates mCW_A (Whitespace modifications - Type 1)."""
    # Adds random newlines and spaces
    lines = source_code.split('\n')
    mutated = []
    for line in lines:
        mutated.append(" " * random.randint(0, 4) + line + " " * random.randint(0, 4))
        if random.random() > 0.8:
            mutated.append("\n")
    return "\n".join(mutated)

def mutate_mSRI(source_code: str) -> str:
    """Simulates mSRI (Systematic renaming of identifiers - Type 2).
       Simple regex replacement for demonstrative purposes.
    """
    # Replace common short names with random strings
    code = source_code
    code = re.sub(r'\bi\b', 'index_x', code)
    code = re.sub(r'\bcount\b', 'totalCountVar', code)
    code = re.sub(r'\btemp\b', 'temp_holder', code)
    return code

def mutate_mDLs(source_code: str, drop_prob=0.1) -> str:
    """Simulates mDLs (Statement Deletion - Type 3)."""
    lines = source_code.split('\n')
    # Randomly drop statement lines (lines ending in ;)
    mutated = []
    for line in lines:
        if line.strip().endswith(';') and random.random() < drop_prob:
            continue
        mutated.append(line)
    return "\n".join(mutated)

def mutate_mSR(source_code: str) -> str:
    """Simulates mSR (Statement Reordering - Type 3)."""
    lines = source_code.split('\n')
    statements = [l for l in lines if l.strip().endswith(';')]
    non_statements = [l for l in lines if not l.strip().endswith(';')]
    
    # Shuffle statements
    random.shuffle(statements)
    
    # Very crude recombination
    return "\n".join(non_statements[:len(non_statements)//2] + statements + non_statements[len(non_statements)//2:])

def generate_mutants(source_code: str):
    """Generates a suite of mutated clones for sensitivity analysis."""
    return {
        "mCW_A": mutate_mCW_A(source_code),
        "mSRI": mutate_mSRI(source_code),
        "mDLs": mutate_mDLs(source_code),
        "mSR": mutate_mSR(source_code)
    }
