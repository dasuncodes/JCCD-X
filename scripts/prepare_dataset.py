#!/usr/bin/env python3
"""Prepare a labeled clone dataset for binary clone detection.

This script reads a labeled dataset (CSV/TSV/JSONL) and writes a binary version
where labels are mapped to 0/1.

Expected output format (JSONL):
{
  "code1": "...",
  "code2": "...",
  "label": 1
}

Binary label mapping:
  ST3, MT3, WT3 -> 1
  Type-1, Type-2, Type-4, Non-clone -> 0

Usage:
  poetry run python scripts/prepare_dataset.py \
    --input path/to/dataset.csv \
    --output data/processed/binary_clone_pairs.jsonl

If the input file has a header row, it can contain one of the following column
names (case-insensitive):
  code1, code2, label

If no header is detected, the first 3 columns are used.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import sys
from typing import Any, Dict, Iterable, Iterator, Mapping, Optional, Tuple


BINARY_LABEL_MAPPING: Mapping[str, int] = {
    "st3": 1,
    "mt3": 1,
    "wt3": 1,
    "type-1": 0,
    "type-2": 0,
    "type-4": 0,
    "non-clone": 0,
}


def normalize_label(lbl: str) -> Optional[int]:
    if lbl is None:
        return None
    key = lbl.strip().lower()
    if not key:
        return None
    return BINARY_LABEL_MAPPING.get(key)


def iter_rows_from_csv(path: pathlib.Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        try:
            first = next(reader)
        except StopIteration:
            return

        # Attempt to detect header row
        header = None
        normalized = [c.strip().lower() for c in first]
        if any(c in ("code1", "code2", "label") for c in normalized):
            header = normalized
        else:
            # No header: treat this row as data
            yield {"code1": first[0], "code2": first[1], "label": first[2]}

        if header is not None:
            for row in reader:
                if not row or all(not cell.strip() for cell in row):
                    continue
                # Pad row to header length
                row = row + [""] * (len(header) - len(row))
                yield {header[i]: row[i] for i in range(len(header))}


def iter_rows(path: pathlib.Path) -> Iterator[Dict[str, Any]]:
    ext = path.suffix.lower()
    if ext in (".csv", ".tsv"):
        return iter_rows_from_csv(path)

    if ext in (".jsonl", ".ndjson"):
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                yield json.loads(line)

    raise ValueError(f"Unsupported input file extension: {ext}")


def prepare_dataset(in_path: pathlib.Path, out_path: pathlib.Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as out_file:
        for row in iter_rows(in_path):
            # Normalize row keys
            code1 = None
            code2 = None
            label = None
            for key, value in row.items():
                k = str(key).strip().lower()
                if k in ("code1", "source1", "left", "a"):
                    code1 = value
                elif k in ("code2", "source2", "right", "b"):
                    code2 = value
                elif k in ("label", "type", "clone_type"):
                    label = value

            # Fallback to positional values if it looks like just columns
            if code1 is None or code2 is None or label is None:
                vals = [v for v in row.values()]
                if len(vals) >= 3:
                    code1 = code1 or vals[0]
                    code2 = code2 or vals[1]
                    label = label or vals[2]

            if code1 is None or code2 is None or label is None:
                raise ValueError(
                    f"Unable to parse row, expected at least 3 fields (code1, code2, label): {row}"
                )

            mapped = normalize_label(str(label))
            if mapped is None:
                raise ValueError(f"Unknown label value '{label}' in row {row}")

            out_obj = {"code1": str(code1), "code2": str(code2), "label": mapped}
            out_file.write(json.dumps(out_obj, ensure_ascii=False) + "\n")


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare a labeled dataset for binary clone detection.")
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        type=pathlib.Path,
        help="Path to the raw dataset file (CSV/TSV/JSONL).",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=pathlib.Path("data/processed/binary_clone_pairs.jsonl"),
        type=pathlib.Path,
        help="Output jsonlines file.",
    )
    args = parser.parse_args(argv)

    if not args.input.exists():
        print(f"ERROR: input file does not exist: {args.input}", file=sys.stderr)
        return 2

    prepare_dataset(args.input, args.output)
    print(f"Wrote binary dataset to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
