#!/usr/bin/env python3
"""Keeps only the rows of a CSV whose query is shorter than a character limit, and writes them,
with an added query_length column, to a separate file. The input file is not changed.

    python loadtest/filter_by_query_length.py loadtest/answers/load_test_questions_300_Data_Augmentation.csv
    python loadtest/filter_by_query_length.py input.csv --max-chars 1000 --output short.csv

Default output: <input>_under<max-chars>.csv next to the input.
"""
import argparse
import csv
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path)
    parser.add_argument("--max-chars", type=int, default=1500,
                        help="keep queries with fewer characters than this (default 1500)")
    parser.add_argument("--column", default="query", help="column holding the query (default: query)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    output = args.output or args.input.with_name(f"{args.input.stem}_under{args.max_chars}.csv")
    if output.resolve() == args.input.resolve():
        sys.exit("output must differ from the input")

    with open(args.input, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    if args.column not in fields:
        sys.exit(f"column {args.column!r} not found (have: {fields})")

    for row in rows:
        row["query_length"] = len(row[args.column] or "")
    kept = [row for row in rows if row["query_length"] < args.max_chars]

    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields + ["query_length"])
        writer.writeheader()
        writer.writerows(kept)

    lengths = [row["query_length"] for row in rows]
    print(f"read {len(rows)} rows from {args.input}")
    print(f"query length: min {min(lengths, default=0)}, max {max(lengths, default=0)}, "
          f"average {sum(lengths) / max(len(lengths), 1):.0f} characters")
    print(f"kept {len(kept)} with < {args.max_chars} characters, removed {len(rows) - len(kept)}")
    print(f"saved: {output}")


if __name__ == "__main__":
    main()
