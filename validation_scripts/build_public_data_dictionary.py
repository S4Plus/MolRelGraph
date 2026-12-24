#!/usr/bin/env python3
"""Filter MolRelGraph dictionaries to files in the public release manifest."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dictionary", type=Path, required=True)
    parser.add_argument("--detailed-dictionary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--output-detailed", type=Path, required=True)
    args = parser.parse_args()

    public_files = {row["path"] for row in read_rows(args.manifest)}
    summary_rows = [
        row for row in read_rows(args.dictionary)
        if row["file"] in public_files or row["record_type"] == "metadata"
    ]
    detailed_rows = [
        row for row in read_rows(args.detailed_dictionary)
        if row["file"] in public_files
    ]
    write_rows(args.output, summary_rows, list(summary_rows[0]))
    write_rows(args.output_detailed, detailed_rows, list(detailed_rows[0]))
    print(f"public_files={len(public_files)}")
    print(f"summary_rows={len(summary_rows)}")
    print(f"detailed_fields={len(detailed_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
