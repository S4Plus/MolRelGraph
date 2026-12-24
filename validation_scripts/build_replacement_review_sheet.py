#!/usr/bin/env python3
"""Build a deterministic, position-stratified replacement review worksheet."""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path


def position_bin(position: int) -> str:
    if position == 1:
        return "position_1"
    if position <= 5:
        return "position_2_5"
    if position <= 10:
        return "position_6_10"
    return "position_gt_10"


def sample_strata(path: Path, seed: int) -> tuple[dict[tuple[str, str], dict[str, str]], dict[tuple[str, str], int]]:
    rng = random.Random(seed)
    selected: dict[tuple[str, str], dict[str, str]] = {}
    counts: dict[tuple[str, str], int] = defaultdict(int)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            try:
                position = int(row["replace_atom:int"])
            except (KeyError, TypeError, ValueError):
                continue
            key = (row["functional_group"], position_bin(position))
            counts[key] += 1
            if counts[key] == 1 or rng.randrange(counts[key]) == 0:
                selected[key] = row
    return selected, counts


def parse_csv_prefix(line: bytes, fields_needed: int) -> list[str]:
    fields: list[bytes] = []
    current = bytearray()
    quoted = False
    index = 0
    while index < len(line):
        value = line[index]
        if value == 34:
            if quoted and index + 1 < len(line) and line[index + 1] == 34:
                current.append(34)
                index += 2
                continue
            quoted = not quoted
        elif value == 44 and not quoted:
            fields.append(bytes(current))
            current.clear()
            if len(fields) >= fields_needed:
                break
        else:
            current.append(value)
        index += 1
    if len(fields) < fields_needed:
        fields.append(bytes(current).rstrip(b"\r\n"))
    return [value.decode("utf-8", errors="replace") for value in fields[:fields_needed]]


def fetch_smiles(path: Path, required_ids: set[str]) -> dict[str, str]:
    found: dict[str, str] = {}
    with path.open("rb") as handle:
        header = parse_csv_prefix(handle.readline(), 5)
        normalised = [name.lstrip("\ufeff") for name in header]
        smiles_index = normalised.index("SMILES")
        fields_needed = smiles_index + 1
        for line in handle:
            fields = parse_csv_prefix(line, fields_needed)
            if len(fields) < fields_needed:
                continue
            molecule_id = fields[0]
            if molecule_id in required_ids:
                found[molecule_id] = fields[smiles_index]
                if len(found) == len(required_ids):
                    break
    return found


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replacement-file", type=Path, required=True)
    parser.add_argument("--molecule-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260711)
    args = parser.parse_args()

    selected, counts = sample_strata(args.replacement_file, args.seed)
    endpoint_names = (":START_ID(molecule)", ":END_ID(molecule)")
    required_ids = {
        row[name]
        for row in selected.values()
        for name in endpoint_names
    }
    smiles = fetch_smiles(args.molecule_file, required_ids)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "functional_group",
        "functional_group_formula",
        "position_stratum",
        "stratum_population",
        "source_id",
        "target_id",
        "replace_atom",
        "source_smiles",
        "target_smiles",
        "automated_round_trip_reference",
        "reviewer_1_position_correct",
        "reviewer_2_position_correct",
        "consensus",
        "review_notes",
    ]
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for key in sorted(selected):
            row = selected[key]
            source_id = row[endpoint_names[0]]
            target_id = row[endpoint_names[1]]
            writer.writerow(
                {
                    "functional_group": row["functional_group"],
                    "functional_group_formula": row["functional_group_formula"],
                    "position_stratum": key[1],
                    "stratum_population": counts[key],
                    "source_id": source_id,
                    "target_id": target_id,
                    "replace_atom": row["replace_atom:int"],
                    "source_smiles": smiles.get(source_id, ""),
                    "target_smiles": smiles.get(target_id, ""),
                    "automated_round_trip_reference": "See deep_relation_validation_final.csv",
                    "reviewer_1_position_correct": "",
                    "reviewer_2_position_correct": "",
                    "consensus": "",
                    "review_notes": "",
                }
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
