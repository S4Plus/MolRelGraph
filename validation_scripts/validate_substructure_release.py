#!/usr/bin/env python3
"""Exhaustively validate a populated MolRelGraph substructure edge file."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase


EXPECTED_HEADER = [
    ":START_ID(molecule)",
    ":END_ID(molecule)",
    "match_atoms:int",
    "query_heavy_atoms:int",
]


def log(message: str) -> None:
    print(f"[substructure_validation] {message}", flush=True)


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


def load_edges(path: Path):
    rows: list[tuple[str, str, int, int]] = []
    malformed = 0
    duplicate = 0
    self_loops = 0
    nonpositive_attributes = 0
    seen: set[tuple[str, str]] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, [])
        if header != EXPECTED_HEADER:
            raise ValueError(f"Unexpected header: {header}")
        for line_no, fields in enumerate(reader, 2):
            if len(fields) != 4:
                malformed += 1
                continue
            source, target = fields[0], fields[1]
            try:
                match_atoms = int(fields[2])
                query_heavy_atoms = int(fields[3])
            except ValueError:
                malformed += 1
                continue
            pair = (source, target)
            if pair in seen:
                duplicate += 1
            else:
                seen.add(pair)
            if source == target:
                self_loops += 1
            if match_atoms <= 0 or query_heavy_atoms <= 0:
                nonpositive_attributes += 1
            rows.append((source, target, match_atoms, query_heavy_atoms))
            if line_no % 20_000 == 0:
                log(f"edge rows loaded={line_no - 1:,}")
    return rows, {
        "malformed_records": malformed,
        "duplicate_directed_pairs": duplicate,
        "self_loops": self_loops,
        "nonpositive_attributes": nonpositive_attributes,
    }


def fetch_smiles(path: Path, required_ids: set[str]) -> dict[str, str]:
    found: dict[str, str] = {}
    with path.open("rb") as handle:
        header = parse_csv_prefix(handle.readline(), 5)
        normalised = [field.lstrip("\ufeff") for field in header]
        smiles_index = normalised.index("SMILES") if "SMILES" in normalised else 4
        required_fields = smiles_index + 1
        for line_no, line in enumerate(handle, 1):
            fields = parse_csv_prefix(line, required_fields)
            if len(fields) >= required_fields and fields[0] in required_ids:
                found[fields[0]] = fields[smiles_index]
                if len(found) == len(required_ids):
                    break
            if line_no % 500_000 == 0:
                log(f"molecule rows={line_no:,}; endpoints found={len(found):,}/{len(required_ids):,}")
    return found


def validate_edges(rows, smiles):
    counters = Counter()
    source_counts = Counter()
    target_counts = Counter()
    heavy_values: list[int] = []
    for index, (source_id, target_id, match_atoms, query_heavy_atoms) in enumerate(rows, 1):
        source_text = smiles.get(source_id, "")
        target_text = smiles.get(target_id, "")
        if not source_text or not target_text:
            counters["missing_endpoint"] += 1
            continue
        source = Chem.MolFromSmiles(source_text)
        target = Chem.MolFromSmiles(target_text)
        if source is None or target is None:
            counters["unparseable_endpoint"] += 1
            continue
        source_heavy = source.GetNumHeavyAtoms()
        target_heavy = target.GetNumHeavyAtoms()
        if source_heavy != query_heavy_atoms:
            counters["query_heavy_atom_mismatch"] += 1
            continue
        if target_heavy <= source_heavy:
            counters["non_strict_size_direction"] += 1
            continue
        match = target.GetSubstructMatch(source)
        if not match:
            counters["exact_match_failure"] += 1
            continue
        # Explicit hydrogen atoms can be present in the query match while the
        # separately stored query size intentionally counts heavy atoms only.
        if len(match) != match_atoms:
            counters["match_attribute_mismatch"] += 1
            continue
        counters["passed"] += 1
        source_counts[source_id] += 1
        target_counts[target_id] += 1
        heavy_values.append(query_heavy_atoms)
        if index % 10_000 == 0:
            log(f"exact checks={index:,}/{len(rows):,}; passed={counters['passed']:,}")
    return counters, source_counts, target_counts, heavy_values


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--substructure-file", type=Path, required=True)
    parser.add_argument("--molecule-file", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    rows, file_checks = load_edges(args.substructure_file)
    required_ids = {row[index] for row in rows for index in (0, 1)}
    log(f"loaded edges={len(rows):,}; unique endpoint IDs={len(required_ids):,}")
    smiles = fetch_smiles(args.molecule_file, required_ids)
    counters, source_counts, target_counts, heavy_values = validate_edges(rows, smiles)

    failures = sum(file_checks.values()) + sum(
        value for key, value in counters.items() if key != "passed"
    )
    passed = counters["passed"]
    status = "pass" if passed == len(rows) and failures == 0 else "fail"
    values = np.asarray(heavy_values, dtype=np.int32)
    summary = {
        "check_name": "substructure_full_exact_match",
        "file": args.substructure_file.name,
        "status": status,
        "records_checked": len(rows),
        "passed": passed,
        "failed": failures,
        "pass_rate": passed / len(rows) if rows else 0.0,
        "unique_source_molecules": len(source_counts),
        "unique_target_molecules": len(target_counts),
        "unique_endpoint_molecules": len(required_ids),
        "missing_endpoint_ids": len(required_ids - smiles.keys()),
        "query_heavy_atoms_min": int(values.min()) if values.size else None,
        "query_heavy_atoms_median": float(np.median(values)) if values.size else None,
        "query_heavy_atoms_max": int(values.max()) if values.size else None,
        "max_edges_per_source": max(source_counts.values(), default=0),
        "file_checks": file_checks,
        "chemistry_failure_counts": dict(counters),
        "rdkit_version": rdBase.rdkitVersion,
        "formal_definition": (
            "Directed candidate-bounded containment edge accepted only when the target has an exact "
            "RDKit substructure match to the strictly smaller source molecule."
        ),
    }
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as handle:
        fields = [
            "check_name", "file", "status", "records_checked", "passed", "failed", "pass_rate",
            "unique_source_molecules", "unique_target_molecules", "unique_endpoint_molecules",
            "missing_endpoint_ids", "query_heavy_atoms_min", "query_heavy_atoms_median",
            "query_heavy_atoms_max", "max_edges_per_source", "notes",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow({
            **{field: summary.get(field, "") for field in fields},
            "notes": summary["formal_definition"],
        })
    args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(json.dumps(summary, ensure_ascii=False))
    return 0 if status == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
