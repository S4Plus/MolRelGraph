#!/usr/bin/env python3
"""Summarise molecule-record eligibility and exact released InChIKey multiplicity."""

from __future__ import annotations

import argparse
import csv
import sqlite3
from pathlib import Path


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


def count_records(path: Path, database: Path) -> dict[str, int]:
    if database.exists():
        database.unlink()
    connection = sqlite3.connect(database)
    connection.execute("PRAGMA journal_mode=OFF")
    connection.execute("PRAGMA synchronous=OFF")
    connection.execute("CREATE TABLE structural_key (inchikey TEXT PRIMARY KEY, occurrences INTEGER NOT NULL)")

    counts = {
        "total": 0,
        "smiles": 0,
        "formula": 0,
        "inchikey": 0,
    }
    pending: list[tuple[str]] = []
    with path.open("rb") as handle:
        header = parse_csv_prefix(handle.readline(), 7)
        normalised = [name.lstrip("\ufeff") for name in header]
        indices = {
            "formula": normalised.index("formula"),
            "smiles": normalised.index("SMILES"),
            "inchikey": normalised.index("inchikey"),
        }
        fields_needed = max(indices.values()) + 1
        for line in handle:
            values = parse_csv_prefix(line, fields_needed)
            if len(values) < fields_needed:
                continue
            counts["total"] += 1
            for field in ("smiles", "formula", "inchikey"):
                if values[indices[field]].strip():
                    counts[field] += 1
            key = values[indices["inchikey"]].strip()
            if key:
                pending.append((key,))
            if len(pending) >= 100_000:
                connection.executemany(
                    "INSERT INTO structural_key VALUES (?, 1) "
                    "ON CONFLICT(inchikey) DO UPDATE SET occurrences=occurrences+1",
                    pending,
                )
                connection.commit()
                pending.clear()
    if pending:
        connection.executemany(
            "INSERT INTO structural_key VALUES (?, 1) "
            "ON CONFLICT(inchikey) DO UPDATE SET occurrences=occurrences+1",
            pending,
        )
        connection.commit()
    counts["unique_inchikey"] = connection.execute(
        "SELECT COUNT(*) FROM structural_key"
    ).fetchone()[0]
    counts["duplicated_inchikey_keys"] = connection.execute(
        "SELECT COUNT(*) FROM structural_key WHERE occurrences > 1"
    ).fetchone()[0]
    connection.close()
    return counts


def edge_count(path: Path) -> int:
    with path.open("rb") as handle:
        return max(sum(1 for _line in handle) - 1, 0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--molecule-file", type=Path, required=True)
    parser.add_argument("--molecule-formula-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work-database", type=Path, required=True)
    args = parser.parse_args()

    counts = count_records(args.molecule_file, args.work_database)
    eligible = edge_count(args.molecule_formula_file)
    total = counts["total"]
    rows = [
        ("total_molecular_records", total, total, "Provenance-preserving rows in molecule.csv"),
        ("records_with_nonempty_smiles", counts["smiles"], total, "Rows with a non-empty released SMILES"),
        ("relation_eligible_records", eligible, total, "Rows represented by a molecule-formula edge"),
        ("records_outside_relation_construction", total - eligible, total, "Source records retained outside structure-derived relation construction"),
        ("records_with_nonempty_inchikey", counts["inchikey"], total, "Rows with a non-empty released InChIKey"),
        ("distinct_nonempty_inchikeys", counts["unique_inchikey"], counts["inchikey"], "Distinct exact released structural keys"),
        ("inchikeys_shared_by_multiple_records", counts["duplicated_inchikey_keys"], counts["unique_inchikey"], "Exact keys assigned to multiple provenance-preserving records"),
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value", "denominator", "rate", "interpretation"])
        for metric, value, denominator, interpretation in rows:
            writer.writerow(
                [
                    metric,
                    value,
                    denominator,
                    f"{value / denominator:.8f}" if denominator else "",
                    interpretation,
                ]
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
