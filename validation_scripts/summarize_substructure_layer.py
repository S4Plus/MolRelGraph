#!/usr/bin/env python3
"""Summarise the released substructure layer and build a review worksheet."""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem


def log(message: str) -> None:
    print(f"[substructure_profile] {message}", flush=True)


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


def load_edges(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append({
                "source_id": row[":START_ID(molecule)"],
                "target_id": row[":END_ID(molecule)"],
                "match_atoms": int(row["match_atoms:int"]),
                "query_heavy_atoms": int(row["query_heavy_atoms:int"]),
            })
    return rows


def fetch_smiles(path: Path, required_ids: set[str]) -> dict[str, str]:
    found: dict[str, str] = {}
    with path.open("rb") as handle:
        header = [field.lstrip("\ufeff") for field in parse_csv_prefix(handle.readline(), 5)]
        smiles_index = header.index("SMILES") if "SMILES" in header else 4
        required_fields = smiles_index + 1
        for line_no, line in enumerate(handle, 1):
            fields = parse_csv_prefix(line, required_fields)
            if len(fields) >= required_fields and fields[0] in required_ids:
                found[fields[0]] = fields[smiles_index]
                if len(found) == len(required_ids):
                    break
            if line_no % 500_000 == 0:
                log(f"molecule rows={line_no:,}; endpoints={len(found):,}/{len(required_ids):,}")
    return found


def named_bin(value: int, bins: list[tuple[int, int | None, str]]) -> str:
    for lower, upper, label in bins:
        if value >= lower and (upper is None or value <= upper):
            return label
    raise ValueError(value)


def profile_row(section: str, category: str, label: str, count: int, denominator: int, notes: str = ""):
    return {
        "section": section,
        "category": category,
        "label": label,
        "count": count,
        "denominator": denominator,
        "fraction": f"{count / denominator:.10f}" if denominator else "",
        "notes": notes,
    }


def write_profile(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["section", "category", "label", "count", "denominator", "fraction", "notes"],
        )
        writer.writeheader()
        writer.writerows(rows)


def quartile_label(value: int) -> str:
    if value <= 9:
        return "Q1: 2-9 heavy atoms"
    if value <= 16:
        return "Q2: 10-16 heavy atoms"
    if value <= 22:
        return "Q3: 17-22 heavy atoms"
    return "Q4: 23-32 heavy atoms"


def degree_label(value: int) -> str:
    return named_bin(value, [
        (1, 1, "degree 1"),
        (2, 5, "degree 2-5"),
        (6, 20, "degree 6-20"),
        (21, None, "degree >20"),
    ])


def build_review(rows, source_degree, smiles, sample_per_stratum: int, seed: int):
    rng = random.Random(seed)
    reservoirs: dict[str, list[dict[str, object]]] = defaultdict(list)
    seen = Counter()
    for row in rows:
        key = f"{quartile_label(int(row['query_heavy_atoms']))} | {degree_label(source_degree[str(row['source_id'])])}"
        seen[key] += 1
        bucket = reservoirs[key]
        if len(bucket) < sample_per_stratum:
            bucket.append(row)
        else:
            index = rng.randrange(seen[key])
            if index < sample_per_stratum:
                bucket[index] = row

    review_rows = []
    case_number = 0
    for stratum in sorted(reservoirs):
        for row in reservoirs[stratum]:
            case_number += 1
            source_id = str(row["source_id"])
            target_id = str(row["target_id"])
            source = Chem.MolFromSmiles(smiles[source_id])
            target = Chem.MolFromSmiles(smiles[target_id])
            match = target.GetSubstructMatch(source) if source is not None and target is not None else ()
            review_rows.append({
                "case_id": f"substructure_{case_number:03d}",
                "stratum": stratum,
                "source_id": source_id,
                "target_id": target_id,
                "source_smiles": smiles[source_id],
                "target_smiles": smiles[target_id],
                "query_heavy_atoms": row["query_heavy_atoms"],
                "target_heavy_atoms": row["target_heavy_atoms"],
                "heavy_atom_increase": row["heavy_atom_increase"],
                "source_out_degree": source_degree[source_id],
                "stored_match_atoms": row["match_atoms"],
                "recomputed_match_atoms": len(match),
                "automatic_exact_match": bool(match),
                "review_decision": "",
                "reviewer_confidence": "",
                "review_comments": "",
            })
    return review_rows


def write_review(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "case_id", "stratum", "source_id", "target_id", "source_smiles", "target_smiles",
        "query_heavy_atoms", "target_heavy_atoms", "heavy_atom_increase", "source_out_degree",
        "stored_match_atoms", "recomputed_match_atoms", "automatic_exact_match",
        "review_decision", "reviewer_confidence", "review_comments",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--substructure-file", type=Path, required=True)
    parser.add_argument("--molecule-file", type=Path, required=True)
    parser.add_argument("--output-profile", type=Path, required=True)
    parser.add_argument("--output-review", type=Path, required=True)
    parser.add_argument("--eligible-molecules", type=int, default=5_098_808)
    parser.add_argument("--sample-per-stratum", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260811)
    args = parser.parse_args()

    rows = load_edges(args.substructure_file)
    source_degree = Counter(str(row["source_id"]) for row in rows)
    target_degree = Counter(str(row["target_id"]) for row in rows)
    source_ids = set(source_degree)
    target_ids = set(target_degree)
    endpoint_ids = source_ids | target_ids
    log(f"edges={len(rows):,}; endpoints={len(endpoint_ids):,}")
    smiles = fetch_smiles(args.molecule_file, endpoint_ids)
    if len(smiles) != len(endpoint_ids):
        raise RuntimeError(f"Missing endpoint SMILES: {len(endpoint_ids) - len(smiles)}")

    molecule_cache = {identifier: Chem.MolFromSmiles(text) for identifier, text in smiles.items()}
    if any(mol is None for mol in molecule_cache.values()):
        raise RuntimeError("At least one endpoint SMILES failed to parse")
    exact_failures = 0
    for row in rows:
        source_id = str(row["source_id"])
        target_id = str(row["target_id"])
        source = molecule_cache[source_id]
        target = molecule_cache[target_id]
        source_heavy = source.GetNumHeavyAtoms()
        target_heavy = target.GetNumHeavyAtoms()
        match = target.GetSubstructMatch(source)
        if not match or len(match) != int(row["match_atoms"]) or source_heavy != int(row["query_heavy_atoms"]):
            exact_failures += 1
        row["target_heavy_atoms"] = target_heavy
        row["heavy_atom_increase"] = target_heavy - source_heavy
    if exact_failures:
        raise RuntimeError(f"Exact validation failures: {exact_failures}")

    profile = [
        profile_row("overview", "records", "directed_edges", len(rows), len(rows)),
        profile_row("overview", "molecule_roles", "unique_sources", len(source_ids), args.eligible_molecules),
        profile_row("overview", "molecule_roles", "unique_targets", len(target_ids), args.eligible_molecules),
        profile_row("overview", "molecule_roles", "unique_endpoints", len(endpoint_ids), args.eligible_molecules),
        profile_row("overview", "molecule_roles", "source_target_overlap", len(source_ids & target_ids), len(endpoint_ids)),
    ]

    query_size_counts = Counter(int(row["query_heavy_atoms"]) for row in rows)
    for size in sorted(query_size_counts):
        profile.append(profile_row("distribution", "query_heavy_atoms", str(size), query_size_counts[size], len(rows)))

    query_quartiles = Counter(quartile_label(int(row["query_heavy_atoms"])) for row in rows)
    for label in ["Q1: 2-9 heavy atoms", "Q2: 10-16 heavy atoms", "Q3: 17-22 heavy atoms", "Q4: 23-32 heavy atoms"]:
        profile.append(profile_row("distribution", "query_size_stratum", label, query_quartiles[label], len(rows)))

    delta_bins = [
        (1, 1, "+1"), (2, 3, "+2 to +3"), (4, 5, "+4 to +5"),
        (6, 10, "+6 to +10"), (11, None, ">+10"),
    ]
    delta_counts = Counter(named_bin(int(row["heavy_atom_increase"]), delta_bins) for row in rows)
    for _lower, _upper, label in delta_bins:
        profile.append(profile_row("distribution", "target_heavy_atom_increase", label, delta_counts[label], len(rows)))

    degree_bins = [(1, 1, "1"), (2, 5, "2-5"), (6, 20, "6-20"), (21, 100, "21-100"), (101, None, ">100")]
    for category, degree_counter in (("source_out_degree", source_degree), ("target_in_degree", target_degree)):
        binned = Counter(named_bin(value, degree_bins) for value in degree_counter.values())
        for _lower, _upper, label in degree_bins:
            profile.append(profile_row("distribution", category, label, binned[label], len(degree_counter), "molecule counts"))

    role_counts = {
        "source_only": len(source_ids - target_ids),
        "target_only": len(target_ids - source_ids),
        "both_roles": len(source_ids & target_ids),
    }
    for label, count in role_counts.items():
        profile.append(profile_row("distribution", "endpoint_role", label, count, len(endpoint_ids)))

    source_degree_values = np.asarray(list(source_degree.values()), dtype=np.int64)
    for quantile, value in zip(("p25", "median", "p75", "p95", "p99", "max"), [
        *np.quantile(source_degree_values, [0.25, 0.5, 0.75, 0.95, 0.99], method="nearest"),
        source_degree_values.max(),
    ]):
        profile.append(profile_row("summary", "source_out_degree", quantile, int(value), 1, "degree statistic"))

    write_profile(args.output_profile, profile)
    review_rows = build_review(rows, source_degree, smiles, args.sample_per_stratum, args.seed)
    write_review(args.output_review, review_rows)
    log(f"profile_rows={len(profile):,}; review_cases={len(review_rows):,}; exact_failures=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
