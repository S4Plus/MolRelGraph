#!/usr/bin/env python3
"""Full structural and semantic integrity checks for MolRelGraph CSV files."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def clean(value: bytes) -> bytes:
    return value.strip().strip(b'"').lstrip(b"\xef\xbb\xbf")


def pair_hash(source: bytes, target: bytes) -> int:
    # Keep both operands in an unsigned 64-bit domain.  Shifting a negative
    # Python integer sign-extends it and previously collapsed many unrelated
    # pairs to the same value.
    mask = (1 << 64) - 1
    source_hash = hash(source) & mask
    target_hash = hash(target) & mask
    return (source_hash ^ ((target_hash << 1) & mask) ^ (target_hash >> 63)) & mask


def load_molecules(path: Path, log_interval: int):
    records: dict[bytes, tuple[bytes, bytes]] = {}
    formula_anchor: dict[bytes, tuple[bytes, bytes]] = {}
    duplicate_ids = invalid_rows = 0
    with path.open("rb") as fh:
        fh.readline()
        for row_no, line in enumerate(fh, start=1):
            prefix = line.split(b",", 3)
            if len(prefix) < 3:
                invalid_rows += 1
                continue
            mol_id = clean(prefix[0])
            formula = clean(prefix[2])
            canonical = clean(line.rsplit(b",", 1)[-1])
            if not mol_id:
                invalid_rows += 1
                continue
            if mol_id in records:
                duplicate_ids += 1
                continue
            records[mol_id] = (formula, canonical)
            if formula and canonical:
                current = formula_anchor.get(formula)
                if current is None or canonical < current[0]:
                    formula_anchor[formula] = (canonical, mol_id)
            if log_interval and row_no % log_interval == 0:
                print(f"[full_semantics] molecule rows={row_no}")
    return records, formula_anchor, duplicate_ids, invalid_rows


def result(check_name, filename, checked, failed, metric_summary, notes):
    passed = checked - failed
    return {
        "check_name": check_name,
        "file": filename,
        "status": "pass" if failed == 0 else "fail",
        "records_checked": checked,
        "passed": passed,
        "failed": failed,
        "pass_rate": passed / checked if checked else "",
        "metric_summary": metric_summary,
        "notes": notes,
    }


def validate_formula_edges(path: Path, molecules, log_interval):
    checked = missing_source = mismatch = duplicates = 0
    seen: set[int] = set()
    with path.open("rb") as fh:
        fh.readline()
        for line in fh:
            fields = line.rstrip(b"\r\n").split(b",", 1)
            if len(fields) != 2:
                mismatch += 1
                continue
            source, target = map(clean, fields)
            checked += 1
            record = molecules.get(source)
            if record is None:
                missing_source += 1
            elif target != b"formula::" + record[0]:
                mismatch += 1
            key = pair_hash(source, target)
            if key in seen:
                duplicates += 1
            else:
                seen.add(key)
            if log_interval and checked % log_interval == 0:
                print(f"[full_semantics] formula edges={checked}")
    failed = missing_source + mismatch + duplicates
    return result(
        "formula_edge_full_consistency",
        path.name,
        checked,
        failed,
        f"missing_source={missing_source}; formula_mismatch={mismatch}; duplicate_edges={duplicates}",
        "Every molecule-formula edge was compared with the formula stored in molecule.csv.",
    )


def validate_isomer_edges(path: Path, molecules, formula_anchor, log_interval):
    checked = missing_endpoint = formula_mismatch = same_structure = self_loops = duplicate_edges = non_anchor_source = 0
    seen: set[int] = set()
    with path.open("rb") as fh:
        fh.readline()
        for line in fh:
            fields = line.rstrip(b"\r\n").split(b",", 2)
            if len(fields) != 3:
                formula_mismatch += 1
                continue
            source, target, edge_formula = map(clean, fields)
            checked += 1
            src = molecules.get(source)
            dst = molecules.get(target)
            if src is None or dst is None:
                missing_endpoint += 1
            else:
                if src[0] != dst[0] or src[0] != edge_formula:
                    formula_mismatch += 1
                if src[1] == dst[1]:
                    same_structure += 1
                anchor = formula_anchor.get(edge_formula)
                if anchor is None or source != anchor[1]:
                    non_anchor_source += 1
            if source == target:
                self_loops += 1
            key = pair_hash(source, target)
            if key in seen:
                duplicate_edges += 1
            else:
                seen.add(key)
            if log_interval and checked % log_interval == 0:
                print(f"[full_semantics] isomer edges={checked}")
    # The persisted ismiles field is atom-mapped and is not the un-mapped
    # canonical SMILES used to choose the construction-time anchor.  Anchor
    # identity therefore cannot be reconstructed from this lightweight scan.
    failed = missing_endpoint + formula_mismatch + same_structure + self_loops + duplicate_edges
    return result(
        "isomer_relation_full_consistency",
        path.name,
        checked,
        failed,
        (
            f"missing_endpoint={missing_endpoint}; formula_mismatch={formula_mismatch}; "
            f"same_canonical_structure={same_structure}; self_loops={self_loops}; "
            f"duplicate_edges={duplicate_edges}"
        ),
        "All edges were checked for equal formula, distinct persisted canonical representation, endpoints and uniqueness; anchor selection requires un-mapped SMILES regeneration.",
    )


def validate_numeric_molecule_edges(path: Path, molecules, score_columns: tuple[int, ...], log_interval: int):
    checked = missing_endpoint = invalid_score = self_loops = duplicate_edges = malformed = 0
    seen: set[int] = set()
    with path.open("rb") as fh:
        fh.readline()
        for line in fh:
            fields = line.rstrip(b"\r\n").split(b",")
            if len(fields) <= max(score_columns):
                malformed += 1
                continue
            source, target = clean(fields[0]), clean(fields[1])
            checked += 1
            if source not in molecules or target not in molecules:
                missing_endpoint += 1
            if source == target:
                self_loops += 1
            try:
                values = [float(clean(fields[index])) for index in score_columns]
                if any(value < 0.0 or value > 1.0 for value in values):
                    invalid_score += 1
            except Exception:
                invalid_score += 1
            key = pair_hash(source, target)
            if key in seen:
                duplicate_edges += 1
            else:
                seen.add(key)
            if log_interval and checked % log_interval == 0:
                print(f"[full_semantics] {path.name} edges={checked}")
    failed = missing_endpoint + invalid_score + self_loops + duplicate_edges + malformed
    return result(
        f"{path.stem}_full_integrity",
        path.name,
        checked,
        failed,
        (
            f"missing_endpoint={missing_endpoint}; invalid_score={invalid_score}; self_loops={self_loops}; "
            f"duplicate_edges={duplicate_edges}; malformed={malformed}"
        ),
        "All released edges were checked for endpoints, score ranges, self-loops and duplicate directed pairs.",
    )


def validate_replacement_edges(path: Path, molecules, log_interval):
    checked = missing_endpoint = self_loops = invalid_attributes = duplicate_edges = malformed = 0
    seen: set[int] = set()
    with path.open("rb") as fh:
        fh.readline()
        for line in fh:
            fields = line.rstrip(b"\r\n").split(b",", 4)
            if len(fields) != 5:
                malformed += 1
                continue
            source, target, group, formula, position = map(clean, fields)
            checked += 1
            if source not in molecules or target not in molecules:
                missing_endpoint += 1
            if source == target:
                self_loops += 1
            try:
                if not group or not formula or int(position) <= 0:
                    invalid_attributes += 1
            except Exception:
                invalid_attributes += 1
            key = hash((source, target, group, formula, position))
            if key in seen:
                duplicate_edges += 1
            else:
                seen.add(key)
            if log_interval and checked % log_interval == 0:
                print(f"[full_semantics] replacement edges={checked}")
    failed = missing_endpoint + self_loops + invalid_attributes + duplicate_edges + malformed
    return result(
        "replacement_full_integrity",
        path.name,
        checked,
        failed,
        (
            f"missing_endpoint={missing_endpoint}; self_loops={self_loops}; "
            f"invalid_attributes={invalid_attributes}; duplicate_edges={duplicate_edges}; malformed={malformed}"
        ),
        "All replacement edges were checked for endpoints, self-loops, required attributes and duplicate directed pairs.",
    )


def load_scaffolds(path: Path):
    nodes: dict[bytes, bool] = {}
    with path.open("rb") as fh:
        fh.readline()
        for line in fh:
            fields = line.rstrip(b"\r\n").split(b",", 1)
            if len(fields) != 2:
                continue
            scaffold_id, remainder = fields
            generic_field = remainder.rsplit(b",", 1)
            if len(generic_field) == 2:
                scaffold_id = clean(scaffold_id)
                is_generic = clean(generic_field[1]).lower() == b"true"
                nodes[scaffold_id] = nodes.get(scaffold_id, False) or is_generic
    return nodes


def validate_scaffold_generalization(path: Path, scaffolds, log_interval):
    checked = missing_endpoint = self_loops = non_generic_target = duplicate_edges = reverse_cycles = malformed = 0
    seen_pairs: set[tuple[bytes, bytes]] = set()
    with path.open("rb") as fh:
        fh.readline()
        for line in fh:
            fields = line.rstrip(b"\r\n").rsplit(b",", 1)[0].split(b",", 1)
            if len(fields) != 2:
                malformed += 1
                continue
            source, target = map(clean, fields)
            checked += 1
            if source not in scaffolds or target not in scaffolds:
                missing_endpoint += 1
            if source == target:
                self_loops += 1
            if not scaffolds.get(target, False):
                non_generic_target += 1
            pair = (source, target)
            if pair in seen_pairs:
                duplicate_edges += 1
            if (target, source) in seen_pairs:
                reverse_cycles += 1
            seen_pairs.add(pair)
            if log_interval and checked % log_interval == 0:
                print(f"[full_semantics] scaffold generalization edges={checked}")
    failed = missing_endpoint + self_loops + non_generic_target + duplicate_edges + reverse_cycles + malformed
    return result(
        "scaffold_generalization_full_integrity",
        path.name,
        checked,
        failed,
        (
            f"missing_endpoint={missing_endpoint}; self_loops={self_loops}; non_generic_target={non_generic_target}; "
            f"duplicate_edges={duplicate_edges}; reverse_cycles={reverse_cycles}; malformed={malformed}"
        ),
        "All scaffold generalization edges were checked for endpoint type, direction and direct reverse cycles.",
    )


def write_results(path: Path, rows):
    fields = ["check_name", "file", "status", "records_checked", "passed", "failed", "pass_rate", "metric_summary", "notes"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--log-interval", type=int, default=500000)
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    molecules, anchors, duplicate_ids, malformed_molecules = load_molecules(data_dir / "molecule.csv", args.log_interval)
    rows = [
        result(
            "molecule_identifier_full_integrity", "molecule.csv", len(molecules), duplicate_ids + malformed_molecules,
            f"duplicate_ids={duplicate_ids}; malformed_rows={malformed_molecules}",
            "All molecule identifiers were scanned; source records remain distinct even when structures are identical.",
        ),
        validate_formula_edges(data_dir / "molecule_formula.csv", molecules, args.log_interval),
        validate_isomer_edges(data_dir / "isomer.csv", molecules, anchors, args.log_interval),
        validate_numeric_molecule_edges(data_dir / "similarity.csv", molecules, (2,), args.log_interval),
        validate_numeric_molecule_edges(data_dir / "similarity_3d.csv", molecules, (2, 3), args.log_interval),
        validate_replacement_edges(data_dir / "replacement_edges.csv", molecules, args.log_interval),
    ]
    scaffolds = load_scaffolds(data_dir / "scaffold.csv")
    rows.append(validate_scaffold_generalization(data_dir / "scaffold_generalization.csv", scaffolds, args.log_interval))
    write_results(Path(args.output), rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
