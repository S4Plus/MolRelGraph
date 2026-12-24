#!/usr/bin/env python3
"""Sample relation-file integrity checks for MolRelGraph.

This validator checks what can be independently verified from the released CSV
tables without rerunning expensive relation generators. It complements
``validate_chemistry_relations_light.py``:

* 3D similarity: endpoint presence, score range and method field integrity.
* Replacement: endpoint presence and replacement-attribute parseability.
* Reaction-template files: explicit header-only or non-empty file status.

These checks do not claim full semantic regeneration of 3D shape scores,
replacement products or simulated reaction-template outputs.
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path


def normalize_header(header: str) -> str:
    return header.strip().lstrip("\ufeff")


def find_id_column(headers: list[str]) -> str:
    for header in headers:
        h = normalize_header(header)
        if h.startswith("id:ID") or h == "id":
            return header
    return headers[0]


def find_endpoint_columns(headers: list[str]) -> tuple[str, str]:
    start = None
    end = None
    for header in headers:
        h = normalize_header(header)
        if h.startswith(":START_ID"):
            start = header
        elif h.startswith(":END_ID"):
            end = header
    if start is None or end is None:
        raise ValueError(f"missing START_ID/END_ID columns in {headers}")
    return start, end


def first_existing(row: dict[str, str], names: list[str]) -> str:
    normalized = {normalize_header(key): key for key in row}
    for name in names:
        key = normalized.get(name)
        if key is not None:
            return (row.get(key) or "").strip()
    return ""


def reservoir_sample(path: Path, sample_size: int, seed: int) -> tuple[list[dict[str, str]], int, list[str]]:
    if not path.exists():
        return [], 0, []
    rng = random.Random(seed)
    sample: list[dict[str, str]] = []
    seen = 0
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        for row in reader:
            seen += 1
            if len(sample) < sample_size:
                sample.append(row)
            else:
                idx = rng.randrange(seen)
                if idx < sample_size:
                    sample[idx] = row
    return sample, seen, fieldnames


def scan_molecule_ids(path: Path, required_ids: set[str], log_interval: int = 500000) -> set[str]:
    found: set[str] = set()
    if not path.exists() or not required_ids:
        return found
    # molecule.csv can contain very large quoted geometry fields. For endpoint
    # membership we only need the first column, so avoid full CSV row parsing.
    with path.open("rb") as fh:
        header = fh.readline()
        if not header:
            return found
        for line_no, line in enumerate(fh, start=1):
            if log_interval and line_no % log_interval == 0:
                print(f"[relation_integrity] scanned molecule rows={line_no}, found_endpoint_ids={len(found)}/{len(required_ids)}")
            mol_id = line.split(b",", 1)[0].decode("utf-8", errors="ignore").strip().lstrip("\ufeff")
            if mol_id in required_ids:
                found.add(mol_id)
                if len(found) == len(required_ids):
                    print(f"[relation_integrity] all sampled endpoint ids found after scanning {line_no} molecule rows")
                    break
    return found


def result(check_name, filename, sampled, valid, passed, failed, skipped, notes, metric_summary=""):
    denominator = passed + failed
    pass_rate = "" if denominator == 0 else round(passed / denominator, 6)
    status = "skipped" if denominator == 0 else ("pass" if failed == 0 else "fail")
    return {
        "check_name": check_name,
        "file": filename,
        "status": status,
        "sampled_records": sampled,
        "valid_input_records": valid,
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "pass_rate": pass_rate,
        "metric_summary": metric_summary,
        "notes": notes,
    }


def parse_float(value: str):
    try:
        return float(value)
    except Exception:
        return None


def validate_similarity_3d(rows: list[dict[str, str]], start_col: str, end_col: str, found_ids: set[str]):
    passed = failed = skipped = valid = 0
    shape_values = []
    usr_values = []
    for row in rows:
        source = (row.get(start_col) or "").strip()
        target = (row.get(end_col) or "").strip()
        shape = parse_float(first_existing(row, ["shape_similarity:float", "shape_similarity"]))
        usr = parse_float(first_existing(row, ["usr_similarity:float", "usr_similarity"]))
        method = first_existing(row, ["method"])
        if not source or not target or shape is None or usr is None:
            skipped += 1
            continue
        valid += 1
        shape_values.append(shape)
        usr_values.append(usr)
        ok = (
            source in found_ids
            and target in found_ids
            and 0.0 <= shape <= 1.0
            and 0.0 <= usr <= 1.0
            and bool(method)
        )
        if ok:
            passed += 1
        else:
            failed += 1
    summary = ""
    if shape_values and usr_values:
        summary = (
            f"shape_min={min(shape_values):.6g}; shape_max={max(shape_values):.6g}; "
            f"usr_min={min(usr_values):.6g}; usr_max={max(usr_values):.6g}"
        )
    return result(
        "similarity_3d_edge_integrity",
        "similarity_3d.csv",
        len(rows),
        valid,
        passed,
        failed,
        skipped,
        "Checked sampled 3D similarity endpoints, score ranges and method fields. This is not full shape-score regeneration.",
        summary,
    )


def validate_replacement(rows: list[dict[str, str]], start_col: str, end_col: str, found_ids: set[str]):
    passed = failed = skipped = valid = 0
    replace_atoms = []
    for row in rows:
        source = (row.get(start_col) or "").strip()
        target = (row.get(end_col) or "").strip()
        fg = first_existing(row, ["functional_group"])
        formula = first_existing(row, ["functional_group_formula"])
        atom_raw = first_existing(row, ["replace_atom:int", "replace_atom"])
        try:
            atom_idx = int(atom_raw)
        except Exception:
            atom_idx = None
        if not source or not target:
            skipped += 1
            continue
        valid += 1
        if atom_idx is not None:
            replace_atoms.append(atom_idx)
        ok = source in found_ids and target in found_ids and bool(fg) and bool(formula) and atom_idx is not None and atom_idx > 0
        if ok:
            passed += 1
        else:
            failed += 1
    summary = ""
    if replace_atoms:
        summary = f"replace_atom_min={min(replace_atoms)}; replace_atom_max={max(replace_atoms)}"
    return result(
        "replacement_edge_integrity",
        "replacement_edges.csv",
        len(rows),
        valid,
        passed,
        failed,
        skipped,
        "Checked sampled replacement endpoints and replacement attribute parseability. This is not full product regeneration.",
        summary,
    )


def file_status(data_dir: Path, filename: str, check_name: str):
    path = data_dir / filename
    if not path.exists():
        return result(check_name, filename, 0, 0, 0, 1, 0, "Expected file is missing.")
    rows, total, _ = reservoir_sample(path, 1, 1)
    if total == 0:
        return result(check_name, filename, 0, 0, 0, 0, 0, "File exists and contains only a header row.")
    return result(check_name, filename, total, total, total, 0, 0, "File exists and contains records.")


def write_results(path: Path, rows: list[dict[str, object]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "check_name",
        "file",
        "status",
        "sampled_records",
        "valid_input_records",
        "passed",
        "failed",
        "skipped",
        "pass_rate",
        "metric_summary",
        "notes",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sample-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=29)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    sampled_3d, _, headers_3d = reservoir_sample(data_dir / "similarity_3d.csv", args.sample_size, args.seed)
    sampled_repl, _, headers_repl = reservoir_sample(data_dir / "replacement_edges.csv", args.sample_size, args.seed + 1)

    required_ids: set[str] = set()
    headers: dict[str, tuple[str, str]] = {}
    if headers_3d:
        headers["similarity_3d.csv"] = find_endpoint_columns(headers_3d)
        for row in sampled_3d:
            start, end = headers["similarity_3d.csv"]
            required_ids.update([(row.get(start) or "").strip(), (row.get(end) or "").strip()])
    if headers_repl:
        headers["replacement_edges.csv"] = find_endpoint_columns(headers_repl)
        for row in sampled_repl:
            start, end = headers["replacement_edges.csv"]
            required_ids.update([(row.get(start) or "").strip(), (row.get(end) or "").strip()])
    required_ids.discard("")

    found_ids = scan_molecule_ids(data_dir / "molecule.csv", required_ids)

    rows = []
    if sampled_3d and "similarity_3d.csv" in headers:
        rows.append(validate_similarity_3d(sampled_3d, *headers["similarity_3d.csv"], found_ids))
    else:
        rows.append(result("similarity_3d_edge_integrity", "similarity_3d.csv", 0, 0, 0, 0, 0, "No positive 3D similarity records were available for sampling."))

    if sampled_repl and "replacement_edges.csv" in headers:
        rows.append(validate_replacement(sampled_repl, *headers["replacement_edges.csv"], found_ids))
    else:
        rows.append(result("replacement_edge_integrity", "replacement_edges.csv", 0, 0, 0, 0, 0, "No positive replacement records were available for sampling."))

    rows.append(file_status(data_dir, "reaction_template.csv", "reaction_template_file_status"))
    rows.append(file_status(data_dir, "molecule_template.csv", "molecule_template_file_status"))
    rows.append(file_status(data_dir, "template_product.csv", "template_product_file_status"))
    rows.append(file_status(data_dir, "transform.csv", "transform_file_status"))

    write_results(Path(args.output), rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
