#!/usr/bin/env python3
"""Validate replacement edges by reconstructing every released target.

The validator is designed for multi-million-edge releases. It builds a compact
endpoint-SMILES lookup once, processes edges in resumable chunks and writes one
JSON result per completed chunk. The released CSV files are never modified.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import os
import sys
import time
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


LOOKUP: dict[str, str] = {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--molecule-file", type=Path, required=True)
    parser.add_argument("--replacement-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lookup-csv", type=Path)
    parser.add_argument("--chunk-size", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    parser.add_argument("--max-edges", type=int, default=0, help="Zero validates the complete file.")
    parser.add_argument("--log-interval-chunks", type=int, default=25)
    parser.add_argument("--failure-detail-limit", type=int, default=1000)
    return parser.parse_args()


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


def collect_endpoint_ids(path: Path, max_edges: int, log_interval: int = 500000) -> set[str]:
    endpoint_ids: set[str] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        start_col = next(name for name in reader.fieldnames or [] if name.lstrip("\ufeff").startswith(":START_ID"))
        end_col = next(name for name in reader.fieldnames or [] if name.lstrip("\ufeff").startswith(":END_ID"))
        for edge_count, row in enumerate(reader, start=1):
            endpoint_ids.add(row[start_col])
            endpoint_ids.add(row[end_col])
            if log_interval and edge_count % log_interval == 0:
                print(
                    f"[replacement_full] endpoint scan edges={edge_count:,}, unique_ids={len(endpoint_ids):,}",
                    flush=True,
                )
            if max_edges and edge_count >= max_edges:
                break
    return endpoint_ids


def build_lookup_csv(molecule_file: Path, replacement_file: Path, lookup_csv: Path, max_edges: int) -> None:
    needed = collect_endpoint_ids(replacement_file, max_edges)
    lookup_csv.parent.mkdir(parents=True, exist_ok=True)
    temporary = lookup_csv.with_suffix(lookup_csv.suffix + ".building")
    found = 0
    with molecule_file.open("rb") as source, temporary.open("w", encoding="utf-8", newline="") as target:
        header = parse_csv_prefix(source.readline(), 128)
        normalised = [name.lstrip("\ufeff") for name in header]
        id_index = normalised.index("id:ID(molecule)")
        smiles_index = normalised.index("SMILES")
        fields_needed = max(id_index, smiles_index) + 1
        writer = csv.writer(target)
        writer.writerow(["molecule_id", "SMILES"])
        for row_count, line in enumerate(source, start=1):
            fields = parse_csv_prefix(line, fields_needed)
            if len(fields) < fields_needed:
                continue
            molecule_id = fields[id_index]
            if molecule_id in needed:
                writer.writerow([molecule_id, fields[smiles_index]])
                found += 1
            if row_count % 500000 == 0:
                print(
                    f"[replacement_full] molecule scan rows={row_count:,}, found={found:,}/{len(needed):,}",
                    flush=True,
                )
            if found == len(needed):
                break
    temporary.replace(lookup_csv)
    if found != len(needed):
        raise RuntimeError(f"Missing {len(needed) - found:,} replacement endpoint molecules")


def load_lookup(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            result[row["molecule_id"]] = row["SMILES"]
    return result


def init_worker(lookup: dict[str, str]) -> None:
    from rdkit import RDLogger

    global LOOKUP
    RDLogger.DisableLog("rdApp.warning")
    LOOKUP = lookup


def canonical_smiles(Chem, molecule) -> str:
    copy = Chem.Mol(molecule)
    for atom in copy.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(copy, canonical=True, isomericSmiles=True)


def validate_chunk(task: tuple[int, list[tuple[str, str, str, str, str]], int]) -> dict[str, object]:
    from rdkit import Chem
    from product.relationship_produce.chemistry_utils import get_heavy_atom_index_map, replace_hydrogen

    chunk_index, rows, detail_limit = task
    counts: Counter[str] = Counter()
    failures: list[dict[str, str]] = []
    started = time.time()
    for source_id, target_id, group_text, formula, position_text in rows:
        reason = ""
        source = Chem.MolFromSmiles(LOOKUP.get(source_id, ""))
        target = Chem.MolFromSmiles(LOOKUP.get(target_id, ""))
        group = Chem.MolFromSmiles(group_text)
        try:
            position = int(position_text)
        except (TypeError, ValueError):
            position = -1
        if source is None or target is None or group is None or position <= 0:
            reason = "unparseable_input"
        else:
            atom_index = next(
                (
                    atom_idx
                    for atom_idx, heavy_idx in get_heavy_atom_index_map(source).items()
                    if heavy_idx + 1 == position
                ),
                None,
            )
            if atom_index is None:
                reason = "invalid_attachment_position"
            else:
                rebuilt, _, _ = replace_hydrogen(source, atom_index, group)
                if rebuilt is None:
                    reason = "reconstruction_failed"
                elif canonical_smiles(Chem, rebuilt) != canonical_smiles(Chem, target):
                    reason = "target_mismatch"
        if reason:
            counts[reason] += 1
            if len(failures) < detail_limit:
                failures.append(
                    {
                        "source_id": source_id,
                        "target_id": target_id,
                        "functional_group": group_text,
                        "functional_group_formula": formula,
                        "replace_atom": position_text,
                        "failure_reason": reason,
                    }
                )
        else:
            counts["passed"] += 1
    return {
        "chunk_index": chunk_index,
        "records": len(rows),
        "passed": counts.pop("passed", 0),
        "failures": sum(counts.values()),
        "failure_types": dict(sorted(counts.items())),
        "failure_details": failures,
        "elapsed_seconds": round(time.time() - started, 4),
    }


def iter_tasks(path: Path, chunk_size: int, max_edges: int, completed: set[int], detail_limit: int):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        start_col = next(name for name in fieldnames if name.lstrip("\ufeff").startswith(":START_ID"))
        end_col = next(name for name in fieldnames if name.lstrip("\ufeff").startswith(":END_ID"))
        chunk: list[tuple[str, str, str, str, str]] = []
        chunk_index = 0
        seen = 0
        for row in reader:
            seen += 1
            chunk.append(
                (
                    row[start_col],
                    row[end_col],
                    row.get("functional_group", ""),
                    row.get("functional_group_formula", ""),
                    row.get("replace_atom:int", ""),
                )
            )
            if len(chunk) == chunk_size:
                if chunk_index not in completed:
                    yield chunk_index, chunk, detail_limit
                chunk = []
                chunk_index += 1
            if max_edges and seen >= max_edges:
                break
        if chunk and chunk_index not in completed:
            yield chunk_index, chunk, detail_limit


def write_chunk_result(work_dir: Path, result: dict[str, object]) -> None:
    path = work_dir / f"chunk-{int(result['chunk_index']):08d}.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def aggregate(work_dir: Path, output_dir: Path, lookup_count: int) -> dict[str, object]:
    total_records = total_passed = total_failed = 0
    failure_types: Counter[str] = Counter()
    details: list[dict[str, str]] = []
    chunks = sorted(work_dir.glob("chunk-*.json"))
    for path in chunks:
        result = json.loads(path.read_text(encoding="utf-8"))
        total_records += int(result["records"])
        total_passed += int(result["passed"])
        total_failed += int(result["failures"])
        failure_types.update(result["failure_types"])
        details.extend(result["failure_details"])
    summary = {
        "check_name": "replacement_full_round_trip_regeneration",
        "status": "pass" if total_records and total_failed == 0 else "fail" if total_failed else "incomplete",
        "completed_chunks": len(chunks),
        "endpoint_lookup_records": lookup_count,
        "validated_records": total_records,
        "passed": total_passed,
        "failed": total_failed,
        "pass_rate": total_passed / total_records if total_records else None,
        "failure_types": dict(sorted(failure_types.items())),
        "notes": "Every processed target was reconstructed from the released source, substituent and one-based heavy-atom position.",
    }
    (output_dir / "replacement_full_validation.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (output_dir / "replacement_full_validation.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = [
            "check_name", "status", "validated_records", "passed", "failed", "pass_rate", "failure_types", "notes",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(
            {
                field: (
                    json.dumps(summary["failure_types"], sort_keys=True)
                    if field == "failure_types"
                    else summary[field]
                )
                for field in fields
            }
        )
    with (output_dir / "replacement_full_validation_failures.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["source_id", "target_id", "functional_group", "functional_group_formula", "replace_atom", "failure_reason"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(details)
    return summary


def main() -> int:
    args = parse_args()
    if args.chunk_size <= 0 or args.workers <= 0:
        raise ValueError("chunk-size and workers must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    work_dir = args.output_dir / "chunks"
    work_dir.mkdir(parents=True, exist_ok=True)
    lookup_csv = args.lookup_csv or (args.output_dir / "replacement_endpoint_smiles.csv")
    if not lookup_csv.exists():
        build_lookup_csv(args.molecule_file, args.replacement_file, lookup_csv, args.max_edges)
    lookup = load_lookup(lookup_csv)
    completed = {int(path.stem.split("-")[-1]) for path in work_dir.glob("chunk-*.json")}
    print(
        f"[replacement_full] lookup={len(lookup):,}, completed_chunks={len(completed):,}, "
        f"workers={args.workers}, chunk_size={args.chunk_size}",
        flush=True,
    )
    tasks = iter_tasks(
        args.replacement_file,
        args.chunk_size,
        args.max_edges,
        completed,
        args.failure_detail_limit,
    )
    context = multiprocessing.get_context("fork")
    with context.Pool(args.workers, initializer=init_worker, initargs=(lookup,)) as pool:
        for completed_now, result in enumerate(pool.imap(validate_chunk, tasks, chunksize=1), start=1):
            write_chunk_result(work_dir, result)
            if completed_now % args.log_interval_chunks == 0:
                print(
                    f"[replacement_full] new_chunks={completed_now:,}, last_chunk={result['chunk_index']}, "
                    f"last_passed={result['passed']:,}, last_failed={result['failures']:,}",
                    flush=True,
                )
    summary = aggregate(work_dir, args.output_dir, len(lookup))
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0 if summary["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
