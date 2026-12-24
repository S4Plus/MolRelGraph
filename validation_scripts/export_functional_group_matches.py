#!/usr/bin/env python3
"""Export complete match-level functional-group/fragment annotations.

The graph-ready edge table intentionally stores a compact position summary.
This optional exporter reruns the released 57-pattern vocabulary and writes one
row per complete RDKit match. Output is sharded and resumable because the full
release can contain many tens of millions of match records.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import multiprocessing
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


QUERIES: list[tuple[str, object]] = []


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--molecule-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    parser.add_argument("--molecules-per-shard", type=int, default=2000)
    parser.add_argument("--max-molecules", type=int, default=0, help="Zero exports the complete file.")
    parser.add_argument("--compression-level", type=int, default=6)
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


def init_worker(patterns: list[str]) -> None:
    from rdkit import Chem

    global QUERIES
    QUERIES = []
    for pattern in patterns:
        query_text = pattern.replace("[*]", "")
        query = Chem.MolFromSmarts(query_text)
        if query is None:
            query = Chem.MolFromSmiles(query_text)
        if query is not None:
            QUERIES.append((f"fg::{pattern}", query))


def process_shard(task: tuple[int, list[tuple[str, str]], str, int]) -> dict[str, object]:
    from rdkit import Chem

    shard_index, rows, output_name, compression_level = task
    output = Path(output_name)
    temporary = output.with_suffix(output.suffix + ".tmp")
    molecule_count = parsed_count = edge_count = match_count = 0
    with gzip.open(temporary, "wt", encoding="utf-8", newline="", compresslevel=compression_level) as handle:
        writer = csv.writer(handle)
        writer.writerow(["molecule_id", "functional_group_id", "match_index", "atom_indices"])
        for molecule_id, smiles in rows:
            molecule_count += 1
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None:
                continue
            parsed_count += 1
            for group_id, query in QUERIES:
                matches = molecule.GetSubstructMatches(query, uniquify=True)
                if not matches:
                    continue
                edge_count += 1
                for match_index, match in enumerate(matches, start=1):
                    writer.writerow([molecule_id, group_id, match_index, ";".join(str(index) for index in match)])
                    match_count += 1
    temporary.replace(output)
    result = {
        "shard_index": shard_index,
        "molecules": molecule_count,
        "parsed_molecules": parsed_count,
        "annotation_edges": edge_count,
        "match_records": match_count,
        "file": output.name,
    }
    sidecar = output.with_suffix(".json")
    sidecar.write_text(json.dumps(result, sort_keys=True, indent=2), encoding="utf-8")
    return result


def iter_shards(molecule_file: Path, output_dir: Path, shard_size: int, max_molecules: int, compression_level: int):
    with molecule_file.open("rb") as handle:
        header = parse_csv_prefix(handle.readline(), 128)
        normalised = [name.lstrip("\ufeff") for name in header]
        id_index = normalised.index("id:ID(molecule)")
        smiles_index = normalised.index("SMILES")
        fields_needed = max(id_index, smiles_index) + 1
        rows: list[tuple[str, str]] = []
        shard_index = 0
        seen = 0
        for line in handle:
            fields = parse_csv_prefix(line, fields_needed)
            if len(fields) < fields_needed:
                continue
            rows.append((fields[id_index], fields[smiles_index]))
            seen += 1
            if len(rows) == shard_size:
                output = output_dir / f"part-{shard_index:06d}.csv.gz"
                if not output.exists() or not output.with_suffix(".json").exists():
                    yield shard_index, rows, str(output), compression_level
                rows = []
                shard_index += 1
            if max_molecules and seen >= max_molecules:
                break
        if rows:
            output = output_dir / f"part-{shard_index:06d}.csv.gz"
            if not output.exists() or not output.with_suffix(".json").exists():
                yield shard_index, rows, str(output), compression_level


def write_manifest(output_dir: Path, pattern_count: int) -> dict[str, object]:
    totals = {
        "molecules": 0,
        "parsed_molecules": 0,
        "annotation_edges": 0,
        "match_records": 0,
    }
    shards = []
    for path in sorted(output_dir.glob("part-*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        shards.append(row)
        for key in totals:
            totals[key] += int(row[key])
    manifest = {
        "schema": ["molecule_id", "functional_group_id", "match_index", "atom_indices"],
        "pattern_count": pattern_count,
        "shard_count": len(shards),
        **totals,
        "position_semantics": "zero-based RDKit atom indices; every atom in every unique match is retained",
        "relationship_to_graph_edge": (
            "Rows expand molecule_functional_group.csv annotations. The graph-ready count and compact positions remain unchanged."
        ),
        "shards": shards,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def main() -> int:
    from product.relationship_produce.constants import COMMON_FUNCTIONAL_GROUPS

    args = parse_args()
    if args.molecules_per_shard <= 0 or args.workers <= 0:
        raise ValueError("molecules-per-shard and workers must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tasks = iter_shards(
        args.molecule_file,
        args.output_dir,
        args.molecules_per_shard,
        args.max_molecules,
        args.compression_level,
    )
    context = multiprocessing.get_context("spawn")
    with context.Pool(args.workers, initializer=init_worker, initargs=(COMMON_FUNCTIONAL_GROUPS,)) as pool:
        for completed, result in enumerate(pool.imap_unordered(process_shard, tasks, chunksize=1), start=1):
            print(
                f"[functional_matches] completed_shards={completed}, shard={result['shard_index']}, "
                f"molecules={result['molecules']}, matches={result['match_records']}",
                flush=True,
            )
    manifest = write_manifest(args.output_dir, len(COMMON_FUNCTIONAL_GROUPS))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
