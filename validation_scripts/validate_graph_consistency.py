#!/usr/bin/env python3
"""Validate MolRelGraph CSV files for release-level graph consistency.

The script performs file-level checks that do not require RDKit:

1. required node and edge files exist;
2. node identifiers can be indexed without duplicates;
3. sampled edge endpoints resolve to existing source and target nodes;
4. record counts are reported for all files.

For very large edge files, endpoint validation is sampled by default. Use
``--max-edges-per-file 0`` to scan every edge, but expect this to be slow for
hundreds of millions of edges.
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
import tempfile
from pathlib import Path


NODE_FILES = {
    "molecule": "molecule.csv",
    "formula": "formula.csv",
    "functional_group": "functional_group.csv",
    "scaffold": "scaffold.csv",
    "reaction_template": "reaction_template.csv",
}

EDGE_FILES = [
    ("molecule_formula.csv", "molecule", "formula"),
    ("molecule_functional_group.csv", "molecule", "functional_group"),
    ("molecule_scaffold.csv", "molecule", "scaffold"),
    ("scaffold_generalization.csv", "scaffold", "scaffold"),
    ("isomer.csv", "molecule", "molecule"),
    ("replacement_edges.csv", "molecule", "molecule"),
    ("similarity.csv", "molecule", "molecule"),
    ("similarity_3d.csv", "molecule", "molecule"),
    ("substructure.csv", "molecule", "molecule"),
    ("molecule_template.csv", "molecule", "reaction_template"),
    ("template_product.csv", "reaction_template", "molecule"),
    ("transform.csv", "molecule", "molecule"),
]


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
        if h.startswith(":END_ID"):
            end = header
    if start is None or end is None:
        raise ValueError(f"missing START_ID/END_ID columns in headers: {headers}")
    return start, end


def create_tables(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    for node_type in NODE_FILES:
        cur.execute(f"CREATE TABLE IF NOT EXISTS node_{node_type} (id TEXT PRIMARY KEY)")
    conn.commit()


def load_node_ids(conn: sqlite3.Connection, node_type: str, path: Path) -> dict[str, int | str]:
    if not path.exists():
        return {"records": 0, "duplicates": 0, "status": "missing"}

    cur = conn.cursor()
    records = 0
    duplicates = 0
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return {"records": 0, "duplicates": 0, "status": "empty"}
        id_col = find_id_column(reader.fieldnames)
        for row in reader:
            mol_id = (row.get(id_col) or "").strip()
            if not mol_id:
                continue
            records += 1
            try:
                cur.execute(f"INSERT INTO node_{node_type} (id) VALUES (?)", (mol_id,))
            except sqlite3.IntegrityError:
                duplicates += 1
            if records % 100000 == 0:
                conn.commit()
    conn.commit()
    return {"records": records, "duplicates": duplicates, "status": "present"}


def exists_id(conn: sqlite3.Connection, node_type: str, value: str) -> bool:
    cur = conn.execute(f"SELECT 1 FROM node_{node_type} WHERE id=? LIMIT 1", (value,))
    return cur.fetchone() is not None


def validate_edge_file(
    conn: sqlite3.Connection,
    data_dir: Path,
    filename: str,
    source_type: str,
    target_type: str,
    max_edges: int,
) -> dict[str, int | str]:
    path = data_dir / filename
    if not path.exists():
        return {
            "file": filename,
            "status": "missing",
            "records_checked": 0,
            "missing_source": 0,
            "missing_target": 0,
        }

    checked = 0
    missing_source = 0
    missing_target = 0
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return {
                "file": filename,
                "status": "empty",
                "records_checked": 0,
                "missing_source": 0,
                "missing_target": 0,
            }
        start_col, end_col = find_endpoint_columns(reader.fieldnames)
        for row in reader:
            if max_edges and checked >= max_edges:
                break
            source = (row.get(start_col) or "").strip()
            target = (row.get(end_col) or "").strip()
            checked += 1
            if not source or not exists_id(conn, source_type, source):
                missing_source += 1
            if not target or not exists_id(conn, target_type, target):
                missing_target += 1
    return {
        "file": filename,
        "status": "present",
        "records_checked": checked,
        "missing_source": missing_source,
        "missing_target": missing_target,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, help="Directory containing MolRelGraph CSV files")
    parser.add_argument("--output", required=True, help="Output validation CSV")
    parser.add_argument(
        "--max-edges-per-file",
        type=int,
        default=100000,
        help="Number of edges to check per edge file. Use 0 to scan all edges.",
    )
    parser.add_argument("--sqlite-db", default="", help="Optional path for the temporary SQLite id index")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    if args.sqlite_db:
        db_path = Path(args.sqlite_db)
        conn = sqlite3.connect(db_path)
        temp_context = None
    else:
        temp_context = tempfile.TemporaryDirectory(prefix="molrelgraph-validation-")
        conn = sqlite3.connect(Path(temp_context.name) / "ids.sqlite")

    try:
        create_tables(conn)
        rows: list[dict[str, str | int]] = []

        for node_type, filename in NODE_FILES.items():
            stats = load_node_ids(conn, node_type, data_dir / filename)
            rows.append(
                {
                    "check_type": "node_ids",
                    "file": filename,
                    "source_type": node_type,
                    "target_type": "",
                    "status": stats["status"],
                    "records_checked": stats["records"],
                    "missing_source": "",
                    "missing_target": "",
                    "duplicates": stats["duplicates"],
                }
            )

        for filename, source_type, target_type in EDGE_FILES:
            stats = validate_edge_file(conn, data_dir, filename, source_type, target_type, args.max_edges_per_file)
            rows.append(
                {
                    "check_type": "edge_endpoints",
                    "file": filename,
                    "source_type": source_type,
                    "target_type": target_type,
                    "status": stats["status"],
                    "records_checked": stats["records_checked"],
                    "missing_source": stats["missing_source"],
                    "missing_target": stats["missing_target"],
                    "duplicates": "",
                }
            )

        with output.open("w", encoding="utf-8", newline="") as fh:
            fieldnames = [
                "check_type",
                "file",
                "source_type",
                "target_type",
                "status",
                "records_checked",
                "missing_source",
                "missing_target",
                "duplicates",
            ]
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    finally:
        conn.close()
        if temp_context is not None:
            temp_context.cleanup()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
