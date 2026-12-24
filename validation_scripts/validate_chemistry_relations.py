#!/usr/bin/env python3
"""Sample chemistry-level validation for MolRelGraph CSV releases.

This script complements ``validate_graph_consistency.py``. The consistency
validator checks whether graph endpoints exist; this script checks whether a
sample of chemical relations can be independently recomputed with RDKit.

The script is intentionally conservative. Checks that cannot be recomputed from
the released CSV files are reported as ``skipped`` rather than treated as
successful. This prevents manuscript validation values from being inferred or
invented.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sqlite3
import tempfile
from pathlib import Path
from typing import Iterable


MOLECULE_FILE = "molecule.csv"
FUNCTIONAL_GROUP_FILE = "functional_group.csv"
SCAFFOLD_FILE = "scaffold.csv"


def load_rdkit():
    try:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import rdMolDescriptors
        from rdkit.Chem.Scaffolds import MurckoScaffold
    except Exception as exc:  # pragma: no cover - depends on local env
        raise RuntimeError(
            "RDKit is required for chemistry-level validation. "
            "Install RDKit in the active Python environment before running this script."
        ) from exc
    return Chem, DataStructs, rdMolDescriptors, MurckoScaffold


def normalize_header(header: str) -> str:
    return header.strip().lstrip("\ufeff")


def first_existing(row: dict[str, str], candidates: Iterable[str]) -> str:
    normalized = {normalize_header(key): key for key in row}
    for candidate in candidates:
        key = normalized.get(candidate)
        if key is not None:
            return (row.get(key) or "").strip()
    return ""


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
        raise ValueError(f"missing START_ID/END_ID columns in {headers}")
    return start, end


def read_csv_rows(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            yield row


def reservoir_sample_csv(path: Path, sample_size: int, seed: int) -> list[dict[str, str]]:
    if sample_size <= 0 or not path.exists():
        return []

    rng = random.Random(seed)
    sample: list[dict[str, str]] = []
    seen = 0
    for row in read_csv_rows(path):
        seen += 1
        if len(sample) < sample_size:
            sample.append(row)
            continue
        idx = rng.randrange(seen)
        if idx < sample_size:
            sample[idx] = row
    return sample


def create_molecule_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS molecule (
            id TEXT PRIMARY KEY,
            smiles TEXT,
            ismiles TEXT,
            formula TEXT
        )
        """
    )
    conn.commit()


def load_molecules(
    conn: sqlite3.Connection,
    molecule_csv: Path,
    sample_size: int,
    seed: int,
) -> tuple[int, int, list[dict[str, str]]]:
    create_molecule_table(conn)
    rng = random.Random(seed)
    sample: list[dict[str, str]] = []
    records = 0
    duplicates = 0

    with molecule_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return records, duplicates, sample
        id_col = find_id_column(reader.fieldnames)
        for row in reader:
            mol_id = (row.get(id_col) or "").strip()
            if not mol_id:
                continue
            smiles = first_existing(row, ["SMILES", "smiles"])
            ismiles = first_existing(row, ["ismiles", "canonical_smiles"])
            formula = first_existing(row, ["formula"])
            records += 1
            try:
                conn.execute(
                    "INSERT INTO molecule (id, smiles, ismiles, formula) VALUES (?, ?, ?, ?)",
                    (mol_id, smiles, ismiles, formula),
                )
            except sqlite3.IntegrityError:
                duplicates += 1
            if sample_size > 0:
                sample_row = {"id": mol_id, "SMILES": smiles, "ismiles": ismiles, "formula": formula}
                if len(sample) < sample_size:
                    sample.append(sample_row)
                else:
                    idx = rng.randrange(records)
                    if idx < sample_size:
                        sample[idx] = sample_row
            if records % 100000 == 0:
                conn.commit()
    conn.commit()
    return records, duplicates, sample


def get_molecule(conn: sqlite3.Connection, mol_id: str) -> dict[str, str] | None:
    cur = conn.execute("SELECT id, smiles, ismiles, formula FROM molecule WHERE id=? LIMIT 1", (mol_id,))
    row = cur.fetchone()
    if row is None:
        return None
    return {"id": row[0], "SMILES": row[1] or "", "ismiles": row[2] or "", "formula": row[3] or ""}


def load_node_map(path: Path, fields: list[str]) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    nodes: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return nodes
        id_col = find_id_column(reader.fieldnames)
        for row in reader:
            node_id = (row.get(id_col) or "").strip()
            if not node_id:
                continue
            nodes[node_id] = {field: first_existing(row, [field]) for field in fields}
    return nodes


def result_row(
    check_name: str,
    file_name: str,
    sampled: int,
    valid_input: int,
    passed: int,
    failed: int,
    skipped: int,
    notes: str,
    metric_summary: str = "",
) -> dict[str, str | int | float]:
    denominator = passed + failed
    pass_rate = "" if denominator == 0 else round(passed / denominator, 6)
    status = "skipped" if denominator == 0 else ("pass" if failed == 0 else "fail")
    return {
        "check_name": check_name,
        "file": file_name,
        "status": status,
        "sampled_records": sampled,
        "valid_input_records": valid_input,
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "pass_rate": pass_rate,
        "metric_summary": metric_summary,
        "notes": notes,
    }


def mol_from_record(Chem, rec: dict[str, str]):
    smiles = (rec.get("ismiles") or rec.get("SMILES") or "").strip()
    if not smiles:
        return None
    return Chem.MolFromSmiles(smiles)


def canonical_smiles(Chem, smiles: str) -> str:
    if not smiles:
        return ""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def construction_ismiles(Chem, smiles: str) -> str:
    if not smiles:
        return ""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    mapped = Chem.Mol(mol)
    heavy_index = 0
    for atom in mapped.GetAtoms():
        if atom.GetAtomicNum() > 1:
            heavy_index += 1
            atom.SetAtomMapNum(heavy_index)
        else:
            atom.SetAtomMapNum(0)
    without_h = Chem.RemoveHs(mapped, sanitize=False)
    try:
        Chem.SanitizeMol(without_h)
    except Exception:
        try:
            Chem.SanitizeMol(mapped)
            without_h = mapped
        except Exception:
            return Chem.MolToSmiles(mol)
    return Chem.MolToSmiles(without_h)


def validate_molecule_identity(Chem, rdMolDescriptors, molecule_sample: list[dict[str, str]]) -> list[dict[str, str | int | float]]:
    sampled = len(molecule_sample)
    canonical_valid = 0
    canonical_passed = 0
    canonical_failed = 0
    formula_valid = 0
    formula_passed = 0
    formula_failed = 0
    skipped = 0

    for rec in molecule_sample:
        mol = mol_from_record(Chem, rec)
        if mol is None:
            skipped += 1
            continue
        source_smiles = (rec.get("SMILES") or rec.get("ismiles") or "").strip()
        stored_ismiles = (rec.get("ismiles") or "").strip()
        stored_formula = (rec.get("formula") or "").strip()

        if source_smiles and stored_ismiles:
            canonical_valid += 1
            recomputed = construction_ismiles(Chem, source_smiles)
            if recomputed and recomputed == stored_ismiles:
                canonical_passed += 1
            else:
                canonical_failed += 1

        if stored_formula:
            formula_valid += 1
            recomputed_formula = rdMolDescriptors.CalcMolFormula(mol)
            if recomputed_formula == stored_formula:
                formula_passed += 1
            else:
                formula_failed += 1

    return [
        result_row(
            "construction_smiles_regeneration",
            MOLECULE_FILE,
            sampled,
            canonical_valid,
            canonical_passed,
            canonical_failed,
            skipped + (sampled - canonical_valid - skipped),
            "Independently regenerated the released atom-mapped construction SMILES from source SMILES.",
        ),
        result_row(
            "formula_regeneration",
            MOLECULE_FILE,
            sampled,
            formula_valid,
            formula_passed,
            formula_failed,
            skipped + (sampled - formula_valid - skipped),
            "Recomputed RDKit molecular formula from released molecule SMILES and compared with stored formula.",
        ),
    ]


def validate_molecule_formula_edges(Chem, rdMolDescriptors, conn: sqlite3.Connection, data_dir: Path, sample_size: int, seed: int):
    path = data_dir / "molecule_formula.csv"
    sampled_rows = reservoir_sample_csv(path, sample_size, seed)
    if not sampled_rows:
        return result_row("molecule_formula_edge_formula", "molecule_formula.csv", 0, 0, 0, 0, 0, "No sampled rows.")

    passed = failed = skipped = valid = 0
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        start_col, end_col = find_endpoint_columns(reader.fieldnames or [])
    for row in sampled_rows:
        mol_id = (row.get(start_col) or "").strip()
        formula_id = (row.get(end_col) or "").strip()
        mol_rec = get_molecule(conn, mol_id)
        if mol_rec is None or not formula_id.startswith("formula::"):
            skipped += 1
            continue
        mol = mol_from_record(Chem, mol_rec)
        if mol is None:
            skipped += 1
            continue
        valid += 1
        expected_formula = formula_id.split("formula::", 1)[1]
        if rdMolDescriptors.CalcMolFormula(mol) == expected_formula:
            passed += 1
        else:
            failed += 1
    return result_row(
        "molecule_formula_edge_formula",
        "molecule_formula.csv",
        len(sampled_rows),
        valid,
        passed,
        failed,
        skipped,
        "Recomputed source molecule formula and compared with formula node identifier.",
    )


def build_functional_group_query(Chem, fg_smiles: str):
    query_smiles = fg_smiles.replace("[*]", "")
    if not query_smiles:
        return None
    query = Chem.MolFromSmarts(query_smiles)
    if query is None:
        query = Chem.MolFromSmiles(query_smiles)
    return query


def validate_functional_group_edges(Chem, conn: sqlite3.Connection, data_dir: Path, sample_size: int, seed: int):
    edge_path = data_dir / "molecule_functional_group.csv"
    fg_nodes = load_node_map(data_dir / FUNCTIONAL_GROUP_FILE, ["smiles", "formula"])
    sampled_rows = reservoir_sample_csv(edge_path, sample_size, seed)
    if not sampled_rows:
        return result_row("functional_group_substructure_match", "molecule_functional_group.csv", 0, 0, 0, 0, 0, "No sampled rows.")

    with edge_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        start_col, end_col = find_endpoint_columns(reader.fieldnames or [])

    query_cache = {}
    passed = failed = skipped = valid = 0
    for row in sampled_rows:
        mol_id = (row.get(start_col) or "").strip()
        fg_id = (row.get(end_col) or "").strip()
        mol_rec = get_molecule(conn, mol_id)
        fg = fg_nodes.get(fg_id)
        if mol_rec is None or fg is None:
            skipped += 1
            continue
        mol = mol_from_record(Chem, mol_rec)
        if mol is None:
            skipped += 1
            continue
        query = query_cache.get(fg_id)
        if query is None and fg_id not in query_cache:
            query = build_functional_group_query(Chem, fg.get("smiles", ""))
            query_cache[fg_id] = query
        if query is None:
            skipped += 1
            continue
        valid += 1
        if mol.HasSubstructMatch(query):
            passed += 1
        else:
            failed += 1
    return result_row(
        "functional_group_substructure_match",
        "molecule_functional_group.csv",
        len(sampled_rows),
        valid,
        passed,
        failed,
        skipped,
        "Recomputed SMARTS/SMILES substructure match for sampled molecule-functional_group edges.",
    )


def validate_scaffold_edges(Chem, MurckoScaffold, conn: sqlite3.Connection, data_dir: Path, sample_size: int, seed: int):
    edge_path = data_dir / "molecule_scaffold.csv"
    scaffold_nodes = load_node_map(data_dir / SCAFFOLD_FILE, ["smiles", "is_generic:boolean", "is_generic"])
    sampled_rows = reservoir_sample_csv(edge_path, sample_size, seed)
    if not sampled_rows:
        return result_row("murcko_scaffold_match", "molecule_scaffold.csv", 0, 0, 0, 0, 0, "No sampled rows.")

    with edge_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        start_col, end_col = find_endpoint_columns(reader.fieldnames or [])

    passed = failed = skipped = valid = 0
    for row in sampled_rows:
        mol_id = (row.get(start_col) or "").strip()
        scaffold_id = (row.get(end_col) or "").strip()
        mol_rec = get_molecule(conn, mol_id)
        scaffold = scaffold_nodes.get(scaffold_id)
        if mol_rec is None or scaffold is None:
            skipped += 1
            continue
        mol = mol_from_record(Chem, mol_rec)
        target_smiles = scaffold.get("smiles", "")
        if mol is None or not target_smiles:
            skipped += 1
            continue
        try:
            scaffold_mol = MurckoScaffold.GetScaffoldForMol(mol)
            target = canonical_smiles(Chem, target_smiles)
            recomputed = Chem.MolToSmiles(scaffold_mol, canonical=True, isomericSmiles=True) if scaffold_mol is not None else ""
        except Exception:
            skipped += 1
            continue
        valid += 1
        if target and recomputed == target:
            passed += 1
        else:
            failed += 1
    return result_row(
        "murcko_scaffold_match",
        "molecule_scaffold.csv",
        len(sampled_rows),
        valid,
        passed,
        failed,
        skipped,
        "Recomputed RDKit Murcko scaffold and compared with target scaffold SMILES.",
    )


def morgan_fp(Chem, rdMolDescriptors, mol, fingerprint_bits: int):
    if mol is None:
        return None
    return rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, 2, nBits=fingerprint_bits)


def validate_similarity_edges(Chem, DataStructs, rdMolDescriptors, conn, data_dir, sample_size, seed, fingerprint_bits, score_tolerance):
    edge_path = data_dir / "similarity.csv"
    sampled_rows = reservoir_sample_csv(edge_path, sample_size, seed)
    if not sampled_rows:
        return result_row("similarity_2d_tanimoto", "similarity.csv", 0, 0, 0, 0, 0, "No sampled rows.")

    with edge_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        start_col, end_col = find_endpoint_columns(reader.fieldnames or [])

    fp_cache = {}
    passed = failed = skipped = valid = 0
    abs_errors = []
    for row in sampled_rows:
        source_id = (row.get(start_col) or "").strip()
        target_id = (row.get(end_col) or "").strip()
        stored_raw = first_existing(row, ["similarity:float", "similarity"])
        try:
            stored_score = float(stored_raw)
        except Exception:
            skipped += 1
            continue
        fps = []
        for mol_id in (source_id, target_id):
            if mol_id not in fp_cache:
                rec = get_molecule(conn, mol_id)
                mol = mol_from_record(Chem, rec) if rec else None
                fp_cache[mol_id] = morgan_fp(Chem, rdMolDescriptors, mol, fingerprint_bits)
            fps.append(fp_cache[mol_id])
        if fps[0] is None or fps[1] is None:
            skipped += 1
            continue
        valid += 1
        recomputed = float(DataStructs.TanimotoSimilarity(fps[0], fps[1]))
        err = abs(recomputed - stored_score)
        abs_errors.append(err)
        if err <= score_tolerance:
            passed += 1
        else:
            failed += 1
    metric_summary = ""
    if abs_errors:
        metric_summary = (
            f"mean_abs_error={sum(abs_errors) / len(abs_errors):.6g}; "
            f"max_abs_error={max(abs_errors):.6g}; tolerance={score_tolerance}"
        )
    return result_row(
        "similarity_2d_tanimoto",
        "similarity.csv",
        len(sampled_rows),
        valid,
        passed,
        failed,
        skipped,
        "Recomputed Morgan fingerprint Tanimoto similarity for sampled similarity edges.",
        metric_summary,
    )


def validate_substructure_edges(Chem, conn, data_dir, sample_size, seed):
    edge_path = data_dir / "substructure.csv"
    sampled_rows = reservoir_sample_csv(edge_path, sample_size, seed)
    if not sampled_rows:
        return result_row("substructure_exact_match", "substructure.csv", 0, 0, 0, 0, 0, "No sampled rows.")

    with edge_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        start_col, end_col = find_endpoint_columns(reader.fieldnames or [])

    mol_cache = {}
    passed = failed = skipped = valid = 0
    for row in sampled_rows:
        query_id = (row.get(start_col) or "").strip()
        target_id = (row.get(end_col) or "").strip()
        for mol_id in (query_id, target_id):
            if mol_id not in mol_cache:
                rec = get_molecule(conn, mol_id)
                mol_cache[mol_id] = mol_from_record(Chem, rec) if rec else None
        query_mol = mol_cache.get(query_id)
        target_mol = mol_cache.get(target_id)
        if query_mol is None or target_mol is None:
            skipped += 1
            continue
        valid += 1
        if target_mol.HasSubstructMatch(query_mol):
            passed += 1
        else:
            failed += 1
    return result_row(
        "substructure_exact_match",
        "substructure.csv",
        len(sampled_rows),
        valid,
        passed,
        failed,
        skipped,
        "Checked whether the target molecule contains the source molecule as an exact RDKit substructure.",
    )


def validate_similarity_3d_placeholder(data_dir: Path, sample_size: int, seed: int):
    edge_path = data_dir / "similarity_3d.csv"
    sampled_rows = reservoir_sample_csv(edge_path, sample_size, seed)
    notes = (
        "Sampled rows are present, but robust independent 3D validation requires released coordinates "
        "with atom identity/order or persisted 3D descriptors. This script does not infer those values."
    )
    return result_row(
        "similarity_3d_recomputable_from_release",
        "similarity_3d.csv",
        len(sampled_rows),
        0,
        0,
        0,
        len(sampled_rows),
        notes,
    )


def validate_reaction_template_placeholder(data_dir: Path, sample_size: int, seed: int):
    transform_path = data_dir / "transform.csv"
    sampled_rows = reservoir_sample_csv(transform_path, sample_size, seed)
    notes = (
        "Sampled transform rows are present, but independent reaction-template validation requires "
        "the exact template execution code and template parameterisation. Reported as skipped here."
    )
    return result_row(
        "reaction_template_recomputable_from_release",
        "transform.csv",
        len(sampled_rows),
        0,
        0,
        0,
        len(sampled_rows),
        notes,
    )


def write_results(path: Path, rows: list[dict[str, str | int | float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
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
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, help="Directory containing final MolRelGraph CSV files")
    parser.add_argument("--output", required=True, help="Output chemistry validation CSV")
    parser.add_argument("--sample-size", type=int, default=1000, help="Rows to sample per validation target")
    parser.add_argument("--seed", type=int, default=13, help="Reservoir sampling seed")
    parser.add_argument("--fingerprint-bits", type=int, default=2048, help="Morgan fingerprint size for 2D validation")
    parser.add_argument("--score-tolerance", type=float, default=0.02, help="Allowed absolute error for stored similarity")
    parser.add_argument("--sqlite-db", default="", help="Optional molecule index SQLite path")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    molecule_csv = data_dir / MOLECULE_FILE
    if not molecule_csv.exists():
        raise FileNotFoundError(f"missing required file: {molecule_csv}")

    Chem, DataStructs, rdMolDescriptors, MurckoScaffold = load_rdkit()

    if args.sqlite_db:
        db_path = Path(args.sqlite_db)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path)
        temp_context = None
    else:
        temp_context = tempfile.TemporaryDirectory(prefix="molrelgraph-chem-validation-")
        conn = sqlite3.connect(Path(temp_context.name) / "molecules.sqlite")

    try:
        total_molecules, duplicate_molecules, molecule_sample = load_molecules(
            conn,
            molecule_csv,
            sample_size=int(args.sample_size),
            seed=int(args.seed),
        )

        rows: list[dict[str, str | int | float]] = []
        rows.append(
            result_row(
                "molecule_id_duplicates",
                MOLECULE_FILE,
                total_molecules,
                total_molecules,
                total_molecules - duplicate_molecules,
                duplicate_molecules,
                0,
                "Loaded molecule identifiers into a SQLite primary-key table.",
            )
        )
        rows.extend(validate_molecule_identity(Chem, rdMolDescriptors, molecule_sample))
        rows.append(validate_molecule_formula_edges(Chem, rdMolDescriptors, conn, data_dir, args.sample_size, args.seed + 1))
        rows.append(validate_functional_group_edges(Chem, conn, data_dir, args.sample_size, args.seed + 2))
        rows.append(validate_scaffold_edges(Chem, MurckoScaffold, conn, data_dir, args.sample_size, args.seed + 3))
        rows.append(
            validate_similarity_edges(
                Chem,
                DataStructs,
                rdMolDescriptors,
                conn,
                data_dir,
                args.sample_size,
                args.seed + 4,
                args.fingerprint_bits,
                args.score_tolerance,
            )
        )
        rows.append(validate_substructure_edges(Chem, conn, data_dir, args.sample_size, args.seed + 5))
        rows.append(validate_similarity_3d_placeholder(data_dir, args.sample_size, args.seed + 6))
        rows.append(validate_reaction_template_placeholder(data_dir, args.sample_size, args.seed + 7))
        write_results(Path(args.output), rows)
    finally:
        conn.close()
        if temp_context is not None:
            temp_context.cleanup()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
