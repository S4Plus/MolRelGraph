#!/usr/bin/env python3
"""Lightweight sampled chemistry validation for very large MolRelGraph CSVs.

Unlike ``validate_chemistry_relations.py``, this script does not build a full
SQLite molecule index. It samples relation rows first, collects the molecule
ids required by those samples, then scans ``molecule.csv`` once to retrieve
only the required molecules and a small molecule-level reservoir sample.
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path


def load_rdkit():
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.Scaffolds import MurckoScaffold

    return Chem, DataStructs, rdMolDescriptors, MurckoScaffold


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
        raise ValueError(f"missing START_ID/END_ID columns in {headers}")
    return start, end


def first_existing(row: dict[str, str], names: list[str]) -> str:
    normalized = {normalize_header(key): key for key in row}
    for name in names:
        key = normalized.get(name)
        if key is not None:
            return (row.get(key) or "").strip()
    return ""


def reservoir_sample(path: Path, sample_size: int, seed: int) -> tuple[list[dict[str, str]], int]:
    if not path.exists() or sample_size <= 0:
        return [], 0
    rng = random.Random(seed)
    sample: list[dict[str, str]] = []
    seen = 0
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            seen += 1
            if len(sample) < sample_size:
                sample.append(row)
                continue
            idx = rng.randrange(seen)
            if idx < sample_size:
                sample[idx] = row
    return sample, seen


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
            if node_id:
                nodes[node_id] = {field: first_existing(row, [field]) for field in fields}
    return nodes


def collect_edge_ids(sampled_edges: dict[str, list[dict[str, str]]], headers: dict[str, tuple[str, str]]) -> set[str]:
    ids: set[str] = set()
    for filename, rows in sampled_edges.items():
        start_col, end_col = headers[filename]
        for row in rows:
            if filename in {"molecule_formula.csv", "molecule_functional_group.csv", "molecule_scaffold.csv"}:
                mol_id = (row.get(start_col) or "").strip()
                if mol_id:
                    ids.add(mol_id)
            elif filename in {"similarity.csv", "substructure.csv", "replacement_edges.csv"}:
                source = (row.get(start_col) or "").strip()
                target = (row.get(end_col) or "").strip()
                if source:
                    ids.add(source)
                if target:
                    ids.add(target)
    return ids


def scan_molecules(path: Path, required_ids: set[str], sample_size: int, seed: int) -> tuple[dict[str, dict[str, str]], list[dict[str, str]], int]:
    rng = random.Random(seed)
    found: dict[str, dict[str, str]] = {}
    sample: list[dict[str, str]] = []
    total = 0
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return found, sample, total
        id_col = find_id_column(reader.fieldnames)
        for row in reader:
            total += 1
            mol_id = (row.get(id_col) or "").strip()
            rec = {
                "id": mol_id,
                "SMILES": first_existing(row, ["SMILES", "smiles"]),
                "ismiles": first_existing(row, ["ismiles", "canonical_smiles"]),
                "formula": first_existing(row, ["formula"]),
            }
            if mol_id in required_ids:
                found[mol_id] = rec
            if len(sample) < sample_size:
                sample.append(rec)
            else:
                idx = rng.randrange(total)
                if idx < sample_size:
                    sample[idx] = rec
    return found, sample, total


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


def mol_from_record(Chem, rec: dict[str, str] | None):
    if not rec:
        return None
    smiles = (rec.get("SMILES") or rec.get("ismiles") or "").strip()
    if not smiles:
        return None
    return Chem.MolFromSmiles(smiles)


def canonical(Chem, smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return ""
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def construction_ismiles(Chem, smiles: str) -> str:
    """Independently reproduce the released atom-mapped construction SMILES."""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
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


def validate_molecules(Chem, rdMolDescriptors, rows):
    can_valid = can_pass = can_fail = 0
    formula_valid = formula_pass = formula_fail = 0
    skipped = 0
    for rec in rows:
        mol = mol_from_record(Chem, rec)
        if mol is None:
            skipped += 1
            continue
        if rec.get("SMILES") and rec.get("ismiles"):
            can_valid += 1
            if construction_ismiles(Chem, rec["SMILES"]) == rec["ismiles"]:
                can_pass += 1
            else:
                can_fail += 1
        if rec.get("formula"):
            formula_valid += 1
            if rdMolDescriptors.CalcMolFormula(mol) == rec["formula"]:
                formula_pass += 1
            else:
                formula_fail += 1
    return [
        result("construction_smiles_regeneration", "molecule.csv", len(rows), can_valid, can_pass, can_fail, skipped + len(rows) - can_valid - skipped, "The released atom-mapped construction SMILES was independently regenerated from source SMILES."),
        result("formula_regeneration", "molecule.csv", len(rows), formula_valid, formula_pass, formula_fail, skipped + len(rows) - formula_valid - skipped, "Lightweight reservoir sample from molecule.csv."),
    ]


def validate_formula_edges(Chem, rdMolDescriptors, molecule_map, rows, start_col, end_col):
    passed = failed = skipped = valid = 0
    for row in rows:
        rec = molecule_map.get((row.get(start_col) or "").strip())
        formula_id = (row.get(end_col) or "").strip()
        mol = mol_from_record(Chem, rec)
        if mol is None or not formula_id.startswith("formula::"):
            skipped += 1
            continue
        valid += 1
        if rdMolDescriptors.CalcMolFormula(mol) == formula_id.split("formula::", 1)[1]:
            passed += 1
        else:
            failed += 1
    return result("molecule_formula_edge_formula", "molecule_formula.csv", len(rows), valid, passed, failed, skipped, "Formula edge target was compared with recomputed RDKit formula.")


def build_fg_query(Chem, smiles: str):
    query_smiles = smiles.replace("[*]", "")
    if not query_smiles:
        return None
    return Chem.MolFromSmarts(query_smiles) or Chem.MolFromSmiles(query_smiles)


def validate_fg_edges(Chem, molecule_map, fg_nodes, rows, start_col, end_col):
    cache = {}
    passed = failed = skipped = valid = 0
    for row in rows:
        rec = molecule_map.get((row.get(start_col) or "").strip())
        fg_id = (row.get(end_col) or "").strip()
        fg = fg_nodes.get(fg_id)
        mol = mol_from_record(Chem, rec)
        if mol is None or fg is None:
            skipped += 1
            continue
        if fg_id not in cache:
            cache[fg_id] = build_fg_query(Chem, fg.get("smiles", ""))
        query = cache[fg_id]
        if query is None:
            skipped += 1
            continue
        valid += 1
        if mol.HasSubstructMatch(query):
            passed += 1
        else:
            failed += 1
    return result("functional_group_substructure_match", "molecule_functional_group.csv", len(rows), valid, passed, failed, skipped, "SMARTS/SMILES functional-group query was matched against sampled source molecules.")


def validate_scaffold_edges(Chem, MurckoScaffold, molecule_map, scaffold_nodes, rows, start_col, end_col):
    passed = failed = skipped = valid = 0
    for row in rows:
        rec = molecule_map.get((row.get(start_col) or "").strip())
        scaf = scaffold_nodes.get((row.get(end_col) or "").strip())
        mol = mol_from_record(Chem, rec)
        if mol is None or scaf is None:
            skipped += 1
            continue
        target = canonical(Chem, scaf.get("smiles", ""))
        try:
            recomputed_mol = MurckoScaffold.GetScaffoldForMol(mol)
            recomputed = Chem.MolToSmiles(recomputed_mol, canonical=True, isomericSmiles=True) if recomputed_mol is not None else ""
        except Exception:
            skipped += 1
            continue
        valid += 1
        if target and recomputed == target:
            passed += 1
        else:
            failed += 1
    return result("murcko_scaffold_match", "molecule_scaffold.csv", len(rows), valid, passed, failed, skipped, "RDKit Murcko scaffold was recomputed for sampled source molecules.")


def validate_similarity(Chem, DataStructs, rdMolDescriptors, molecule_map, rows, start_col, end_col, bits, tolerance):
    cache = {}
    passed = failed = skipped = valid = 0
    errors = []
    for row in rows:
        try:
            stored = float(first_existing(row, ["similarity:float", "similarity"]))
        except Exception:
            skipped += 1
            continue
        fps = []
        for mol_id in [(row.get(start_col) or "").strip(), (row.get(end_col) or "").strip()]:
            if mol_id not in cache:
                mol = mol_from_record(Chem, molecule_map.get(mol_id))
                cache[mol_id] = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, 2, nBits=bits) if mol is not None else None
            fps.append(cache[mol_id])
        if fps[0] is None or fps[1] is None:
            skipped += 1
            continue
        valid += 1
        score = float(DataStructs.TanimotoSimilarity(fps[0], fps[1]))
        err = abs(score - stored)
        errors.append(err)
        if err <= tolerance:
            passed += 1
        else:
            failed += 1
    summary = ""
    if errors:
        summary = f"mean_abs_error={sum(errors)/len(errors):.6g}; max_abs_error={max(errors):.6g}; tolerance={tolerance}"
    return result("similarity_2d_tanimoto", "similarity.csv", len(rows), valid, passed, failed, skipped, "Morgan fingerprint Tanimoto was recomputed for sampled edges.", summary)


def validate_substructure(Chem, molecule_map, rows, start_col, end_col):
    passed = failed = skipped = valid = 0
    for row in rows:
        query = mol_from_record(Chem, molecule_map.get((row.get(start_col) or "").strip()))
        target = mol_from_record(Chem, molecule_map.get((row.get(end_col) or "").strip()))
        if query is None or target is None:
            skipped += 1
            continue
        valid += 1
        if target.HasSubstructMatch(query):
            passed += 1
        else:
            failed += 1
    return result("substructure_exact_match", "substructure.csv", len(rows), valid, passed, failed, skipped, "Exact RDKit substructure matching on sampled positive edges.")


def write_results(path: Path, rows: list[dict[str, object]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["check_name", "file", "status", "sampled_records", "valid_input_records", "passed", "failed", "skipped", "pass_rate", "metric_summary", "notes"]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--fingerprint-bits", type=int, default=2048)
    parser.add_argument("--score-tolerance", type=float, default=0.02)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    Chem, DataStructs, rdMolDescriptors, MurckoScaffold = load_rdkit()

    edge_files = [
        "molecule_formula.csv",
        "molecule_functional_group.csv",
        "molecule_scaffold.csv",
        "similarity.csv",
        "substructure.csv",
        "replacement_edges.csv",
    ]
    sampled_edges = {}
    headers = {}
    for idx, filename in enumerate(edge_files):
        path = data_dir / filename
        rows, _ = reservoir_sample(path, args.sample_size, args.seed + idx)
        sampled_edges[filename] = rows
        if path.exists():
            with path.open("r", encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh)
                headers[filename] = find_endpoint_columns(reader.fieldnames or [])

    required_ids = collect_edge_ids(sampled_edges, headers)
    molecule_map, molecule_sample, total_molecules = scan_molecules(
        data_dir / "molecule.csv",
        required_ids,
        args.sample_size,
        args.seed + 100,
    )

    fg_nodes = load_node_map(data_dir / "functional_group.csv", ["smiles", "formula"])
    scaffold_nodes = load_node_map(data_dir / "scaffold.csv", ["smiles", "is_generic:boolean", "is_generic"])

    rows = []
    rows.append(result("molecule_records_scanned", "molecule.csv", total_molecules, total_molecules, total_molecules, 0, 0, "Lightweight validator scanned molecule.csv but did not perform duplicate detection."))
    rows.extend(validate_molecules(Chem, rdMolDescriptors, molecule_sample))
    rows.append(validate_formula_edges(Chem, rdMolDescriptors, molecule_map, sampled_edges["molecule_formula.csv"], *headers["molecule_formula.csv"]))
    rows.append(validate_fg_edges(Chem, molecule_map, fg_nodes, sampled_edges["molecule_functional_group.csv"], *headers["molecule_functional_group.csv"]))
    rows.append(validate_scaffold_edges(Chem, MurckoScaffold, molecule_map, scaffold_nodes, sampled_edges["molecule_scaffold.csv"], *headers["molecule_scaffold.csv"]))
    rows.append(validate_similarity(Chem, DataStructs, rdMolDescriptors, molecule_map, sampled_edges["similarity.csv"], *headers["similarity.csv"], args.fingerprint_bits, args.score_tolerance))
    rows.append(validate_substructure(Chem, molecule_map, sampled_edges["substructure.csv"], *headers["substructure.csv"]))
    rows.append(result("replacement_edge_parseability", "replacement_edges.csv", len(sampled_edges["replacement_edges.csv"]), 0, 0, 0, len(sampled_edges["replacement_edges.csv"]), "Replacement regeneration requires the construction package and is reported as skipped by the lightweight validator."))
    rows.append(result("similarity_3d_recomputable_from_release", "similarity_3d.csv", 0, 0, 0, 0, 0, "3D validation requires coordinate/descriptor recomputation and is handled separately."))
    rows.append(result("reaction_template_recomputable_from_release", "transform.csv", 0, 0, 0, 0, 0, "Template transform validation requires template execution context and is handled separately."))
    write_results(Path(args.output), rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
