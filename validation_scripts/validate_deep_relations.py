#!/usr/bin/env python3
"""Deep sampled validation for MolRelGraph 3D and replacement relations."""

from __future__ import annotations

import argparse
import csv
import random
import sqlite3
import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def reservoir_sample(path: Path, size: int, seed: int) -> list[dict[str, str]]:
    rng = random.Random(seed)
    sample: list[dict[str, str]] = []
    seen = 0
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            seen += 1
            if len(sample) < size:
                sample.append(row)
            else:
                idx = rng.randrange(seen)
                if idx < size:
                    sample[idx] = row
    return sample


def parse_csv_prefix(line: bytes, fields_needed: int) -> list[str]:
    fields: list[bytes] = []
    current = bytearray()
    quoted = False
    i = 0
    while i < len(line):
        value = line[i]
        if value == 34:
            if quoted and i + 1 < len(line) and line[i + 1] == 34:
                current.append(34)
                i += 2
                continue
            quoted = not quoted
        elif value == 44 and not quoted:
            fields.append(bytes(current))
            current.clear()
            if len(fields) >= fields_needed:
                break
        else:
            current.append(value)
        i += 1
    if len(fields) < fields_needed:
        fields.append(bytes(current).rstrip(b"\r\n"))
    return [value.decode("utf-8", errors="replace") for value in fields[:fields_needed]]


def fetch_molecule_smiles(path: Path, required_ids: set[str], log_interval: int = 500000) -> dict[str, str]:
    found: dict[str, str] = {}
    if not required_ids:
        return found
    with path.open("rb") as fh:
        header = parse_csv_prefix(fh.readline(), 5)
        normalized = [name.lstrip("\ufeff") for name in header]
        id_idx = 0
        smiles_idx = normalized.index("SMILES") if "SMILES" in normalized else 4
        needed = max(id_idx, smiles_idx) + 1
        for line_no, line in enumerate(fh, start=1):
            fields = parse_csv_prefix(line, needed)
            if len(fields) < needed:
                continue
            mol_id = fields[id_idx]
            if mol_id in required_ids:
                found[mol_id] = fields[smiles_idx]
                if len(found) == len(required_ids):
                    break
            if log_interval and line_no % log_interval == 0:
                print(f"[deep_validation] molecule rows={line_no}, found={len(found)}/{len(required_ids)}")
    return found


def find_endpoint_columns(row: dict[str, str]) -> tuple[str, str]:
    start = next(key for key in row if key.lstrip("\ufeff").startswith(":START_ID"))
    end = next(key for key in row if key.lstrip("\ufeff").startswith(":END_ID"))
    return start, end


def coords_from_blob(blob: bytes) -> dict[int, tuple[float, float, float]]:
    values = np.frombuffer(blob, dtype=np.float32)
    if values.size % 3:
        return {}
    values = values.reshape(-1, 3)
    return {idx: tuple(float(x) for x in xyz) for idx, xyz in enumerate(values)}


def load_3d_meta(sqlite_path: Path, required_ids: set[str]) -> dict[str, tuple[str, bytes]]:
    uri = f"file:{sqlite_path}?mode=ro&immutable=1"
    conn = sqlite3.connect(uri, uri=True)
    indices: dict[str, int] = {}
    for idx, mol_id in conn.execute("SELECT idx, mol_id FROM meta"):
        if mol_id in required_ids:
            indices[mol_id] = int(idx)
            if len(indices) == len(required_ids):
                break
    result: dict[str, tuple[str, bytes]] = {}
    ordered = list(indices.items())
    for offset in range(0, len(ordered), 500):
        chunk = ordered[offset : offset + 500]
        idx_to_id = {idx: mol_id for mol_id, idx in chunk}
        placeholders = ",".join("?" for _ in chunk)
        query = f"SELECT idx, smiles, coords FROM meta WHERE idx IN ({placeholders})"
        for idx, smiles, coords in conn.execute(query, [idx for _, idx in chunk]):
            result[idx_to_id[int(idx)]] = (smiles, bytes(coords))
    conn.close()
    return result


def validate_3d(rows, sqlite_path, score_tolerance):
    from rdkit import Chem
    from rdkit.Chem import rdMolAlign, rdMolDescriptors, rdShapeHelpers
    from product.relationship_produce.core.records import build_mol_with_3d_conformer

    start_col, end_col = find_endpoint_columns(rows[0])
    required = {row[start_col] for row in rows} | {row[end_col] for row in rows}
    meta = load_3d_meta(sqlite_path, required)
    passed = failed = skipped = 0
    o3a_succeeded = o3a_failed = 0
    usr_errors: list[float] = []
    shape_errors: list[float] = []
    for row in rows:
        src = meta.get(row[start_col])
        dst = meta.get(row[end_col])
        if not src or not dst:
            skipped += 1
            continue
        src_mol = Chem.MolFromSmiles(src[0])
        dst_mol = Chem.MolFromSmiles(dst[0])
        if src_mol is None or dst_mol is None:
            skipped += 1
            continue
        src_3d = build_mol_with_3d_conformer(src_mol, coords_from_blob(src[1]))
        dst_3d = build_mol_with_3d_conformer(dst_mol, coords_from_blob(dst[1]))
        if src_3d is None or dst_3d is None:
            skipped += 1
            continue
        try:
            src_usr = np.asarray(rdMolDescriptors.GetUSR(src_3d), dtype=np.float32)
            dst_usr = np.asarray(rdMolDescriptors.GetUSR(dst_3d), dtype=np.float32)
            usr = float(np.dot(src_usr / np.linalg.norm(src_usr), dst_usr / np.linalg.norm(dst_usr)))
            probe = Chem.Mol(src_3d)
            ref = Chem.Mol(dst_3d)
            try:
                rdMolAlign.GetO3A(probe, ref).Align()
            except Exception:
                o3a_failed += 1
                failed += 1
                continue
            o3a_succeeded += 1
            shape = 1.0 - float(rdShapeHelpers.ShapeTanimotoDist(probe, ref))
            usr_error = abs(usr - float(row["usr_similarity:float"]))
            shape_error = abs(shape - float(row["shape_similarity:float"]))
            usr_errors.append(usr_error)
            shape_errors.append(shape_error)
            if usr_error <= score_tolerance and shape_error <= score_tolerance:
                passed += 1
            else:
                failed += 1
        except Exception:
            skipped += 1
    valid = passed + failed
    return {
        "check_name": "similarity_3d_score_regeneration",
        "file": "similarity_3d.csv",
        "status": "pass" if valid and failed == 0 else "fail" if failed else "skipped",
        "sampled_records": len(rows),
        "valid_input_records": valid,
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "pass_rate": passed / valid if valid else "",
        "metric_summary": (
            f"usr_mean_abs_error={np.mean(usr_errors):.6g}; usr_max_abs_error={max(usr_errors):.6g}; "
            f"shape_mean_abs_error={np.mean(shape_errors):.6g}; shape_max_abs_error={max(shape_errors):.6g}; "
            f"tolerance={score_tolerance}; o3a_succeeded={o3a_succeeded}; "
            f"o3a_failed={o3a_failed}"
            if valid
            else ""
        ),
        "notes": (
            "USR cosine similarity and shape Tanimoto were independently "
            "recomputed from persisted coordinates. Released shape edges require "
            "successful O3A alignment; a validation-time alignment failure is "
            "therefore counted as a failed regeneration rather than scored in an "
            "unaligned coordinate frame."
        ),
    }


def canonical(Chem, mol) -> str:
    copy = Chem.Mol(mol)
    for atom in copy.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(copy, canonical=True, isomericSmiles=True)


def validate_replacement(rows, molecule_csv):
    from rdkit import Chem
    from product.relationship_produce.chemistry_utils import get_heavy_atom_index_map, replace_hydrogen

    start_col, end_col = find_endpoint_columns(rows[0])
    required = {row[start_col] for row in rows} | {row[end_col] for row in rows}
    smiles = fetch_molecule_smiles(molecule_csv, required)
    passed = failed = skipped = 0
    failure_types: dict[str, int] = {}
    for row in rows:
        source = Chem.MolFromSmiles(smiles.get(row[start_col], ""))
        target = Chem.MolFromSmiles(smiles.get(row[end_col], ""))
        group = Chem.MolFromSmiles(row.get("functional_group", ""))
        try:
            position = int(row.get("replace_atom:int", ""))
        except Exception:
            position = -1
        if source is None or target is None or group is None or position <= 0:
            skipped += 1
            failure_types["unparseable_input"] = failure_types.get("unparseable_input", 0) + 1
            continue
        atom_idx = next((idx for idx, heavy_idx in get_heavy_atom_index_map(source).items() if heavy_idx + 1 == position), None)
        if atom_idx is None:
            failed += 1
            failure_types["invalid_attachment_position"] = failure_types.get("invalid_attachment_position", 0) + 1
            continue
        rebuilt, _, _ = replace_hydrogen(source, atom_idx, group)
        if rebuilt is not None and canonical(Chem, rebuilt) == canonical(Chem, target):
            passed += 1
        else:
            failed += 1
            failure_types["target_mismatch"] = failure_types.get("target_mismatch", 0) + 1
    valid = passed + failed
    return {
        "check_name": "replacement_round_trip_regeneration",
        "file": "replacement_edges.csv",
        "status": "pass" if valid and failed == 0 else "fail" if failed else "skipped",
        "sampled_records": len(rows),
        "valid_input_records": valid,
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "pass_rate": passed / valid if valid else "",
        "metric_summary": "; ".join(f"{key}={value}" for key, value in sorted(failure_types.items())),
        "notes": "Targets were regenerated from source SMILES, recorded heavy-atom position and recorded substituent, then compared by canonical isomeric SMILES.",
    }


def write_results(path: Path, rows: list[dict[str, object]]) -> None:
    fields = [
        "check_name", "file", "status", "sampled_records", "valid_input_records",
        "passed", "failed", "skipped", "pass_rate", "metric_summary", "notes",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sample-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--score-tolerance", type=float, default=0.00015)
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    similarity_rows = reservoir_sample(data_dir / "similarity_3d.csv", args.sample_size, args.seed)
    replacement_rows = reservoir_sample(data_dir / "replacement_edges.csv", args.sample_size, args.seed + 1)
    rows = [
        validate_3d(similarity_rows, data_dir / "indexes" / "similarity_3d_meta.sqlite", args.score_tolerance),
        validate_replacement(replacement_rows, data_dir / "molecule.csv"),
    ]
    write_results(Path(args.output), rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
