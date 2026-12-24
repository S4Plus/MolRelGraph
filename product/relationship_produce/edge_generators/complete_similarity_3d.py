import time

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolAlign, rdMolDescriptors, rdShapeHelpers
from tqdm import tqdm

from ..core.records import build_mol_with_3d_conformer, load_3d_coordinates_map


def _build_complete_3d_records(records, coords_file):
    coords_map = load_3d_coordinates_map(coords_file)
    usable = []
    for rec in records:
        coords = coords_map.get(str(rec["mol_id"]))
        if not coords:
            continue
        mol3d = build_mol_with_3d_conformer(rec["mol"], coords)
        if mol3d is None:
            continue
        try:
            usr = np.asarray(rdMolDescriptors.GetUSR(mol3d), dtype=np.float32)
        except Exception:
            continue
        if usr.size == 0:
            continue
        norm = float(np.linalg.norm(usr))
        if norm > 0:
            usr = usr / norm
        usable.append({"record": rec, "mol3d": mol3d, "usr": usr})
    return usable


def _shape_similarity(mol_a, mol_b):
    probe = Chem.Mol(mol_a)
    ref = Chem.Mol(mol_b)
    try:
        o3a = rdMolAlign.GetO3A(probe, ref)
        o3a.Align()
    except Exception:
        pass
    return 1.0 - float(rdShapeHelpers.ShapeTanimotoDist(probe, ref))


def generate_complete_similarity_3d_batch(context):
    records = context["records"]
    output_files = context["output_files"]
    config = context["config"].complete_similarity_3d

    start = time.time()
    if not config.coords_file:
        return {"duration_seconds": round(time.time() - start, 4), "counts": {"complete_similarity_3d_edges": 0, "usable_3d_molecules": 0}}

    usable = _build_complete_3d_records(records, config.coords_file)
    edge_count = 0

    with open(output_files["complete_similarity_3d_edges"], "a") as edge_f:
        total = len(usable)
        for i in tqdm(range(total), desc="生成全量3D相似性关系"):
            src = usable[i]
            for j in range(i + 1, total):
                dst = usable[j]
                try:
                    shape_similarity = _shape_similarity(src["mol3d"], dst["mol3d"])
                except Exception:
                    continue
                if shape_similarity >= config.threshold:
                    usr_similarity = float(np.dot(src["usr"], dst["usr"]))
                    edge_f.write(
                        f"{src['record']['mol_id']},{dst['record']['mol_id']},{shape_similarity:.4f},{usr_similarity:.4f},complete_shape\n"
                    )
                    edge_count += 1

    return {
        "duration_seconds": round(time.time() - start, 4),
        "counts": {"complete_similarity_3d_edges": edge_count, "usable_3d_molecules": len(usable)},
    }


def generate_complete_similarity_3d_incremental(context):
    existing_records = context["existing_records"]
    new_record = context["new_record"]
    output_files = context["output_files"]
    config = context["config"].complete_similarity_3d

    start = time.time()
    if not config.coords_file:
        return {"duration_seconds": round(time.time() - start, 4), "counts": {"complete_similarity_3d_edges": 0, "usable_3d_molecules": 0}}

    usable_existing = _build_complete_3d_records(existing_records, config.coords_file)
    usable_new = _build_complete_3d_records([new_record], config.coords_file)
    if not usable_new:
        return {
            "duration_seconds": round(time.time() - start, 4),
            "counts": {"complete_similarity_3d_edges": 0, "usable_3d_molecules": len(usable_existing)},
        }

    query = usable_new[0]
    edge_count = 0
    with open(output_files["complete_similarity_3d_edges"], "a") as edge_f:
        for other in tqdm(usable_existing, desc="生成增量全量3D相似性关系"):
            try:
                shape_similarity = _shape_similarity(query["mol3d"], other["mol3d"])
            except Exception:
                continue
            if shape_similarity >= config.threshold:
                usr_similarity = float(np.dot(query["usr"], other["usr"]))
                edge_f.write(
                    f"{new_record['mol_id']},{other['record']['mol_id']},{shape_similarity:.4f},{usr_similarity:.4f},complete_shape\n"
                )
                edge_count += 1

    return {
        "duration_seconds": round(time.time() - start, 4),
        "counts": {"complete_similarity_3d_edges": edge_count, "usable_3d_molecules": len(usable_existing) + 1},
    }
