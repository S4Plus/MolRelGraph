import time
from collections import defaultdict

from tqdm import tqdm


def generate_formula_isomer_batch(context):
    records = context["records"]
    output_files = context["output_files"]

    start = time.time()
    formula_to_records = defaultdict(list)
    for rec in tqdm(records, desc="聚合分子式"):
        formula_to_records[rec["formula"]].append(rec)

    formula_items = list(formula_to_records.items())
    formula_nodes = 0
    molecule_formula_edges = 0
    isomer_edges = 0

    with open(output_files["formula_nodes"], "a") as formula_node_f, open(output_files["molecule_formula_edges"], "a") as edge_f:
        for formula, recs in tqdm(formula_items, desc="写入分子式关系"):
            if not formula:
                continue
            formula_id = f"formula::{formula}"
            formula_node_f.write(f"{formula_id},{formula}\n")
            formula_nodes += 1
            for rec in recs:
                edge_f.write(f"{rec['mol_id']},{formula_id}\n")
                molecule_formula_edges += 1

    with open(output_files["isomer_edges"], "a") as edge_f:
        for formula, recs in tqdm(formula_items, desc="生成同分异构关系"):
            if not formula or len(recs) < 2:
                continue
            by_canonical = defaultdict(list)
            for rec in recs:
                by_canonical[rec["canonical_smiles"]].append(rec)
            if len(by_canonical) < 2:
                continue

            canonical_keys = sorted(by_canonical.keys())
            anchor_canonical = canonical_keys[0]
            anchor_id = by_canonical[anchor_canonical][0]["mol_id"]

            for canonical_smiles in canonical_keys[1:]:
                for rec in by_canonical[canonical_smiles]:
                    edge_f.write(f"{anchor_id},{rec['mol_id']},{formula}\n")
                    isomer_edges += 1

    return {
        "duration_seconds": round(time.time() - start, 4),
        "counts": {
            "formula_nodes": formula_nodes,
            "molecule_formula_edges": molecule_formula_edges,
            "isomer_edges": isomer_edges,
        },
    }


def generate_formula_isomer_incremental(context):
    existing_records = context["existing_records"]
    new_record = context["new_record"]
    output_files = context["output_files"]

    start = time.time()
    formula_nodes = 0
    molecule_formula_edges = 0
    isomer_edges = 0

    formula = new_record["formula"]
    existing_formulas = {rec["formula"] for rec in existing_records if rec["formula"]}

    if formula:
        if formula not in existing_formulas:
            with open(output_files["formula_nodes"], "a") as formula_node_f:
                formula_node_f.write(f"formula::{formula},{formula}\n")
            formula_nodes = 1

        with open(output_files["molecule_formula_edges"], "a") as edge_f:
            edge_f.write(f"{new_record['mol_id']},formula::{formula}\n")
        molecule_formula_edges = 1

    same_formula_records = [rec for rec in existing_records if rec["formula"] == formula]
    combined = same_formula_records + [new_record]
    if formula and len(combined) >= 2:
        by_canonical = defaultdict(list)
        for rec in combined:
            by_canonical[rec["canonical_smiles"]].append(rec)
        if len(by_canonical) >= 2:
            canonical_keys = sorted(by_canonical.keys())
            anchor_canonical = canonical_keys[0]
            anchor_id = by_canonical[anchor_canonical][0]["mol_id"]
            with open(output_files["isomer_edges"], "a") as edge_f:
                if new_record["canonical_smiles"] == anchor_canonical:
                    for canonical_smiles in canonical_keys[1:]:
                        for rec in by_canonical[canonical_smiles]:
                            if rec["mol_id"] == new_record["mol_id"]:
                                continue
                            edge_f.write(f"{new_record['mol_id']},{rec['mol_id']},{formula}\n")
                            isomer_edges += 1
                else:
                    edge_f.write(f"{anchor_id},{new_record['mol_id']},{formula}\n")
                    isomer_edges += 1

    return {
        "duration_seconds": round(time.time() - start, 4),
        "counts": {
            "formula_nodes": formula_nodes,
            "molecule_formula_edges": molecule_formula_edges,
            "isomer_edges": isomer_edges,
        },
    }
