import time

from tqdm import tqdm


def generate_scaffold_batch(context):
    records = context["records"]
    output_files = context["output_files"]

    start = time.time()
    scaffold_nodes = {}
    scaffold_generalization = set()
    molecule_scaffold_edges = 0

    with open(output_files["molecule_scaffold_edges"], "a") as edge_f:
        for rec in tqdm(records, desc="生成骨架关系"):
            scaffold_smiles = rec["scaffold"]
            if not scaffold_smiles:
                continue

            scaffold_id = f"scaffold::{scaffold_smiles}"
            scaffold_nodes[scaffold_id] = (scaffold_smiles, "false")
            edge_f.write(f"{rec['mol_id']},{scaffold_id}\n")
            molecule_scaffold_edges += 1

            generic_scaffold = rec["generic_scaffold"]
            if generic_scaffold and generic_scaffold != scaffold_smiles:
                generic_id = f"scaffold::{generic_scaffold}"
                scaffold_nodes[generic_id] = (generic_scaffold, "true")
                scaffold_generalization.add((scaffold_id, generic_id, "GENERALIZES_TO"))

    with open(output_files["scaffold_nodes"], "a") as node_f:
        for scaffold_id, (smiles, is_generic) in scaffold_nodes.items():
            node_f.write(f"{scaffold_id},{smiles},{is_generic}\n")

    with open(output_files["scaffold_generalization_edges"], "a") as edge_f:
        for s_id, g_id, relation in scaffold_generalization:
            edge_f.write(f"{s_id},{g_id},{relation}\n")

    elapsed = time.time() - start
    return {
        "duration_seconds": round(elapsed, 4),
        "counts": {
            "scaffold_nodes": len(scaffold_nodes),
            "molecule_scaffold_edges": molecule_scaffold_edges,
            "scaffold_generalization_edges": len(scaffold_generalization),
        },
    }


def generate_scaffold_incremental(context):
    existing_records = context["existing_records"]
    new_record = context["new_record"]
    output_files = context["output_files"]

    start = time.time()
    existing_scaffolds = set()
    existing_generalizations = set()
    for rec in existing_records:
        if rec["scaffold"]:
            existing_scaffolds.add(f"scaffold::{rec['scaffold']}")
        if rec["generic_scaffold"]:
            existing_scaffolds.add(f"scaffold::{rec['generic_scaffold']}")
        if rec["scaffold"] and rec["generic_scaffold"] and rec["scaffold"] != rec["generic_scaffold"]:
            existing_generalizations.add((f"scaffold::{rec['scaffold']}", f"scaffold::{rec['generic_scaffold']}", "GENERALIZES_TO"))

    scaffold_nodes = []
    scaffold_generalization_edges = []
    molecule_scaffold_edges = 0

    scaffold_smiles = new_record["scaffold"]
    if scaffold_smiles:
        scaffold_id = f"scaffold::{scaffold_smiles}"
        if scaffold_id not in existing_scaffolds:
            scaffold_nodes.append((scaffold_id, scaffold_smiles, "false"))
        with open(output_files["molecule_scaffold_edges"], "a") as edge_f:
            edge_f.write(f"{new_record['mol_id']},{scaffold_id}\n")
        molecule_scaffold_edges = 1

        generic_scaffold = new_record["generic_scaffold"]
        if generic_scaffold and generic_scaffold != scaffold_smiles:
            generic_id = f"scaffold::{generic_scaffold}"
            if generic_id not in existing_scaffolds and not any(row[0] == generic_id for row in scaffold_nodes):
                scaffold_nodes.append((generic_id, generic_scaffold, "true"))
            relation = (scaffold_id, generic_id, "GENERALIZES_TO")
            if relation not in existing_generalizations:
                scaffold_generalization_edges.append(relation)

    if scaffold_nodes:
        with open(output_files["scaffold_nodes"], "a") as node_f:
            for scaffold_id, smiles, is_generic in scaffold_nodes:
                node_f.write(f"{scaffold_id},{smiles},{is_generic}\n")

    if scaffold_generalization_edges:
        with open(output_files["scaffold_generalization_edges"], "a") as edge_f:
            for s_id, g_id, relation in scaffold_generalization_edges:
                edge_f.write(f"{s_id},{g_id},{relation}\n")

    return {
        "duration_seconds": round(time.time() - start, 4),
        "counts": {
            "scaffold_nodes": len(scaffold_nodes),
            "molecule_scaffold_edges": molecule_scaffold_edges,
            "scaffold_generalization_edges": len(scaffold_generalization_edges),
        },
    }
