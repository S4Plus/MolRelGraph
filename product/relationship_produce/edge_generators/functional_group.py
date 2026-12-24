import time

from rdkit import Chem
from tqdm import tqdm

from ..chemistry_utils import get_exact_atom_count
from ..constants import COMMON_FUNCTIONAL_GROUPS
from ..io_utils import read_existing_column_values


def _build_functional_group_queries():
    fg_entries = []
    for fg_smiles in COMMON_FUNCTIONAL_GROUPS:
        query_smiles = fg_smiles.replace("[*]", "")
        if not query_smiles:
            continue
        query_mol = Chem.MolFromSmarts(query_smiles)
        if query_mol is None:
            query_mol = Chem.MolFromSmiles(query_smiles)
        if query_mol is None:
            continue
        fg_entries.append(
            {
                "id": f"fg::{fg_smiles}",
                "smiles": fg_smiles,
                "formula": get_exact_atom_count(fg_smiles),
                "query": query_mol,
            }
        )
    return fg_entries


def _write_fg_edges(record, fg_entries, output_files):
    fg_edges = 0
    with open(output_files["molecule_functional_group_edges"], "a") as edge_f:
        mol = record["mol"]
        for fg in fg_entries:
            matches = mol.GetSubstructMatches(fg["query"], uniquify=True)
            if not matches:
                continue
            count = len(matches)
            sampled_positions = []
            for match in matches[:3]:
                sampled_positions.append("-".join(str(x) for x in match[:6]))
            positions = ";".join(sampled_positions)
            edge_f.write(f"{record['mol_id']},{fg['id']},{count},{positions}\n")
            fg_edges += 1
    return fg_edges


def generate_functional_group_batch(context):
    records = context["records"]
    output_files = context["output_files"]

    start = time.time()
    fg_entries = _build_functional_group_queries()

    with open(output_files["functional_group_nodes"], "a") as fg_node_f:
        for fg in fg_entries:
            fg_node_f.write(f"{fg['id']},{fg['smiles']},{fg['formula']}\n")

    fg_edges = 0
    for rec in tqdm(records, desc="生成官能团关系"):
        fg_edges += _write_fg_edges(rec, fg_entries, output_files)

    return {
        "duration_seconds": round(time.time() - start, 4),
        "counts": {
            "functional_group_nodes": len(fg_entries),
            "molecule_functional_group_edges": fg_edges,
        },
    }


def generate_functional_group_incremental(context):
    new_record = context["new_record"]
    output_files = context["output_files"]

    start = time.time()
    fg_entries = _build_functional_group_queries()
    existing_ids = read_existing_column_values(output_files["functional_group_nodes"], "id:ID(functional_group)")
    missing_nodes = [fg for fg in fg_entries if fg["id"] not in existing_ids]

    if missing_nodes:
        with open(output_files["functional_group_nodes"], "a") as fg_node_f:
            for fg in missing_nodes:
                fg_node_f.write(f"{fg['id']},{fg['smiles']},{fg['formula']}\n")

    fg_edges = _write_fg_edges(new_record, fg_entries, output_files)
    return {
        "duration_seconds": round(time.time() - start, 4),
        "counts": {
            "functional_group_nodes": len(missing_nodes),
            "molecule_functional_group_edges": fg_edges,
        },
    }
