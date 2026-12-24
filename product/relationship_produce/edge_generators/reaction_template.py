import csv
import itertools
import multiprocessing
import os
import time

from rdkit import Chem
from rdkit.Chem import rdChemReactions
from tqdm import tqdm

from ..io_utils import read_existing_column_values

REACTION_MP_CONTEXT = None


def load_reaction_templates(template_file):
    templates = []
    if not template_file or not os.path.exists(template_file):
        return templates

    with open(template_file, "r", newline="") as f:
        reader = csv.DictReader(f)
        required_cols = {"template_id", "reaction_smarts"}
        if not required_cols.issubset(set(reader.fieldnames or [])):
            raise ValueError("反应模板文件缺少必需列: template_id, reaction_smarts")

        for row in reader:
            template_id = str(row.get("template_id", "")).strip()
            rxn_smarts = str(row.get("reaction_smarts", "")).strip()
            if not template_id or not rxn_smarts:
                continue
            try:
                reaction = rdChemReactions.ReactionFromSmarts(rxn_smarts)
                if reaction is None:
                    continue
                num_reactants = max(1, reaction.GetNumReactantTemplates())
                reactant_queries = []
                for i in range(num_reactants):
                    reactant_query = None
                    try:
                        reactant_query = reaction.GetReactantTemplate(i)
                        if reactant_query is not None and reactant_query.GetNumAtoms() == 0:
                            reactant_query = None
                    except Exception:
                        reactant_query = None
                    reactant_queries.append(reactant_query)
                prior = float(row.get("prior", 0.5)) if row.get("prior", "") != "" else 0.5
                reaction_class = str(row.get("reaction_class", "unknown")).strip() or "unknown"
                source = str(row.get("source", "custom")).strip() or "custom"
                templates.append(
                    {
                        "template_id": template_id,
                        "reaction_smarts": rxn_smarts,
                        "reaction_class": reaction_class,
                        "source": source,
                        "prior": max(0.0, min(1.0, prior)),
                        "reaction": reaction,
                        "num_reactants": num_reactants,
                        "reactant_queries": reactant_queries,
                    }
                )
            except Exception:
                continue
    return templates


def score_reaction_transformation(template_prior, reactant_mol, product_mol, candidate_count=1):
    if reactant_mol is None or product_mol is None:
        return 0.0
    reactant_heavy = max(1, reactant_mol.GetNumHeavyAtoms())
    product_heavy = max(1, product_mol.GetNumHeavyAtoms())
    size_ratio = min(reactant_heavy, product_heavy) / max(reactant_heavy, product_heavy)
    branching_penalty = 1.0 / (1.0 + max(0, candidate_count - 1) * 0.2)
    confidence = 0.6 * float(template_prior) + 0.3 * size_ratio + 0.1 * branching_penalty
    return max(0.0, min(1.0, confidence))


def _iter_limited_combinations(candidate_lists, max_combinations):
    if not candidate_lists:
        yield ()
        return
    count = 0
    for combo in itertools.product(*candidate_lists):
        if len(set(combo)) < len(combo):
            continue
        yield combo
        count += 1
        if count >= max_combinations:
            break


def _batched_source_indices(total_size, batch_size):
    step = max(1, int(batch_size))
    for start in range(0, total_size, step):
        yield list(range(start, min(start + step, total_size)))


def _collect_reaction_edges_for_sources(
    source_indices,
    records,
    templates,
    template_slot_candidates,
    smiles_to_id,
    reaction_score_threshold,
    max_products_per_template,
    max_reactant_combinations_per_template,
):
    used_template_edges = set()
    template_product_edges = set()
    transform_edges = set()

    for source_idx in source_indices:
        rec = records[source_idx]
        source_mol = rec["mol"]
        for template in templates:
            num_reactants = template["num_reactants"]
            queries = template["reactant_queries"]
            slot_candidates = template_slot_candidates[template["template_id"]]

            source_slots = []
            for slot, query in enumerate(queries):
                if query is None or source_mol.HasSubstructMatch(query):
                    source_slots.append(slot)
            if not source_slots:
                continue

            local_candidates = 0
            for source_slot in source_slots:
                other_slots = [slot for slot in range(num_reactants) if slot != source_slot]
                other_candidate_lists = []
                valid_slots = True
                for slot in other_slots:
                    candidates = [idx for idx in slot_candidates[slot] if idx != source_idx]
                    if not candidates:
                        valid_slots = False
                        break
                    other_candidate_lists.append(candidates)
                if not valid_slots:
                    continue

                for other_combo in _iter_limited_combinations(other_candidate_lists, max_reactant_combinations_per_template):
                    reactant_indices = [None] * num_reactants
                    reactant_indices[source_slot] = source_idx
                    for pos, slot in enumerate(other_slots):
                        reactant_indices[slot] = other_combo[pos]
                    if any(idx is None for idx in reactant_indices):
                        continue
                    if len(set(reactant_indices)) < len(reactant_indices):
                        continue

                    reactant_mols = tuple(records[idx]["mol"] for idx in reactant_indices)
                    reactant_ids = [records[idx]["mol_id"] for idx in reactant_indices]
                    try:
                        products = template["reaction"].RunReactants(reactant_mols)
                    except Exception:
                        continue
                    if not products:
                        continue

                    for product_tuple in products[:max_products_per_template]:
                        if not product_tuple:
                            continue
                        for product_mol in product_tuple:
                            try:
                                Chem.SanitizeMol(product_mol)
                            except Exception:
                                continue
                            product_smiles = Chem.MolToSmiles(product_mol, canonical=True)
                            target_id = smiles_to_id.get(product_smiles)
                            if not target_id or target_id in reactant_ids:
                                continue

                            local_candidates += 1
                            confidence = score_reaction_transformation(
                                template_prior=template["prior"],
                                reactant_mol=source_mol,
                                product_mol=product_mol,
                                candidate_count=local_candidates,
                            )
                            if confidence < reaction_score_threshold:
                                continue

                            template_product_edges.add((template["template_id"], target_id))
                            for role_idx, reactant_id in enumerate(reactant_ids):
                                used_template_edges.add((reactant_id, template["template_id"], f"reactant_{role_idx+1}"))
                                if reactant_id != target_id:
                                    transform_edges.add((reactant_id, target_id, template["template_id"], f"{confidence:.4f}"))

    return used_template_edges, template_product_edges, transform_edges


def _reaction_worker_source_chunk(source_indices):
    ctx = REACTION_MP_CONTEXT
    if ctx is None:
        return set(), set(), set()
    return _collect_reaction_edges_for_sources(
        source_indices=source_indices,
        records=ctx["records"],
        templates=ctx["templates"],
        template_slot_candidates=ctx["template_slot_candidates"],
        smiles_to_id=ctx["smiles_to_id"],
        reaction_score_threshold=ctx["reaction_score_threshold"],
        max_products_per_template=ctx["max_products_per_template"],
        max_reactant_combinations_per_template=ctx["max_reactant_combinations_per_template"],
    )


def _prepare_template_slot_candidates(records, templates, max_reactant_candidates_per_slot):
    template_slot_candidates = {}
    for template in tqdm(templates, desc="预计算反应模板候选"):
        slot_candidates = []
        for query in template["reactant_queries"]:
            if query is None:
                matches = list(range(len(records)))
            else:
                matches = [idx for idx, rec in enumerate(records) if rec["mol"].HasSubstructMatch(query)]
            if max_reactant_candidates_per_slot > 0 and len(matches) > max_reactant_candidates_per_slot:
                matches = matches[:max_reactant_candidates_per_slot]
            slot_candidates.append(matches)
        template_slot_candidates[template["template_id"]] = slot_candidates
    return template_slot_candidates


def _write_reaction_template_nodes(output_files, templates, required_template_ids=None):
    existing_ids = read_existing_column_values(output_files["reaction_template_nodes"], "id:ID(reaction_template)")
    required_ids = set(required_template_ids or [])
    if required_ids:
        missing_templates = [t for t in templates if t["template_id"] in required_ids and t["template_id"] not in existing_ids]
    else:
        missing_templates = [t for t in templates if t["template_id"] not in existing_ids]
    if missing_templates:
        with open(output_files["reaction_template_nodes"], "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            for template in missing_templates:
                writer.writerow(
                    [
                        template["template_id"],
                        template["reaction_smarts"],
                        template["reaction_class"],
                        template["source"],
                        f"{template['prior']:.4f}",
                    ]
                )
    print(
        "[reaction_template] 模板节点检查: "
        f"loaded_templates={len(templates)}, existing_nodes={len(existing_ids)}, "
        f"required={len(required_ids) if required_ids else 'all'}, written={len(missing_templates)}"
    )
    return len(missing_templates)


def _referenced_template_ids(used_template_edges, template_product_edges, transform_edges):
    ids = set()
    ids.update(edge[1] for edge in used_template_edges)
    ids.update(edge[0] for edge in template_product_edges)
    ids.update(edge[2] for edge in transform_edges)
    return ids


def generate_reaction_template_batch(context):
    records = context["records"]
    output_files = context["output_files"]
    config = context["config"]

    start = time.time()
    templates = load_reaction_templates(config.reaction_template_file)
    if not templates:
        return {
            "duration_seconds": round(time.time() - start, 4),
            "counts": {
                "reaction_template_nodes": 0,
                "molecule_template_edges": 0,
                "template_product_edges": 0,
                "transform_edges": 0,
            },
        }

    reaction_template_nodes = _write_reaction_template_nodes(output_files, templates)
    smiles_to_id = {rec["canonical_smiles"]: rec["mol_id"] for rec in records}
    template_slot_candidates = _prepare_template_slot_candidates(records, templates, config.max_reactant_candidates_per_slot)

    used_template_edges = set()
    template_product_edges = set()
    transform_edges = set()
    workers = int(config.reaction_workers) if config.reaction_workers is not None else 1
    if workers <= 0:
        workers = min(multiprocessing.cpu_count(), 8)

    source_chunks = list(_batched_source_indices(len(records), config.reaction_source_batch_size))
    use_parallel = workers > 1 and len(records) > max(1, int(config.reaction_source_batch_size))
    if use_parallel:
        start_method = multiprocessing.get_start_method(allow_none=True)
        if start_method not in (None, "fork"):
            print(f"当前多进程启动方式为 {start_method}，反应模板关系回退到串行模式")
            use_parallel = False

    if use_parallel:
        global REACTION_MP_CONTEXT
        REACTION_MP_CONTEXT = {
            "records": records,
            "templates": templates,
            "template_slot_candidates": template_slot_candidates,
            "smiles_to_id": smiles_to_id,
            "reaction_score_threshold": config.reaction_score_threshold,
            "max_products_per_template": config.max_products_per_template,
            "max_reactant_combinations_per_template": config.max_reactant_combinations_per_template,
        }
        try:
            with multiprocessing.Pool(processes=workers) as pool:
                for u_edges, tp_edges, tr_edges in tqdm(
                    pool.imap_unordered(_reaction_worker_source_chunk, source_chunks),
                    total=len(source_chunks),
                    desc=f"生成反应模板关系(多进程x{workers})",
                ):
                    used_template_edges.update(u_edges)
                    template_product_edges.update(tp_edges)
                    transform_edges.update(tr_edges)
        finally:
            REACTION_MP_CONTEXT = None
    else:
        for source_chunk in tqdm(source_chunks, desc="生成反应模板关系"):
            u_edges, tp_edges, tr_edges = _collect_reaction_edges_for_sources(
                source_indices=source_chunk,
                records=records,
                templates=templates,
                template_slot_candidates=template_slot_candidates,
                smiles_to_id=smiles_to_id,
                reaction_score_threshold=config.reaction_score_threshold,
                max_products_per_template=config.max_products_per_template,
                max_reactant_combinations_per_template=config.max_reactant_combinations_per_template,
            )
            used_template_edges.update(u_edges)
            template_product_edges.update(tp_edges)
            transform_edges.update(tr_edges)

    with open(output_files["molecule_template_edges"], "a") as f:
        for start_id, end_id, role in used_template_edges:
            f.write(f"{start_id},{end_id},{role}\n")
    with open(output_files["template_product_edges"], "a") as f:
        for start_id, end_id in template_product_edges:
            f.write(f"{start_id},{end_id}\n")
    with open(output_files["transform_edges"], "a") as f:
        for start_id, end_id, template_id, confidence in transform_edges:
            f.write(f"{start_id},{end_id},{template_id},{confidence}\n")

    referenced_template_ids = _referenced_template_ids(used_template_edges, template_product_edges, transform_edges)
    repaired_template_nodes = _write_reaction_template_nodes(output_files, templates, referenced_template_ids)
    reaction_template_nodes += repaired_template_nodes
    print(
        "[reaction_template] 模板边引用检查: "
        f"referenced_templates={len(referenced_template_ids)}, repaired_nodes={repaired_template_nodes}"
    )

    return {
        "duration_seconds": round(time.time() - start, 4),
        "counts": {
            "reaction_template_nodes": reaction_template_nodes,
            "molecule_template_edges": len(used_template_edges),
            "template_product_edges": len(template_product_edges),
            "transform_edges": len(transform_edges),
        },
    }


def generate_reaction_template_incremental(context):
    existing_records = context["existing_records"]
    new_record = context["new_record"]
    output_files = context["output_files"]
    config = context["config"]

    start = time.time()
    templates = load_reaction_templates(config.reaction_template_file)
    if not templates:
        return {
            "duration_seconds": round(time.time() - start, 4),
            "counts": {
                "reaction_template_nodes": 0,
                "molecule_template_edges": 0,
                "template_product_edges": 0,
                "transform_edges": 0,
            },
        }

    reaction_template_nodes = _write_reaction_template_nodes(output_files, templates)
    combined_records = existing_records + [new_record]
    smiles_to_id = {rec["canonical_smiles"]: rec["mol_id"] for rec in combined_records}
    template_slot_candidates = _prepare_template_slot_candidates(
        combined_records, templates, config.max_reactant_candidates_per_slot
    )

    source_indices = list(range(len(combined_records)))
    used_template_edges, template_product_edges, transform_edges = _collect_reaction_edges_for_sources(
        source_indices=source_indices,
        records=combined_records,
        templates=templates,
        template_slot_candidates=template_slot_candidates,
        smiles_to_id=smiles_to_id,
        reaction_score_threshold=config.reaction_score_threshold,
        max_products_per_template=config.max_products_per_template,
        max_reactant_combinations_per_template=config.max_reactant_combinations_per_template,
    )

    new_id = new_record["mol_id"]
    used_template_edges = {edge for edge in used_template_edges if edge[0] == new_id}
    template_product_edges = {edge for edge in template_product_edges if edge[1] == new_id}
    transform_edges = {edge for edge in transform_edges if edge[0] == new_id or edge[1] == new_id}

    with open(output_files["molecule_template_edges"], "a") as f:
        for start_id, end_id, role in used_template_edges:
            f.write(f"{start_id},{end_id},{role}\n")
    with open(output_files["template_product_edges"], "a") as f:
        for start_id, end_id in template_product_edges:
            f.write(f"{start_id},{end_id}\n")
    with open(output_files["transform_edges"], "a") as f:
        for start_id, end_id, template_id, confidence in transform_edges:
            f.write(f"{start_id},{end_id},{template_id},{confidence}\n")

    return {
        "duration_seconds": round(time.time() - start, 4),
        "counts": {
            "reaction_template_nodes": reaction_template_nodes,
            "molecule_template_edges": len(used_template_edges),
            "template_product_edges": len(template_product_edges),
            "transform_edges": len(transform_edges),
        },
    }
