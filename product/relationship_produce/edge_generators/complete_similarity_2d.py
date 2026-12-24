import time

from rdkit.Chem import DataStructs
from tqdm import tqdm

from ..core.records import build_similarity_input_records


def generate_complete_similarity_2d_batch(context):
    records = context["records"]
    output_files = context["output_files"]
    config = context["config"].complete_similarity_2d

    start = time.time()
    similarity_records = build_similarity_input_records(records, fingerprint_bits=config.fingerprint_bits)
    edge_count = 0

    with open(output_files["complete_similarity_edges"], "a") as edge_f:
        total = len(similarity_records)
        for i in tqdm(range(total), desc="生成全量2D相似性关系"):
            item = similarity_records[i]
            for j in range(i + 1, total):
                other = similarity_records[j]
                sim = DataStructs.TanimotoSimilarity(item["fingerprint"], other["fingerprint"])
                if sim >= config.threshold:
                    edge_f.write(f"{item['record']['mol_id']},{other['record']['mol_id']},{sim:.4f}\n")
                    edge_count += 1

    return {"duration_seconds": round(time.time() - start, 4), "counts": {"complete_similarity_edges": edge_count}}


def generate_complete_similarity_2d_incremental(context):
    existing_records = context["existing_records"]
    new_record = context["new_record"]
    output_files = context["output_files"]
    config = context["config"].complete_similarity_2d

    start = time.time()
    edge_count = 0
    if not existing_records:
        return {"duration_seconds": round(time.time() - start, 4), "counts": {"complete_similarity_edges": 0}}

    all_records = build_similarity_input_records(existing_records + [new_record], fingerprint_bits=config.fingerprint_bits)
    query = all_records[-1]
    existing = all_records[:-1]

    with open(output_files["complete_similarity_edges"], "a") as edge_f:
        for other in tqdm(existing, desc="生成增量全量2D相似性关系"):
            sim = DataStructs.TanimotoSimilarity(query["fingerprint"], other["fingerprint"])
            if sim >= config.threshold:
                edge_f.write(f"{new_record['mol_id']},{other['record']['mol_id']},{sim:.4f}\n")
                edge_count += 1

    return {"duration_seconds": round(time.time() - start, 4), "counts": {"complete_similarity_edges": edge_count}}
