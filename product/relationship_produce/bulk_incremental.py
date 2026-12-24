from __future__ import annotations

import gc
import multiprocessing
import os
import sqlite3
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from rdkit import Chem
from tqdm import tqdm

from .constants import ADDITIONAL_RELATION_NAMES
from .core.records import load_molecule_records
from .edge_generators.similarity_2d import (
    _build_tanimoto_tasks,
    _consume_tanimoto_tasks,
    _prepare_streaming_similarity_store,
    _stream_similarity_batches,
)
from .edge_generators.similarity_3d import (
    _consume_shape_tasks,
    _fetch_meta_rows,
    _load_prepared_similarity3d_store,
    _prepare_streaming_similarity3d_store,
    _similarity3d_store_paths,
)
from .edge_generators.similarity_pair_views import (
    build_similarity_2d_pair_view,
    build_similarity_3d_pair_view,
)
from .edge_generators.substructure import (
    SUBSTRUCTURE_ALGORITHM_VERSION,
    _atom_count_signature,
    _pattern_bits,
    _rank_and_limit_substructure_candidates,
    generate_sharded_substructure_edges,
)
from .edge_generators.substructure_indexed import generate_indexed_substructure_edges
from .io_utils import get_output_file_paths, normalize_smiles_value
from .memory_monitor import monitor_memory_usage
from .replacement import (
    _init_replacement_worker,
    _within_heavy_atom_limit,
    process_molecule_optimized,
)


def active_bulk_relations(config):
    if config.selected_additional_relations is None:
        return list(ADDITIONAL_RELATION_NAMES)
    return list(config.selected_additional_relations)


def generate_bulk_cross_relationships(old_output_dir, incremental_output_dir, config, skip_cross_replacement=False):
    old_files = get_output_file_paths(old_output_dir)
    new_files = get_output_file_paths(incremental_output_dir)
    old_molecule_csv = old_files["molecules"]
    new_molecule_csv = new_files["molecules"]
    active_relations = active_bulk_relations(config)

    if not os.path.exists(old_molecule_csv):
        raise FileNotFoundError(f"找不到旧库 molecule.csv: {old_molecule_csv}")
    if not os.path.exists(new_molecule_csv):
        raise FileNotFoundError(f"找不到新批次 molecule.csv: {new_molecule_csv}")

    print("[bulk-incremental] 开始生成 old-new 跨批次关系")
    print(f"[bulk-incremental] 旧库: {old_output_dir}")
    print(f"[bulk-incremental] 新批次: {incremental_output_dir}")
    print(f"[bulk-incremental] 跨批次增强关系: {', '.join(active_relations)}")

    start = time.time()
    timing = {}

    if not skip_cross_replacement:
        relation_start = time.time()
        timing["replacement_cross"] = generate_cross_replacement_edges(
            old_molecule_csv=old_molecule_csv,
            new_molecule_csv=new_molecule_csv,
            output_file=new_files["replacement"],
            config=config,
        )
        timing["replacement_cross"]["duration_seconds"] = round(time.time() - relation_start, 4)

    if "formula_isomer" in active_relations:
        relation_start = time.time()
        timing["formula_isomer_cross"] = generate_cross_formula_isomer_edges(
            old_molecule_csv=old_molecule_csv,
            new_molecule_csv=new_molecule_csv,
            output_file=new_files["isomer_edges"],
            batch_size=config.processing.csv_batch_size,
        )
        timing["formula_isomer_cross"]["duration_seconds"] = round(time.time() - relation_start, 4)

    if "similarity" in active_relations:
        relation_start = time.time()
        timing["similarity_cross"] = generate_cross_similarity_2d_edges(
            old_molecule_csv=old_molecule_csv,
            new_molecule_csv=new_molecule_csv,
            old_output_dir=old_output_dir,
            incremental_output_dir=incremental_output_dir,
            directed_output_file=new_files["similarity_directed_edges"],
            pair_output_file=new_files["similarity_edges"],
            audit_file=new_files["similarity_audit_json"],
            config=config.additional_relationships.similarity_2d,
        )
        timing["similarity_cross"]["duration_seconds"] = round(time.time() - relation_start, 4)

    if "similarity_3d" in active_relations:
        relation_start = time.time()
        timing["similarity_3d_cross"] = generate_cross_similarity_3d_edges(
            old_molecule_csv=old_molecule_csv,
            new_molecule_csv=new_molecule_csv,
            old_output_dir=old_output_dir,
            incremental_output_dir=incremental_output_dir,
            directed_output_file=new_files["similarity_3d_directed_edges"],
            pair_output_file=new_files["similarity_3d_edges"],
            failure_output_file=new_files["similarity_3d_failures"],
            audit_file=new_files["similarity_3d_audit_json"],
            config=config.additional_relationships.similarity_3d,
        )
        timing["similarity_3d_cross"]["duration_seconds"] = round(time.time() - relation_start, 4)

    if "substructure" in active_relations:
        relation_start = time.time()
        timing["substructure_cross"] = generate_cross_substructure_edges(
            old_molecule_csv=old_molecule_csv,
            new_molecule_csv=new_molecule_csv,
            output_file=new_files["substructure_edges"],
            config=config.additional_relationships,
        )
        timing["substructure_cross"]["duration_seconds"] = round(time.time() - relation_start, 4)

    for unsupported in ("complete_similarity", "complete_similarity_3d"):
        if unsupported in active_relations:
            print(
                f"[bulk-incremental] {unsupported} 是全量两两精算关系，"
                "批量增量不自动生成 old-new 全交叉边；需要时应单独评估后专门执行。"
            )

    if "reaction_template" in active_relations:
        print(
            "[bulk-incremental] reaction_template 的新批次内部边已由 batch 生成；"
            "old-new 跨批次反应组合属于组合爆炸型计算，本入口暂不默认追加。"
        )

    timing["total_bulk_cross_relationships"] = {"duration_seconds": round(time.time() - start, 4)}
    print(
        "[bulk-incremental] 跨批次关系完成: "
        f"elapsed={time.time() - start:.2f}s, mem={monitor_memory_usage():.1f}MB"
    )
    return timing


def generate_cross_formula_isomer_edges(old_molecule_csv, new_molecule_csv, output_file, batch_size=10000):
    print("[bulk formula_isomer] 构建旧库分子式索引")
    old_by_formula = defaultdict(dict)
    for chunk in pd.read_csv(old_molecule_csv, chunksize=batch_size):
        for mol_id, formula, ismiles in _iter_formula_rows(chunk):
            old_by_formula[formula].setdefault(ismiles, mol_id)

    cross_edges = set()
    processed_new = 0
    print("[bulk formula_isomer] 扫描新批次并生成 old-new 同分异构边")
    for chunk in pd.read_csv(new_molecule_csv, chunksize=batch_size):
        new_by_formula = defaultdict(dict)
        for mol_id, formula, ismiles in _iter_formula_rows(chunk):
            processed_new += 1
            new_by_formula[formula].setdefault(ismiles, mol_id)

        for formula, new_canons in new_by_formula.items():
            old_canons = old_by_formula.get(formula)
            if not old_canons:
                continue
            combined_canons = set(old_canons) | set(new_canons)
            if len(combined_canons) < 2:
                continue
            anchor_canon = sorted(combined_canons)[0]
            anchor_id = old_canons.get(anchor_canon) or new_canons.get(anchor_canon)

            if anchor_canon in new_canons:
                for old_canon, old_id in old_canons.items():
                    if old_canon != anchor_canon:
                        cross_edges.add((anchor_id, old_id, formula))
            else:
                for new_canon, new_id in new_canons.items():
                    if new_canon != anchor_canon:
                        cross_edges.add((anchor_id, new_id, formula))

        print(
            f"[bulk formula_isomer] 已扫描新分子 {processed_new}, "
            f"当前跨批次同分异构边 {len(cross_edges)}"
        )

    with open(output_file, "a", encoding="utf-8") as f:
        for src, dst, formula in sorted(cross_edges):
            f.write(f"{src},{dst},{formula}\n")

    print(f"[bulk formula_isomer] 完成: cross_edges={len(cross_edges)}")
    return {"counts": {"isomer_cross_edges": len(cross_edges)}}


def _iter_formula_rows(chunk):
    id_col = "id:ID(molecule)"
    smiles_col = "SMILES"
    formula_col = "formula"
    ismiles_col = "ismiles"
    for row in chunk.itertuples(index=False):
        row_map = dict(zip(chunk.columns, row))
        mol_id = str(row_map.get(id_col, "")).strip()
        formula = str(row_map.get(formula_col, "")).strip()
        ismiles = str(row_map.get(ismiles_col, "")).strip()
        if not ismiles:
            smiles = normalize_smiles_value(row_map.get(smiles_col, ""))
            mol = Chem.MolFromSmiles(smiles) if smiles else None
            if mol is not None:
                ismiles = Chem.MolToSmiles(mol, canonical=True)
        if mol_id and formula and ismiles:
            yield mol_id, formula, ismiles


def generate_cross_similarity_2d_edges(
    old_molecule_csv,
    new_molecule_csv,
    old_output_dir,
    incremental_output_dir,
    directed_output_file,
    pair_output_file,
    audit_file,
    config,
):
    print("[bulk similarity] 构建旧库 2D FAISS 索引")
    old_index_dir = os.path.join(incremental_output_dir, "cross_indexes", "old_similarity_2d")
    store = _prepare_streaming_similarity_store(
        old_molecule_csv,
        old_index_dir,
        fingerprint_bits=config.fingerprint_bits,
        batch_size=config.stream_batch_size,
        ann_vector_mode=config.ann_vector_mode,
        ann_dim=config.ann_dim,
        simhash_seed=config.simhash_seed,
        use_gpu=config.use_gpu,
        gpu_device=config.gpu_device,
        gpu_use_float16=config.gpu_use_float16,
        faiss_index_type=config.faiss_index_type,
        ivf_nlist=config.ivf_nlist,
        ivf_nprobe=config.ivf_nprobe,
        ivf_train_size=config.ivf_train_size,
        ivf_train_seed=config.ivf_train_seed,
        reuse_prepared_index=config.reuse_prepared_index,
        reuse_faiss_index=config.reuse_faiss_index,
        persist_index=config.persist_index,
    )
    del old_output_dir
    if store["total"] == 0:
        return {"counts": {"similarity_cross_edges": 0, "indexed_old_molecules": 0}}

    candidate_pool_size = max(int(config.top_k), int(config.candidate_pool_size))
    k = min(max(1, candidate_pool_size), store["total"])
    similarity_edges = 0
    tanimoto_checks = 0
    queried = 0
    tanimoto_workers = max(1, int(config.tanimoto_workers))
    tanimoto_task_batch_size = max(1, int(config.tanimoto_task_batch_size))
    tanimoto_pool = None
    if tanimoto_workers > 1:
        from .edge_generators.similarity_2d import _create_tanimoto_pool
        tanimoto_pool = _create_tanimoto_pool(store, tanimoto_workers)
        print(
            f"[bulk similarity] 启用多进程2D Tanimoto过滤: "
            f"workers={tanimoto_workers}, task_batch_size={tanimoto_task_batch_size}, "
            "worker_memmap=reuse"
        )

    try:
        with open(directed_output_file, "a", encoding="utf-8") as edge_f:
            for batch_ids, batch_packed, batch_counts, batch_dense in tqdm(
                _stream_similarity_batches(
                    new_molecule_csv,
                    fingerprint_bits=config.fingerprint_bits,
                    batch_size=config.query_batch_size,
                    ann_vector_mode=config.ann_vector_mode,
                    ann_dim=store["ann_dim"],
                    simhash_seed=config.simhash_seed,
                ),
                desc="生成2D相似度跨批次边",
            ):
                batch_start = time.time()
                faiss_start = time.time()
                scores, neighbors = store["index"].search(batch_dense, k)
                faiss_time = time.time() - faiss_start
                task_start = time.time()
                tasks = _build_tanimoto_tasks(
                    batch_packed,
                    batch_counts,
                    neighbors,
                    scores,
                    store,
                    threshold=config.threshold,
                    task_query_batch_size=tanimoto_task_batch_size,
                    query_offset=0,
                    source_ids=batch_ids,
                    same_index=False,
                    include_ids=tanimoto_pool is None,
                    final_top_k=config.top_k,
                )
                task_time = time.time() - task_start
                tanimoto_start = time.time()
                batch_edges, batch_checks = _consume_tanimoto_tasks(
                    edge_f,
                    tasks,
                    tanimoto_workers=tanimoto_workers,
                    tanimoto_task_batch_size=tanimoto_task_batch_size,
                    pool=tanimoto_pool,
                )
                tanimoto_time = time.time() - tanimoto_start
                similarity_edges += batch_edges
                tanimoto_checks += batch_checks
                queried += len(batch_ids)
                batch_time = time.time() - batch_start
                print(
                    f"[bulk similarity] 已查询新分子 {queried}, "
                    f"cross_edges={similarity_edges}, tanimoto_checks={tanimoto_checks}, "
                    f"batch_time={batch_time:.2f}s, faiss={faiss_time:.2f}s, "
                    f"task={task_time:.2f}s, tanimoto={tanimoto_time:.2f}s, "
                    f"mem={monitor_memory_usage():.1f}MB"
                )
                del batch_packed, batch_counts, batch_dense, scores, neighbors, tasks
                gc.collect()
    finally:
        if tanimoto_pool is not None:
            tanimoto_pool.close()
            tanimoto_pool.join()

    pair_audit = build_similarity_2d_pair_view(
        directed_file=directed_output_file,
        pair_file=pair_output_file,
        audit_file=audit_file,
        work_dir=os.path.join(incremental_output_dir, "similarity_2d_pair_parts"),
        partition_count=config.pair_partition_count,
        max_open_files=config.pair_max_open_files,
        extra_audit={
            "query_count": queried,
            "candidate_pool_size": candidate_pool_size,
            "final_top_k": int(config.top_k),
            "threshold": float(config.threshold),
            "ann_vector_mode": store["ann_vector_mode"],
            "ann_dimension": store["ann_dim"],
            "faiss_index_type": store["faiss_index_type"],
            "ivf_nlist": store["ivf_nlist"],
            "ivf_nprobe": store["ivf_nprobe"],
            "ivf_train_seed": int(config.ivf_train_seed),
            "ivf_train_sampling": "uniform_without_replacement",
            "exact_tanimoto_evaluations": tanimoto_checks,
            "incremental_package": True,
        },
    )

    print(
        f"[bulk similarity] 完成: cross_directed={similarity_edges}, "
        f"delta_pairs={pair_audit['unique_unordered_pairs']}, indexed_old={store['total']}"
    )
    return {
        "counts": {
            "similarity_cross_edges": similarity_edges,
            "similarity_delta_pairs": pair_audit["unique_unordered_pairs"],
            "indexed_old_molecules": store["total"],
            "tanimoto_workers": tanimoto_workers,
            "tanimoto_checks": tanimoto_checks,
        }
    }


def generate_cross_similarity_3d_edges(
    old_molecule_csv,
    new_molecule_csv,
    old_output_dir,
    incremental_output_dir,
    directed_output_file,
    pair_output_file,
    failure_output_file,
    audit_file,
    config,
):
    old_coords = _resolve_coords_file(old_output_dir, config.coords_file)
    new_coords = _resolve_coords_file(incremental_output_dir, None)
    if not old_coords or not new_coords:
        print(
            "[bulk similarity_3d] 缺少旧库或新批次3D坐标，跳过跨批次3D相似度: "
            f"old_coords={old_coords}, new_coords={new_coords}"
        )
        return {"counts": {"similarity_3d_cross_edges": 0, "usable_old_3d_molecules": 0, "usable_new_3d_molecules": 0}}

    print("[bulk similarity_3d] 准备旧库3D索引")
    old_store = None
    if config.reuse_prepared_index:
        old_store = _load_prepared_similarity3d_store(
            old_output_dir,
            use_gpu=config.use_gpu,
            gpu_device=config.gpu_device,
            gpu_use_float16=config.gpu_use_float16,
            faiss_index_type=config.faiss_index_type,
            ivf_nlist=config.ivf_nlist,
            ivf_nprobe=config.ivf_nprobe,
            ivf_train_size=config.ivf_train_size,
            ivf_train_seed=config.ivf_train_seed,
        )
    if old_store is None:
        old_store = _prepare_streaming_similarity3d_store(
            old_molecule_csv,
            old_coords,
            old_output_dir,
            stream_batch_size=config.stream_batch_size,
            use_gpu=config.use_gpu,
            gpu_device=config.gpu_device,
            gpu_use_float16=config.gpu_use_float16,
            faiss_index_type=config.faiss_index_type,
            ivf_nlist=config.ivf_nlist,
            ivf_nprobe=config.ivf_nprobe,
            ivf_train_size=config.ivf_train_size,
            ivf_train_seed=config.ivf_train_seed,
        )

    print("[bulk similarity_3d] 准备新批次3D查询向量")
    new_store = _load_prepared_similarity3d_query_store(incremental_output_dir)
    if new_store is None:
        new_store = _prepare_streaming_similarity3d_store(
            new_molecule_csv,
            new_coords,
            incremental_output_dir,
            stream_batch_size=config.stream_batch_size,
            use_gpu=False,
            gpu_device=config.gpu_device,
            gpu_use_float16=config.gpu_use_float16,
            faiss_index_type="flat",
        )

    if old_store["total"] == 0 or new_store["total"] == 0:
        return {
            "counts": {
                "similarity_3d_cross_edges": 0,
                "usable_old_3d_molecules": old_store["total"],
                "usable_new_3d_molecules": new_store["total"],
            }
        }

    candidate_pool_size = max(int(config.top_k), int(config.candidate_pool_size))
    k = min(max(1, candidate_pool_size), old_store["total"])
    edge_count = 0
    shape_evaluations = 0
    failure_count = 0
    o3a_success = 0
    o3a_failed = 0
    old_conn = sqlite3.connect(old_store["sqlite_path"])
    new_conn = sqlite3.connect(new_store["sqlite_path"])
    shape_workers = max(1, int(config.shape_workers))
    shape_task_batch_size = max(1, int(config.shape_task_batch_size))
    shape_executor = None
    if shape_workers > 1:
        mp_context = multiprocessing.get_context("spawn")
        shape_executor = ProcessPoolExecutor(max_workers=shape_workers, mp_context=mp_context)
        print(
            f"[bulk similarity_3d] 启用多进程3D shape精算: "
            f"workers={shape_workers}, task_batch_size={shape_task_batch_size}"
        )

    try:
        with open(directed_output_file, "a", encoding="utf-8") as edge_f, open(
            failure_output_file, "a", encoding="utf-8"
        ) as failure_f:
            for start_idx in tqdm(range(0, new_store["total"], config.query_batch_size), desc="生成3D相似度跨批次边"):
                end_idx = min(start_idx + config.query_batch_size, new_store["total"])
                query_vectors = np.asarray(new_store["vectors"][start_idx:end_idx], dtype=np.float32)
                neighbor_scores, neighbors = old_store["index"].search(query_vectors, k)

                needed_old = {int(j) for row in neighbors for j in row if int(j) >= 0}
                needed_new = set(range(start_idx, end_idx))
                old_meta = _fetch_meta_rows(old_conn, needed_old)
                new_meta = _fetch_meta_rows(new_conn, needed_new)
                shape_tasks = []

                for local_i in range(end_idx - start_idx):
                    new_idx = start_idx + local_i
                    src_meta = new_meta.get(new_idx)
                    if src_meta is None:
                        continue
                    candidates = []
                    for rank, old_idx in enumerate(neighbors[local_i], start=1):
                        old_idx = int(old_idx)
                        if old_idx < 0:
                            continue
                        usr_similarity = float(neighbor_scores[local_i, rank - 1])
                        if usr_similarity < config.usr_prefilter:
                            continue
                        dst_meta = old_meta.get(old_idx)
                        if dst_meta is None:
                            continue
                        candidates.append((dst_meta, usr_similarity, rank))
                    if candidates:
                        shape_tasks.append((src_meta, candidates))

                (
                    batch_edges,
                    batch_evaluations,
                    batch_failures,
                    batch_o3a_success,
                    batch_o3a_failed,
                ) = _consume_shape_tasks(
                    edge_f,
                    failure_f,
                    shape_tasks,
                    threshold=config.threshold,
                    final_top_k=config.top_k,
                    shape_workers=shape_workers,
                    shape_task_batch_size=shape_task_batch_size,
                    executor=shape_executor,
                )
                edge_count += batch_edges
                shape_evaluations += batch_evaluations
                failure_count += batch_failures
                o3a_success += batch_o3a_success
                o3a_failed += batch_o3a_failed

                print(
                    f"[bulk similarity_3d] 已查询新3D分子 {end_idx}/{new_store['total']}, "
                    f"cross_edges={edge_count}, shape_eval={shape_evaluations}, "
                    f"o3a_success={o3a_success}, o3a_failed={o3a_failed}, mem={monitor_memory_usage():.1f}MB"
                )
                del query_vectors, neighbor_scores, neighbors, old_meta, new_meta, shape_tasks
                gc.collect()
    finally:
        if shape_executor is not None:
            shape_executor.shutdown(wait=True)
        old_conn.close()
        new_conn.close()
    pair_audit = build_similarity_3d_pair_view(
        directed_file=directed_output_file,
        pair_file=pair_output_file,
        audit_file=audit_file,
        work_dir=os.path.join(incremental_output_dir, "similarity_3d_pair_parts"),
        partition_count=config.pair_partition_count,
        max_open_files=config.pair_max_open_files,
        extra_audit={
            "query_count": new_store["total"],
            "candidate_pool_size": candidate_pool_size,
            "final_top_k": int(config.top_k),
            "threshold": float(config.threshold),
            "usr_prefilter": float(config.usr_prefilter),
            "faiss_index_type": old_store.get("faiss_index_type"),
            "ivf_nlist": old_store.get("ivf_nlist"),
            "ivf_nprobe": old_store.get("ivf_nprobe"),
            "ivf_train_seed": int(config.ivf_train_seed),
            "ivf_train_sampling": "uniform_without_replacement",
            "shape_evaluations": shape_evaluations,
            "o3a_success": o3a_success,
            "o3a_failed": o3a_failed,
            "failure_records": failure_count,
            "incremental_package": True,
        },
    )
    print(
        f"[bulk similarity_3d] 完成: cross_edges={edge_count}, "
        f"old_usable={old_store['total']}, new_usable={new_store['total']}"
    )
    return {
        "counts": {
            "similarity_3d_cross_edges": edge_count,
            "similarity_3d_delta_pairs": pair_audit["unique_unordered_pairs"],
            "usable_old_3d_molecules": old_store["total"],
            "usable_new_3d_molecules": new_store["total"],
            "shape_evaluations": shape_evaluations,
            "o3a_success": o3a_success,
            "o3a_failed": o3a_failed,
            "faiss_index_kind": old_store["index_kind"],
        }
    }


def _resolve_coords_file(output_dir, configured_coords_file):
    if configured_coords_file and os.path.exists(configured_coords_file):
        return configured_coords_file
    candidate = os.path.join(output_dir, "coords_from_geometry.csv")
    if os.path.exists(candidate) and os.path.getsize(candidate) > 0:
        return candidate
    return None


def _load_prepared_similarity3d_query_store(output_dir):
    _, sqlite_path, vectors_path = _similarity3d_store_paths(output_dir)
    if not os.path.exists(sqlite_path) or not os.path.exists(vectors_path):
        return None

    try:
        conn = sqlite3.connect(sqlite_path)
        total = int(conn.execute("SELECT COUNT(*) FROM meta").fetchone()[0])
        conn.close()
    except Exception as exc:
        print(f"[bulk similarity_3d] 读取新批次3D查询元数据失败，将重新准备: {exc}")
        return None

    expected_size = total * 12 * np.dtype(np.float32).itemsize
    actual_size = os.path.getsize(vectors_path)
    if total <= 0 or actual_size != expected_size:
        print(
            "[bulk similarity_3d] 新批次3D查询向量文件尺寸不匹配，将重新准备: "
            f"total={total}, expected_bytes={expected_size}, actual_bytes={actual_size}"
        )
        return None

    vectors = np.memmap(vectors_path, mode="r", dtype=np.float32, shape=(total, 12))
    print(
        f"[bulk similarity_3d] 复用新批次3D查询向量: total={total}, "
        f"sqlite={sqlite_path}, vectors={vectors_path}"
    )
    return {
        "sqlite_path": sqlite_path,
        "vectors_path": vectors_path,
        "vectors": vectors,
        "index": None,
        "gpu_resources": None,
        "index_kind": "query_only",
        "total": total,
        "reused_prepared_index": True,
    }


def generate_cross_substructure_edges(old_molecule_csv, new_molecule_csv, output_file, config):
    mode = str(getattr(config, "substructure_index_mode", "indexed") or "indexed").strip().lower()
    if mode == "indexed":
        output_dir = os.path.dirname(output_file)
        print(
            "[bulk substructure] 使用独立磁盘倒排索引生成 old-new 精确子结构边"
        )
        result = generate_indexed_substructure_edges(
            molecule_csv_files=[old_molecule_csv, new_molecule_csv],
            output_file=output_file,
            output_dir=output_dir,
            config=config,
            append_existing=True,
            cross_only=True,
        )
        counts = result.setdefault("counts", {})
        counts["substructure_cross_edges"] = counts.get("substructure_edges", 0)
        return result

    print("[bulk substructure] 读取旧库分子记录")
    old_records = load_molecule_records(old_molecule_csv)
    print("[bulk substructure] 读取新批次分子记录")
    new_records = load_molecule_records(new_molecule_csv)
    if not old_records or not new_records:
        return {"counts": {"substructure_cross_edges": 0}}

    if mode == "sharded":
        print("[bulk substructure] 使用分片倒排索引模式生成 old-new 子结构边")
        stats_new_old = generate_sharded_substructure_edges(
            query_records=new_records,
            target_records=old_records,
            output_file=output_file,
            config=config,
            label="cross_new_to_old",
            append=True,
        )
        stats_old_new = generate_sharded_substructure_edges(
            query_records=old_records,
            target_records=new_records,
            output_file=output_file,
            config=config,
            label="cross_old_to_new",
            append=True,
        )
        edge_count = (
            stats_new_old.get("counts", {}).get("substructure_edges", 0)
            + stats_old_new.get("counts", {}).get("substructure_edges", 0)
        )
        exact_checks = (
            stats_new_old.get("counts", {}).get("exact_checks", 0)
            + stats_old_new.get("counts", {}).get("exact_checks", 0)
        )
        elapsed = stats_new_old.get("duration_seconds", 0) + stats_old_new.get("duration_seconds", 0)
        print(f"[bulk substructure] 分片模式完成: cross_edges={edge_count}, exact_checks={exact_checks}")
        return {
            "duration_seconds": round(elapsed, 4),
            "counts": {
                "substructure_cross_edges": edge_count,
                "exact_checks": exact_checks,
                "mode": "sharded",
            },
        }

    old_bits, old_postings = _build_pattern_postings(old_records, config.fingerprint_bits, "旧库")
    new_bits, new_postings = _build_pattern_postings(new_records, config.fingerprint_bits, "新批次")

    edge_count = 0
    exact_checks = 0
    with open(output_file, "a", encoding="utf-8") as edge_f:
        stats = _write_substructure_cross_direction(
            query_records=new_records,
            query_bits=new_bits,
            target_records=old_records,
            target_bits=old_bits,
            target_postings=old_postings,
            config=config,
            edge_f=edge_f,
            label="new->old",
        )
        edge_count += stats["edges"]
        exact_checks += stats["exact_checks"]

        stats = _write_substructure_cross_direction(
            query_records=old_records,
            query_bits=old_bits,
            target_records=new_records,
            target_bits=new_bits,
            target_postings=new_postings,
            config=config,
            edge_f=edge_f,
            label="old->new",
        )
        edge_count += stats["edges"]
        exact_checks += stats["exact_checks"]

    print(f"[bulk substructure] 完成: cross_edges={edge_count}, exact_checks={exact_checks}")
    return {"counts": {"substructure_cross_edges": edge_count, "exact_checks": exact_checks}}


def _build_pattern_postings(records, fingerprint_bits, label):
    postings = defaultdict(list)
    bits_list = []
    for idx, rec in enumerate(tqdm(records, desc=f"构建{label}子结构倒排索引")):
        bits = _pattern_bits(rec, fingerprint_bits)
        bits_list.append(bits)
        for bit in bits:
            postings[bit].append(idx)
        if idx > 0 and idx % 500000 == 0:
            print(f"[bulk substructure] {label}索引进度 {idx}/{len(records)}, mem={monitor_memory_usage():.1f}MB")
    return bits_list, postings


def _write_substructure_cross_direction(
    query_records,
    query_bits,
    target_records,
    target_bits,
    target_postings,
    config,
    edge_f,
    label,
):
    edges = 0
    exact_checks = 0
    no_candidates = 0
    start = time.time()

    print(
        f"[bulk substructure] {label} algorithm={SUBSTRUCTURE_ALGORITHM_VERSION}, "
        "candidate_filter=element_counts+rarest_posting+complete_pattern_subset, "
        f"candidate_cap={getattr(config, 'substructure_candidate_cap_per_shard', 64)}"
    )

    for q_idx, query in enumerate(tqdm(query_records, desc=f"生成子结构跨批次边({label})")):
        q_bits = query_bits[q_idx]
        if query.get("heavy_atoms", 0) <= 0:
            continue
        query_atom_counts = _atom_count_signature(query)

        if q_bits:
            rarest_bit = min(q_bits, key=lambda bit: len(target_postings.get(bit, ())))
            posting = target_postings.get(rarest_bit, ())
            candidates = [
                idx
                for idx in posting
                if target_records[idx]["heavy_atoms"] > query["heavy_atoms"]
                and q_bits.issubset(target_bits[idx])
                and np.all(_atom_count_signature(target_records[idx]) >= query_atom_counts)
            ]
        else:
            candidates = [
                idx
                for idx, target in enumerate(target_records)
                if target["heavy_atoms"] > query["heavy_atoms"]
                and np.all(_atom_count_signature(target) >= query_atom_counts)
            ]
        candidates, _ = _rank_and_limit_substructure_candidates(
            candidates,
            query,
            q_bits,
            target_records,
            target_bits,
            int(getattr(config, "substructure_candidate_cap_per_shard", 64) or 64),
        )
        if not candidates:
            no_candidates += 1
            continue

        for t_idx in candidates:
            target = target_records[t_idx]
            exact_checks += 1
            if target["mol"].HasSubstructMatch(query["mol"]):
                match = target["mol"].GetSubstructMatch(query["mol"])
                edge_f.write(f"{query['mol_id']},{target['mol_id']},{len(match)},{query['heavy_atoms']}\n")
                edges += 1

        if q_idx > 0 and q_idx % 50000 == 0:
            elapsed = max(time.time() - start, 1e-6)
            print(
                f"[bulk substructure] {label} progress={q_idx}/{len(query_records)}, "
                f"edges={edges}, exact_checks={exact_checks}, no_candidates={no_candidates}, "
                f"qps={q_idx/elapsed:.2f}, "
                f"mem={monitor_memory_usage():.1f}MB"
            )

    return {"edges": edges, "exact_checks": exact_checks}


def generate_cross_replacement_edges(old_molecule_csv, new_molecule_csv, output_file, config):
    print("[bulk replacement] 构建 old+new canonical SMILES 索引")
    canonical_set, old_prefer_map, new_prefer_map, old_ids, new_ids = _build_replacement_indexes(
        old_molecule_csv,
        new_molecule_csv,
        config.processing.csv_batch_size,
    )
    functional_groups = _build_replacement_functional_groups()
    worker_count = max(1, int(multiprocessing.cpu_count() * config.processing.cpu_percent))
    batch_size = max(1, config.processing.csv_batch_size // 10)
    limit = config.replacement.limit_heavy_atom_num

    total_edges = 0
    with open(output_file, "a", encoding="utf-8") as edge_f:
        total_edges += _write_replacement_cross_direction(
            source_csv=new_molecule_csv,
            target_ids=old_ids,
            canonical_set=canonical_set,
            smiles_to_id=old_prefer_map,
            functional_groups=functional_groups,
            output_f=edge_f,
            worker_count=worker_count,
            batch_size=batch_size,
            csv_batch_size=config.processing.csv_batch_size,
            limit_heavy_atom_num=limit,
            label="new->old",
        )
        total_edges += _write_replacement_cross_direction(
            source_csv=old_molecule_csv,
            target_ids=new_ids,
            canonical_set=canonical_set,
            smiles_to_id=new_prefer_map,
            functional_groups=functional_groups,
            output_f=edge_f,
            worker_count=worker_count,
            batch_size=batch_size,
            csv_batch_size=config.processing.csv_batch_size,
            limit_heavy_atom_num=limit,
            label="old->new",
        )

    print(f"[bulk replacement] 完成: cross_edges={total_edges}")
    return {"counts": {"replacement_cross_edges": total_edges}}


def _build_replacement_indexes(old_molecule_csv, new_molecule_csv, batch_size):
    canonical_set = set()
    old_map = {}
    new_map = {}
    old_ids = set()
    new_ids = set()

    for mol_id, canonical in _iter_canonical_rows(old_molecule_csv, batch_size, "old replacement index"):
        old_ids.add(mol_id)
        canonical_set.add(canonical)
        old_map[canonical] = mol_id
        new_map.setdefault(canonical, mol_id)

    for mol_id, canonical in _iter_canonical_rows(new_molecule_csv, batch_size, "new replacement index"):
        new_ids.add(mol_id)
        canonical_set.add(canonical)
        new_map[canonical] = mol_id
        old_map.setdefault(canonical, mol_id)

    print(
        f"[bulk replacement] 索引完成: canonical={len(canonical_set)}, "
        f"old_ids={len(old_ids)}, new_ids={len(new_ids)}, mem={monitor_memory_usage():.1f}MB"
    )
    return canonical_set, old_map, new_map, old_ids, new_ids


def _iter_canonical_rows(molecule_csv, batch_size, desc):
    total = 0
    for chunk in tqdm(pd.read_csv(molecule_csv, chunksize=batch_size), desc=desc):
        for row in chunk.itertuples(index=False):
            row_map = dict(zip(chunk.columns, row))
            mol_id = str(row_map.get("id:ID(molecule)", "")).strip()
            smiles = normalize_smiles_value(row_map.get("SMILES", ""))
            if not mol_id or not smiles:
                continue
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue
            total += 1
            yield mol_id, Chem.MolToSmiles(mol, canonical=True)
        print(f"[bulk replacement] {desc}: 已扫描有效分子 {total}")


def _build_replacement_functional_groups():
    from .chemistry_utils import get_exact_atom_count
    from .constants import COMMON_FUNCTIONAL_GROUPS

    functional_groups = []
    for fg_smiles in COMMON_FUNCTIONAL_GROUPS:
        fg_mol = Chem.MolFromSmiles(fg_smiles)
        if fg_mol:
            functional_groups.append((fg_smiles, fg_mol, get_exact_atom_count(fg_smiles)))
    return functional_groups


def _write_replacement_cross_direction(
    source_csv,
    target_ids,
    canonical_set,
    smiles_to_id,
    functional_groups,
    output_f,
    worker_count,
    batch_size,
    csv_batch_size,
    limit_heavy_atom_num,
    label,
):
    print(f"[bulk replacement] 开始方向 {label}, workers={worker_count}")
    edge_count = 0
    processed = 0
    start = time.time()
    seen_edges = set()

    with multiprocessing.Pool(
        processes=worker_count,
        initializer=_init_replacement_worker,
        initargs=(canonical_set, smiles_to_id, functional_groups),
    ) as pool:
        for chunk in pd.read_csv(source_csv, chunksize=csv_batch_size):
            tasks = []
            for row in chunk.itertuples(index=False):
                row_map = dict(zip(chunk.columns, row))
                mol_id = str(row_map.get("id:ID(molecule)", "")).strip()
                smiles = normalize_smiles_value(row_map.get("SMILES", ""))
                if not mol_id or not smiles:
                    continue
                mol = Chem.MolFromSmiles(smiles)
                if not _within_heavy_atom_limit(mol, limit_heavy_atom_num):
                    continue
                canonical = Chem.MolToSmiles(mol, canonical=True)
                tasks.append((canonical, mol_id))

            for start_idx in range(0, len(tasks), batch_size):
                sub_tasks = tasks[start_idx : start_idx + batch_size]
                if not sub_tasks:
                    continue
                for replacements, _ in pool.map(process_molecule_optimized, sub_tasks):
                    for edge in replacements:
                        if edge[1] not in target_ids or edge in seen_edges:
                            continue
                        seen_edges.add(edge)
                        source_id, target_id, fg_smiles, fg_formula, replace_atom = edge
                        if isinstance(replace_atom, int) and replace_atom > 0:
                            output_f.write(f"{source_id},{target_id},{fg_smiles},{fg_formula},{replace_atom}\n")
                            edge_count += 1
                processed += len(sub_tasks)

            elapsed = max(time.time() - start, 1e-6)
            print(
                f"[bulk replacement] {label}: processed={processed}, "
                f"edges={edge_count}, qps={processed/elapsed:.2f}, mem={monitor_memory_usage():.1f}MB"
            )
            del tasks
            gc.collect()

    return edge_count
