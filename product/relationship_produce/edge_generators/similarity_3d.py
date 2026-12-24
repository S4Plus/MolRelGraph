import gc
import multiprocessing
import os
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolAlign, rdMolDescriptors, rdShapeHelpers
from tqdm import tqdm

from ..core.index_store import load_index_bundle, save_index_bundle, search_topk
from ..core.records import build_mol_with_3d_conformer, load_3d_coordinates_map
from ..io_utils import normalize_smiles_value
from .similarity_2d import faiss, faiss_search_topk
from .similarity_pair_views import build_similarity_3d_pair_view


def _move_3d_index_to_gpu(index, use_gpu=False, gpu_device=0, gpu_use_float16=False):
    if faiss is None:
        return None, None, "none"
    if not use_gpu:
        return index, None, "cpu"
    try:
        if not hasattr(faiss, "StandardGpuResources"):
            print("当前FAISS不包含GPU能力，回退到CPU FAISS")
            return index, None, "cpu"
        gpu_resources = faiss.StandardGpuResources()
        co = faiss.GpuClonerOptions()
        co.useFloat16 = bool(gpu_use_float16)
        gpu_index = faiss.index_cpu_to_gpu(gpu_resources, int(gpu_device), index, co)
        print(
            f"使用GPU FAISS构建3D相似性索引: device={gpu_device}, "
            f"use_float16={bool(gpu_use_float16)}"
        )
        return gpu_index, gpu_resources, "gpu"
    except Exception as exc:
        print(f"GPU FAISS 初始化失败，回退到CPU FAISS: {exc}")
        return index, None, "cpu"


def _build_3d_faiss_index(
    use_gpu=False,
    gpu_device=0,
    gpu_use_float16=False,
    faiss_index_type="flat",
    train_vectors=None,
    ivf_nlist=8192,
    ivf_nprobe=16,
    ivf_train_seed=20260711,
):
    if faiss is None:
        return None, None, "none", None, None

    faiss_index_type = str(faiss_index_type or "flat").lower()
    if faiss_index_type == "flat":
        cpu_index = faiss.IndexFlatIP(12)
        index, gpu_resources, device_kind = _move_3d_index_to_gpu(
            cpu_index,
            use_gpu=use_gpu,
            gpu_device=gpu_device,
            gpu_use_float16=gpu_use_float16,
        )
        return index, gpu_resources, f"{device_kind}_flat", None, None

    if faiss_index_type != "ivf":
        raise ValueError("similarity_3d.faiss_index_type 仅支持 flat 或 ivf")

    train_vectors = np.asarray(train_vectors, dtype=np.float32) if train_vectors is not None else np.empty((0, 12), dtype=np.float32)
    if train_vectors.ndim != 2 or train_vectors.shape[1] != 12 or train_vectors.shape[0] == 0:
        raise RuntimeError("构建3D IVF FAISS索引需要至少一个12维训练向量")

    actual_nlist = min(int(ivf_nlist), int(train_vectors.shape[0]))
    actual_nlist = max(1, actual_nlist)
    actual_nprobe = min(max(1, int(ivf_nprobe)), actual_nlist)
    quantizer = faiss.IndexFlatIP(12)
    cpu_index = faiss.IndexIVFFlat(quantizer, 12, actual_nlist, faiss.METRIC_INNER_PRODUCT)
    cpu_index.cp.seed = int(ivf_train_seed)
    cpu_index.nprobe = actual_nprobe
    print(
        "[similarity_3d] 训练3D IVF FAISS索引: "
        f"train_vectors={train_vectors.shape[0]}, nlist={actual_nlist}, "
        f"nprobe={actual_nprobe}, seed={int(ivf_train_seed)}"
    )
    cpu_index.train(train_vectors)
    index, gpu_resources, device_kind = _move_3d_index_to_gpu(
        cpu_index,
        use_gpu=use_gpu,
        gpu_device=gpu_device,
        gpu_use_float16=gpu_use_float16,
    )
    if hasattr(index, "nprobe"):
        index.nprobe = actual_nprobe
    return index, gpu_resources, f"{device_kind}_ivf", actual_nlist, actual_nprobe


def _similarity3d_store_paths(output_dir):
    index_dir = os.path.join(output_dir, "indexes")
    return (
        index_dir,
        os.path.join(index_dir, "similarity_3d_meta.sqlite"),
        os.path.join(index_dir, "similarity_3d_usr_vectors.bin"),
    )


def _load_prepared_similarity3d_store(
    output_dir,
    use_gpu=False,
    gpu_device=0,
    gpu_use_float16=False,
    index_add_batch_size=200000,
    faiss_index_type="flat",
    ivf_nlist=8192,
    ivf_nprobe=16,
    ivf_train_size=400000,
    ivf_train_seed=20260711,
):
    index_dir, sqlite_path, vectors_path = _similarity3d_store_paths(output_dir)
    if not os.path.exists(sqlite_path) or not os.path.exists(vectors_path):
        print(
            "[similarity_3d] 未找到可复用3D索引文件，"
            f"sqlite={sqlite_path}, vectors={vectors_path}"
        )
        return None

    try:
        conn = sqlite3.connect(sqlite_path)
        total = int(conn.execute("SELECT COUNT(*) FROM meta").fetchone()[0])
        conn.close()
    except Exception as exc:
        print(f"[similarity_3d] 读取可复用 sqlite 失败，将重新准备3D索引: {exc}")
        return None

    expected_size = total * 12 * np.dtype(np.float32).itemsize
    actual_size = os.path.getsize(vectors_path)
    if total <= 0 or actual_size != expected_size:
        print(
            "[similarity_3d] 可复用3D向量文件尺寸不匹配，将重新准备3D索引: "
            f"total={total}, expected_bytes={expected_size}, actual_bytes={actual_size}"
        )
        return None

    vectors = np.memmap(vectors_path, mode="r", dtype=np.float32, shape=(total, 12))
    train_vectors = None
    if str(faiss_index_type or "flat").lower() == "ivf":
        train_limit = min(int(ivf_train_size), total)
        train_indices = np.random.default_rng(int(ivf_train_seed)).choice(
            total, size=train_limit, replace=False
        )
        train_vectors = np.asarray(vectors[train_indices], dtype=np.float32)

    index, gpu_resources, index_kind, actual_nlist, actual_nprobe = _build_3d_faiss_index(
        use_gpu=use_gpu,
        gpu_device=gpu_device,
        gpu_use_float16=gpu_use_float16,
        faiss_index_type=faiss_index_type,
        train_vectors=train_vectors,
        ivf_nlist=ivf_nlist,
        ivf_nprobe=ivf_nprobe,
        ivf_train_seed=ivf_train_seed,
    )
    if index is None:
        raise RuntimeError("FAISS 不可用，无法执行 similarity_3d")

    print(
        f"[similarity_3d] 复用已准备3D USR向量: total={total}, "
        f"sqlite={sqlite_path}, vectors={vectors_path}, index_kind={index_kind}"
    )
    for start_idx in tqdm(range(0, total, index_add_batch_size), desc="加载复用3D USR向量到FAISS"):
        end_idx = min(start_idx + index_add_batch_size, total)
        index.add(np.asarray(vectors[start_idx:end_idx], dtype=np.float32))

    return {
        "sqlite_path": sqlite_path,
        "vectors_path": vectors_path,
        "vectors": vectors,
        "index": index,
        "gpu_resources": gpu_resources,
        "index_kind": index_kind,
        "faiss_index_type": str(faiss_index_type or "flat").lower(),
        "ivf_nlist": actual_nlist,
        "ivf_nprobe": actual_nprobe,
        "total": total,
        "reused_prepared_index": True,
    }


def _iter_grouped_coords(coords_file, batch_size=200000):
    id_candidates = ["molecule_id", "id:ID(molecule)", "ID", "id"]
    current_id = None
    current_rows = []
    for chunk in pd.read_csv(coords_file, chunksize=batch_size):
        id_col = next((c for c in id_candidates if c in chunk.columns), None)
        if id_col is None:
            raise ValueError("3D坐标CSV缺少分子ID列，需包含 molecule_id / id:ID(molecule) / ID / id 之一")
        required = ["atom_index", "x", "y", "z"]
        missing = [c for c in required if c not in chunk.columns]
        if missing:
            raise ValueError(f"3D坐标CSV缺少必需列: {', '.join(missing)}")
        for mol_id_raw, atom_index_raw, x_raw, y_raw, z_raw in chunk[[id_col, "atom_index", "x", "y", "z"]].itertuples(index=False, name=None):
            try:
                mol_id = str(mol_id_raw)
                atom_index = int(atom_index_raw)
                xyz = (float(x_raw), float(y_raw), float(z_raw))
            except Exception:
                continue
            if current_id is None:
                current_id = mol_id
            if mol_id != current_id:
                yield current_id, current_rows
                current_id = mol_id
                current_rows = []
            current_rows.append((atom_index, xyz))
    if current_id is not None:
        yield current_id, current_rows


def _coords_dict_from_rows(rows):
    rows = sorted(rows, key=lambda item: item[0])
    return {atom_idx: xyz for atom_idx, xyz in rows}


def _coords_blob_from_rows(rows):
    rows = sorted(rows, key=lambda item: item[0])
    return np.asarray([xyz for _, xyz in rows], dtype=np.float32).tobytes()


def _coords_dict_from_blob(blob):
    arr = np.frombuffer(blob, dtype=np.float32)
    if arr.size % 3 != 0:
        return {}
    arr = arr.reshape(-1, 3)
    return {idx: (float(x), float(y), float(z)) for idx, (x, y, z) in enumerate(arr)}


def _prepare_streaming_similarity3d_store(
    molecule_csv,
    coords_file,
    output_dir,
    stream_batch_size=20000,
    use_gpu=False,
    gpu_device=0,
    gpu_use_float16=False,
    faiss_index_type="flat",
    ivf_nlist=8192,
    ivf_nprobe=16,
    ivf_train_size=400000,
    ivf_train_seed=20260711,
):
    index_dir, sqlite_path, vectors_path = _similarity3d_store_paths(output_dir)
    os.makedirs(index_dir, exist_ok=True)
    print(f"[similarity_3d] 准备3D流式存储: sqlite={sqlite_path}, vectors={vectors_path}")
    if os.path.exists(sqlite_path):
        os.remove(sqlite_path)
    if os.path.exists(vectors_path):
        os.remove(vectors_path)

    conn = sqlite3.connect(sqlite_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("CREATE TABLE meta (idx INTEGER PRIMARY KEY, mol_id TEXT, smiles TEXT, coords BLOB)")
    faiss_index_type = str(faiss_index_type or "flat").lower()
    index = None
    gpu_resources = None
    index_kind = "none"
    actual_nlist = None
    actual_nprobe = None
    if faiss_index_type not in {"flat", "ivf"}:
        raise ValueError("similarity_3d.faiss_index_type 仅支持 flat 或 ivf")

    coord_iter = _iter_grouped_coords(coords_file)
    current_coord = next(coord_iter, None)
    inserted = 0

    with open(vectors_path, "wb") as vec_f:
        chunk_idx = 0
        for chunk in pd.read_csv(molecule_csv, chunksize=stream_batch_size, usecols=["id:ID(molecule)", "SMILES"]):
            chunk_idx += 1
            print(f"[similarity_3d] 扫描 molecule.csv 第 {chunk_idx} 批, 当前批 {len(chunk)} 行")
            rows_to_insert = []
            batch_vectors = []
            chunk_matched_coords = 0
            chunk_valid_3d = 0
            for mol_id_raw, smiles_raw in chunk[["id:ID(molecule)", "SMILES"]].itertuples(index=False, name=None):
                mol_id = str(mol_id_raw)
                smiles = normalize_smiles_value(smiles_raw)
                if not smiles:
                    continue

                while current_coord is not None and current_coord[0] < mol_id:
                    current_coord = next(coord_iter, None)
                if current_coord is None or current_coord[0] != mol_id:
                    continue
                chunk_matched_coords += 1

                mol = Chem.MolFromSmiles(smiles)
                if mol is None:
                    continue
                coords_dict = _coords_dict_from_rows(current_coord[1])
                mol3d = build_mol_with_3d_conformer(mol, coords_dict)
                if mol3d is None:
                    current_coord = next(coord_iter, None)
                    continue
                try:
                    usr = np.asarray(rdMolDescriptors.GetUSR(mol3d), dtype=np.float32)
                except Exception:
                    current_coord = next(coord_iter, None)
                    continue
                if usr.size != 12:
                    current_coord = next(coord_iter, None)
                    continue

                norm = float(np.linalg.norm(usr))
                if norm <= 0:
                    current_coord = next(coord_iter, None)
                    continue

                usr_norm = (usr / norm).astype(np.float32, copy=False)
                batch_vectors.append(usr_norm)
                rows_to_insert.append((inserted, mol_id, smiles, sqlite3.Binary(_coords_blob_from_rows(current_coord[1]))))
                inserted += 1
                chunk_valid_3d += 1
                current_coord = next(coord_iter, None)

            if rows_to_insert:
                conn.executemany("INSERT INTO meta(idx, mol_id, smiles, coords) VALUES (?, ?, ?, ?)", rows_to_insert)
                conn.commit()
                vectors = np.vstack(batch_vectors).astype(np.float32, copy=False)
                vectors.tofile(vec_f)
            print(
                f"[similarity_3d] 第 {chunk_idx} 批完成: 命中坐标 {chunk_matched_coords}, "
                f"可用3D分子 {chunk_valid_3d}, 累计已索引 {inserted}"
            )

    conn.close()
    vectors = (
        np.memmap(vectors_path, mode="r", dtype=np.float32, shape=(inserted, 12))
        if inserted > 0
        else np.empty((0, 12), dtype=np.float32)
    )
    if inserted > 0:
        train_vectors = None
        if faiss_index_type == "ivf":
            train_limit = min(int(ivf_train_size), inserted)
            train_indices = np.random.default_rng(int(ivf_train_seed)).choice(
                inserted, size=train_limit, replace=False
            )
            train_vectors = np.asarray(vectors[train_indices], dtype=np.float32)
        index, gpu_resources, index_kind, actual_nlist, actual_nprobe = _build_3d_faiss_index(
            use_gpu=use_gpu,
            gpu_device=gpu_device,
            gpu_use_float16=gpu_use_float16,
            faiss_index_type=faiss_index_type,
            train_vectors=train_vectors,
            ivf_nlist=ivf_nlist,
            ivf_nprobe=ivf_nprobe,
            ivf_train_seed=ivf_train_seed,
        )
        if index is None:
            raise RuntimeError("FAISS 不可用或没有成功构建3D索引")
        for start_idx in tqdm(range(0, inserted, stream_batch_size), desc="加载3D USR向量到FAISS"):
            end_idx = min(start_idx + stream_batch_size, inserted)
            index.add(np.asarray(vectors[start_idx:end_idx], dtype=np.float32))
    print(f"[similarity_3d] 3D向量准备完成, 总可用3D分子: {inserted}, index_kind={index_kind}")
    return {
        "sqlite_path": sqlite_path,
        "vectors_path": vectors_path,
        "vectors": vectors,
        "index": index,
        "gpu_resources": gpu_resources,
        "index_kind": index_kind,
        "faiss_index_type": faiss_index_type,
        "ivf_nlist": actual_nlist,
        "ivf_nprobe": actual_nprobe,
        "total": inserted,
        "reused_prepared_index": False,
    }


def _fetch_meta_rows(conn, indices):
    if not indices:
        return {}
    ordered = sorted(set(int(i) for i in indices))
    placeholders = ",".join("?" for _ in ordered)
    cur = conn.execute(f"SELECT idx, mol_id, smiles, coords FROM meta WHERE idx IN ({placeholders})", ordered)
    return {int(idx): {"mol_id": mol_id, "smiles": smiles, "coords": coords} for idx, mol_id, smiles, coords in cur.fetchall()}


def _build_mol3d_from_meta(meta_row):
    mol = Chem.MolFromSmiles(meta_row["smiles"])
    if mol is None:
        return None
    coords = _coords_dict_from_blob(meta_row["coords"])
    if not coords:
        return None
    return build_mol_with_3d_conformer(mol, coords)


def _shape_similarity_task(task):
    src_meta = task["src"]
    threshold = float(task["threshold"])
    final_top_k = max(1, int(task["final_top_k"]))
    src_mol = _build_mol3d_from_meta(src_meta)
    if src_mol is None:
        return 0, [], [], 0, 0

    successful = []
    failure_lines = []
    evaluations = 0
    o3a_success = 0
    o3a_failed = 0
    for dst_meta, usr_similarity, ann_rank in task["candidates"]:
        # Float32 inner products can exceed one by a few ULPs.
        usr_similarity = min(1.0, max(0.0, float(usr_similarity)))
        dst_mol = _build_mol3d_from_meta(dst_meta)
        if dst_mol is None:
            failure_lines.append(
                f"{src_meta['mol_id']},{dst_meta['mol_id']},{ann_rank},{float(usr_similarity):.8f},"
                "failed,coordinate_or_structure_build_failed\n"
            )
            continue
        evaluations += 1
        left_meta, right_meta = (
            (src_meta, dst_meta)
            if str(src_meta["mol_id"]) <= str(dst_meta["mol_id"])
            else (dst_meta, src_meta)
        )
        left_mol = src_mol if left_meta is src_meta else dst_mol
        right_mol = dst_mol if right_meta is dst_meta else src_mol
        try:
            probe = Chem.Mol(left_mol)
            ref = Chem.Mol(right_mol)
            try:
                o3a = rdMolAlign.GetO3A(probe, ref)
                o3a.Align()
            except Exception as exc:
                reason = type(exc).__name__.replace(",", ";")
                failure_lines.append(
                    f"{src_meta['mol_id']},{dst_meta['mol_id']},{ann_rank},{float(usr_similarity):.8f},"
                    f"failed,{reason}\n"
                )
                o3a_failed += 1
                continue
            shape_similarity = 1.0 - float(rdShapeHelpers.ShapeTanimotoDist(probe, ref))
        except Exception as exc:
            reason = type(exc).__name__.replace(",", ";")
            failure_lines.append(
                f"{src_meta['mol_id']},{dst_meta['mol_id']},{ann_rank},{float(usr_similarity):.8f},"
                f"failed,{reason}\n"
            )
            o3a_failed += 1
            continue
        o3a_success += 1
        successful.append((shape_similarity, int(ann_rank), dst_meta, float(usr_similarity)))

    edge_lines = []
    shape_rank = 0
    for shape_similarity, ann_rank, dst_meta, usr_similarity in sorted(
        successful,
        key=lambda item: (-item[0], item[1], str(item[2]["mol_id"])),
    ):
        if shape_similarity < threshold:
            continue
        shape_rank += 1
        if shape_rank > final_top_k:
            break
        edge_lines.append(
            f"{src_meta['mol_id']},{dst_meta['mol_id']},{ann_rank},{shape_rank},"
            f"{usr_similarity:.8f},{shape_similarity:.8f},success,usr_o3a_shape\n"
        )
    return evaluations, edge_lines, failure_lines, o3a_success, o3a_failed


def _consume_shape_tasks(
    edge_f,
    failure_f,
    tasks,
    threshold,
    final_top_k,
    shape_workers=1,
    shape_task_batch_size=1000,
    executor=None,
):
    if not tasks:
        return 0, 0, 0, 0, 0

    prepared_tasks = []
    for src_meta, candidates in tasks:
        if not candidates:
            continue
        prepared_tasks.append(
            {
                "src": src_meta,
                "candidates": candidates,
                "threshold": threshold,
                "final_top_k": final_top_k,
            }
        )
    if not prepared_tasks:
        return 0, 0, 0, 0, 0

    edge_count = 0
    evaluations = 0
    failure_count = 0
    o3a_success = 0
    o3a_failed = 0
    batch_size = max(1, int(shape_task_batch_size))
    if executor is None or int(shape_workers) <= 1:
        for task in prepared_tasks:
            task_evaluations, edge_lines, failure_lines, task_success, task_failed = _shape_similarity_task(task)
            evaluations += task_evaluations
            edge_count += len(edge_lines)
            failure_count += len(failure_lines)
            o3a_success += task_success
            o3a_failed += task_failed
            edge_f.writelines(edge_lines)
            failure_f.writelines(failure_lines)
        return edge_count, evaluations, failure_count, o3a_success, o3a_failed

    for start_idx in range(0, len(prepared_tasks), batch_size):
        batch = prepared_tasks[start_idx:start_idx + batch_size]
        for task_evaluations, edge_lines, failure_lines, task_success, task_failed in executor.map(
            _shape_similarity_task, batch, chunksize=1
        ):
            evaluations += task_evaluations
            edge_count += len(edge_lines)
            failure_count += len(failure_lines)
            o3a_success += task_success
            o3a_failed += task_failed
            edge_f.writelines(edge_lines)
            failure_f.writelines(failure_lines)
    return edge_count, evaluations, failure_count, o3a_success, o3a_failed


def build_similarity_relationships_3d_streaming(
    molecule_csv,
    output_dir,
    output_files,
    similarity_3d_coords_file,
    similarity_3d_threshold=0.75,
    similarity_3d_top_k=48,
    similarity_3d_candidate_pool_size=96,
    similarity_3d_usr_prefilter=0.88,
    similarity_3d_max_shape_per_source=8,
    stream_batch_size=20000,
    query_batch_size=2000,
    use_gpu=False,
    gpu_device=0,
    gpu_use_float16=False,
    faiss_index_type="flat",
    ivf_nlist=8192,
    ivf_nprobe=16,
    ivf_train_size=400000,
    ivf_train_seed=20260711,
    shape_workers=1,
    shape_task_batch_size=1000,
    pair_partition_count=2048,
    pair_max_open_files=64,
    reuse_prepared_index=False,
):
    start = time.time()
    if not reuse_prepared_index and (not similarity_3d_coords_file or not os.path.exists(similarity_3d_coords_file)):
        return {
            "duration_seconds": round(time.time() - start, 4),
            "counts": {"similarity_3d_edges": 0, "usable_3d_molecules": 0},
        }

    print(
        f"[similarity_3d] 开始流式3D相似度: coords_file={similarity_3d_coords_file}, "
        f"stream_batch_size={stream_batch_size}, query_batch_size={query_batch_size}, "
        f"reuse_prepared_index={bool(reuse_prepared_index)}"
    )
    store = None
    if reuse_prepared_index:
        store = _load_prepared_similarity3d_store(
            output_dir,
            use_gpu=use_gpu,
            gpu_device=gpu_device,
            gpu_use_float16=gpu_use_float16,
            faiss_index_type=faiss_index_type,
            ivf_nlist=ivf_nlist,
            ivf_nprobe=ivf_nprobe,
            ivf_train_size=ivf_train_size,
            ivf_train_seed=ivf_train_seed,
        )
    if store is None:
        store = _prepare_streaming_similarity3d_store(
            molecule_csv,
            similarity_3d_coords_file,
            output_dir,
            stream_batch_size=stream_batch_size,
            use_gpu=use_gpu,
            gpu_device=gpu_device,
            gpu_use_float16=gpu_use_float16,
            faiss_index_type=faiss_index_type,
            ivf_nlist=ivf_nlist,
            ivf_nprobe=ivf_nprobe,
            ivf_train_size=ivf_train_size,
            ivf_train_seed=ivf_train_seed,
        )
    n = store["total"]
    if n < 2:
        return {
            "duration_seconds": round(time.time() - start, 4),
            "counts": {"similarity_3d_edges": 0, "usable_3d_molecules": n},
        }

    candidate_pool_size = max(int(similarity_3d_top_k), int(similarity_3d_candidate_pool_size))
    k = min(max(2, candidate_pool_size + 1), n)
    print(f"[similarity_3d] 开始FAISS查询: total={n}, top_k={k}, index_kind={store['index_kind']}")
    similarity_edges = 0
    shape_evaluations = 0
    alignment_failures = 0
    o3a_success = 0
    o3a_failed = 0
    conn = sqlite3.connect(store["sqlite_path"])
    shape_workers = max(1, int(shape_workers))
    shape_task_batch_size = max(1, int(shape_task_batch_size))
    shape_executor = None
    if shape_workers > 1:
        mp_context = multiprocessing.get_context("spawn")
        shape_executor = ProcessPoolExecutor(max_workers=shape_workers, mp_context=mp_context)
        print(
            f"[similarity_3d] 启用多进程3D shape精算: "
            f"workers={shape_workers}, task_batch_size={shape_task_batch_size}"
        )

    try:
        with open(output_files["similarity_3d_directed_edges"], "a") as edge_f, open(
            output_files["similarity_3d_failures"], "a"
        ) as failure_f:
            for start_idx in tqdm(range(0, n, query_batch_size), desc="生成3D相似性关系(流式FAISS)"):
                end_idx = min(start_idx + query_batch_size, n)
                print(f"[similarity_3d] 查询批次: {start_idx} - {end_idx} / {n}")
                query_vectors = np.asarray(store["vectors"][start_idx:end_idx], dtype=np.float32)
                neighbor_scores, neighbors = store["index"].search(query_vectors, k)

                needed_indices = set(range(start_idx, end_idx))
                for row in neighbors:
                    for j in row:
                        if int(j) >= 0:
                            needed_indices.add(int(j))
                meta_map = _fetch_meta_rows(conn, needed_indices)
                shape_tasks = []

                for local_i in range(end_idx - start_idx):
                    global_i = start_idx + local_i
                    src_meta = meta_map.get(global_i)
                    if src_meta is None:
                        continue
                    candidates = []
                    seen_indices = set()
                    retained_ann_rank = 0
                    for rank, j in enumerate(neighbors[local_i], start=1):
                        j = int(j)
                        if j < 0 or j == global_i or j in seen_indices:
                            continue
                        seen_indices.add(j)
                        retained_ann_rank += 1
                        usr_similarity = float(neighbor_scores[local_i, rank - 1])
                        if usr_similarity < similarity_3d_usr_prefilter:
                            continue
                        dst_meta = meta_map.get(j)
                        if dst_meta is None:
                            continue
                        candidates.append((dst_meta, usr_similarity, retained_ann_rank))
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
                    threshold=similarity_3d_threshold,
                    final_top_k=similarity_3d_top_k,
                    shape_workers=shape_workers,
                    shape_task_batch_size=shape_task_batch_size,
                    executor=shape_executor,
                )
                similarity_edges += batch_edges
                shape_evaluations += batch_evaluations
                alignment_failures += batch_failures
                o3a_success += batch_o3a_success
                o3a_failed += batch_o3a_failed

                print(
                    f"[similarity_3d_stream] 已查询 {end_idx}/{n} 个3D分子, "
                    f"当前有向边数 {similarity_edges}, 形状精算 {shape_evaluations}, "
                    f"O3A成功 {o3a_success}, O3A失败 {o3a_failed}"
                )
                del meta_map, shape_tasks, query_vectors, neighbor_scores, neighbors, needed_indices
                gc.collect()
    finally:
        if shape_executor is not None:
            shape_executor.shutdown(wait=True)
        conn.close()
    print("[similarity_3d] 开始从有向shape Top-K生成无向候选并集")
    pair_audit = build_similarity_3d_pair_view(
        directed_file=output_files["similarity_3d_directed_edges"],
        pair_file=output_files["similarity_3d_edges"],
        audit_file=output_files["similarity_3d_audit_json"],
        work_dir=os.path.join(output_dir, "similarity_3d_pair_parts"),
        partition_count=pair_partition_count,
        max_open_files=pair_max_open_files,
        extra_audit={
            "query_count": n,
            "candidate_pool_size": candidate_pool_size,
            "final_top_k": int(similarity_3d_top_k),
            "threshold": float(similarity_3d_threshold),
            "usr_prefilter": float(similarity_3d_usr_prefilter),
            "faiss_index_type": store.get("faiss_index_type"),
            "ivf_nlist": store.get("ivf_nlist"),
            "ivf_nprobe": store.get("ivf_nprobe"),
            "ivf_train_seed": int(ivf_train_seed),
            "ivf_train_sampling": "uniform_without_replacement",
            "shape_evaluations": shape_evaluations,
            "o3a_success": o3a_success,
            "o3a_failed": o3a_failed,
            "failure_records": alignment_failures,
        },
    )
    print(f"[similarity_3d] 3D pair归并完成: {pair_audit}")
    elapsed = time.time() - start
    print(
        f"3D形状精算次数: {shape_evaluations}，"
        f"USR预过滤阈值: {similarity_3d_usr_prefilter:.2f}，"
        f"每源候选池: {candidate_pool_size}，最终每源最多保留: {similarity_3d_top_k}"
    )
    return {
        "duration_seconds": round(elapsed, 4),
        "counts": {
            "similarity_3d_directed_edges": similarity_edges,
            "similarity_3d_edges": pair_audit["unique_unordered_pairs"],
            "usable_3d_molecules": n,
            "faiss_index_kind": store["index_kind"],
            "faiss_index_type": store.get("faiss_index_type"),
            "ivf_nlist": store.get("ivf_nlist"),
            "ivf_nprobe": store.get("ivf_nprobe"),
            "shape_workers": shape_workers,
            "candidate_pool_size": candidate_pool_size,
            "final_top_k": similarity_3d_top_k,
            "o3a_success": o3a_success,
            "o3a_failed": o3a_failed,
            "reciprocal_pairs": pair_audit["reciprocal_pairs"],
            "nonreciprocal_pairs": pair_audit["nonreciprocal_pairs"],
            "reused_prepared_index": bool(store.get("reused_prepared_index", False)),
        },
    }


def _build_usr_bundle(records, coords_file):
    coords_map = load_3d_coordinates_map(coords_file)
    usable_records = []
    usr_vectors = []
    mol3d_by_id = {}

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
        usable_records.append(rec)
        usr_vectors.append(usr)
        mol3d_by_id[rec["mol_id"]] = mol3d

    if not usr_vectors:
        return coords_map, usable_records, np.empty((0, 12), dtype=np.float32), mol3d_by_id

    x = np.vstack(usr_vectors).astype(np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return coords_map, usable_records, x / norms, mol3d_by_id


def generate_similarity_3d_batch(context):
    output_files = context["output_files"]
    output_dir = context["output_dir"]
    config = context["config"].similarity_3d
    molecule_csv = context.get("molecule_csv")
    if molecule_csv:
        return build_similarity_relationships_3d_streaming(
            molecule_csv=molecule_csv,
            output_dir=output_dir,
            output_files=output_files,
            similarity_3d_coords_file=config.coords_file,
            similarity_3d_threshold=config.threshold,
            similarity_3d_top_k=config.top_k,
            similarity_3d_candidate_pool_size=config.candidate_pool_size,
            similarity_3d_usr_prefilter=config.usr_prefilter,
            similarity_3d_max_shape_per_source=config.max_shape_per_source,
            stream_batch_size=config.stream_batch_size,
            query_batch_size=config.query_batch_size,
            use_gpu=config.use_gpu,
            gpu_device=config.gpu_device,
            gpu_use_float16=config.gpu_use_float16,
            faiss_index_type=config.faiss_index_type,
            ivf_nlist=config.ivf_nlist,
            ivf_nprobe=config.ivf_nprobe,
            ivf_train_size=config.ivf_train_size,
            ivf_train_seed=config.ivf_train_seed,
            shape_workers=config.shape_workers,
            shape_task_batch_size=config.shape_task_batch_size,
            pair_partition_count=config.pair_partition_count,
            pair_max_open_files=config.pair_max_open_files,
            reuse_prepared_index=config.reuse_prepared_index,
        )

    records = context["records"]
    result = {
        "duration_seconds": 0.0,
        "counts": {"similarity_3d_edges": 0, "usable_3d_molecules": 0},
    }
    coords_map = load_3d_coordinates_map(config.coords_file)
    if not coords_map:
        return result
    usable_records = []
    usr_vectors = []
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
        usable_records.append(rec)
        usr_vectors.append(usr)
    if usr_vectors:
        x = np.vstack(usr_vectors).astype(np.float32)
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        save_index_bundle(output_dir, "similarity_3d", [rec["mol_id"] for rec in usable_records], x / norms)
    return result


def build_similarity_relationships_3d(
    records,
    output_files,
    similarity_3d_coords_file,
    similarity_3d_threshold=0.75,
    similarity_3d_top_k=48,
    similarity_3d_usr_prefilter=0.88,
    similarity_3d_max_shape_per_source=8,
):
    del (
        records,
        output_files,
        similarity_3d_coords_file,
        similarity_3d_threshold,
        similarity_3d_top_k,
        similarity_3d_usr_prefilter,
        similarity_3d_max_shape_per_source,
    )
    raise RuntimeError("兼容3D构建路径已停用；请使用 build_similarity_relationships_3d_streaming")


def generate_similarity_3d_incremental(context):
    existing_records = context["existing_records"]
    new_record = context["new_record"]
    output_files = context["output_files"]
    output_dir = context["output_dir"]
    config = context["config"].similarity_3d

    start = time.time()
    if not config.coords_file:
        return {"duration_seconds": round(time.time() - start, 4), "counts": {"similarity_3d_edges": 0, "usable_3d_molecules": 0}}

    coords_map, usable_existing_records, existing_vectors, mol3d_by_id = _build_usr_bundle(existing_records, config.coords_file)
    coords = coords_map.get(str(new_record["mol_id"]))
    if not coords:
        if len(usable_existing_records) > 0:
            save_index_bundle(output_dir, "similarity_3d", [rec["mol_id"] for rec in usable_existing_records], existing_vectors)
        return {"duration_seconds": round(time.time() - start, 4), "counts": {"similarity_3d_edges": 0, "usable_3d_molecules": len(usable_existing_records)}}

    query_mol3d = build_mol_with_3d_conformer(new_record["mol"], coords)
    if query_mol3d is None:
        return {"duration_seconds": round(time.time() - start, 4), "counts": {"similarity_3d_edges": 0, "usable_3d_molecules": len(usable_existing_records)}}

    try:
        query_usr = np.asarray(rdMolDescriptors.GetUSR(query_mol3d), dtype=np.float32)
    except Exception:
        return {"duration_seconds": round(time.time() - start, 4), "counts": {"similarity_3d_edges": 0, "usable_3d_molecules": len(usable_existing_records)}}
    if query_usr.size == 0:
        return {"duration_seconds": round(time.time() - start, 4), "counts": {"similarity_3d_edges": 0, "usable_3d_molecules": len(usable_existing_records)}}

    query_vector = query_usr.reshape(1, -1).astype(np.float32)
    query_vector = query_vector / max(float(np.linalg.norm(query_vector)), 1.0)

    usable_ids = [rec["mol_id"] for rec in usable_existing_records]
    bundle = load_index_bundle(output_dir, "similarity_3d")
    if not bundle or bundle["mol_ids"] != usable_ids:
        save_index_bundle(output_dir, "similarity_3d", usable_ids, existing_vectors)
        bundle = load_index_bundle(output_dir, "similarity_3d")
    if bundle is None:
        bundle = {"mol_ids": usable_ids, "vectors": existing_vectors, "index": None}

    similarity_edges = 0
    failure_count = 0
    if len(usable_existing_records) > 0:
        candidate_pool_size = min(
            max(int(config.top_k), int(config.candidate_pool_size)), len(usable_existing_records)
        )
        neighbor_scores, neighbors = search_topk(bundle, query_vector, candidate_pool_size)
        source_meta = {
            "mol_id": str(new_record["mol_id"]),
            "smiles": new_record["smiles"],
            "coords": _coords_blob_from_rows(list(coords.items())),
        }
        candidates = []
        for ann_rank, (j, usr_similarity) in enumerate(zip(neighbors[0], neighbor_scores[0]), start=1):
            other = usable_existing_records[int(j)]
            other_coords = coords_map.get(str(other["mol_id"]))
            if not other_coords or float(usr_similarity) < config.usr_prefilter:
                continue
            candidates.append(
                (
                    {
                        "mol_id": str(other["mol_id"]),
                        "smiles": other["smiles"],
                        "coords": _coords_blob_from_rows(list(other_coords.items())),
                    },
                    float(usr_similarity),
                    ann_rank,
                )
            )
        _, edge_lines, failure_lines, _, _ = _shape_similarity_task(
            {
                "src": source_meta,
                "candidates": candidates,
                "threshold": config.threshold,
                "final_top_k": config.top_k,
            }
        )
        with open(output_files["similarity_3d_directed_edges"], "a") as directed_f, open(
            output_files["similarity_3d_failures"], "a"
        ) as failure_f, open(output_files["similarity_3d_edges"], "a") as pair_f:
            directed_f.writelines(edge_lines)
            failure_f.writelines(failure_lines)
            failure_count = len(failure_lines)
            for line in edge_lines:
                source_id, target_id, ann_rank, shape_rank, usr, shape, _, method = line.rstrip("\n").split(",")
                if source_id <= target_id:
                    left_id, right_id = source_id, target_id
                else:
                    left_id, right_id = target_id, source_id
                pair_f.write(f"{left_id},{right_id},{shape},{usr},{method}\n")
            similarity_edges = len(edge_lines)

    updated_ids = usable_ids + [new_record["mol_id"]]
    updated_vectors = np.vstack([existing_vectors, query_vector]) if len(usable_ids) > 0 else query_vector
    save_index_bundle(output_dir, "similarity_3d", updated_ids, updated_vectors)
    return {
        "duration_seconds": round(time.time() - start, 4),
        "counts": {
            "similarity_3d_edges": similarity_edges,
            "similarity_3d_failures": failure_count,
            "usable_3d_molecules": len(updated_ids),
        },
    }


def rebuild_similarity_3d_index(records, output_dir, coords_file):
    start = time.time()
    if not coords_file:
        return {
            "duration_seconds": round(time.time() - start, 4),
            "counts": {"indexed_molecules": 0, "usable_3d_molecules": 0},
        }

    _, usable_records, vectors, _ = _build_usr_bundle(records, coords_file)
    save_index_bundle(output_dir, "similarity_3d", [rec["mol_id"] for rec in usable_records], vectors)
    return {
        "duration_seconds": round(time.time() - start, 4),
        "counts": {"indexed_molecules": len(usable_records), "usable_3d_molecules": len(usable_records)},
    }
