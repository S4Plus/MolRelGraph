import json
import multiprocessing
import os
import time
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import DataStructs, rdMolDescriptors
from tqdm import tqdm

from ..core.index_store import load_index_bundle, save_index_bundle, search_topk
from ..core.records import build_similarity_input_records, dense_binary_matrix
from ..io_utils import normalize_smiles_value
from .similarity_pair_views import build_similarity_2d_pair_view

try:
    import faiss
except Exception:
    faiss = None


BITCOUNT_LUT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1).astype(np.uint8)
TANIMOTO_CONTEXT = None
SIMHASH_PROJECTION_CACHE = {}


def _ann_dimension(fingerprint_bits, ann_vector_mode, ann_dim):
    if str(ann_vector_mode or "morgan").lower() == "simhash":
        return int(ann_dim)
    return int(fingerprint_bits)


def _simhash_projection(fingerprint_bits, ann_dim, simhash_seed):
    key = (int(fingerprint_bits), int(ann_dim), int(simhash_seed))
    projection = SIMHASH_PROJECTION_CACHE.get(key)
    if projection is None:
        rng = np.random.default_rng(int(simhash_seed))
        projection = rng.choice(
            np.asarray([-1.0, 1.0], dtype=np.float32),
            size=(int(fingerprint_bits), int(ann_dim)),
        ).astype(np.float32, copy=False)
        SIMHASH_PROJECTION_CACHE[key] = projection
    return projection


def _simhash_vector_from_bits(bit_array, fingerprint_bits, ann_dim, simhash_seed):
    active = np.flatnonzero(bit_array[:fingerprint_bits])
    if active.size == 0:
        return None
    vector = _simhash_projection(fingerprint_bits, ann_dim, simhash_seed)[active].sum(axis=0, dtype=np.float32)
    norm = np.linalg.norm(vector)
    if norm == 0:
        return None
    return (vector / norm).astype(np.float32, copy=False)


def faiss_search_topk(index: Any, vectors: np.ndarray, k: int):
    index.add(vectors)
    distances, neighbors = index.search(vectors, k)
    return distances, neighbors


def _normalized_similarity_matrix(records, fingerprint_bits):
    similarity_records = build_similarity_input_records(records, fingerprint_bits=fingerprint_bits)
    x = dense_binary_matrix(similarity_records, fingerprint_bits=fingerprint_bits)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return similarity_records, x / norms


def _ensure_index_bundle(output_dir, records, bundle_name, fingerprint_bits):
    expected_ids = [rec["mol_id"] for rec in records]
    bundle = load_index_bundle(output_dir, bundle_name)
    if bundle and bundle["mol_ids"] == expected_ids:
        return bundle, build_similarity_input_records(records, fingerprint_bits=fingerprint_bits)

    similarity_records, vectors = _normalized_similarity_matrix(records, fingerprint_bits=fingerprint_bits)
    save_index_bundle(output_dir, bundle_name, expected_ids, vectors)
    reloaded = load_index_bundle(output_dir, bundle_name)
    return {"mol_ids": expected_ids, "vectors": vectors, "index": reloaded["index"] if reloaded else None}, similarity_records


def _stream_similarity_batches(
    molecule_csv,
    fingerprint_bits,
    batch_size,
    ann_vector_mode="morgan",
    ann_dim=128,
    simhash_seed=13,
):
    ann_vector_mode = str(ann_vector_mode or "morgan").lower()
    for chunk in pd.read_csv(molecule_csv, chunksize=batch_size, usecols=["id:ID(molecule)", "SMILES"]):
        chunk["SMILES"] = chunk["SMILES"].map(normalize_smiles_value)
        ids = []
        packed_rows = []
        bit_counts = []
        ann_rows = []

        for mol_id_raw, smiles in chunk[["id:ID(molecule)", "SMILES"]].itertuples(index=False, name=None):
            if not smiles:
                continue
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue
            fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, 2, nBits=fingerprint_bits)
            arr = np.zeros((fingerprint_bits,), dtype=np.uint8)
            DataStructs.ConvertToNumpyArray(fp, arr)
            bit_count = int(arr.sum())
            if bit_count == 0:
                continue

            ids.append(str(mol_id_raw))
            packed_rows.append(np.packbits(arr, bitorder="little"))
            bit_counts.append(bit_count)
            if ann_vector_mode == "simhash":
                ann_vector = _simhash_vector_from_bits(
                    arr,
                    fingerprint_bits=fingerprint_bits,
                    ann_dim=ann_dim,
                    simhash_seed=simhash_seed,
                )
                if ann_vector is None:
                    ids.pop()
                    packed_rows.pop()
                    bit_counts.pop()
                    continue
                ann_rows.append(ann_vector)
            else:
                ann_rows.append(arr.astype(np.float32) / np.sqrt(bit_count))

        if not ids:
            continue

        yield (
            ids,
            np.vstack(packed_rows).astype(np.uint8, copy=False),
            np.asarray(bit_counts, dtype=np.uint16),
            np.vstack(ann_rows).astype(np.float32, copy=False),
        )


def _move_faiss_index_to_gpu(index, use_gpu=False, gpu_device=0, gpu_use_float16=False):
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
            f"使用GPU FAISS构建2D相似性索引: device={gpu_device}, "
            f"use_float16={bool(gpu_use_float16)}"
        )
        return gpu_index, gpu_resources, "gpu"
    except Exception as exc:
        print(f"GPU FAISS 初始化失败，回退到CPU FAISS: {exc}")
        return index, None, "cpu"


def _build_flat_faiss_index(fingerprint_bits, use_gpu=False, gpu_device=0, gpu_use_float16=False):
    if faiss is None:
        return None, None, "none"

    cpu_index = faiss.IndexFlatIP(fingerprint_bits)
    return _move_faiss_index_to_gpu(
        cpu_index,
        use_gpu=use_gpu,
        gpu_device=gpu_device,
        gpu_use_float16=gpu_use_float16,
    )


def _build_ivf_faiss_index(
    fingerprint_bits,
    train_vectors,
    ivf_nlist,
    ivf_nprobe,
    ivf_train_seed=20260711,
    use_gpu=False,
    gpu_device=0,
    gpu_use_float16=False,
):
    if faiss is None:
        return None, None, "none", 0, 0

    train_vectors = np.asarray(train_vectors, dtype=np.float32)
    if train_vectors.ndim != 2 or train_vectors.shape[0] == 0:
        raise RuntimeError("构建2D IVF FAISS索引需要至少一个训练向量")

    actual_nlist = min(int(ivf_nlist), int(train_vectors.shape[0]))
    actual_nlist = max(1, actual_nlist)
    quantizer = faiss.IndexFlatIP(fingerprint_bits)
    cpu_index = faiss.IndexIVFFlat(quantizer, fingerprint_bits, actual_nlist, faiss.METRIC_INNER_PRODUCT)
    cpu_index.cp.seed = int(ivf_train_seed)
    cpu_index.nprobe = min(max(1, int(ivf_nprobe)), actual_nlist)
    print(
        "[similarity_stream] 训练2D IVF FAISS索引: "
        f"train_vectors={train_vectors.shape[0]}, nlist={actual_nlist}, "
        f"nprobe={cpu_index.nprobe}, seed={int(ivf_train_seed)}"
    )
    cpu_index.train(train_vectors)
    index, gpu_resources, device_kind = _move_faiss_index_to_gpu(
        cpu_index,
        use_gpu=use_gpu,
        gpu_device=gpu_device,
        gpu_use_float16=gpu_use_float16,
    )
    if hasattr(index, "nprobe"):
        index.nprobe = min(max(1, int(ivf_nprobe)), actual_nlist)
    return index, gpu_resources, f"{device_kind}_ivf", actual_nlist, min(max(1, int(ivf_nprobe)), actual_nlist)


def _faiss_index_to_cpu(index):
    if faiss is None or index is None:
        return None
    try:
        if hasattr(faiss, "index_gpu_to_cpu"):
            return faiss.index_gpu_to_cpu(index)
    except Exception:
        pass
    return index


def _write_streaming_faiss_index(
    index,
    index_path,
    meta_path,
    *,
    total,
    fingerprint_bits,
    ann_vector_mode,
    ann_dim,
    simhash_seed,
    faiss_index_type,
    index_kind,
    ivf_nlist,
    ivf_nprobe,
    ivf_train_seed,
):
    if faiss is None or index is None:
        return False
    try:
        cpu_index = _faiss_index_to_cpu(index)
        faiss.write_index(cpu_index, index_path)
        meta = {
            "total": int(total),
            "fingerprint_bits": int(fingerprint_bits),
            "ann_vector_mode": str(ann_vector_mode),
            "ann_dim": int(ann_dim),
            "simhash_seed": int(simhash_seed),
            "faiss_index_type": str(faiss_index_type),
            "index_kind": str(index_kind),
            "ivf_nlist": int(ivf_nlist or 0),
            "ivf_nprobe": int(ivf_nprobe or 0),
            "ivf_train_seed": int(ivf_train_seed),
            "ivf_train_sampling": "uniform_without_replacement",
            "ntotal": int(cpu_index.ntotal),
            "d": int(cpu_index.d),
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        print(f"[similarity_stream] 已保存2D FAISS索引: {index_path}")
        return True
    except Exception as exc:
        print(f"[similarity_stream] 保存2D FAISS索引失败，后续仍可重建: {exc}")
        return False


def _load_streaming_faiss_index(
    index_path,
    meta_path,
    *,
    total,
    fingerprint_bits,
    ann_vector_mode,
    ann_dim,
    simhash_seed,
    faiss_index_type,
    ivf_nprobe,
    ivf_train_seed,
    use_gpu=False,
    gpu_device=0,
    gpu_use_float16=False,
):
    if faiss is None or not os.path.exists(index_path) or not os.path.exists(meta_path):
        return None
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if int(meta.get("total", -1)) != int(total):
            print("[similarity_stream] 2D FAISS索引 total 不匹配，重新构建")
            return None
        if int(meta.get("fingerprint_bits", -1)) != int(fingerprint_bits):
            print("[similarity_stream] 2D FAISS索引 fingerprint_bits 不匹配，重新构建")
            return None
        if str(meta.get("ann_vector_mode", "morgan")) != str(ann_vector_mode):
            print("[similarity_stream] 2D FAISS索引 ann_vector_mode 不匹配，重新构建")
            return None
        if int(meta.get("ann_dim", fingerprint_bits)) != int(ann_dim):
            print("[similarity_stream] 2D FAISS索引 ann_dim 不匹配，重新构建")
            return None
        if int(meta.get("simhash_seed", 13)) != int(simhash_seed):
            print("[similarity_stream] 2D FAISS索引 simhash_seed 不匹配，重新构建")
            return None
        if str(meta.get("faiss_index_type", "")) != str(faiss_index_type):
            print("[similarity_stream] 2D FAISS索引类型不匹配，重新构建")
            return None
        if int(meta.get("ivf_train_seed", 20260711)) != int(ivf_train_seed):
            print("[similarity_stream] 2D FAISS索引训练种子不匹配，重新构建")
            return None
        cpu_index = faiss.read_index(index_path)
        if int(cpu_index.ntotal) != int(total) or int(cpu_index.d) != int(ann_dim):
            print("[similarity_stream] 2D FAISS索引维度或数量不匹配，重新构建")
            return None
        actual_nlist = int(meta.get("ivf_nlist", 0)) or None
        actual_nprobe = int(ivf_nprobe)
        if hasattr(cpu_index, "nprobe"):
            actual_nprobe = min(max(1, int(ivf_nprobe)), int(actual_nlist or ivf_nprobe))
            cpu_index.nprobe = actual_nprobe
        index, gpu_resources, device_kind = _move_faiss_index_to_gpu(
            cpu_index,
            use_gpu=use_gpu,
            gpu_device=gpu_device,
            gpu_use_float16=gpu_use_float16,
        )
        index_kind = f"{device_kind}_{faiss_index_type}"
        print(
            "[similarity_stream] 复用已保存2D FAISS索引: "
            f"total={total}, index={index_path}, index_kind={index_kind}, nprobe={actual_nprobe}"
        )
        return index, gpu_resources, index_kind, actual_nlist, actual_nprobe
    except Exception as exc:
        print(f"[similarity_stream] 读取2D FAISS索引失败，重新构建: {exc}")
        return None


def _load_prepared_similarity2d_store(packed_path, counts_path, ids_path, fingerprint_bits):
    if not os.path.exists(packed_path) or not os.path.exists(counts_path) or not os.path.exists(ids_path):
        print(
            "[similarity_stream] 未找到可复用2D指纹文件，重新构建: "
            f"packed={packed_path}, counts={counts_path}, ids={ids_path}"
        )
        return None
    try:
        with open(ids_path, "r", encoding="utf-8") as f:
            ids = json.load(f)
    except Exception as exc:
        print(f"[similarity_stream] 读取2D ids失败，重新构建: {exc}")
        return None

    total = len(ids)
    packed_bytes = (fingerprint_bits + 7) // 8
    expected_packed_size = total * packed_bytes
    expected_counts_size = total * np.dtype(np.uint16).itemsize
    actual_packed_size = os.path.getsize(packed_path)
    actual_counts_size = os.path.getsize(counts_path)
    if total <= 0 or actual_packed_size != expected_packed_size or actual_counts_size != expected_counts_size:
        print(
            "[similarity_stream] 可复用2D指纹文件尺寸不匹配，重新构建: "
            f"total={total}, expected_packed={expected_packed_size}, actual_packed={actual_packed_size}, "
            f"expected_counts={expected_counts_size}, actual_counts={actual_counts_size}"
        )
        return None

    packed = np.memmap(packed_path, mode="r", dtype=np.uint8, shape=(total, packed_bytes))
    counts = np.memmap(counts_path, mode="r", dtype=np.uint16, shape=(total,))
    return ids, packed, counts, total


def _prepare_streaming_similarity_store(
    molecule_csv,
    output_dir,
    fingerprint_bits,
    batch_size,
    ann_vector_mode="morgan",
    ann_dim=128,
    simhash_seed=13,
    use_gpu=False,
    gpu_device=0,
    gpu_use_float16=False,
    faiss_index_type="flat",
    ivf_nlist=4096,
    ivf_nprobe=32,
    ivf_train_size=200000,
    ivf_train_seed=20260711,
    reuse_prepared_index=False,
    reuse_faiss_index=True,
    persist_index=False,
):
    temp_dir = os.path.join(output_dir, "indexes")
    os.makedirs(temp_dir, exist_ok=True)

    packed_path = os.path.join(temp_dir, "similarity_2d_packed.bin")
    counts_path = os.path.join(temp_dir, "similarity_2d_counts.bin")
    ids_path = os.path.join(temp_dir, "similarity_2d_ids.json")
    faiss_index_path = os.path.join(temp_dir, "similarity_2d.faiss.index")
    faiss_meta_path = os.path.join(temp_dir, "similarity_2d.faiss.meta.json")

    packed_bytes = (fingerprint_bits + 7) // 8
    ids = []
    total = 0
    ann_vector_mode = str(ann_vector_mode or "morgan").lower()
    ann_vector_dim = _ann_dimension(fingerprint_bits, ann_vector_mode, ann_dim)
    faiss_index_type = str(faiss_index_type or "flat").lower()
    if faiss_index_type not in {"flat", "ivf"}:
        raise ValueError("similarity_2d.faiss_index_type 仅支持 flat 或 ivf")
    print(
        "[similarity_stream] 2D FAISS召回向量: "
        f"mode={ann_vector_mode}, dim={ann_vector_dim}, fingerprint_bits={fingerprint_bits}, "
        f"simhash_seed={simhash_seed}"
    )

    index = None
    gpu_resources = None
    index_kind = "none"
    ivf_actual_nlist = None
    ivf_actual_nprobe = None

    def build_index_from_packed(all_packed, all_counts, total_count):
        nonlocal index, gpu_resources, index_kind, ivf_actual_nlist, ivf_actual_nprobe
        rebuild_start = time.time()
        print(
            "[similarity_stream] 开始从packed指纹重建2D FAISS索引: "
            f"total={total_count}, index_type={faiss_index_type}, ann_mode={ann_vector_mode}, "
            f"ann_dim={ann_vector_dim}, batch_size={batch_size}, persist_index={persist_index}",
            flush=True,
        )
        if faiss_index_type == "flat":
            print("[similarity_stream] 初始化2D Flat FAISS索引", flush=True)
            index, gpu_resources, device_kind = _build_flat_faiss_index(
                ann_vector_dim,
                use_gpu=use_gpu,
                gpu_device=gpu_device,
                gpu_use_float16=gpu_use_float16,
            )
            index_kind = f"{device_kind}_flat"
            if index is None:
                raise RuntimeError("FAISS 不可用，流式 similarity 需要安装 faiss")
        else:
            train_limit = min(int(ivf_train_size), total_count)
            print(
                "[similarity_stream] 开始生成2D IVF训练向量: "
                f"train_limit={train_limit}, ann_dim={ann_vector_dim}",
                flush=True,
            )
            train_vector_start = time.time()
            train_indices = np.random.default_rng(int(ivf_train_seed)).choice(
                total_count, size=train_limit, replace=False
            )
            train_vectors = _ann_vectors_from_packed_rows_with_progress(
                np.asarray(all_packed[train_indices]),
                fingerprint_bits=fingerprint_bits,
                ann_vector_mode=ann_vector_mode,
                ann_dim=ann_vector_dim,
                simhash_seed=simhash_seed,
                counts=np.asarray(all_counts[train_indices]),
                chunk_size=batch_size,
                label="生成2D IVF训练向量",
            )
            print(
                "[similarity_stream] 2D IVF训练向量生成完成: "
                f"shape={train_vectors.shape}, elapsed={time.time() - train_vector_start:.2f}s",
                flush=True,
            )
            train_start = time.time()
            index, gpu_resources, index_kind, ivf_actual_nlist, ivf_actual_nprobe = _build_ivf_faiss_index(
                ann_vector_dim,
                train_vectors,
                ivf_nlist=ivf_nlist,
                ivf_nprobe=ivf_nprobe,
                ivf_train_seed=ivf_train_seed,
                use_gpu=use_gpu,
                gpu_device=gpu_device,
                gpu_use_float16=gpu_use_float16,
            )
            print(
                "[similarity_stream] 2D IVF FAISS索引训练完成: "
                f"index_kind={index_kind}, nlist={ivf_actual_nlist}, nprobe={ivf_actual_nprobe}, "
                f"elapsed={time.time() - train_start:.2f}s",
                flush=True,
            )
        total_batches = (total_count + batch_size - 1) // batch_size
        print(
            "[similarity_stream] 开始加载复用2D指纹到FAISS: "
            f"total_batches={total_batches}, total={total_count}",
            flush=True,
        )
        for batch_no, start_idx in enumerate(
            tqdm(range(0, total_count, batch_size), desc="加载复用2D指纹到FAISS"),
            start=1,
        ):
            batch_start = time.time()
            end_idx = min(start_idx + batch_size, total_count)
            dense_start = time.time()
            vectors = _ann_vectors_from_packed_rows(
                np.asarray(all_packed[start_idx:end_idx]),
                fingerprint_bits=fingerprint_bits,
                ann_vector_mode=ann_vector_mode,
                ann_dim=ann_vector_dim,
                simhash_seed=simhash_seed,
                counts=np.asarray(all_counts[start_idx:end_idx]),
            )
            dense_time = time.time() - dense_start
            add_start = time.time()
            index.add(vectors)
            add_time = time.time() - add_start
            print(
                f"[similarity_stream] 加载2D FAISS批次 {batch_no}/{total_batches}: "
                f"rows={end_idx - start_idx}, batch_time={time.time() - batch_start:.2f}s, "
                f"dense={dense_time:.2f}s, faiss_add={add_time:.2f}s",
                flush=True,
            )
        print(
            "[similarity_stream] 从packed指纹重建2D FAISS索引完成: "
            f"elapsed={time.time() - rebuild_start:.2f}s",
            flush=True,
        )
        if persist_index:
            print("[similarity_stream] persist_index=true，开始保存2D FAISS索引", flush=True)
            _write_streaming_faiss_index(
                index,
                faiss_index_path,
                faiss_meta_path,
                total=total_count,
                fingerprint_bits=fingerprint_bits,
                ann_vector_mode=ann_vector_mode,
                ann_dim=ann_vector_dim,
                simhash_seed=simhash_seed,
                faiss_index_type=faiss_index_type,
                index_kind=index_kind,
                ivf_nlist=ivf_actual_nlist,
                ivf_nprobe=ivf_actual_nprobe,
                ivf_train_seed=ivf_train_seed,
            )

    if reuse_prepared_index:
        reused = _load_prepared_similarity2d_store(
            packed_path=packed_path,
            counts_path=counts_path,
            ids_path=ids_path,
            fingerprint_bits=fingerprint_bits,
        )
        if reused is not None:
            ids, packed, counts, total = reused
            print(
                "[similarity_stream] 复用已准备2D指纹文件: "
                f"total={total}, packed={packed_path}, counts={counts_path}, ids={ids_path}"
            )
            if total > 0:
                loaded_index = None
                if reuse_faiss_index:
                    loaded_index = _load_streaming_faiss_index(
                        faiss_index_path,
                        faiss_meta_path,
                        total=total,
                        fingerprint_bits=fingerprint_bits,
                        ann_vector_mode=ann_vector_mode,
                        ann_dim=ann_vector_dim,
                        simhash_seed=simhash_seed,
                        faiss_index_type=faiss_index_type,
                        ivf_nprobe=ivf_nprobe,
                        ivf_train_seed=ivf_train_seed,
                        use_gpu=use_gpu,
                        gpu_device=gpu_device,
                        gpu_use_float16=gpu_use_float16,
                    )
                else:
                    print("[similarity_stream] reuse_faiss_index=false，跳过已保存2D FAISS索引复用", flush=True)
                if loaded_index is not None:
                    index, gpu_resources, index_kind, ivf_actual_nlist, ivf_actual_nprobe = loaded_index
                else:
                    build_index_from_packed(packed, counts, total)
            return {
                "ids": ids,
                "packed": packed,
                "counts": counts,
                "index": index,
                "gpu_resources": gpu_resources,
                "index_kind": index_kind,
                "faiss_index_type": faiss_index_type,
                "ann_vector_mode": ann_vector_mode,
                "ann_dim": ann_vector_dim,
                "ivf_nlist": ivf_actual_nlist,
                "ivf_nprobe": ivf_actual_nprobe,
                "total": total,
                "packed_path": packed_path,
                "counts_path": counts_path,
                "ids_path": ids_path,
                "faiss_index_path": faiss_index_path,
                "faiss_meta_path": faiss_meta_path,
                "reused_prepared_index": True,
                "reused_faiss_index": loaded_index is not None if total > 0 else False,
            }

    with open(packed_path, "wb") as packed_f, open(counts_path, "wb") as counts_f:
        for batch_ids, batch_packed, batch_counts, batch_dense in tqdm(
            _stream_similarity_batches(
                molecule_csv,
                fingerprint_bits=fingerprint_bits,
                batch_size=batch_size,
                ann_vector_mode=ann_vector_mode,
                ann_dim=ann_vector_dim,
                simhash_seed=simhash_seed,
            ),
            desc="构建2D相似性索引(流式)",
        ):
            ids.extend(batch_ids)
            batch_packed.tofile(packed_f)
            batch_counts.tofile(counts_f)
            # Build the final index after the complete fingerprint snapshot exists so
            # IVF training can sample uniformly from the full corpus.
            del batch_dense
            total += len(batch_ids)
            print(f"[similarity_stream] 已索引分子: {total}")

    if total == 0:
        with open(ids_path, "w", encoding="utf-8") as f:
            json.dump(ids, f, ensure_ascii=False)
        packed = np.empty((0, packed_bytes), dtype=np.uint8)
        counts = np.empty((0,), dtype=np.uint16)
        return {
            "ids": ids,
            "packed": packed,
            "counts": counts,
            "index": index,
            "gpu_resources": gpu_resources,
            "index_kind": index_kind,
            "faiss_index_type": faiss_index_type,
            "ann_vector_mode": ann_vector_mode,
            "ann_dim": ann_vector_dim,
            "ivf_nlist": ivf_actual_nlist,
            "ivf_nprobe": ivf_actual_nprobe,
            "total": total,
            "packed_path": packed_path,
            "counts_path": counts_path,
            "ids_path": ids_path,
        }
    with open(ids_path, "w", encoding="utf-8") as f:
        json.dump(ids, f, ensure_ascii=False)

    packed = np.memmap(packed_path, mode="r", dtype=np.uint8, shape=(total, packed_bytes))
    counts = np.memmap(counts_path, mode="r", dtype=np.uint16, shape=(total,))
    build_index_from_packed(packed, counts, total)
    return {
        "ids": ids,
        "packed": packed,
        "counts": counts,
        "index": index,
        "gpu_resources": gpu_resources,
        "index_kind": index_kind,
        "faiss_index_type": faiss_index_type,
        "ann_vector_mode": ann_vector_mode,
        "ann_dim": ann_vector_dim,
        "ivf_nlist": ivf_actual_nlist,
        "ivf_nprobe": ivf_actual_nprobe,
        "total": total,
        "packed_path": packed_path,
        "counts_path": counts_path,
        "ids_path": ids_path,
        "faiss_index_path": faiss_index_path,
        "faiss_meta_path": faiss_meta_path,
        "reused_prepared_index": False,
        "reused_faiss_index": False,
    }


def _ann_vectors_from_packed_rows(
    packed_rows,
    fingerprint_bits,
    ann_vector_mode="morgan",
    ann_dim=128,
    simhash_seed=13,
    counts=None,
):
    dense = np.unpackbits(packed_rows, axis=1, bitorder="little")
    if dense.shape[1] > fingerprint_bits:
        dense = dense[:, :fingerprint_bits]
    if str(ann_vector_mode or "morgan").lower() == "simhash":
        projection = _simhash_projection(fingerprint_bits, ann_dim, simhash_seed)
        vectors = np.zeros((dense.shape[0], int(ann_dim)), dtype=np.float32)
        for row_idx, row in enumerate(dense):
            active = np.flatnonzero(row)
            if active.size:
                vectors[row_idx] = projection[active].sum(axis=0, dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms
    dense = dense.astype(np.float32, copy=False)
    if counts is None:
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
    else:
        norms = np.sqrt(np.asarray(counts, dtype=np.float32)).reshape(-1, 1)
    norms[norms == 0] = 1.0
    return dense / norms


def _ann_vectors_from_packed_rows_with_progress(
    packed_rows,
    fingerprint_bits,
    ann_vector_mode="morgan",
    ann_dim=128,
    simhash_seed=13,
    counts=None,
    chunk_size=20000,
    label="生成ANN向量",
):
    total = len(packed_rows)
    if total == 0:
        return _ann_vectors_from_packed_rows(
            packed_rows,
            fingerprint_bits=fingerprint_bits,
            ann_vector_mode=ann_vector_mode,
            ann_dim=ann_dim,
            simhash_seed=simhash_seed,
            counts=counts,
        )

    vectors = []
    chunk_size = max(1, int(chunk_size))
    total_batches = (total + chunk_size - 1) // chunk_size
    start_time = time.time()
    for batch_no, start_idx in enumerate(range(0, total, chunk_size), start=1):
        batch_start = time.time()
        end_idx = min(start_idx + chunk_size, total)
        batch_counts = None if counts is None else np.asarray(counts[start_idx:end_idx])
        vectors.append(
            _ann_vectors_from_packed_rows(
                np.asarray(packed_rows[start_idx:end_idx]),
                fingerprint_bits=fingerprint_bits,
                ann_vector_mode=ann_vector_mode,
                ann_dim=ann_dim,
                simhash_seed=simhash_seed,
                counts=batch_counts,
            )
        )
        print(
            f"[similarity_stream] {label} {batch_no}/{total_batches}: "
            f"rows={end_idx - start_idx}, batch_time={time.time() - batch_start:.2f}s, "
            f"elapsed={time.time() - start_time:.2f}s",
            flush=True,
        )
    return np.vstack(vectors)


def _dense_from_packed_rows(packed_rows, fingerprint_bits, counts=None):
    return _ann_vectors_from_packed_rows(
        packed_rows,
        fingerprint_bits=fingerprint_bits,
        ann_vector_mode="morgan",
        ann_dim=fingerprint_bits,
        counts=counts,
    )


def _tanimoto_from_packed(query_row, query_count, candidate_rows, candidate_counts):
    intersections = BITCOUNT_LUT[np.bitwise_and(candidate_rows, query_row)].sum(axis=1, dtype=np.uint32)
    unions = query_count + candidate_counts.astype(np.uint32) - intersections
    sims = np.divide(intersections, unions, out=np.zeros_like(intersections, dtype=np.float32), where=unions > 0)
    return sims, intersections, unions


def _tanimoto_worker_init(packed_path, counts_path, ids, total, packed_bytes):
    global TANIMOTO_CONTEXT
    TANIMOTO_CONTEXT = {
        "packed": np.memmap(
            packed_path,
            mode="r",
            dtype=np.uint8,
            shape=(int(total), int(packed_bytes)),
        ),
        "counts": np.memmap(
            counts_path,
            mode="r",
            dtype=np.uint16,
            shape=(int(total),),
        ),
        "ids": ids,
    }


def _tanimoto_filter_task(task):
    ctx = TANIMOTO_CONTEXT
    if ctx is None:
        packed = np.memmap(
            task["packed_path"],
            mode="r",
            dtype=np.uint8,
            shape=(int(task["total"]), int(task["packed_bytes"])),
        )
        counts = np.memmap(
            task["counts_path"],
            mode="r",
            dtype=np.uint16,
            shape=(int(task["total"]),),
        )
        ids = task["ids"]
    else:
        packed = ctx["packed"]
        counts = ctx["counts"]
        ids = ctx["ids"]

    threshold = float(task["threshold"])
    final_top_k = max(1, int(task["final_top_k"]))
    same_index = bool(task.get("same_index", True))
    source_ids = task.get("source_ids")
    query_offset = int(task.get("query_offset", 0))
    edge_lines = []
    checks = 0

    for local_i, candidate_indices in enumerate(task["neighbors"]):
        if source_ids is None:
            global_i = query_offset + local_i
            query_id = ids[global_i]
            query_row = task["query_packed"][local_i]
            query_count = int(task["query_counts"][local_i])
        else:
            global_i = None
            query_id = source_ids[local_i]
            query_row = task["query_packed"][local_i]
            query_count = int(task["query_counts"][local_i])

        filtered = []
        ann_ranks = []
        proxy_scores = []
        seen_indices = set()
        retained_ann_rank = 0
        for raw_idx, proxy_score in zip(candidate_indices, task["proxy_scores"][local_i]):
            cand_idx = int(raw_idx)
            if cand_idx < 0 or cand_idx in seen_indices:
                continue
            if same_index and global_i is not None and cand_idx == global_i:
                continue
            seen_indices.add(cand_idx)
            retained_ann_rank += 1
            filtered.append(cand_idx)
            ann_ranks.append(retained_ann_rank)
            proxy_scores.append(float(proxy_score))
        if not filtered:
            continue

        candidate_rows = np.asarray(packed[filtered])
        candidate_counts = np.asarray(counts[filtered])
        sims, intersections, unions = _tanimoto_from_packed(
            query_row, query_count, candidate_rows, candidate_counts
        )
        checks += len(filtered)
        ranked = sorted(
            zip(filtered, ann_ranks, proxy_scores, sims, intersections, unions),
            key=lambda item: (-float(item[3]), int(item[1]), str(ids[item[0]])),
        )
        exact_rank = 0
        for cand_idx, ann_rank, proxy_score, sim, intersection, union in ranked:
            if float(sim) < threshold:
                continue
            exact_rank += 1
            if exact_rank > final_top_k:
                break
            edge_lines.append(
                f"{query_id},{ids[cand_idx]},{ann_rank},{exact_rank},"
                f"{proxy_score:.8f},{float(sim):.8f},{int(intersection)},{int(union)}\n"
            )
    return checks, edge_lines


def _create_tanimoto_pool(store, tanimoto_workers):
    if int(tanimoto_workers) <= 1:
        return None
    packed_bytes = int(store["packed"].shape[1]) if len(store["packed"].shape) > 1 else 0
    start_method = "fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn"
    print(
        "[similarity_stream] 初始化2D Tanimoto worker pool: "
        f"workers={int(tanimoto_workers)}, start_method={start_method}, "
        f"target_ids={len(store['ids'])}, packed_bytes={packed_bytes}"
    )
    ctx = multiprocessing.get_context(start_method)
    return ctx.Pool(
        processes=int(tanimoto_workers),
        initializer=_tanimoto_worker_init,
        initargs=(store["packed_path"], store["counts_path"], store["ids"], store["total"], packed_bytes),
    )


def _consume_tanimoto_tasks(edge_f, tasks, tanimoto_workers=1, tanimoto_task_batch_size=1000, pool=None):
    if not tasks:
        return 0, 0
    edge_count = 0
    checks = 0
    batch_size = max(1, int(tanimoto_task_batch_size))
    if pool is None or int(tanimoto_workers) <= 1:
        for task in tasks:
            task_checks, edge_lines = _tanimoto_filter_task(task)
            checks += task_checks
            edge_count += len(edge_lines)
            edge_f.writelines(edge_lines)
        return edge_count, checks

    for start_idx in range(0, len(tasks), batch_size):
        batch = tasks[start_idx:start_idx + batch_size]
        for task_checks, edge_lines in pool.imap(_tanimoto_filter_task, batch, chunksize=1):
            checks += task_checks
            edge_count += len(edge_lines)
            edge_f.writelines(edge_lines)
    return edge_count, checks


def _build_tanimoto_tasks(
    query_packed,
    query_counts,
    neighbors,
    proxy_scores,
    store,
    threshold,
    task_query_batch_size,
    query_offset=0,
    source_ids=None,
    same_index=True,
    include_ids=True,
    final_top_k=48,
):
    tasks = []
    task_query_batch_size = max(1, int(task_query_batch_size))
    packed_bytes = int(store["packed"].shape[1]) if len(store["packed"].shape) > 1 else 0
    for start_idx in range(0, len(query_packed), task_query_batch_size):
        end_idx = min(start_idx + task_query_batch_size, len(query_packed))
        tasks.append(
            {
                "packed_path": store["packed_path"],
                "counts_path": store["counts_path"],
                "packed_bytes": packed_bytes,
                "total": store["total"],
                "ids": store["ids"] if include_ids else None,
                "threshold": threshold,
                "query_packed": np.asarray(query_packed[start_idx:end_idx], dtype=np.uint8),
                "query_counts": np.asarray(query_counts[start_idx:end_idx], dtype=np.uint16),
                "neighbors": np.asarray(neighbors[start_idx:end_idx], dtype=np.int64),
                "proxy_scores": np.asarray(proxy_scores[start_idx:end_idx], dtype=np.float32),
                "query_offset": int(query_offset) + start_idx,
                "source_ids": source_ids[start_idx:end_idx] if source_ids is not None else None,
                "same_index": same_index,
                "final_top_k": int(final_top_k),
            }
        )
    return tasks


def build_similarity_relationships_2d_streaming(
    molecule_csv,
    output_dir,
    output_files,
    similarity_threshold=0.8,
    faiss_top_k=64,
    candidate_pool_size=256,
    fingerprint_bits=2048,
    ann_vector_mode="morgan",
    ann_dim=128,
    simhash_seed=13,
    stream_batch_size=20000,
    query_batch_size=5000,
    use_gpu=False,
    gpu_device=0,
    gpu_use_float16=False,
    faiss_index_type="flat",
    ivf_nlist=4096,
    ivf_nprobe=32,
    ivf_train_size=200000,
    ivf_train_seed=20260711,
    reuse_prepared_index=False,
    reuse_faiss_index=True,
    tanimoto_workers=1,
    tanimoto_task_batch_size=1000,
    pair_partition_count=2048,
    pair_max_open_files=64,
    persist_index=False,
):
    start = time.time()
    store = _prepare_streaming_similarity_store(
        molecule_csv,
        output_dir,
        fingerprint_bits=fingerprint_bits,
        batch_size=stream_batch_size,
        ann_vector_mode=ann_vector_mode,
        ann_dim=ann_dim,
        simhash_seed=simhash_seed,
        use_gpu=use_gpu,
        gpu_device=gpu_device,
        gpu_use_float16=gpu_use_float16,
        faiss_index_type=faiss_index_type,
        ivf_nlist=ivf_nlist,
        ivf_nprobe=ivf_nprobe,
        ivf_train_size=ivf_train_size,
        ivf_train_seed=ivf_train_seed,
        reuse_prepared_index=reuse_prepared_index,
        reuse_faiss_index=reuse_faiss_index,
        persist_index=persist_index,
    )

    total = store["total"]
    if total == 0:
        return {"duration_seconds": round(time.time() - start, 4), "counts": {"similarity_edges": 0, "indexed_molecules": 0}}

    candidate_pool_size = max(int(faiss_top_k), int(candidate_pool_size))
    k = min(max(2, candidate_pool_size + 1), total)
    similarity_edges = 0
    tanimoto_checks = 0
    tanimoto_workers = max(1, int(tanimoto_workers))
    tanimoto_task_batch_size = max(1, int(tanimoto_task_batch_size))
    tanimoto_pool = None
    if tanimoto_workers > 1:
        tanimoto_pool = _create_tanimoto_pool(store, tanimoto_workers)
        print(
            f"[similarity_stream] 启用多进程2D Tanimoto过滤: "
            f"workers={tanimoto_workers}, task_batch_size={tanimoto_task_batch_size}, "
            "worker_memmap=reuse"
        )

    try:
        with open(output_files["similarity_directed_edges"], "a") as edge_f:
            for start_idx in tqdm(range(0, total, query_batch_size), desc="生成相似性关系(流式FAISS)"):
                batch_start = time.time()
                end_idx = min(start_idx + query_batch_size, total)
                query_packed = np.asarray(store["packed"][start_idx:end_idx])
                query_counts = np.asarray(store["counts"][start_idx:end_idx])
                dense_start = time.time()
                query_dense = _ann_vectors_from_packed_rows(
                    query_packed,
                    fingerprint_bits=fingerprint_bits,
                    ann_vector_mode=store["ann_vector_mode"],
                    ann_dim=store["ann_dim"],
                    simhash_seed=simhash_seed,
                    counts=query_counts,
                )
                dense_time = time.time() - dense_start
                faiss_start = time.time()
                scores, neighbors = store["index"].search(query_dense, k)
                faiss_time = time.time() - faiss_start
                task_start = time.time()
                tasks = _build_tanimoto_tasks(
                    query_packed,
                    query_counts,
                    neighbors,
                    scores,
                    store,
                    threshold=similarity_threshold,
                    task_query_batch_size=tanimoto_task_batch_size,
                    query_offset=start_idx,
                    source_ids=None,
                    same_index=True,
                    include_ids=tanimoto_pool is None,
                    final_top_k=faiss_top_k,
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
                batch_time = time.time() - batch_start

                print(
                    f"[similarity_stream] 已查询 {end_idx}/{total} 个分子, "
                    f"当前边数 {similarity_edges}, tanimoto_checks={tanimoto_checks}, "
                    f"batch_time={batch_time:.2f}s, dense={dense_time:.2f}s, "
                    f"faiss={faiss_time:.2f}s, task={task_time:.2f}s, tanimoto={tanimoto_time:.2f}s"
                )
                del query_packed, query_counts, query_dense, scores, neighbors, tasks
    finally:
        if tanimoto_pool is not None:
            tanimoto_pool.close()
            tanimoto_pool.join()

    print("[similarity_stream] 开始从有向Top-K生成无向候选并集")
    pair_audit = build_similarity_2d_pair_view(
        directed_file=output_files["similarity_directed_edges"],
        pair_file=output_files["similarity_edges"],
        audit_file=output_files["similarity_audit_json"],
        work_dir=os.path.join(output_dir, "similarity_2d_pair_parts"),
        partition_count=pair_partition_count,
        max_open_files=pair_max_open_files,
        extra_audit={
            "query_count": total,
            "candidate_pool_size": candidate_pool_size,
            "final_top_k": int(faiss_top_k),
            "threshold": float(similarity_threshold),
            "ann_vector_mode": store["ann_vector_mode"],
            "ann_dimension": store["ann_dim"],
            "faiss_index_type": store["faiss_index_type"],
            "ivf_nlist": store["ivf_nlist"],
            "ivf_nprobe": store["ivf_nprobe"],
            "ivf_train_seed": int(ivf_train_seed),
            "ivf_train_sampling": "uniform_without_replacement",
            "exact_tanimoto_evaluations": tanimoto_checks,
        },
    )
    print(f"[similarity_stream] 2D pair归并完成: {pair_audit}")
    elapsed = time.time() - start
    return {
        "duration_seconds": round(elapsed, 4),
        "counts": {
            "similarity_directed_edges": similarity_edges,
            "similarity_edges": pair_audit["unique_unordered_pairs"],
            "indexed_molecules": total,
            "faiss_index_kind": store["index_kind"],
            "faiss_index_type": store["faiss_index_type"],
            "ann_vector_mode": store["ann_vector_mode"],
            "ann_dim": store["ann_dim"],
            "ivf_nlist": store["ivf_nlist"],
            "ivf_nprobe": store["ivf_nprobe"],
            "tanimoto_workers": tanimoto_workers,
            "tanimoto_checks": tanimoto_checks,
            "candidate_pool_size": candidate_pool_size,
            "final_top_k": faiss_top_k,
            "reciprocal_pairs": pair_audit["reciprocal_pairs"],
            "nonreciprocal_pairs": pair_audit["nonreciprocal_pairs"],
            "reused_prepared_index": bool(store.get("reused_prepared_index", False)),
            "reused_faiss_index": bool(store.get("reused_faiss_index", False)),
        },
    }


def generate_similarity_2d_batch(context):
    start = time.time()
    output_files = context["output_files"]
    config = context["config"].similarity_2d
    output_dir = context["output_dir"]
    molecule_csv = context.get("molecule_csv")

    if molecule_csv:
        return build_similarity_relationships_2d_streaming(
            molecule_csv=molecule_csv,
            output_dir=output_dir,
            output_files=output_files,
            similarity_threshold=config.threshold,
            faiss_top_k=config.top_k,
            candidate_pool_size=config.candidate_pool_size,
            fingerprint_bits=config.fingerprint_bits,
            ann_vector_mode=config.ann_vector_mode,
            ann_dim=config.ann_dim,
            simhash_seed=config.simhash_seed,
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
            reuse_prepared_index=config.reuse_prepared_index,
            reuse_faiss_index=config.reuse_faiss_index,
            tanimoto_workers=config.tanimoto_workers,
            tanimoto_task_batch_size=config.tanimoto_task_batch_size,
            pair_partition_count=config.pair_partition_count,
            pair_max_open_files=config.pair_max_open_files,
            persist_index=config.persist_index,
        )

    raise ValueError("similarity 批处理需要 molecule_csv；请使用标准 batch/additional 入口")


def generate_similarity_2d_incremental(context):
    existing_records = context["existing_records"]
    new_record = context["new_record"]
    output_files = context["output_files"]
    output_dir = context["output_dir"]
    config = context["config"].similarity_2d

    start = time.time()
    if not existing_records:
        similarity_records, query_vectors = _normalized_similarity_matrix([new_record], fingerprint_bits=config.fingerprint_bits)
        if config.persist_index:
            save_index_bundle(output_dir, "similarity_2d", [new_record["mol_id"]], query_vectors)
        return {"duration_seconds": round(time.time() - start, 4), "counts": {"similarity_edges": 0}}

    bundle, similarity_records = _ensure_index_bundle(output_dir, existing_records, "similarity_2d", config.fingerprint_bits)
    query_records, query_vectors = _normalized_similarity_matrix([new_record], fingerprint_bits=config.fingerprint_bits)
    candidate_pool_size = min(
        max(int(config.top_k), int(config.candidate_pool_size)), len(similarity_records)
    )
    proxy_scores, neighbors = search_topk(bundle, query_vectors, candidate_pool_size)

    candidates = []
    for ann_rank, (j, proxy_score) in enumerate(zip(neighbors[0], proxy_scores[0]), start=1):
        other = similarity_records[int(j)]
        intersection = len(
            set(query_records[0]["fingerprint"].GetOnBits()).intersection(other["fingerprint"].GetOnBits())
        )
        union = (
            query_records[0]["fingerprint"].GetNumOnBits()
            + other["fingerprint"].GetNumOnBits()
            - intersection
        )
        similarity = intersection / union if union else 0.0
        candidates.append((similarity, ann_rank, float(proxy_score), other, intersection, union))

    retained = [item for item in sorted(candidates, key=lambda item: (-item[0], item[1])) if item[0] >= config.threshold][
        : config.top_k
    ]
    with open(output_files["similarity_directed_edges"], "a") as directed_f, open(
        output_files["similarity_edges"], "a"
    ) as pair_f:
        for exact_rank, (similarity, ann_rank, proxy_score, other, intersection, union) in enumerate(
            retained, start=1
        ):
            source_id = str(new_record["mol_id"])
            target_id = str(other["record"]["mol_id"])
            directed_f.write(
                f"{source_id},{target_id},{ann_rank},{exact_rank},{proxy_score:.8f},"
                f"{similarity:.8f},{intersection},{union}\n"
            )
            if source_id <= target_id:
                left_id, right_id = source_id, target_id
            else:
                left_id, right_id = target_id, source_id
            pair_f.write(f"{left_id},{right_id},{similarity:.8f}\n")
    similarity_edges = len(retained)

    if config.persist_index:
        updated_ids = [rec["mol_id"] for rec in existing_records] + [new_record["mol_id"]]
        updated_vectors = np.vstack([bundle["vectors"], query_vectors])
        save_index_bundle(output_dir, "similarity_2d", updated_ids, updated_vectors)
    return {"duration_seconds": round(time.time() - start, 4), "counts": {"similarity_edges": similarity_edges}}


def build_similarity_relationships_2d(
    records,
    output_files,
    similarity_threshold=0.8,
    similarity_probe_bits=8,
    max_similarity_posting=3000,
    fingerprint_bits=2048,
):
    del records, output_files, similarity_threshold, similarity_probe_bits, max_similarity_posting, fingerprint_bits
    raise RuntimeError("兼容2D构建路径已停用；请使用 build_similarity_relationships_2d_streaming")


def build_similarity_relationships_2d_faiss(
    records,
    output_files,
    similarity_threshold=0.8,
    faiss_top_k=64,
    fingerprint_bits=2048,
):
    del records, output_files, similarity_threshold, faiss_top_k, fingerprint_bits
    raise RuntimeError("兼容2D FAISS路径已停用；请使用 build_similarity_relationships_2d_streaming")


def rebuild_similarity_2d_index(records, output_dir, fingerprint_bits=2048):
    start = time.time()
    _, vectors = _normalized_similarity_matrix(records, fingerprint_bits=fingerprint_bits)
    save_index_bundle(output_dir, "similarity_2d", [rec["mol_id"] for rec in records], vectors)
    return {
        "duration_seconds": round(time.time() - start, 4),
        "counts": {"indexed_molecules": len(records)},
    }
