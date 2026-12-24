from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import signal
import shutil
import time
from collections import OrderedDict

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from tqdm import tqdm

from ..constants import CSV_HEADERS
from ..io_utils import normalize_smiles_value
from ..memory_monitor import monitor_memory_usage


INDEX_VERSION = "independent_inverted_v1"
SCREENED_ATOMIC_NUMBERS = (5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 53)
ELEMENT_POSITIONS = {number: idx for idx, number in enumerate(SCREENED_ATOMIC_NUMBERS)}
BYTE_POPCOUNT = np.asarray([int(value).bit_count() for value in range(256)], dtype=np.uint8)
WORKER_CONTEXT = None


class _ExactMatchTimeout(Exception):
    pass


def _timeout_handler(signum, frame):
    raise _ExactMatchTimeout()


def _get_substructure_match_with_timeout(target, query, timeout_seconds):
    if timeout_seconds <= 0 or not hasattr(signal, "setitimer"):
        return target.GetSubstructMatch(query), False
    previous_handler = signal.signal(signal.SIGALRM, _timeout_handler)
    signal.setitimer(signal.ITIMER_REAL, timeout_seconds)
    try:
        return target.GetSubstructMatch(query), False
    except _ExactMatchTimeout:
        return (), True
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


def _source_signature(path):
    stat = os.stat(path)
    return {
        "path": os.path.normpath(path),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def _file_signature(path):
    if not os.path.exists(path):
        return None
    stat = os.stat(path)
    return {"size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}


def _atomic_json(path, payload):
    temp_path = path + ".tmp"
    with open(temp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp_path, path)


def _store_paths(output_dir):
    index_dir = os.path.join(output_dir, "indexes", "substructure_indexed")
    os.makedirs(index_dir, exist_ok=True)
    return {
        "dir": index_dir,
        "manifest": os.path.join(index_dir, "manifest.json"),
        "words": os.path.join(index_dir, "pattern_words.bin"),
        "heavy": os.path.join(index_dir, "heavy_atoms.bin"),
        "rings": os.path.join(index_dir, "ring_counts.bin"),
        "elements": os.path.join(index_dir, "element_counts.bin"),
        "groups": os.path.join(index_dir, "source_groups.bin"),
        "id_offsets": os.path.join(index_dir, "id_offsets.bin"),
        "id_data": os.path.join(index_dir, "id_data.bin"),
        "smiles_offsets": os.path.join(index_dir, "smiles_offsets.bin"),
        "smiles_data": os.path.join(index_dir, "smiles_data.bin"),
        "posting_offsets": os.path.join(index_dir, "posting_offsets.bin"),
        "postings": os.path.join(index_dir, "postings.bin"),
    }


def _pattern_words(mol, fingerprint_bits):
    fingerprint = Chem.PatternFingerprint(mol, fpSize=int(fingerprint_bits))
    raw = np.frombuffer(DataStructs.BitVectToBinaryText(fingerprint), dtype=np.uint8)
    words = np.zeros((int(fingerprint_bits) + 63) // 64, dtype=np.uint64)
    words.view(np.uint8)[: len(raw)] = raw
    return words


def _element_counts(mol):
    counts = np.zeros(len(SCREENED_ATOMIC_NUMBERS), dtype=np.uint16)
    for atom in mol.GetAtoms():
        position = ELEMENT_POSITIONS.get(atom.GetAtomicNum())
        if position is not None and counts[position] < np.iinfo(np.uint16).max:
            counts[position] += 1
    return counts


def _unpack_words(words, fingerprint_bits):
    byte_view = np.asarray(words).view(np.uint8).reshape(len(words), -1)
    return np.unpackbits(byte_view, axis=1, bitorder="little")[:, :fingerprint_bits]


def _manifest_matches(manifest, molecule_csv_files, fingerprint_bits, bucket_max):
    if not manifest or manifest.get("status") != "complete":
        return False
    try:
        sources = [_source_signature(path) for path in molecule_csv_files]
    except OSError:
        return False
    return (
        manifest.get("algorithm") == INDEX_VERSION
        and manifest.get("sources") == sources
        and int(manifest.get("fingerprint_bits", -1)) == int(fingerprint_bits)
        and int(manifest.get("heavy_bucket_max", -1)) == int(bucket_max)
        and manifest.get("screened_atomic_numbers") == list(SCREENED_ATOMIC_NUMBERS)
    )


def _load_store(paths, molecule_csv_files, fingerprint_bits, bucket_max):
    try:
        with open(paths["manifest"], "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, ValueError, TypeError):
        return None
    if not _manifest_matches(
        manifest, molecule_csv_files, fingerprint_bits, bucket_max
    ):
        return None

    total = int(manifest["total"])
    word_count = (int(fingerprint_bits) + 63) // 64
    bucket_count = int(bucket_max) + 1
    key_count = bucket_count * int(fingerprint_bits)
    posting_count = int(manifest["posting_count"])
    expected_sizes = {
        "words": total * word_count * np.dtype(np.uint64).itemsize,
        "heavy": total * np.dtype(np.uint16).itemsize,
        "rings": total * np.dtype(np.uint16).itemsize,
        "elements": total * len(SCREENED_ATOMIC_NUMBERS) * np.dtype(np.uint16).itemsize,
        "groups": total * np.dtype(np.uint16).itemsize,
        "id_offsets": (total + 1) * np.dtype(np.uint64).itemsize,
        "smiles_offsets": (total + 1) * np.dtype(np.uint64).itemsize,
        "posting_offsets": (key_count + 1) * np.dtype(np.uint64).itemsize,
        "postings": posting_count * np.dtype(np.uint32).itemsize,
    }
    for key, expected in expected_sizes.items():
        if not os.path.exists(paths[key]) or os.path.getsize(paths[key]) != expected:
            return None
    if not os.path.exists(paths["id_data"]) or not os.path.exists(paths["smiles_data"]):
        return None

    id_offsets = np.memmap(paths["id_offsets"], mode="r", dtype=np.uint64, shape=(total + 1,))
    smiles_offsets = np.memmap(
        paths["smiles_offsets"], mode="r", dtype=np.uint64, shape=(total + 1,)
    )
    if int(id_offsets[-1]) != os.path.getsize(paths["id_data"]):
        return None
    if int(smiles_offsets[-1]) != os.path.getsize(paths["smiles_data"]):
        return None

    return {
        "paths": paths,
        "manifest": manifest,
        "molecule_csv_files": list(molecule_csv_files),
        "total": total,
        "fingerprint_bits": int(fingerprint_bits),
        "word_count": word_count,
        "bucket_max": int(bucket_max),
        "bucket_count": bucket_count,
        "words": np.memmap(paths["words"], mode="r", dtype=np.uint64, shape=(total, word_count)),
        "heavy": np.memmap(paths["heavy"], mode="r", dtype=np.uint16, shape=(total,)),
        "rings": np.memmap(paths["rings"], mode="r", dtype=np.uint16, shape=(total,)),
        "elements": np.memmap(
            paths["elements"],
            mode="r",
            dtype=np.uint16,
            shape=(total, len(SCREENED_ATOMIC_NUMBERS)),
        ),
        "groups": np.memmap(paths["groups"], mode="r", dtype=np.uint16, shape=(total,)),
        "id_offsets": id_offsets,
        "id_data": np.memmap(paths["id_data"], mode="r", dtype=np.uint8),
        "smiles_offsets": smiles_offsets,
        "smiles_data": np.memmap(paths["smiles_data"], mode="r", dtype=np.uint8),
        "posting_offsets": np.memmap(
            paths["posting_offsets"], mode="r", dtype=np.uint64, shape=(key_count + 1,)
        ),
        "postings": np.memmap(paths["postings"], mode="r", dtype=np.uint32, shape=(posting_count,)),
        "reused": True,
    }


def _remove_partial_store(paths):
    for key, path in paths.items():
        if key in {"dir", "manifest"}:
            continue
        for candidate in (path, path + ".tmp"):
            try:
                os.remove(candidate)
            except FileNotFoundError:
                pass


def prepare_indexed_substructure_store(
    molecule_csv_files,
    output_dir,
    fingerprint_bits=2048,
    bucket_max=128,
    batch_size=5000,
):
    molecule_csv_files = [os.path.normpath(path) for path in molecule_csv_files]
    fingerprint_bits = int(fingerprint_bits)
    bucket_max = max(1, min(int(bucket_max), np.iinfo(np.uint16).max))
    batch_size = max(1, int(batch_size))
    paths = _store_paths(output_dir)
    reused = _load_store(paths, molecule_csv_files, fingerprint_bits, bucket_max)
    if reused is not None:
        print(
            "[substructure indexed] 复用独立子结构索引: "
            f"total={reused['total']}, postings={reused['manifest']['posting_count']}, "
            f"index_dir={paths['dir']}"
        )
        return reused

    _remove_partial_store(paths)
    start = time.time()
    word_count = (fingerprint_bits + 63) // 64
    bucket_count = bucket_max + 1
    bit_bucket_counts = np.zeros((bucket_count, fingerprint_bits), dtype=np.uint64)
    temp = {key: value + ".tmp" for key, value in paths.items() if key not in {"dir", "manifest"}}
    total_rows = valid_rows = invalid_rows = 0
    id_offset = smiles_offset = 0

    print(
        "[substructure indexed] 第一阶段：构建紧凑分子存储并统计posting: "
        f"sources={len(molecule_csv_files)}, fingerprint_bits={fingerprint_bits}, "
        f"heavy_bucket_max={bucket_max}, batch_size={batch_size}"
    )
    RDLogger.DisableLog("rdApp.warning")
    try:
        with (
            open(temp["words"], "wb") as words_f,
            open(temp["heavy"], "wb") as heavy_f,
            open(temp["rings"], "wb") as rings_f,
            open(temp["elements"], "wb") as elements_f,
            open(temp["groups"], "wb") as groups_f,
            open(temp["id_offsets"], "wb") as id_offsets_f,
            open(temp["id_data"], "wb") as id_data_f,
            open(temp["smiles_offsets"], "wb") as smiles_offsets_f,
            open(temp["smiles_data"], "wb") as smiles_data_f,
        ):
            np.asarray([0], dtype=np.uint64).tofile(id_offsets_f)
            np.asarray([0], dtype=np.uint64).tofile(smiles_offsets_f)
            for group_id, molecule_csv in enumerate(molecule_csv_files):
                reader = pd.read_csv(
                    molecule_csv,
                    chunksize=batch_size,
                    usecols=["id:ID(molecule)", "SMILES"],
                    dtype={"id:ID(molecule)": str, "SMILES": str},
                )
                for chunk in reader:
                    total_rows += len(chunk)
                    batch_words = []
                    batch_heavy = []
                    batch_rings = []
                    batch_elements = []
                    batch_ids = []
                    batch_smiles = []
                    for molecule_id, raw_smiles in chunk.itertuples(index=False, name=None):
                        smiles = normalize_smiles_value(raw_smiles)
                        molecule_id = normalize_smiles_value(molecule_id)
                        mol = Chem.MolFromSmiles(smiles) if molecule_id and smiles else None
                        if mol is None:
                            invalid_rows += 1
                            continue
                        batch_words.append(_pattern_words(mol, fingerprint_bits))
                        batch_heavy.append(mol.GetNumHeavyAtoms())
                        batch_rings.append(mol.GetRingInfo().NumRings())
                        batch_elements.append(_element_counts(mol))
                        batch_ids.append(molecule_id.encode("utf-8"))
                        batch_smiles.append(smiles.encode("utf-8"))

                    if not batch_words:
                        continue
                    words = np.asarray(batch_words, dtype=np.uint64).reshape(-1, word_count)
                    heavy = np.asarray(batch_heavy, dtype=np.uint16)
                    rings = np.asarray(batch_rings, dtype=np.uint16)
                    elements = np.asarray(batch_elements, dtype=np.uint16)
                    groups = np.full(len(words), group_id, dtype=np.uint16)
                    buckets = np.minimum(heavy, bucket_max).astype(np.intp)
                    unpacked = _unpack_words(words, fingerprint_bits)
                    for bucket in np.unique(buckets):
                        bit_bucket_counts[bucket] += unpacked[buckets == bucket].sum(
                            axis=0, dtype=np.uint64
                        )

                    words.tofile(words_f)
                    heavy.tofile(heavy_f)
                    rings.tofile(rings_f)
                    elements.tofile(elements_f)
                    groups.tofile(groups_f)
                    for value in batch_ids:
                        id_data_f.write(value)
                        id_offset += len(value)
                        np.asarray([id_offset], dtype=np.uint64).tofile(id_offsets_f)
                    for value in batch_smiles:
                        smiles_data_f.write(value)
                        smiles_offset += len(value)
                        np.asarray([smiles_offset], dtype=np.uint64).tofile(smiles_offsets_f)
                    valid_rows += len(words)
                    if valid_rows % 200000 < len(words):
                        elapsed = max(time.time() - start, 1e-9)
                        print(
                            "[substructure indexed] 分子索引进度: "
                            f"valid={valid_rows}, input={total_rows}, invalid={invalid_rows}, "
                            f"rate={valid_rows / elapsed:.1f}/s, mem={monitor_memory_usage():.1f}MB"
                        )
    finally:
        RDLogger.EnableLog("rdApp.warning")

    for key in (
        "words",
        "heavy",
        "rings",
        "elements",
        "groups",
        "id_offsets",
        "id_data",
        "smiles_offsets",
        "smiles_data",
    ):
        os.replace(temp[key], paths[key])
    counts_flat = bit_bucket_counts.reshape(-1)
    posting_offsets = np.empty(len(counts_flat) + 1, dtype=np.uint64)
    posting_offsets[0] = 0
    np.cumsum(counts_flat, out=posting_offsets[1:])
    posting_count = int(posting_offsets[-1])
    posting_offsets.tofile(temp["posting_offsets"])
    with open(temp["postings"], "wb") as handle:
        handle.truncate(posting_count * np.dtype(np.uint32).itemsize)
    postings = np.memmap(temp["postings"], mode="r+", dtype=np.uint32, shape=(posting_count,))
    cursors = posting_offsets[:-1].copy()
    words_store = np.memmap(
        paths["words"], mode="r", dtype=np.uint64, shape=(valid_rows, word_count)
    )
    heavy_store = np.memmap(paths["heavy"], mode="r", dtype=np.uint16, shape=(valid_rows,))

    fill_batch = max(256, min(batch_size, 5000))
    print(
        "[substructure indexed] 第二阶段：写入磁盘CSR posting: "
        f"postings={posting_count}, estimated_size={posting_count * 4 / 2**30:.2f}GiB, "
        f"fill_batch={fill_batch}"
    )
    fill_start = time.time()
    for start_idx in tqdm(range(0, valid_rows, fill_batch), desc="构建子结构CSR倒排索引"):
        end_idx = min(valid_rows, start_idx + fill_batch)
        words = np.asarray(words_store[start_idx:end_idx])
        bits = _unpack_words(words, fingerprint_bits)
        local_rows, bit_indices = np.nonzero(bits)
        if not len(local_rows):
            continue
        buckets = np.minimum(heavy_store[start_idx:end_idx], bucket_max).astype(np.uint64)
        keys = buckets[local_rows] * fingerprint_bits + bit_indices.astype(np.uint64)
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        sorted_rows = (local_rows[order] + start_idx).astype(np.uint32, copy=False)
        starts = np.empty(len(sorted_keys), dtype=bool)
        starts[0] = True
        starts[1:] = sorted_keys[1:] != sorted_keys[:-1]
        start_positions = np.where(starts, np.arange(len(sorted_keys)), 0)
        group_starts = np.maximum.accumulate(start_positions).astype(np.uint64, copy=False)
        within_group = np.arange(len(sorted_keys), dtype=np.uint64) - group_starts
        destinations = (cursors[sorted_keys] + within_group).astype(np.uint64, copy=False)
        postings[destinations] = sorted_rows
        unique_keys, key_counts = np.unique(sorted_keys, return_counts=True)
        cursors[unique_keys] += key_counts.astype(np.uint64)
    postings.flush()
    del postings
    if not np.array_equal(cursors, posting_offsets[1:]):
        raise RuntimeError("子结构CSR posting计数不一致，拒绝发布不完整索引")
    os.replace(temp["posting_offsets"], paths["posting_offsets"])
    os.replace(temp["postings"], paths["postings"])

    manifest = {
        "status": "complete",
        "algorithm": INDEX_VERSION,
        "sources": [_source_signature(path) for path in molecule_csv_files],
        "fingerprint_bits": fingerprint_bits,
        "heavy_bucket_max": bucket_max,
        "screened_atomic_numbers": list(SCREENED_ATOMIC_NUMBERS),
        "input_rows": total_rows,
        "total": valid_rows,
        "invalid_rows": invalid_rows,
        "posting_count": posting_count,
        "build_seconds": round(time.time() - start, 4),
        "posting_fill_seconds": round(time.time() - fill_start, 4),
    }
    _atomic_json(paths["manifest"], manifest)
    store = _load_store(paths, molecule_csv_files, fingerprint_bits, bucket_max)
    if store is None:
        raise RuntimeError("独立子结构索引构建后完整性检查失败")
    store["reused"] = False
    print(
        "[substructure indexed] 独立索引完成: "
        f"total={valid_rows}, invalid={invalid_rows}, postings={posting_count}, "
        f"elapsed={(time.time() - start) / 3600:.2f}h"
    )
    return store


def _decode_blob(data, offsets, index):
    start = int(offsets[index])
    end = int(offsets[index + 1])
    return bytes(data[start:end]).decode("utf-8")


class _MolCache:
    def __init__(self, capacity):
        self.capacity = max(1, int(capacity))
        self.values = OrderedDict()

    def get(self, index, store):
        mol = self.values.pop(index, None)
        if mol is None:
            smiles = _decode_blob(store["smiles_data"], store["smiles_offsets"], index)
            mol = Chem.MolFromSmiles(smiles)
        self.values[index] = mol
        if len(self.values) > self.capacity:
            self.values.popitem(last=False)
        return mol


def _sample_posting(posting, limit, query_index, bucket):
    if len(posting) <= limit:
        return np.asarray(posting, dtype=np.uint32), 0
    # Evenly spaced deterministic sampling avoids selecting only low molecule IDs.
    offset = (int(query_index) * 2654435761 + int(bucket) * 2246822519) % len(posting)
    positions = (offset + (np.arange(limit, dtype=np.uint64) * len(posting)) // limit) % len(posting)
    return np.asarray(posting[positions], dtype=np.uint32), len(posting) - limit


def _candidate_indices(query_index, store, candidate_cap, posting_scan_limit, cross_only):
    query_heavy = int(store["heavy"][query_index])
    if query_heavy <= 0:
        return np.empty(0, dtype=np.uint32), {"scanned": 0, "omitted": 0, "truncated": False}
    query_words = np.asarray(store["words"][query_index])
    active_bits = np.flatnonzero(
        np.unpackbits(query_words.view(np.uint8), bitorder="little")[: store["fingerprint_bits"]]
    )
    if not len(active_bits):
        return np.empty(0, dtype=np.uint32), {"scanned": 0, "omitted": 0, "truncated": False}

    query_elements = np.asarray(store["elements"][query_index])
    query_group = int(store["groups"][query_index])
    selected = []
    selected_count = 0
    scanned = omitted = 0
    first_bucket = min(query_heavy + 1, store["bucket_max"])
    for bucket in range(first_bucket, store["bucket_count"]):
        if scanned >= posting_scan_limit or selected_count >= candidate_cap:
            for remaining_bucket in range(bucket, store["bucket_count"]):
                remaining_keys = remaining_bucket * store["fingerprint_bits"] + active_bits
                remaining_counts = (
                    store["posting_offsets"][remaining_keys + 1]
                    - store["posting_offsets"][remaining_keys]
                )
                if len(remaining_counts) and np.all(remaining_counts > 0):
                    omitted += int(np.min(remaining_counts))
            break
        keys = bucket * store["fingerprint_bits"] + active_bits
        counts = store["posting_offsets"][keys + 1] - store["posting_offsets"][keys]
        if not np.any(counts):
            continue
        rare_position = int(np.argmin(counts))
        if int(counts[rare_position]) == 0:
            continue
        key = int(keys[rare_position])
        begin = int(store["posting_offsets"][key])
        end = int(store["posting_offsets"][key + 1])
        remaining_scan = posting_scan_limit - scanned
        posting, skipped = _sample_posting(
            store["postings"][begin:end], remaining_scan, query_index, bucket
        )
        scanned += len(posting)
        omitted += skipped
        if not len(posting):
            continue

        mask = posting != query_index
        mask &= store["heavy"][posting] > query_heavy
        if cross_only:
            mask &= store["groups"][posting] != query_group
        posting = posting[mask]
        if not len(posting):
            continue
        posting = posting[np.all(store["elements"][posting] >= query_elements, axis=1)]
        if not len(posting):
            continue
        target_words = store["words"][posting]
        posting = posting[np.all((target_words & query_words) == query_words, axis=1)]
        if len(posting):
            selected.append(posting)
            selected_count += len(posting)

    if not selected:
        return np.empty(0, dtype=np.uint32), {
            "scanned": scanned,
            "omitted": omitted,
            "truncated": bool(omitted),
        }
    candidates = np.unique(np.concatenate(selected))
    before_cap = len(candidates)
    heavy_delta = store["heavy"][candidates].astype(np.int32) - query_heavy
    element_surplus = np.sum(
        store["elements"][candidates].astype(np.int32) - query_elements.astype(np.int32), axis=1
    )
    xor_bytes = np.bitwise_xor(store["words"][candidates], query_words).view(np.uint8)
    extra_bits = BYTE_POPCOUNT[xor_bytes].sum(axis=1)
    ring_delta = np.abs(store["rings"][candidates].astype(np.int32) - int(store["rings"][query_index]))
    order = np.lexsort((candidates, extra_bits, ring_delta, element_surplus, heavy_delta))
    candidates = candidates[order[:candidate_cap]]
    omitted += max(0, before_cap - len(candidates))
    return candidates, {
        "scanned": scanned,
        "omitted": omitted,
        "truncated": bool(omitted),
        "before_cap": before_cap,
    }


def _worker_init(store_spec, settings):
    global WORKER_CONTEXT
    store = _load_store(
        _store_paths(store_spec["output_dir"]),
        store_spec["molecule_csv_files"],
        store_spec["fingerprint_bits"],
        store_spec["bucket_max"],
    )
    if store is None:
        raise RuntimeError("worker无法加载独立子结构索引")
    RDLogger.DisableLog("rdApp.warning")
    signal.signal(signal.SIGALRM, _timeout_handler)
    WORKER_CONTEXT = {
        "store": store,
        "settings": settings,
        "cache": _MolCache(settings["mol_cache_size"]),
    }


def _process_query_part(task):
    start_idx, end_idx, part_path, stats_path = task
    context = WORKER_CONTEXT
    if context is None:
        raise RuntimeError("子结构worker未初始化")
    store = context["store"]
    settings = context["settings"]
    cache = context["cache"]
    stats = {
        "start": start_idx,
        "end": end_idx,
        "queries": 0,
        "queries_no_candidates": 0,
        "queries_truncated": 0,
        "posting_entries_scanned": 0,
        "candidates_omitted": 0,
        "candidate_total": 0,
        "candidate_max": 0,
        "exact_checks": 0,
        "exact_timeouts": 0,
        "timed_out_queries": 0,
        "edge_cap_reached": 0,
        "edges": 0,
    }
    temp_path = part_path + ".tmp"
    with open(temp_path, "w", encoding="utf-8") as edge_f:
        for query_index in range(start_idx, end_idx):
            stats["queries"] += 1
            candidates, candidate_stats = _candidate_indices(
                query_index,
                store,
                settings["candidate_cap"],
                settings["posting_scan_limit"],
                settings["cross_only"],
            )
            stats["posting_entries_scanned"] += candidate_stats["scanned"]
            stats["candidates_omitted"] += candidate_stats["omitted"]
            stats["queries_truncated"] += int(candidate_stats["truncated"])
            if not len(candidates):
                stats["queries_no_candidates"] += 1
                continue
            stats["candidate_total"] += len(candidates)
            stats["candidate_max"] = max(stats["candidate_max"], len(candidates))
            query_mol = cache.get(query_index, store)
            if query_mol is None:
                continue
            query_id = _decode_blob(store["id_data"], store["id_offsets"], query_index)
            query_heavy = int(store["heavy"][query_index])
            query_edges = 0
            for target_index in candidates:
                target_index = int(target_index)
                target_mol = cache.get(target_index, store)
                stats["exact_checks"] += 1
                if target_mol is None:
                    continue
                match, timed_out = _get_substructure_match_with_timeout(
                    target_mol, query_mol, settings["pair_timeout_seconds"]
                )
                if timed_out:
                    stats["exact_timeouts"] += 1
                    stats["timed_out_queries"] += 1
                    break
                if not match:
                    continue
                target_id = _decode_blob(store["id_data"], store["id_offsets"], target_index)
                edge_f.write(f"{query_id},{target_id},{len(match)},{query_heavy}\n")
                stats["edges"] += 1
                query_edges += 1
                if query_edges >= settings["edge_cap"]:
                    stats["edge_cap_reached"] += 1
                    break
        edge_f.flush()
        os.fsync(edge_f.fileno())
    os.replace(temp_path, part_path)
    _atomic_json(stats_path, stats)
    return stats


def _part_stats(stats_path, start_idx, end_idx):
    try:
        with open(stats_path, "r", encoding="utf-8") as handle:
            stats = json.load(handle)
    except (OSError, ValueError, TypeError):
        return None
    if int(stats.get("start", -1)) != start_idx or int(stats.get("end", -1)) != end_idx:
        return None
    return stats


def _accumulate(total, stats):
    for key in total:
        if key == "candidate_max":
            total[key] = max(total[key], int(stats.get(key, 0)))
        else:
            total[key] += int(stats.get(key, 0))


def _run_signature(store, settings):
    payload = {
        "algorithm": INDEX_VERSION,
        "index_sources": store["manifest"]["sources"],
        **settings,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def generate_indexed_substructure_edges(
    molecule_csv_files,
    output_file,
    output_dir,
    config,
    append_existing=False,
    cross_only=False,
):
    start_time = time.time()
    fingerprint_bits = int(getattr(config, "fingerprint_bits", 2048) or 2048)
    bucket_max = int(getattr(config, "substructure_heavy_bucket_max", 128) or 128)
    index_batch_size = int(getattr(config, "substructure_index_batch_size", 5000) or 5000)
    store = prepare_indexed_substructure_store(
        molecule_csv_files,
        output_dir,
        fingerprint_bits=fingerprint_bits,
        bucket_max=bucket_max,
        batch_size=index_batch_size,
    )
    settings = {
        "candidate_cap": max(1, int(getattr(config, "substructure_candidate_cap", 256) or 256)),
        "edge_cap": max(1, int(getattr(config, "substructure_edge_cap", 64) or 64)),
        "posting_scan_limit": max(
            1, int(getattr(config, "substructure_posting_scan_limit", 20000) or 20000)
        ),
        "query_batch_size": max(
            1, int(getattr(config, "substructure_query_batch_size", 512) or 512)
        ),
        "mol_cache_size": max(
            1, int(getattr(config, "substructure_mol_cache_size", 50000) or 50000)
        ),
        "cross_only": bool(cross_only),
        "append_existing": bool(append_existing),
        "pair_timeout_seconds": max(
            0.0,
            float(getattr(config, "substructure_pair_timeout_seconds", 1.0) or 0.0),
        ),
    }
    run_id = _run_signature(store, settings)
    run_dir = os.path.join(output_dir, "substructure_parts", f"{INDEX_VERSION}_{run_id}")
    os.makedirs(run_dir, exist_ok=True)
    run_manifest_path = os.path.join(run_dir, "run_manifest.json")
    try:
        with open(run_manifest_path, "r", encoding="utf-8") as handle:
            completed = json.load(handle)
    except (OSError, ValueError, TypeError):
        completed = None
    if (
        completed
        and completed.get("status") == "complete"
        and completed.get("output_signature") == _file_signature(output_file)
    ):
        print(
            "[substructure indexed] 输出已完成，直接复用: "
            f"output={output_file}, run_id={run_id}"
        )
        return completed["result"]

    tasks = []
    reused_stats = []
    batch_size = settings["query_batch_size"]
    for start_idx in range(0, store["total"], batch_size):
        end_idx = min(store["total"], start_idx + batch_size)
        part_path = os.path.join(run_dir, f"part_{start_idx:09d}_{end_idx:09d}.csv")
        stats_path = part_path + ".stats.json"
        stats = _part_stats(stats_path, start_idx, end_idx) if os.path.exists(part_path) else None
        if stats is None:
            tasks.append((start_idx, end_idx, part_path, stats_path))
        else:
            reused_stats.append(stats)

    workers = int(getattr(config, "substructure_workers", 1) or 1)
    workers = max(1, multiprocessing.cpu_count() if workers <= 0 else workers)
    log_interval = max(1, int(getattr(config, "substructure_log_interval_chunks", 10) or 10))
    store_spec = {
        "output_dir": output_dir,
        "molecule_csv_files": list(molecule_csv_files),
        "fingerprint_bits": fingerprint_bits,
        "bucket_max": bucket_max,
    }
    total_stats = {
        "queries": 0,
        "queries_no_candidates": 0,
        "queries_truncated": 0,
        "posting_entries_scanned": 0,
        "candidates_omitted": 0,
        "candidate_total": 0,
        "candidate_max": 0,
        "exact_checks": 0,
        "exact_timeouts": 0,
        "timed_out_queries": 0,
        "edge_cap_reached": 0,
        "edges": 0,
    }
    for stats in reused_stats:
        _accumulate(total_stats, stats)
    print(
        "[substructure indexed] 开始独立有界查询: "
        f"total={store['total']}, chunks={len(tasks) + len(reused_stats)}, "
        f"remaining_chunks={len(tasks)}, workers={workers}, candidate_cap={settings['candidate_cap']}, "
        f"edge_cap={settings['edge_cap']}, posting_scan_limit={settings['posting_scan_limit']}, "
        f"pair_timeout={settings['pair_timeout_seconds']:.2f}s, cross_only={cross_only}, run_id={run_id}"
    )

    completed_chunks = len(reused_stats)
    if workers == 1:
        _worker_init(store_spec, settings)
        iterator = map(_process_query_part, tasks)
        pool = None
    else:
        pool = multiprocessing.Pool(
            processes=workers,
            initializer=_worker_init,
            initargs=(store_spec, settings),
            maxtasksperchild=20,
        )
        iterator = pool.imap_unordered(_process_query_part, tasks)
    failed = False
    try:
        for stats in tqdm(iterator, total=len(tasks), desc=f"独立子结构查询(x{workers})"):
            completed_chunks += 1
            _accumulate(total_stats, stats)
            if completed_chunks == 1 or completed_chunks % log_interval == 0 or completed_chunks == len(tasks) + len(reused_stats):
                elapsed = max(time.time() - start_time, 1e-9)
                qps = total_stats["queries"] / elapsed
                total_chunks = len(tasks) + len(reused_stats)
                eta = (total_chunks - completed_chunks) * elapsed / max(completed_chunks, 1)
                print(
                    "[substructure indexed] 进度: "
                    f"chunks={completed_chunks}/{total_chunks}, queries={total_stats['queries']}, "
                    f"edges={total_stats['edges']}, exact_checks={total_stats['exact_checks']}, "
                    f"exact_timeouts={total_stats['exact_timeouts']}, "
                    f"truncated_queries={total_stats['queries_truncated']}, "
                    f"posting_scanned={total_stats['posting_entries_scanned']}, "
                    f"qps={qps:.1f}, elapsed={elapsed / 3600:.2f}h, eta={eta / 3600:.2f}h, "
                    f"mem={monitor_memory_usage():.1f}MB"
                )
    except BaseException:
        failed = True
        raise
    finally:
        if pool is not None:
            if failed:
                pool.terminate()
            else:
                pool.close()
            pool.join()

    part_paths = sorted(
        os.path.join(run_dir, name)
        for name in os.listdir(run_dir)
        if name.startswith("part_") and name.endswith(".csv")
    )
    expected_parts = len(tasks) + len(reused_stats)
    if len(part_paths) != expected_parts:
        raise RuntimeError(
            f"子结构part文件不完整: expected={expected_parts}, actual={len(part_paths)}"
        )
    merge_path = output_file + ".merging"
    with open(merge_path, "w", encoding="utf-8") as output:
        if append_existing and os.path.exists(output_file) and os.path.getsize(output_file) > 0:
            with open(output_file, "r", encoding="utf-8") as existing:
                shutil.copyfileobj(existing, output, length=1024 * 1024)
        else:
            output.write(CSV_HEADERS["substructure_edges"])
        for path in part_paths:
            with open(path, "r", encoding="utf-8") as part:
                shutil.copyfileobj(part, output, length=1024 * 1024)
        output.flush()
        os.fsync(output.fileno())
    os.replace(merge_path, output_file)

    elapsed = time.time() - start_time
    result = {
        "duration_seconds": round(elapsed, 4),
        "counts": {
            "substructure_edges": total_stats["edges"],
            "queries": total_stats["queries"],
            "queries_no_candidates": total_stats["queries_no_candidates"],
            "queries_truncated": total_stats["queries_truncated"],
            "posting_entries_scanned": total_stats["posting_entries_scanned"],
            "candidates_omitted": total_stats["candidates_omitted"],
            "candidate_total": total_stats["candidate_total"],
            "candidate_max": total_stats["candidate_max"],
            "exact_checks": total_stats["exact_checks"],
            "exact_timeouts": total_stats["exact_timeouts"],
            "timed_out_queries": total_stats["timed_out_queries"],
            "edge_cap_reached": total_stats["edge_cap_reached"],
            "mode": INDEX_VERSION,
            "index_reused": bool(store.get("reused", False)),
        },
    }
    _atomic_json(
        run_manifest_path,
        {
            "status": "complete",
            "run_id": run_id,
            "settings": settings,
            "output_signature": _file_signature(output_file),
            "result": result,
        },
    )
    _atomic_json(os.path.join(store["paths"]["dir"], "last_run_audit.json"), result)
    print(
        "[substructure indexed] 完成: "
        f"edges={total_stats['edges']}, exact_checks={total_stats['exact_checks']}, "
        f"truncated_queries={total_stats['queries_truncated']}, elapsed={elapsed / 3600:.2f}h"
    )
    return result
