import gc
import json
import multiprocessing
import os
import pickle
import shutil
import tempfile
import time
from collections import defaultdict

import numpy as np
from rdkit import Chem
from rdkit import DataStructs
from tqdm import tqdm

from ..constants import CSV_HEADERS
from ..memory_monitor import monitor_memory_usage


SUBSTRUCTURE_CONTEXT = None
SHARDED_SUBSTRUCTURE_CONTEXT = None
SUBSTRUCTURE_ALGORITHM_VERSION = "bounded_v5"
ATOM_COUNT_WIDTH = 119


def _fingerprint_bits_and_words(record, fingerprint_bits):
    fingerprint = Chem.PatternFingerprint(record["mol"], fpSize=fingerprint_bits)
    bits = frozenset(fingerprint.GetOnBits())
    binary = DataStructs.BitVectToBinaryText(fingerprint)
    word_count = (fingerprint_bits + 63) // 64
    words = np.zeros(word_count, dtype=np.uint64)
    raw = np.frombuffer(binary, dtype=np.uint8)
    words.view(np.uint8)[: len(raw)] = raw
    return bits, words


def _pattern_bits(record, fingerprint_bits):
    return _fingerprint_bits_and_words(record, fingerprint_bits)[0]


def _bits_to_words(bits, fingerprint_bits):
    words = np.zeros((fingerprint_bits + 63) // 64, dtype=np.uint64)
    for bit in bits:
        words[bit // 64] |= np.uint64(1) << np.uint64(bit % 64)
    return words


def _atom_count_signature(record):
    """Return exact explicit-atom counts indexed by atomic number."""
    counts = np.zeros(ATOM_COUNT_WIDTH, dtype=np.uint16)
    for atom in record["mol"].GetAtoms():
        atomic_number = atom.GetAtomicNum()
        if 0 <= atomic_number < ATOM_COUNT_WIDTH:
            counts[atomic_number] += 1
    return counts


def _build_atom_count_matrix(records):
    counts = np.zeros((len(records), ATOM_COUNT_WIDTH), dtype=np.uint16)
    for idx, record in enumerate(records):
        counts[idx] = _atom_count_signature(record)
    return counts


def _filter_candidates_by_atom_counts(candidates, target_atom_counts, query_atom_counts):
    """Apply an exact necessary condition for injective subgraph matching."""
    if target_atom_counts is None or query_atom_counts is None or len(candidates) == 0:
        return candidates
    query_elements = np.flatnonzero(query_atom_counts)
    if query_elements.size == 0:
        return candidates
    candidate_array = np.asarray(candidates, dtype=np.int32)
    selected_counts = target_atom_counts[np.ix_(candidate_array, query_elements)]
    mask = np.all(selected_counts >= query_atom_counts[query_elements], axis=1)
    return candidate_array[mask]


def _rank_and_limit_substructure_candidates(
    candidates,
    query,
    query_bits,
    target_records,
    target_bits_list,
    candidate_cap,
    target_heavy_atoms=None,
):
    """Select a deterministic local-superstructure candidate neighbourhood."""
    candidate_count = len(candidates)
    if candidate_cap <= 0 or candidate_count <= candidate_cap:
        return list(candidates), 0

    candidate_array = np.asarray(candidates, dtype=np.int32)
    if target_heavy_atoms is None:
        heavy_atoms = np.fromiter(
            (target_records[int(idx)]["heavy_atoms"] for idx in candidate_array),
            dtype=np.int32,
            count=candidate_count,
        )
    else:
        heavy_atoms = target_heavy_atoms[candidate_array]
    extra_pattern_bits = np.fromiter(
        (len(target_bits_list[int(idx)]) - len(query_bits) for idx in candidate_array),
        dtype=np.int32,
        count=candidate_count,
    )
    heavy_atom_delta = heavy_atoms - int(query.get("heavy_atoms", 0))
    order = np.lexsort((candidate_array, extra_pattern_bits, heavy_atom_delta))
    selected = candidate_array[order[:candidate_cap]].tolist()
    return selected, candidate_count - len(selected)


def _substructure_worker_init(records, pattern_bits_list, pattern_postings, config):
    global SUBSTRUCTURE_CONTEXT
    SUBSTRUCTURE_CONTEXT = {
        "records": records,
        "pattern_bits_list": pattern_bits_list,
        "pattern_postings": pattern_postings,
        "config": config,
    }


def _sharded_substructure_worker_init(
    target_records,
    target_bits_list,
    target_words,
    target_heavy_atoms,
    target_atom_counts,
    target_postings,
    config,
):
    global SHARDED_SUBSTRUCTURE_CONTEXT
    SHARDED_SUBSTRUCTURE_CONTEXT = {
        "target_records": target_records,
        "target_bits_list": target_bits_list,
        "target_words": target_words,
        "target_heavy_atoms": target_heavy_atoms,
        "target_atom_counts": target_atom_counts,
        "target_postings": target_postings,
        "config": config,
    }


def _resolve_substructure_workers(config):
    workers = int(getattr(config, "substructure_workers", 1) or 1)
    if workers <= 0:
        return max(1, min(multiprocessing.cpu_count(), 8))
    return workers


def _resolve_safe_substructure_workers(config, requested_workers):
    if requested_workers <= 1:
        return 1

    current_mem_mb = monitor_memory_usage()
    fork_limit_mb = int(getattr(config, "substructure_fork_memory_limit_mb", 120000) or 0)
    if fork_limit_mb > 0 and current_mem_mb >= fork_limit_mb:
        print(
            "[substructure] 当前主进程内存过高，自动关闭多进程以避免 fork OOM: "
            f"mem={current_mem_mb:.1f}MB, fork_memory_limit={fork_limit_mb}MB, "
            f"requested_workers={requested_workers}, effective_workers=1"
        )
        return 1

    return requested_workers


def _resolve_query_indices(records):
    # 不限制 query 重原子数：所有有重原子的分子都作为潜在子结构 query。
    return [idx for idx, rec in enumerate(records) if rec.get("heavy_atoms", 0) > 0]


def _candidate_indices_for_query(q_idx, records, pattern_bits_list, pattern_postings):
    query = records[q_idx]
    query_bits = pattern_bits_list[q_idx]
    query_atom_counts = _atom_count_signature(query)
    if not query_bits:
        return [
            idx
            for idx, target in enumerate(records)
            if idx != q_idx and target["heavy_atoms"] > query["heavy_atoms"]
            and np.all(_atom_count_signature(target) >= query_atom_counts)
        ], 0

    # PatternFingerprint screening is monotonic for substructure matching: a
    # true target must contain every active query bit. Start from the smallest
    # local posting, then apply the complete bit-subset test before any exact
    # RDKit matching. No posting or candidate cap is allowed in complete mode.
    rarest_bit = min(query_bits, key=lambda bit: len(pattern_postings.get(bit, ())))
    posting = pattern_postings.get(rarest_bit, ())
    candidate_list = [
        idx
        for idx in posting
        if idx != q_idx
        and records[idx]["heavy_atoms"] > query["heavy_atoms"]
        and query_bits.issubset(pattern_bits_list[idx])
        and np.all(_atom_count_signature(records[idx]) >= query_atom_counts)
    ]
    return candidate_list, 0


def _process_substructure_chunk(payload):
    chunk_id, query_indices, temp_dir = payload
    ctx = SUBSTRUCTURE_CONTEXT
    if ctx is None:
        raise RuntimeError("SUBSTRUCTURE_CONTEXT 未初始化")

    records = ctx["records"]
    pattern_bits_list = ctx["pattern_bits_list"]
    pattern_postings = ctx["pattern_postings"]
    config = ctx["config"]

    out_path = os.path.join(temp_dir, f"substructure_part_{chunk_id:08d}.csv")
    stats = {
        "chunk_id": chunk_id,
        "queries": 0,
        "queries_no_bits": 0,
        "queries_no_candidates": 0,
        "candidate_total": 0,
        "candidate_max": 0,
        "queries_truncated": 0,
        "candidates_truncated": 0,
        "skipped_postings": 0,
        "exact_checks": 0,
        "edges": 0,
        "output": out_path,
    }

    with open(out_path, "w", encoding="utf-8") as edge_f:
        for q_idx in query_indices:
            stats["queries"] += 1
            query = records[q_idx]
            query_bits = pattern_bits_list[q_idx]
            if not query_bits:
                stats["queries_no_bits"] += 1

            candidate_list, skipped_postings = _candidate_indices_for_query(
                q_idx,
                records,
                pattern_bits_list,
                pattern_postings,
            )
            candidate_list, truncated = _rank_and_limit_substructure_candidates(
                candidate_list,
                query,
                query_bits,
                records,
                pattern_bits_list,
                int(getattr(config, "substructure_candidate_cap_per_shard", 64) or 64),
            )
            if truncated:
                stats["queries_truncated"] += 1
                stats["candidates_truncated"] += truncated
            stats["skipped_postings"] += skipped_postings
            if not candidate_list:
                stats["queries_no_candidates"] += 1
                continue

            stats["candidate_total"] += len(candidate_list)
            stats["candidate_max"] = max(stats["candidate_max"], len(candidate_list))

            for t_idx in candidate_list:
                target = records[t_idx]
                stats["exact_checks"] += 1
                if target["mol"].HasSubstructMatch(query["mol"]):
                    match = target["mol"].GetSubstructMatch(query["mol"])
                    edge_f.write(f"{query['mol_id']},{target['mol_id']},{len(match)},{query['heavy_atoms']}\n")
                    stats["edges"] += 1

    return stats


def _iter_chunks(items, chunk_size):
    chunk = []
    for item in items:
        chunk.append(item)
        if len(chunk) >= chunk_size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def _merge_substructure_parts_atomic(output_file, part_paths, append_existing=False):
    """Publish completed parts without exposing a partial relation file."""
    temp_file = output_file + ".merging"
    with open(temp_file, "w", encoding="utf-8") as out_f:
        if append_existing and os.path.exists(output_file) and os.path.getsize(output_file) > 0:
            with open(output_file, "r", encoding="utf-8") as existing_f:
                shutil.copyfileobj(existing_f, out_f, length=1024 * 1024)
        else:
            out_f.write(CSV_HEADERS["substructure_edges"])
        for path in part_paths:
            if not path or not os.path.exists(path):
                continue
            with open(path, "r", encoding="utf-8") as in_f:
                shutil.copyfileobj(in_f, out_f, length=1024 * 1024)
        out_f.flush()
        os.fsync(out_f.fileno())
    os.replace(temp_file, output_file)


def _accumulate_substructure_stats(stats_total, stats):
    for key in stats_total:
        if key == "candidate_max":
            stats_total[key] = max(stats_total[key], stats[key])
        else:
            stats_total[key] += stats[key]


def _run_substructure_tasks_serial(tasks, records, pattern_bits_list, pattern_postings, config, stats_total, part_paths, start, log_interval):
    _substructure_worker_init(records, pattern_bits_list, pattern_postings, config)
    for done_chunks, task in enumerate(tqdm(tasks, desc="生成子结构关系"), start=1):
        stats = _process_substructure_chunk(task)
        part_paths.append(stats["output"])
        _accumulate_substructure_stats(stats_total, stats)
        if done_chunks == 1 or done_chunks % log_interval == 0 or done_chunks == len(tasks):
            _log_substructure_progress(done_chunks, len(tasks), stats_total, start, stats)


def _log_substructure_progress(done_chunks, total_chunks, stats_total, start_time, last_chunk_stats=None):
    elapsed = max(time.time() - start_time, 1e-6)
    queries = stats_total["queries"]
    qps = queries / elapsed
    avg_candidates = stats_total["candidate_total"] / max(queries - stats_total["queries_no_candidates"], 1)
    exact_per_query = stats_total["exact_checks"] / max(queries, 1)
    remaining_chunks = total_chunks - done_chunks
    eta = remaining_chunks * (elapsed / max(done_chunks, 1))
    print(
        "[substructure] 进度 "
        f"{done_chunks}/{total_chunks} chunks, "
        f"queries={queries}, edges={stats_total['edges']}, "
        f"exact_checks={stats_total['exact_checks']}, "
        f"no_bits={stats_total['queries_no_bits']}, "
        f"no_candidates={stats_total['queries_no_candidates']}, "
        f"truncated_queries={stats_total['queries_truncated']}, "
        f"truncated_candidates={stats_total['candidates_truncated']}, "
        f"skipped_postings={stats_total['skipped_postings']}, "
        f"avg_candidates={avg_candidates:.2f}, max_candidates={stats_total['candidate_max']}, "
        f"exact/query={exact_per_query:.2f}, qps={qps:.2f}, "
        f"elapsed={elapsed/3600:.2f}h, eta={eta/3600:.2f}h, "
        f"mem={monitor_memory_usage():.1f}MB"
    )
    if last_chunk_stats:
        print(
            "[substructure] 最近chunk "
            f"id={last_chunk_stats['chunk_id']}, queries={last_chunk_stats['queries']}, "
            f"edges={last_chunk_stats['edges']}, exact_checks={last_chunk_stats['exact_checks']}, "
            f"candidate_total={last_chunk_stats['candidate_total']}, "
            f"skipped_postings={last_chunk_stats['skipped_postings']}, "
            f"no_bits={last_chunk_stats['queries_no_bits']}, "
            f"no_candidates={last_chunk_stats['queries_no_candidates']}, "
            f"truncated_queries={last_chunk_stats['queries_truncated']}, "
            f"truncated_candidates={last_chunk_stats['candidates_truncated']}"
        )


def _resolve_substructure_index_mode(config):
    mode = str(getattr(config, "substructure_index_mode", "indexed") or "indexed").strip().lower()
    if mode not in {"memory", "sharded", "indexed"}:
        raise ValueError("additional_relationships.substructure_index_mode 仅支持 memory、sharded 或 indexed")
    return mode


def _safe_label(label):
    return "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in str(label))


def _part_line_count(path):
    if not os.path.exists(path):
        return 0
    with open(path, "rb") as f:
        return sum(chunk.count(b"\n") for chunk in iter(lambda: f.read(1024 * 1024), b""))


def _build_sharded_pattern_index(target_records, config, label):
    postings = defaultdict(list)
    bits_list = []
    word_count = (config.fingerprint_bits + 63) // 64
    words = np.zeros((len(target_records), word_count), dtype=np.uint64)
    for idx, rec in enumerate(tqdm(target_records, desc=f"构建子结构倒排索引({label})")):
        bits, packed = _fingerprint_bits_and_words(rec, config.fingerprint_bits)
        bits_list.append(bits)
        words[idx] = packed
        for bit in bits:
            postings[bit].append(idx)
    packed_postings = {
        bit: np.asarray(indices, dtype=np.int32)
        for bit, indices in postings.items()
    }
    return bits_list, packed_postings, words


def _candidate_indices_for_query_against_target(
    query,
    query_bits,
    target_records,
    target_bits_list,
    target_postings,
    query_words=None,
    target_words=None,
    target_heavy_atoms=None,
    query_atom_counts=None,
    target_atom_counts=None,
    intersection_bits=8,
    vector_threshold=4096,
):
    if query_atom_counts is None:
        query_atom_counts = _atom_count_signature(query)

    if not query_bits:
        query_heavy = query.get("heavy_atoms", 0)
        query_id = query.get("mol_id")
        candidates = [
            idx
            for idx, target in enumerate(target_records)
            if target.get("mol_id") != query_id
            and target["heavy_atoms"] > query_heavy
        ]
        candidates = _filter_candidates_by_atom_counts(
            candidates, target_atom_counts, query_atom_counts
        )
        return np.asarray(candidates, dtype=np.int32).tolist(), 0

    query_heavy = query.get("heavy_atoms", 0)
    query_id = query.get("mol_id")
    ordered_bits = sorted(query_bits, key=lambda bit: len(target_postings.get(bit, ())))
    first_posting = target_postings.get(ordered_bits[0], ())
    if len(first_posting) == 0:
        return [], 0

    if target_words is None or query_words is None:
        candidate_list = [
            int(idx)
            for idx in first_posting
            if target_records[int(idx)].get("mol_id") != query_id
            and target_records[int(idx)]["heavy_atoms"] > query_heavy
            and query_bits.issubset(target_bits_list[int(idx)])
        ]
        candidate_list = _filter_candidates_by_atom_counts(
            candidate_list, target_atom_counts, query_atom_counts
        )
        return np.asarray(candidate_list, dtype=np.int32).tolist(), 0

    # Intersect a few of the rarest sorted postings in NumPy/C. Once the
    # candidate set is small enough, a packed 2048-bit subset test checks all
    # remaining fingerprint bits at once. Both stages are necessary conditions
    # for an exact substructure match, so this changes runtime but not recall.
    candidates = np.asarray(first_posting, dtype=np.int32)
    max_intersections = max(1, int(intersection_bits))
    stop_size = max(1, int(vector_threshold))
    for bit in ordered_bits[1:max_intersections]:
        if candidates.size <= stop_size:
            break
        posting = target_postings.get(bit, ())
        if len(posting) == 0:
            return [], 0
        candidates = np.intersect1d(
            candidates,
            np.asarray(posting, dtype=np.int32),
            assume_unique=True,
        )
        if candidates.size == 0:
            return [], 0

    if target_heavy_atoms is None:
        heavy = np.fromiter(
            (target_records[int(idx)]["heavy_atoms"] for idx in candidates),
            dtype=np.int32,
            count=len(candidates),
        )
    else:
        heavy = target_heavy_atoms[candidates]
    candidates = candidates[heavy > query_heavy]
    if candidates.size == 0:
        return [], 0

    candidates = _filter_candidates_by_atom_counts(
        candidates, target_atom_counts, query_atom_counts
    )
    if candidates.size == 0:
        return [], 0

    subset_mask = np.all(
        np.bitwise_and(target_words[candidates], query_words) == query_words,
        axis=1,
    )
    return candidates[subset_mask].tolist(), 0


def _process_substructure_query_chunk_sharded(
    query_records,
    target_records,
    target_bits_list,
    target_postings,
    config,
    output_path,
    query_bits_list=None,
    query_words=None,
    target_words=None,
    target_heavy_atoms=None,
    query_atom_counts=None,
    target_atom_counts=None,
):
    stats = {
        "queries": 0,
        "queries_no_bits": 0,
        "queries_no_candidates": 0,
        "candidate_total": 0,
        "candidate_max": 0,
        "queries_truncated": 0,
        "candidates_truncated": 0,
        "skipped_postings": 0,
        "exact_checks": 0,
        "edges": 0,
    }
    with open(output_path, "w", encoding="utf-8") as edge_f:
        for local_idx, query in enumerate(query_records):
            stats["queries"] += 1
            if query.get("heavy_atoms", 0) <= 0:
                stats["queries_no_bits"] += 1
                continue
            if query_bits_list is None:
                query_bits, packed_query = _fingerprint_bits_and_words(
                    query, config.fingerprint_bits
                )
            else:
                query_bits = query_bits_list[local_idx]
                packed_query = (
                    query_words[local_idx]
                    if query_words is not None
                    else _bits_to_words(query_bits, config.fingerprint_bits)
                )
            packed_atom_counts = (
                query_atom_counts[local_idx]
                if query_atom_counts is not None
                else _atom_count_signature(query)
            )
            if not query_bits:
                stats["queries_no_bits"] += 1

            candidate_list, skipped_postings = _candidate_indices_for_query_against_target(
                query,
                query_bits,
                target_records,
                target_bits_list,
                target_postings,
                query_words=packed_query,
                target_words=target_words,
                target_heavy_atoms=target_heavy_atoms,
                query_atom_counts=packed_atom_counts,
                target_atom_counts=target_atom_counts,
                intersection_bits=getattr(
                    config, "substructure_intersection_bits", 8
                ),
                vector_threshold=getattr(
                    config, "substructure_vector_threshold", 4096
                ),
            )
            candidate_list, truncated = _rank_and_limit_substructure_candidates(
                candidate_list,
                query,
                query_bits,
                target_records,
                target_bits_list,
                int(getattr(config, "substructure_candidate_cap_per_shard", 64) or 64),
                target_heavy_atoms=target_heavy_atoms,
            )
            if truncated:
                stats["queries_truncated"] += 1
                stats["candidates_truncated"] += truncated
            stats["skipped_postings"] += skipped_postings
            if not candidate_list:
                stats["queries_no_candidates"] += 1
                continue

            stats["candidate_total"] += len(candidate_list)
            stats["candidate_max"] = max(stats["candidate_max"], len(candidate_list))
            for t_idx in candidate_list:
                target = target_records[t_idx]
                stats["exact_checks"] += 1
                if target["mol"].HasSubstructMatch(query["mol"]):
                    match = target["mol"].GetSubstructMatch(query["mol"])
                    edge_f.write(f"{query['mol_id']},{target['mol_id']},{len(match)},{query['heavy_atoms']}\n")
                    stats["edges"] += 1
    return stats


def _process_substructure_query_chunk_sharded_worker(payload):
    chunk_id, query_records, query_bits_list, query_words, query_atom_counts, output_path = payload
    ctx = SHARDED_SUBSTRUCTURE_CONTEXT
    if ctx is None:
        raise RuntimeError("SHARDED_SUBSTRUCTURE_CONTEXT 未初始化")
    stats = _process_substructure_query_chunk_sharded(
        query_records=query_records,
        target_records=ctx["target_records"],
        target_bits_list=ctx["target_bits_list"],
        target_postings=ctx["target_postings"],
        config=ctx["config"],
        output_path=output_path,
        query_bits_list=query_bits_list,
        query_words=query_words,
        query_atom_counts=query_atom_counts,
        target_words=ctx["target_words"],
        target_heavy_atoms=ctx["target_heavy_atoms"],
        target_atom_counts=ctx["target_atom_counts"],
    )
    stats["chunk_id"] = chunk_id
    stats["output"] = output_path
    return stats


def _merge_chunk_outputs(output_path, chunk_paths):
    temp_path = output_path + ".merging"
    with open(temp_path, "w", encoding="utf-8") as out_f:
        for path in chunk_paths:
            if not path or not os.path.exists(path):
                continue
            with open(path, "r", encoding="utf-8") as in_f:
                for line in in_f:
                    out_f.write(line)
        out_f.flush()
        os.fsync(out_f.fileno())
    os.replace(temp_path, output_path)


def _write_stats_marker(path, stats):
    payload = {key: value for key, value in stats.items() if key != "output"}
    temp_path = path + ".tmp"
    with open(temp_path, "w", encoding="utf-8") as marker_f:
        json.dump(payload, marker_f, sort_keys=True)
        marker_f.flush()
        os.fsync(marker_f.fileno())
    os.replace(temp_path, path)


def _read_stats_marker(path):
    try:
        with open(path, "r", encoding="utf-8") as marker_f:
            stats = json.load(marker_f)
    except (OSError, ValueError, TypeError):
        return None
    required = {
        "queries",
        "queries_no_bits",
        "queries_no_candidates",
        "candidate_total",
        "candidate_max",
        "queries_truncated",
        "candidates_truncated",
        "skipped_postings",
        "exact_checks",
        "edges",
    }
    return stats if required.issubset(stats) else None


def _estimate_query_candidate_cost(
    query_bits, target_postings, target_count, candidate_cost_cap=None
):
    if not query_bits:
        cost = target_count
    else:
        cost = min(len(target_postings.get(bit, ())) for bit in query_bits)
    if candidate_cost_cap is not None and candidate_cost_cap > 0:
        cost = min(cost, candidate_cost_cap)
    return cost


def _plan_cost_bounded_query_tasks(
    query_bits_list,
    target_postings,
    target_count,
    max_queries,
    cost_limit,
    candidate_cost_cap=None,
):
    """Create deterministic tasks bounded by count and estimated posting work."""
    tasks = []
    start_idx = 0
    current_cost = 0
    current_count = 0
    for query_idx, query_bits in enumerate(query_bits_list):
        query_cost = _estimate_query_candidate_cost(
            query_bits,
            target_postings,
            target_count,
            candidate_cost_cap=candidate_cost_cap,
        )
        if current_count and (
            current_count >= max_queries or current_cost + query_cost > cost_limit
        ):
            tasks.append((start_idx, query_idx, current_cost))
            start_idx = query_idx
            current_cost = 0
            current_count = 0
        current_cost += query_cost
        current_count += 1
    if current_count:
        tasks.append((start_idx, len(query_bits_list), current_cost))
    return tasks


def _query_bits_cache_path(parts_dir, query_shard_id):
    cache_dir = os.path.join(parts_dir, "query_bits")
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, f"query_bits_q{query_shard_id:06d}.pkl")


def _load_or_build_query_bits_cache(query_shard, config, cache_path, query_shard_id):
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            cached = pickle.load(f)
        if isinstance(cached, tuple) and len(cached) == 3:
            bits_list, words, atom_counts = cached
        else:
            bits_list, words, atom_counts = cached, None, None
        if (
            len(bits_list) == len(query_shard)
            and words is not None
            and words.shape[0] == len(query_shard)
            and atom_counts is not None
            and atom_counts.shape == (len(query_shard), ATOM_COUNT_WIDTH)
        ):
            return bits_list, words, atom_counts, True
        print(
            "[substructure sharded] query_bits缓存尺寸不匹配，重新构建: "
            f"query_shard={query_shard_id}, cached={len(bits_list)}, expected={len(query_shard)}"
        )

    word_count = (config.fingerprint_bits + 63) // 64
    words = np.zeros((len(query_shard), word_count), dtype=np.uint64)
    atom_counts = np.zeros((len(query_shard), ATOM_COUNT_WIDTH), dtype=np.uint16)
    bits_list = []
    for index, query in enumerate(query_shard):
        bits, packed = _fingerprint_bits_and_words(query, config.fingerprint_bits)
        bits_list.append(bits)
        words[index] = packed
        atom_counts[index] = _atom_count_signature(query)
    tmp_path = cache_path + ".tmp"
    with open(tmp_path, "wb") as f:
        pickle.dump((bits_list, words, atom_counts), f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_path, cache_path)
    return bits_list, words, atom_counts, False


def _process_sharded_part(
    query_shard,
    query_bits_list,
    query_words,
    query_atom_counts,
    target_shard,
    target_bits_list,
    target_words,
    target_heavy_atoms,
    target_atom_counts,
    target_postings,
    config,
    part_path,
    workers,
    pool=None,
):
    chunk_size = int(getattr(config, "substructure_query_batch_size", 512) or 512)
    if chunk_size <= 0:
        chunk_size = 512
    task_cost_limit = max(
        1, int(getattr(config, "substructure_task_cost_limit", 32768) or 32768)
    )
    candidate_cap = max(
        1,
        int(
            getattr(config, "substructure_candidate_cap_per_shard", 64)
            or 64
        ),
    )

    stats_total = {
        "queries": 0,
        "queries_no_bits": 0,
        "queries_no_candidates": 0,
        "candidate_total": 0,
        "candidate_max": 0,
        "queries_truncated": 0,
        "candidates_truncated": 0,
        "skipped_postings": 0,
        "exact_checks": 0,
        "edges": 0,
    }

    if len(query_shard) <= chunk_size:
        return _process_substructure_query_chunk_sharded(
            query_records=query_shard,
            target_records=target_shard,
            target_bits_list=target_bits_list,
            target_postings=target_postings,
            config=config,
            output_path=part_path,
            query_bits_list=query_bits_list,
            query_words=query_words,
            query_atom_counts=query_atom_counts,
            target_words=target_words,
            target_heavy_atoms=target_heavy_atoms,
            target_atom_counts=target_atom_counts,
        )

    part_tmp_dir = part_path + ".chunks"
    os.makedirs(part_tmp_dir, exist_ok=True)
    task_ranges = _plan_cost_bounded_query_tasks(
        query_bits_list,
        target_postings,
        len(target_shard),
        chunk_size,
        task_cost_limit,
        candidate_cost_cap=candidate_cap,
    )
    tasks = []
    chunk_results = []
    for chunk_id, (start_idx, end_idx, estimated_cost) in enumerate(task_ranges):
        chunk_path = os.path.join(part_tmp_dir, f"chunk_{chunk_id:08d}.csv")
        chunk_done_path = chunk_path + ".done"
        completed_stats = (
            _read_stats_marker(chunk_done_path)
            if os.path.exists(chunk_path) and os.path.exists(chunk_done_path)
            else None
        )
        if completed_stats is not None:
            completed_stats["chunk_id"] = chunk_id
            completed_stats["output"] = chunk_path
            chunk_results.append(completed_stats)
            _accumulate_substructure_stats(stats_total, completed_stats)
            continue
        tasks.append(
            (
                chunk_id,
                query_shard[start_idx:end_idx],
                query_bits_list[start_idx:end_idx],
                query_words[start_idx:end_idx],
                query_atom_counts[start_idx:end_idx],
                chunk_path,
            )
        )

    completed_task_count = len(chunk_results)
    total_task_count = len(task_ranges)
    if completed_task_count:
        print(
            "[substructure sharded] 复用已完成微任务: "
            f"{completed_task_count}/{total_task_count}, part={os.path.basename(part_path)}"
        )

    def collect_result(stats):
        nonlocal completed_task_count
        _write_stats_marker(stats["output"] + ".done", stats)
        chunk_results.append(stats)
        _accumulate_substructure_stats(stats_total, stats)
        completed_task_count += 1
        log_interval = max(
            1, int(getattr(config, "substructure_log_interval_chunks", 10) or 10)
        )
        if (
            completed_task_count == 1
            or completed_task_count % log_interval == 0
            or completed_task_count == total_task_count
        ):
            print(
                "[substructure sharded] part微任务进度: "
                f"part={os.path.basename(part_path)}, "
                f"tasks={completed_task_count}/{total_task_count}, "
                f"queries={stats_total['queries']}, edges={stats_total['edges']}, "
                f"exact_checks={stats_total['exact_checks']}, "
                f"candidate_max={stats_total['candidate_max']}"
            )

    try:
        if pool is not None:
            iterator = pool.imap_unordered(_process_substructure_query_chunk_sharded_worker, tasks)
            for stats in iterator:
                collect_result(stats)
        else:
            with multiprocessing.Pool(
                processes=workers,
                initializer=_sharded_substructure_worker_init,
                initargs=(
                    target_shard,
                    target_bits_list,
                    target_words,
                    target_heavy_atoms,
                    target_atom_counts,
                    target_postings,
                    config,
                ),
            ) as local_pool:
                iterator = local_pool.imap_unordered(_process_substructure_query_chunk_sharded_worker, tasks)
                for stats in iterator:
                    collect_result(stats)
    except OSError as exc:
        if getattr(exc, "errno", None) != 12:
            raise
        print(
            "[substructure sharded] 多进程启动失败，回退到串行处理当前part: "
            f"{exc}. workers={workers}, query_count={len(query_shard)}"
        )
        return _process_substructure_query_chunk_sharded(
            query_records=query_shard,
            target_records=target_shard,
            target_bits_list=target_bits_list,
            target_postings=target_postings,
            config=config,
            output_path=part_path,
            query_bits_list=query_bits_list,
            query_words=query_words,
            query_atom_counts=query_atom_counts,
            target_words=target_words,
            target_heavy_atoms=target_heavy_atoms,
            target_atom_counts=target_atom_counts,
        )

    chunk_paths = [stats["output"] for stats in sorted(chunk_results, key=lambda item: item["chunk_id"])]
    _merge_chunk_outputs(part_path, chunk_paths)
    return stats_total


def generate_sharded_substructure_edges(
    query_records,
    target_records,
    output_file,
    config,
    label,
    append=True,
):
    start = time.time()
    target_shard_size = int(getattr(config, "substructure_target_shard_size", 200000) or 200000)
    query_shard_size = int(getattr(config, "substructure_query_shard_size", 50000) or 50000)
    log_interval = int(getattr(config, "substructure_log_interval_chunks", 10) or 10)
    if target_shard_size <= 0 or query_shard_size <= 0:
        raise ValueError("substructure_target_shard_size 和 substructure_query_shard_size 必须大于 0")

    output_dir = os.path.dirname(output_file)
    candidate_cap = int(
        getattr(config, "substructure_candidate_cap_per_shard", 64) or 64
    )
    parts_label = (
        f"{label}_{SUBSTRUCTURE_ALGORITHM_VERSION}"
        f"_fp{config.fingerprint_bits}"
        f"_ts{target_shard_size}"
        f"_qs{query_shard_size}"
        f"_cap{candidate_cap}"
    )
    parts_dir = os.path.join(output_dir, "substructure_parts", _safe_label(parts_label))
    os.makedirs(parts_dir, exist_ok=True)
    total_target_shards = (len(target_records) + target_shard_size - 1) // target_shard_size
    total_query_chunks = (len(query_records) + query_shard_size - 1) // query_shard_size
    total_parts = total_target_shards * total_query_chunks
    workers = _resolve_substructure_workers(config)
    workers = _resolve_safe_substructure_workers(config, workers)
    start_method = multiprocessing.get_start_method(allow_none=True)
    if workers > 1 and start_method not in (None, "fork"):
        print(f"[substructure sharded] 当前多进程启动方式为 {start_method}，回退到串行模式")
        workers = 1
    print(
        "[substructure sharded] 开始: "
        f"label={label}, query_records={len(query_records)}, target_records={len(target_records)}, "
        f"target_shard_size={target_shard_size}, query_shard_size={query_shard_size}, "
        f"target_shards={total_target_shards}, query_chunks={total_query_chunks}, total_parts={total_parts}, "
        f"workers={workers}, query_chunk_size={getattr(config, 'substructure_query_batch_size', 512)}, "
        f"task_cost_limit={getattr(config, 'substructure_task_cost_limit', 32768)}, "
        f"algorithm={SUBSTRUCTURE_ALGORITHM_VERSION}, "
        "candidate_filter=element_counts+numpy_posting_intersection+packed_subset, "
        f"intersection_bits={getattr(config, 'substructure_intersection_bits', 8)}, "
        f"vector_threshold={getattr(config, 'substructure_vector_threshold', 4096)}, "
        f"candidate_cap_per_query_per_shard={getattr(config, 'substructure_candidate_cap_per_shard', 64)}, "
        f"mem={monitor_memory_usage():.1f}MB"
    )

    stats_total = {
        "queries": 0,
        "queries_no_bits": 0,
        "queries_no_candidates": 0,
        "candidate_total": 0,
        "candidate_max": 0,
        "queries_truncated": 0,
        "candidates_truncated": 0,
        "skipped_postings": 0,
        "exact_checks": 0,
        "edges": 0,
    }
    completed_parts = 0
    part_paths = []

    for target_start in range(0, len(target_records), target_shard_size):
        target_end = min(target_start + target_shard_size, len(target_records))
        target_shard = target_records[target_start:target_end]
        target_shard_id = target_start // target_shard_size
        shard_label = f"{label}:target_{target_shard_id + 1}/{total_target_shards}"
        print(
            "[substructure sharded] 构建target分片索引: "
            f"{target_start}-{target_end}/{len(target_records)}, "
            f"mem={monitor_memory_usage():.1f}MB"
        )
        target_bits_list, target_postings, target_words = _build_sharded_pattern_index(
            target_shard, config, shard_label
        )
        target_heavy_atoms = np.fromiter(
            (record["heavy_atoms"] for record in target_shard),
            dtype=np.int32,
            count=len(target_shard),
        )
        target_atom_counts = _build_atom_count_matrix(target_shard)
        print(
            "[substructure sharded] target分片索引完成: "
            f"target_shard={target_shard_id + 1}/{total_target_shards}, "
            f"posting_bits={len(target_postings)}, mem={monitor_memory_usage():.1f}MB"
        )

        pool = None
        if workers > 1:
            try:
                pool = multiprocessing.Pool(
                    processes=workers,
                    initializer=_sharded_substructure_worker_init,
                    initargs=(
                        target_shard,
                        target_bits_list,
                        target_words,
                        target_heavy_atoms,
                        target_atom_counts,
                        target_postings,
                        config,
                    ),
                )
                print(
                    "[substructure sharded] target分片多进程池已启动: "
                    f"target_shard={target_shard_id + 1}/{total_target_shards}, workers={workers}"
                )
            except OSError as exc:
                if getattr(exc, "errno", None) != 12:
                    raise
                print(
                    "[substructure sharded] target分片多进程池启动失败，当前target分片回退串行: "
                    f"{exc}. workers={workers}, mem={monitor_memory_usage():.1f}MB"
                )

        try:
            for query_start in range(0, len(query_records), query_shard_size):
                query_end = min(query_start + query_shard_size, len(query_records))
                query_shard_id = query_start // query_shard_size
                part_name = f"part_t{target_shard_id:06d}_q{query_shard_id:06d}.csv"
                part_path = os.path.join(parts_dir, part_name)
                done_path = part_path + ".done"
                if os.path.exists(done_path) and os.path.exists(part_path):
                    edges = _part_line_count(part_path)
                    stats_total["edges"] += edges
                    completed_parts += 1
                    part_paths.append(part_path)
                    if completed_parts == 1 or completed_parts % log_interval == 0 or completed_parts == total_parts:
                        _log_substructure_progress(completed_parts, total_parts, stats_total, start, {"chunk_id": part_name, "queries": 0, "edges": edges, "exact_checks": 0, "candidate_total": 0, "candidate_max": 0, "skipped_postings": 0, "queries_no_bits": 0, "queries_no_candidates": 0, "queries_truncated": 0, "candidates_truncated": 0})
                    continue

                query_shard = query_records[query_start:query_end]
                query_bits_cache = _query_bits_cache_path(parts_dir, query_shard_id)
                (
                    query_bits_list,
                    query_words,
                    query_atom_counts,
                    cache_hit,
                ) = _load_or_build_query_bits_cache(
                    query_shard,
                    config,
                    query_bits_cache,
                    query_shard_id,
                )
                if completed_parts == 0 or completed_parts % log_interval == 0:
                    print(
                        "[substructure sharded] query_bits缓存: "
                        f"query_shard={query_shard_id + 1}/{total_query_chunks}, "
                        f"cache_hit={cache_hit}, path={query_bits_cache}"
                    )

                part_stats = _process_sharded_part(
                    query_shard=query_shard,
                    query_bits_list=query_bits_list,
                    query_words=query_words,
                    query_atom_counts=query_atom_counts,
                    target_shard=target_shard,
                    target_bits_list=target_bits_list,
                    target_words=target_words,
                    target_heavy_atoms=target_heavy_atoms,
                    target_atom_counts=target_atom_counts,
                    target_postings=target_postings,
                    config=config,
                    part_path=part_path,
                    workers=workers if pool is not None else 1,
                    pool=pool,
                )
                _write_stats_marker(done_path, part_stats)
                shutil.rmtree(part_path + ".chunks", ignore_errors=True)
                _accumulate_substructure_stats(stats_total, part_stats)
                completed_parts += 1
                part_paths.append(part_path)
                if completed_parts == 1 or completed_parts % log_interval == 0 or completed_parts == total_parts:
                    last = dict(part_stats)
                    last["chunk_id"] = part_name
                    _log_substructure_progress(completed_parts, total_parts, stats_total, start, last)
        finally:
            if pool is not None:
                pool.close()
                pool.join()

        del (
            target_bits_list,
            target_postings,
            target_words,
            target_heavy_atoms,
            target_atom_counts,
            target_shard,
        )
        gc.collect()
        print(
            "[substructure sharded] target分片释放完成: "
            f"target_shard={target_shard_id + 1}/{total_target_shards}, mem={monitor_memory_usage():.1f}MB"
        )

    print(
        f"[substructure sharded] 开始原子合并 {len(part_paths)} 个分片结果文件 -> {output_file}, "
        f"append_existing={append}"
    )
    _merge_substructure_parts_atomic(output_file, sorted(part_paths), append_existing=append)
    elapsed = time.time() - start
    print(
        "[substructure sharded] 完成: "
        f"label={label}, edges={stats_total['edges']}, queries={stats_total['queries']}, "
        f"exact_checks={stats_total['exact_checks']}, "
        f"truncated_queries={stats_total['queries_truncated']}, "
        f"truncated_candidates={stats_total['candidates_truncated']}, "
        f"elapsed={elapsed/3600:.2f}h, "
        f"mem={monitor_memory_usage():.1f}MB"
    )
    return {
        "duration_seconds": round(elapsed, 4),
        "counts": {
            "substructure_edges": stats_total["edges"],
            "queries": stats_total["queries"],
            "exact_checks": stats_total["exact_checks"],
            "candidate_total": stats_total["candidate_total"],
            "candidate_max": stats_total["candidate_max"],
            "queries_truncated": stats_total["queries_truncated"],
            "candidates_truncated": stats_total["candidates_truncated"],
            "mode": "sharded",
        },
    }


def generate_substructure_batch(context):
    output_files = context["output_files"]
    config = context["config"]
    mode = _resolve_substructure_index_mode(config)

    if mode == "indexed":
        from .substructure_indexed import generate_indexed_substructure_edges

        molecule_csv = context.get("molecule_csv")
        if not molecule_csv:
            raise ValueError("indexed 子结构模式需要 molecule_csv")
        return generate_indexed_substructure_edges(
            molecule_csv_files=[molecule_csv],
            output_file=output_files["substructure_edges"],
            output_dir=context["output_dir"],
            config=config,
            append_existing=False,
            cross_only=False,
        )

    records = context["records"]

    start = time.time()
    if mode == "sharded":
        print(
            "[substructure] 使用分片倒排索引模式，避免构建全量内存索引: "
            f"records={len(records)}, heavy_atom_limit=none, "
            f"fingerprint_bits={config.fingerprint_bits}, algorithm={SUBSTRUCTURE_ALGORITHM_VERSION}, "
            "candidate_filter=element_counts+numpy_posting_intersection+packed_subset, "
            f"candidate_cap_per_shard={getattr(config, 'substructure_candidate_cap_per_shard', 64)}"
        )
        return generate_sharded_substructure_edges(
            query_records=records,
            target_records=records,
            output_file=output_files["substructure_edges"],
            config=config,
            label="batch",
            append=False,
        )

    print(
        "[substructure] 开始生成子结构关系: "
        f"records={len(records)}, heavy_atom_limit=none, "
        f"fingerprint_bits={config.fingerprint_bits}, algorithm={SUBSTRUCTURE_ALGORITHM_VERSION}, "
        "candidate_filter=element_counts+rarest_posting+complete_pattern_subset, "
        f"candidate_cap_per_shard={getattr(config, 'substructure_candidate_cap_per_shard', 64)}"
    )

    pattern_postings = defaultdict(list)
    pattern_bits_list = []
    print("[substructure] 开始构建 PatternFingerprint 倒排索引")
    for idx, rec in enumerate(tqdm(records, desc="构建子结构倒排索引")):
        bits = _pattern_bits(rec, config.fingerprint_bits)
        pattern_bits_list.append(bits)
        for bit in bits:
            pattern_postings[bit].append(idx)
        if idx > 0 and idx % 500000 == 0:
            print(
                f"[substructure] 倒排索引进度: {idx}/{len(records)}, "
                f"posting_bits={len(pattern_postings)}, mem={monitor_memory_usage():.1f}MB"
            )

    query_indices = _resolve_query_indices(records)
    chunk_size = int(getattr(config, "substructure_query_batch_size", 512) or 512)
    chunks = list(_iter_chunks(query_indices, chunk_size))
    workers = _resolve_substructure_workers(config)
    workers = _resolve_safe_substructure_workers(config, workers)
    log_interval = int(getattr(config, "substructure_log_interval_chunks", 10) or 10)
    print(
        "[substructure] 倒排索引完成: "
        f"query_count={len(query_indices)}, chunks={len(chunks)}, chunk_size={chunk_size}, "
        f"workers={workers}, posting_bits={len(pattern_postings)}, mem={monitor_memory_usage():.1f}MB"
    )

    stats_total = {
        "queries": 0,
        "queries_no_bits": 0,
        "queries_no_candidates": 0,
        "candidate_total": 0,
        "candidate_max": 0,
        "queries_truncated": 0,
        "candidates_truncated": 0,
        "skipped_postings": 0,
        "exact_checks": 0,
        "edges": 0,
    }
    part_paths = []

    temp_root = os.path.dirname(output_files["substructure_edges"])
    with tempfile.TemporaryDirectory(prefix="substructure_parts_", dir=temp_root) as temp_dir:
        tasks = [(chunk_id, chunk, temp_dir) for chunk_id, chunk in enumerate(chunks)]
        if workers > 1:
            start_method = multiprocessing.get_start_method(allow_none=True)
            if start_method not in (None, "fork"):
                print(f"[substructure] 当前多进程启动方式为 {start_method}，回退到串行模式")
                workers = 1

        if workers > 1:
            try:
                with multiprocessing.Pool(
                    processes=workers,
                    initializer=_substructure_worker_init,
                    initargs=(records, pattern_bits_list, pattern_postings, config),
                ) as pool:
                    iterator = pool.imap_unordered(_process_substructure_chunk, tasks)
                    for done_chunks, stats in enumerate(tqdm(iterator, total=len(tasks), desc=f"生成子结构关系(多进程x{workers})"), start=1):
                        part_paths.append(stats["output"])
                        _accumulate_substructure_stats(stats_total, stats)
                        if done_chunks == 1 or done_chunks % log_interval == 0 or done_chunks == len(tasks):
                            _log_substructure_progress(done_chunks, len(tasks), stats_total, start, stats)
            except OSError as exc:
                if getattr(exc, "errno", None) != 12:
                    raise
                print(
                    "[substructure] 多进程启动失败，自动回退到串行继续执行: "
                    f"{exc}. 这通常是倒排索引占用内存过高后 fork 子进程失败。"
                )
                _run_substructure_tasks_serial(
                    tasks,
                    records,
                    pattern_bits_list,
                    pattern_postings,
                    config,
                    stats_total,
                    part_paths,
                    start,
                    log_interval,
                )
        else:
            _run_substructure_tasks_serial(
                tasks,
                records,
                pattern_bits_list,
                pattern_postings,
                config,
                stats_total,
                part_paths,
                start,
                log_interval,
            )

        print(f"[substructure] 开始原子合并 {len(part_paths)} 个临时结果文件")
        _merge_substructure_parts_atomic(
            output_files["substructure_edges"],
            sorted(part_paths),
            append_existing=False,
        )

    elapsed = time.time() - start
    print(
        "[substructure] 完成: "
        f"edges={stats_total['edges']}, queries={stats_total['queries']}, "
        f"exact_checks={stats_total['exact_checks']}, elapsed={elapsed/3600:.2f}h, "
        f"mem={monitor_memory_usage():.1f}MB"
    )
    gc.collect()
    return {
        "duration_seconds": round(elapsed, 4),
        "counts": {
            "substructure_edges": stats_total["edges"],
            "queries": stats_total["queries"],
            "exact_checks": stats_total["exact_checks"],
            "candidate_total": stats_total["candidate_total"],
            "candidate_max": stats_total["candidate_max"],
            "queries_truncated": stats_total["queries_truncated"],
            "candidates_truncated": stats_total["candidates_truncated"],
        },
    }


def generate_substructure_incremental(context):
    existing_records = context["existing_records"]
    new_record = context["new_record"]
    output_files = context["output_files"]
    config = context["config"]

    start = time.time()
    substructure_edges = 0
    exact_checks = 0
    new_bits = _pattern_bits(new_record, config.fingerprint_bits)
    existing_bits = [_pattern_bits(rec, config.fingerprint_bits) for rec in existing_records]

    print(
        "[substructure incremental] 开始: "
        f"existing={len(existing_records)}, new_id={new_record['mol_id']}, "
        f"new_heavy_atoms={new_record['heavy_atoms']}, heavy_atom_limit=none, "
        f"algorithm={SUBSTRUCTURE_ALGORITHM_VERSION}, "
        f"candidate_cap_per_shard={getattr(config, 'substructure_candidate_cap_per_shard', 64)}"
    )

    with open(output_files["substructure_edges"], "a") as edge_f:
        if new_record.get("heavy_atoms", 0) > 0:
            candidates = [
                rec
                for rec, bits in zip(existing_records, existing_bits)
                if rec["heavy_atoms"] > new_record["heavy_atoms"]
                and (not new_bits or new_bits.issubset(bits))
            ]
            print(f"[substructure incremental] 新分子作为query候选: {len(candidates)}")
            for target in candidates:
                exact_checks += 1
                if target["mol"].HasSubstructMatch(new_record["mol"]):
                    match = target["mol"].GetSubstructMatch(new_record["mol"])
                    edge_f.write(f"{new_record['mol_id']},{target['mol_id']},{len(match)},{new_record['heavy_atoms']}\n")
                    substructure_edges += 1

        reverse_candidates = 0
        for rec, bits in zip(existing_records, existing_bits):
            if rec["heavy_atoms"] >= new_record["heavy_atoms"]:
                continue
            if bits and not bits.issubset(new_bits):
                continue
            reverse_candidates += 1
            exact_checks += 1
            if new_record["mol"].HasSubstructMatch(rec["mol"]):
                match = new_record["mol"].GetSubstructMatch(rec["mol"])
                edge_f.write(f"{rec['mol_id']},{new_record['mol_id']},{len(match)},{rec['heavy_atoms']}\n")
                substructure_edges += 1

    elapsed = time.time() - start
    print(
        "[substructure incremental] 完成: "
        f"edges={substructure_edges}, reverse_candidates={reverse_candidates}, "
        f"exact_checks={exact_checks}, elapsed={elapsed:.2f}s, mem={monitor_memory_usage():.1f}MB"
    )
    return {
        "duration_seconds": round(elapsed, 4),
        "counts": {"substructure_edges": substructure_edges, "exact_checks": exact_checks},
    }
