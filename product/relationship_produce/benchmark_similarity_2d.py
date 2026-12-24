from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import faiss
import numpy as np

from .edge_generators.similarity_2d import BITCOUNT_LUT, _simhash_projection


def _simhash_queries(packed: np.ndarray, bits: int, dim: int, seed: int) -> np.ndarray:
    projection = _simhash_projection(bits, dim, seed)
    vectors = np.empty((len(packed), dim), dtype=np.float32)
    for row_index, row in enumerate(packed):
        active = np.flatnonzero(np.unpackbits(row, bitorder="little")[:bits])
        vector = projection[active].sum(axis=0, dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        vectors[row_index] = vector / max(norm, 1e-12)
    return vectors


def _exact_topk(packed, counts, query_index: int, top_k: int, block_size: int):
    query_row = np.asarray(packed[query_index], dtype=np.uint8)
    query_count = int(counts[query_index])
    best_ids = np.empty(0, dtype=np.int64)
    best_scores = np.empty(0, dtype=np.float32)
    for start in range(0, len(packed), block_size):
        end = min(start + block_size, len(packed))
        rows = np.asarray(packed[start:end], dtype=np.uint8)
        intersections = BITCOUNT_LUT[np.bitwise_and(rows, query_row)].sum(axis=1, dtype=np.uint32)
        unions = query_count + np.asarray(counts[start:end], dtype=np.uint32) - intersections
        scores = np.divide(
            intersections,
            unions,
            out=np.zeros(end - start, dtype=np.float32),
            where=unions > 0,
        )
        if start <= query_index < end:
            scores[query_index - start] = -1.0
        local_count = min(top_k, len(scores))
        local_ids = np.argpartition(scores, -local_count)[-local_count:]
        merged_ids = np.concatenate((best_ids, local_ids.astype(np.int64) + start))
        merged_scores = np.concatenate((best_scores, scores[local_ids]))
        keep_count = min(top_k, len(merged_scores))
        keep = np.argpartition(merged_scores, -keep_count)[-keep_count:]
        best_ids, best_scores = merged_ids[keep], merged_scores[keep]
    order = np.argsort(best_scores)[::-1]
    return best_ids[order], best_scores[order]


def _candidate_exact_scores(packed, counts, query_index: int, candidate_ids: list[int]):
    rows = np.asarray(packed[candidate_ids], dtype=np.uint8)
    intersections = BITCOUNT_LUT[np.bitwise_and(rows, packed[query_index])].sum(axis=1, dtype=np.uint32)
    unions = int(counts[query_index]) + np.asarray(counts[candidate_ids], dtype=np.uint32) - intersections
    scores = np.divide(intersections, unions, out=np.zeros(len(candidate_ids), dtype=np.float32), where=unions > 0)
    return scores


def _parse_ints(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark 2D ANN candidate-pool and exact-reranking work points")
    parser.add_argument("--output-dir", required=True, help="Directory containing indexes/similarity_2d_*")
    parser.add_argument("--output", required=True)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--final-k", type=int, default=48)
    parser.add_argument("--candidate-pools", default="96,192,256,512")
    parser.add_argument("--nprobes", default="32,64,128")
    parser.add_argument("--block-size", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=20260711)
    args = parser.parse_args()

    index_dir = Path(args.output_dir) / "indexes"
    metadata = json.loads((index_dir / "similarity_2d.faiss.meta.json").read_text(encoding="utf-8"))
    total = int(metadata["total"])
    bits = int(metadata["fingerprint_bits"])
    packed = np.memmap(
        index_dir / "similarity_2d_packed.bin", mode="r", dtype=np.uint8, shape=(total, bits // 8)
    )
    counts = np.memmap(index_dir / "similarity_2d_counts.bin", mode="r", dtype=np.uint16, shape=(total,))
    index = faiss.read_index(str(index_dir / "similarity_2d.faiss.index"))
    rng = np.random.default_rng(args.seed)
    query_ids = rng.choice(total, size=min(args.queries, total), replace=False)
    query_vectors = _simhash_queries(
        np.asarray(packed[query_ids]), bits, int(metadata["ann_dim"]), int(metadata["simhash_seed"])
    )

    exact_references = []
    reference_start = time.time()
    for number, query_id in enumerate(query_ids, start=1):
        exact_references.append(_exact_topk(packed, counts, int(query_id), args.final_k, args.block_size))
        if number % 10 == 0 or number == len(query_ids):
            print(f"[2d_benchmark] exact reference {number}/{len(query_ids)}", flush=True)
    reference_seconds = time.time() - reference_start

    rows = []
    for nprobe in _parse_ints(args.nprobes):
        if hasattr(index, "nprobe"):
            index.nprobe = min(nprobe, int(metadata["ivf_nlist"]))
        for candidate_pool in _parse_ints(args.candidate_pools):
            search_start = time.time()
            _, neighbors = index.search(query_vectors, min(candidate_pool + 1, total))
            search_seconds = time.time() - search_start
            recalls = []
            tie_recalls = []
            score_ratios = []
            high_similarity_recalls = []
            rerank_start = time.time()
            for query_id, candidate_row, (exact_ids, exact_scores) in zip(
                query_ids, neighbors, exact_references
            ):
                candidates = []
                seen = set()
                for raw_id in candidate_row:
                    candidate_id = int(raw_id)
                    if candidate_id < 0 or candidate_id == int(query_id) or candidate_id in seen:
                        continue
                    seen.add(candidate_id)
                    candidates.append(candidate_id)
                    if len(candidates) >= candidate_pool:
                        break
                candidate_scores = _candidate_exact_scores(packed, counts, int(query_id), candidates)
                order = np.argsort(candidate_scores)[::-1][: args.final_k]
                final_ids = np.asarray(candidates, dtype=np.int64)[order]
                final_scores = candidate_scores[order]
                exact_set = set(int(value) for value in exact_ids)
                recalls.append(len(exact_set.intersection(final_ids.tolist())) / args.final_k)
                cutoff = float(exact_scores[-1])
                tie_recalls.append(float(np.count_nonzero(final_scores >= cutoff)) / args.final_k)
                score_ratios.append(float(np.mean(final_scores)) / max(float(np.mean(exact_scores)), 1e-12))
                high_exact = {int(value) for value, score in zip(exact_ids, exact_scores) if float(score) >= 0.8}
                if high_exact:
                    high_similarity_recalls.append(len(high_exact.intersection(final_ids.tolist())) / len(high_exact))
            rerank_seconds = time.time() - rerank_start
            rows.append(
                {
                    "query_count": len(query_ids),
                    "corpus_size": total,
                    "ann_dim": int(metadata["ann_dim"]),
                    "nlist": int(metadata["ivf_nlist"]),
                    "nprobe": nprobe,
                    "candidate_pool_size": candidate_pool,
                    "final_top_k": args.final_k,
                    "mean_recall_at_k": float(np.mean(recalls)),
                    "median_recall_at_k": float(np.median(recalls)),
                    "minimum_recall_at_k": float(np.min(recalls)),
                    "tie_aware_mean_recall_at_k": float(np.mean(tie_recalls)),
                    "mean_score_ratio": float(np.mean(score_ratios)),
                    "mean_recall_tanimoto_ge_0_8": (
                        float(np.mean(high_similarity_recalls)) if high_similarity_recalls else ""
                    ),
                    "reference_seconds": reference_seconds,
                    "ann_search_seconds": search_seconds,
                    "exact_rerank_seconds": rerank_seconds,
                    "seed": args.seed,
                }
            )
            print(
                f"[2d_benchmark] nprobe={nprobe}, pool={candidate_pool}, "
                f"recall={rows[-1]['mean_recall_at_k']:.4f}, "
                f"high_sim_recall={rows[-1]['mean_recall_tanimoto_ge_0_8']}",
                flush=True,
            )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
