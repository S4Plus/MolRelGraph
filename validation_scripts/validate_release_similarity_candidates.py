#!/usr/bin/env python3
"""Validate the candidate retrieval used to create the released 2D edges."""

from __future__ import annotations

import argparse
import random
import csv
from pathlib import Path

import faiss
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdMolDescriptors


def parse_csv_prefix(line: bytes, fields_needed: int) -> list[str]:
    fields: list[bytes] = []
    current = bytearray()
    quoted = False
    index = 0
    while index < len(line):
        value = line[index]
        if value == 34:
            if quoted and index + 1 < len(line) and line[index + 1] == 34:
                current.append(34)
                index += 2
                continue
            quoted = not quoted
        elif value == 44 and not quoted:
            fields.append(bytes(current))
            current.clear()
            if len(fields) >= fields_needed:
                break
        else:
            current.append(value)
        index += 1
    if len(fields) < fields_needed:
        fields.append(bytes(current).rstrip(b"\r\n"))
    return [
        value.decode("utf-8", errors="replace")
        for value in fields[:fields_needed]
    ]


def reservoir_smiles(path: Path, size: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    sample: list[str] = []
    with path.open("rb") as handle:
        header = parse_csv_prefix(handle.readline(), 5)
        smiles_index = [name.lstrip("\ufeff") for name in header].index("SMILES")
        for seen, line in enumerate(handle, start=1):
            values = parse_csv_prefix(line, 5)
            if len(values) <= smiles_index:
                continue
            smiles = values[smiles_index]
            if len(sample) < size:
                sample.append(smiles)
                continue
            position = rng.randrange(seen)
            if position < size:
                sample[position] = smiles
    return sample


def prepare_fingerprints(smiles_values: list[str]) -> tuple[list, np.ndarray]:
    fingerprints = []
    vectors = []
    for smiles in smiles_values:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            continue
        fingerprint = rdMolDescriptors.GetMorganFingerprintAsBitVect(
            molecule, 2, nBits=2048
        )
        vector = np.zeros(2048, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fingerprint, vector)
        norm = float(np.linalg.norm(vector))
        if norm == 0:
            continue
        fingerprints.append(fingerprint)
        vectors.append(vector / norm)
    return fingerprints, np.asarray(vectors, dtype=np.float32)


def evaluate(
    fingerprints: list,
    vectors: np.ndarray,
    query_count: int,
    top_k: int,
    threshold: float,
    seed: int,
) -> list[dict[str, object]]:
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    rng = np.random.default_rng(seed)
    query_ids = rng.choice(
        len(vectors), size=min(query_count, len(vectors)), replace=False
    )
    _, candidate_ids = index.search(vectors[query_ids], top_k + 1)

    recalls = []
    tie_aware_recalls = []
    score_ratios = []
    threshold_recalls = []
    threshold_precisions = []
    threshold_positive_counts = []

    for query_id, candidate_row in zip(query_ids, candidate_ids):
        exact_scores = np.asarray(
            DataStructs.BulkTanimotoSimilarity(
                fingerprints[int(query_id)], fingerprints
            ),
            dtype=np.float32,
        )
        exact_scores[int(query_id)] = -1.0
        candidates = [
            int(value)
            for value in candidate_row
            if value >= 0 and int(value) != int(query_id)
        ][:top_k]
        candidate_set = set(candidates)

        exact_top = np.argpartition(exact_scores, -top_k)[-top_k:]
        exact_top_set = set(int(value) for value in exact_top)
        recalls.append(len(exact_top_set & candidate_set) / top_k)

        cutoff = float(np.partition(exact_scores, -top_k)[-top_k])
        tie_aware_recalls.append(
            sum(exact_scores[value] >= cutoff for value in candidate_set) / top_k
        )

        exact_mean = float(np.mean(exact_scores[exact_top]))
        candidate_mean = float(np.mean([exact_scores[value] for value in candidates]))
        score_ratios.append(candidate_mean / exact_mean if exact_mean > 0 else 1.0)

        threshold_exact = {
            int(value)
            for value in np.flatnonzero(exact_scores >= threshold)
        }
        threshold_candidates = {
            value for value in candidate_set if exact_scores[value] >= threshold
        }
        if threshold_exact:
            threshold_recalls.append(
                len(threshold_candidates & threshold_exact) / len(threshold_exact)
            )
            threshold_precisions.append(
                len(threshold_candidates) / max(len(candidate_set), 1)
            )
            threshold_positive_counts.append(len(threshold_exact))

    common = {
        "candidate_method": "FAISS IndexFlatIP on L2-normalized 2048-bit Morgan vectors",
        "corpus_size": len(vectors),
        "query_count": len(query_ids),
        "top_k": top_k,
        "threshold": threshold,
        "seed": seed,
        "notes": (
            "Fixed reservoir subset; exhaustive Morgan-Tanimoto scores within "
            "the subset are the reference. This reproduces the candidate method "
            "used for the released similarity.csv rather than a later "
            "development implementation."
        ),
    }
    summaries = [
        ("mean_recall_at_k", recalls),
        ("median_recall_at_k", recalls, np.median),
        ("minimum_recall_at_k", recalls, np.min),
        ("tie_aware_mean_recall_at_k", tie_aware_recalls),
        ("mean_candidate_to_exact_score_ratio", score_ratios),
        ("mean_threshold_recall", threshold_recalls),
        ("median_threshold_recall", threshold_recalls, np.median),
        ("mean_threshold_candidate_precision", threshold_precisions),
        ("mean_exact_threshold_neighbours", threshold_positive_counts),
    ]
    rows = []
    for item in summaries:
        name, values = item[0], item[1]
        reducer = item[2] if len(item) == 3 else np.mean
        rows.append(
            {
                "check_name": name,
                "value": float(reducer(values)) if values else "",
                "eligible_query_count": len(values),
                **common,
            }
        )
    return rows


def evaluate_packed(
    packed: np.ndarray,
    bit_counts: np.ndarray,
    query_count: int,
    top_k: int,
    threshold: float,
    seed: int,
) -> list[dict[str, object]]:
    vectors = np.unpackbits(packed, axis=1).astype(np.float32)
    vectors /= np.maximum(np.sqrt(bit_counts.astype(np.float32))[:, None], 1.0)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    rng = np.random.default_rng(seed)
    query_ids = rng.choice(
        len(vectors), size=min(query_count, len(vectors)), replace=False
    )
    _, candidate_ids = index.search(vectors[query_ids], top_k + 1)
    popcount = np.asarray([int(value).bit_count() for value in range(256)], dtype=np.uint8)

    recalls = []
    tie_aware_recalls = []
    score_ratios = []
    threshold_recalls = []
    threshold_precisions = []
    threshold_positive_counts = []
    for query_id, candidate_row in zip(query_ids, candidate_ids):
        intersection = popcount[
            np.bitwise_and(packed, packed[int(query_id)])
        ].sum(axis=1, dtype=np.uint16)
        union = (
            bit_counts.astype(np.uint32)
            + int(bit_counts[int(query_id)])
            - intersection.astype(np.uint32)
        )
        exact_scores = np.divide(
            intersection,
            union,
            out=np.zeros(len(packed), dtype=np.float32),
            where=union > 0,
        )
        exact_scores[int(query_id)] = -1.0
        candidates = [
            int(value)
            for value in candidate_row
            if value >= 0 and int(value) != int(query_id)
        ][:top_k]
        candidate_set = set(candidates)
        exact_top = np.argpartition(exact_scores, -top_k)[-top_k:]
        exact_top_set = set(int(value) for value in exact_top)
        recalls.append(len(exact_top_set & candidate_set) / top_k)
        cutoff = float(np.partition(exact_scores, -top_k)[-top_k])
        tie_aware_recalls.append(
            sum(exact_scores[value] >= cutoff for value in candidate_set) / top_k
        )
        exact_mean = float(np.mean(exact_scores[exact_top]))
        candidate_mean = float(np.mean([exact_scores[value] for value in candidates]))
        score_ratios.append(candidate_mean / exact_mean if exact_mean > 0 else 1.0)
        threshold_exact = {
            int(value)
            for value in np.flatnonzero(exact_scores >= threshold)
        }
        threshold_candidates = {
            value for value in candidate_set if exact_scores[value] >= threshold
        }
        if threshold_exact:
            threshold_recalls.append(
                len(threshold_candidates & threshold_exact) / len(threshold_exact)
            )
            threshold_precisions.append(
                len(threshold_candidates) / max(len(candidate_set), 1)
            )
            threshold_positive_counts.append(len(threshold_exact))

    common = {
        "candidate_method": "FAISS IndexFlatIP on L2-normalized 2048-bit Morgan vectors",
        "corpus_size": len(vectors),
        "query_count": len(query_ids),
        "top_k": top_k,
        "threshold": threshold,
        "seed": seed,
        "notes": (
            "Fixed sample from the packed Morgan fingerprints persisted by the "
            "release run; exhaustive Tanimoto scores within the sample are the "
            "reference. This reproduces the released Flat-FAISS candidate method."
        ),
    }
    summaries = [
        ("mean_recall_at_k", recalls),
        ("median_recall_at_k", recalls, np.median),
        ("minimum_recall_at_k", recalls, np.min),
        ("tie_aware_mean_recall_at_k", tie_aware_recalls),
        ("mean_candidate_to_exact_score_ratio", score_ratios),
        ("mean_threshold_recall", threshold_recalls),
        ("median_threshold_recall", threshold_recalls, np.median),
        ("mean_threshold_candidate_precision", threshold_precisions),
        ("mean_exact_threshold_neighbours", threshold_positive_counts),
    ]
    rows = []
    for item in summaries:
        name, values = item[0], item[1]
        reducer = item[2] if len(item) == 3 else np.mean
        rows.append(
            {
                "check_name": name,
                "value": float(reducer(values)) if values else "",
                "eligible_query_count": len(values),
                **common,
            }
        )
    return rows


def main() -> int:
    RDLogger.DisableLog("rdApp.*")
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--index-dir")
    parser.add_argument("--output", required=True)
    parser.add_argument("--corpus-size", type=int, default=20000)
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--top-k", type=int, default=48)
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=20260711)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if args.index_dir:
        index_dir = Path(args.index_dir)
        counts_all = np.memmap(
            index_dir / "similarity_2d_counts.bin", dtype=np.uint16, mode="r"
        )
        packed_all = np.memmap(
            index_dir / "similarity_2d_packed.bin",
            dtype=np.uint8,
            mode="r",
            shape=(len(counts_all), 256),
        )
        rng = np.random.default_rng(args.seed)
        selected = np.sort(
            rng.choice(
                len(counts_all),
                size=min(args.corpus_size, len(counts_all)),
                replace=False,
            )
        )
        rows = evaluate_packed(
            np.asarray(packed_all[selected]),
            np.asarray(counts_all[selected]),
            args.queries,
            args.top_k,
            args.threshold,
            args.seed,
        )
    else:
        smiles_values = reservoir_smiles(
            data_dir / "molecule.csv", args.corpus_size, args.seed
        )
        fingerprints, vectors = prepare_fingerprints(smiles_values)
        rows = evaluate(
            fingerprints,
            vectors,
            args.queries,
            args.top_k,
            args.threshold,
            args.seed,
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
