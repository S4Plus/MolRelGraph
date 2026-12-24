#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import time

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdSubstructLibrary

from product.relationship_produce.edge_generators.substructure_indexed import (
    BYTE_POPCOUNT,
    _load_store,
    _store_paths,
)


HEAVY_ATOM_BINS = ((1, 10), (11, 15), (16, 20), (21, 25), (26, 10**9))


def _arguments():
    parser = argparse.ArgumentParser(
        description="在可管理语料上穷举验证有界子结构关系的召回率"
    )
    parser.add_argument("--molecule-csv", required=True)
    parser.add_argument("--substructure-csv", required=True)
    parser.add_argument("--index-output-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sample-per-bin", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260711)
    parser.add_argument("--workers", type=int, default=16)
    return parser.parse_args()


def _mean(rows, key):
    return statistics.mean(row[key] for row in rows) if rows else None


def main():
    args = _arguments()
    RDLogger.DisableLog("rdApp.warning")
    frame = pd.read_csv(
        args.molecule_csv,
        usecols=["id:ID(molecule)", "SMILES"],
        dtype={"id:ID(molecule)": str, "SMILES": str},
    )
    molecule_ids = []
    molecules = []
    heavy_atoms = []
    for molecule_id, smiles in frame.itertuples(index=False, name=None):
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if mol is None:
            continue
        molecule_ids.append(str(molecule_id))
        molecules.append(mol)
        heavy_atoms.append(mol.GetNumHeavyAtoms())
    id_to_index = {molecule_id: idx for idx, molecule_id in enumerate(molecule_ids)}

    released = {}
    with open(args.substructure_csv, "r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            released.setdefault(row[":START_ID(molecule)"], set()).add(
                row[":END_ID(molecule)"]
            )

    with open(
        _store_paths(args.index_output_dir)["manifest"], "r", encoding="utf-8"
    ) as handle:
        manifest = json.load(handle)
    store = _load_store(
        _store_paths(args.index_output_dir),
        [args.molecule_csv],
        int(manifest["fingerprint_bits"]),
        int(manifest["heavy_bucket_max"]),
    )
    if store is None:
        raise RuntimeError("无法加载与 molecule.csv 对应的独立子结构索引")

    rng = random.Random(args.seed)
    query_indices = []
    for lower, upper in HEAVY_ATOM_BINS:
        pool = [
            idx for idx, count in enumerate(heavy_atoms) if lower <= count <= upper
        ]
        query_indices.extend(rng.sample(pool, min(args.sample_per_bin, len(pool))))

    library = rdSubstructLibrary.SubstructLibrary(
        rdSubstructLibrary.CachedTrustedSmilesMolHolder(),
        rdSubstructLibrary.PatternHolder(),
    )
    for mol in molecules:
        library.AddMol(mol)

    started = time.time()
    query_rows = []
    for completed, query_index in enumerate(query_indices, start=1):
        matches = library.GetMatches(
            molecules[query_index],
            recursionPossible=True,
            useChirality=False,
            useQueryQueryMatches=False,
            numThreads=args.workers,
            maxResults=len(molecules),
        )
        truth_indices = np.asarray(
            [idx for idx in matches if heavy_atoms[idx] > heavy_atoms[query_index]],
            dtype=np.uint32,
        )
        truth = {molecule_ids[int(idx)] for idx in truth_indices}
        query_id = molecule_ids[query_index]
        observed = released.get(query_id, set())

        if len(truth_indices):
            query_words = np.asarray(store["words"][query_index])
            query_elements = np.asarray(store["elements"][query_index])
            heavy_delta = (
                store["heavy"][truth_indices].astype(np.int32)
                - heavy_atoms[query_index]
            )
            element_surplus = np.sum(
                store["elements"][truth_indices].astype(np.int32)
                - query_elements.astype(np.int32),
                axis=1,
            )
            ring_delta = np.abs(
                store["rings"][truth_indices].astype(np.int32)
                - int(store["rings"][query_index])
            )
            extra_bits = BYTE_POPCOUNT[
                np.bitwise_xor(store["words"][truth_indices], query_words).view(
                    np.uint8
                )
            ].sum(axis=1)
            order = np.lexsort(
                (truth_indices, extra_bits, ring_delta, element_surplus, heavy_delta)
            )
            ranked_truth = {
                molecule_ids[int(idx)] for idx in truth_indices[order[:64]]
            }
        else:
            ranked_truth = set()

        query_rows.append(
            {
                "id": query_id,
                "heavy_atoms": heavy_atoms[query_index],
                "truth_edges": len(truth),
                "released_edges": len(observed),
                "found_truth": len(observed & truth),
                "truth_top64": len(ranked_truth),
                "found_top64": len(observed & ranked_truth),
                "all_recall": len(observed & truth) / len(truth) if truth else None,
                "top64_recall": (
                    len(observed & ranked_truth) / len(ranked_truth)
                    if ranked_truth
                    else None
                ),
            }
        )
        if completed % 100 == 0:
            print(
                f"[substructure recall] {completed}/{len(query_indices)}, "
                f"elapsed={time.time() - started:.2f}s"
            )

    positive = [row for row in query_rows if row["truth_edges"]]
    summary = {
        "queries": len(query_rows),
        "queries_with_truth": len(positive),
        "macro_all_positive_recall": _mean(positive, "all_recall"),
        "micro_all_positive_recall": (
            sum(row["found_truth"] for row in positive)
            / sum(row["truth_edges"] for row in positive)
            if positive
            else None
        ),
        "macro_ranked_top64_recall": _mean(positive, "top64_recall"),
        "micro_ranked_top64_recall": (
            sum(row["found_top64"] for row in positive)
            / sum(row["truth_top64"] for row in positive)
            if positive
            else None
        ),
        "minimum_ranked_top64_recall": (
            min(row["top64_recall"] for row in positive) if positive else None
        ),
        "elapsed_seconds": time.time() - started,
        "bins": {},
    }
    for lower, upper in HEAVY_ATOM_BINS:
        rows = [
            row
            for row in positive
            if lower <= row["heavy_atoms"] <= upper
        ]
        summary["bins"][f"{lower}-{upper}"] = {
            "positive_queries": len(rows),
            "mean_truth_edges": _mean(rows, "truth_edges"),
            "macro_all_recall": _mean(rows, "all_recall"),
            "macro_top64_recall": _mean(rows, "top64_recall"),
        }

    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(
            {"summary": summary, "queries": query_rows},
            handle,
            ensure_ascii=False,
            indent=2,
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
