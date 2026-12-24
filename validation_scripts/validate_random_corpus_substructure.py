#!/usr/bin/env python3
"""Repeat containment retrieval validation on a full-release random corpus."""
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import random
import time

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdSubstructLibrary

from product.relationship_produce.edge_generators import substructure_indexed as algorithm

CONTEXT = {}
BINS = [(1, 10), (11, 15), (16, 20), (21, 25), (26, 65535)]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def query_worker(index, result_queue):
    c = CONTEXT
    store = c['store']
    try:
        query = c['mols'][index]
        truth = np.array([i for i in c['library'].GetMatches(query, useChirality=False,
                         numThreads=1, maxResults=store['total'])
                          if store['heavy'][i] > store['heavy'][index]], dtype=np.uint32)
        ranked = truth
        if len(truth):
            words = store['words'][index]
            surplus = (store['elements'][truth].astype(np.int32)-store['elements'][index]).sum(axis=1)
            extra = algorithm.BYTE_POPCOUNT[np.bitwise_xor(store['words'][truth], words).view(np.uint8)].sum(axis=1)
            order = np.lexsort((truth, extra,
                               np.abs(store['rings'][truth].astype(np.int32)-int(store['rings'][index])),
                               surplus, store['heavy'][truth].astype(np.int32)-int(store['heavy'][index])))
            ranked = truth[order[:64]]
        algorithm._worker_init(c['spec'], c['settings'])
        part = c['output'] / 'parts' / f'{index}.csv'
        stats = algorithm._process_query_part((index, index+1, str(part), str(part.with_suffix('.json'))))
        with part.open() as handle:
            observed = {row[1] for row in csv.reader(handle)}
        truth_ids = {c['ids'][int(i)] for i in truth}
        ranked_ids = {c['ids'][int(i)] for i in ranked}
        found = len(observed & truth_ids)
        found_top = len(observed & ranked_ids)
        result_queue.put(dict(index=index, id=c['ids'][index], status='complete', heavy_atoms=int(store['heavy'][index]),
                              truth_edges=len(truth), released_edges=len(observed), found_truth=found,
                              truth_top64=len(ranked), found_top64=found_top,
                              all_recall=found/len(truth) if len(truth) else None,
                              top64_recall=found_top/len(ranked) if len(ranked) else None,
                              observed_outside_truth=len(observed-truth_ids), stats=stats))
    except Exception as error:
        result_queue.put(dict(index=index, id=c['ids'][index], status='error', reason=repr(error)))


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--full-index', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--corpus-size', type=int, default=200000)
    p.add_argument('--per-bin', type=int, default=100)
    p.add_argument('--seed', type=int, default=20260913)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--query-timeout', type=float, default=90)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'parts').mkdir(exist_ok=True)
    RDLogger.DisableLog('rdApp.warning')
    manifest = json.loads((args.full_index / 'manifest.json').read_text())
    full_n = manifest['total']
    selected = np.sort(np.random.default_rng(args.seed).choice(full_n, args.corpus_size, replace=False))
    arrays = {}
    for name in ['id', 'smiles']:
        arrays[name+'_offsets'] = np.fromfile(args.full_index / (name+'_offsets.bin'), dtype=np.uint64)
        arrays[name+'_data'] = np.memmap(args.full_index / (name+'_data.bin'), dtype=np.uint8, mode='r')

    def decode(name, i):
        a, b = arrays[name+'_offsets'][i:i+2]
        return bytes(arrays[name+'_data'][int(a):int(b)]).decode()

    corpus = args.output / 'molecules.csv'
    with corpus.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['id:ID(molecule)', 'SMILES'])
        writer.writerows((decode('id', int(i)), decode('smiles', int(i))) for i in selected)
    np.save(args.output / 'full_index_row_positions.npy', selected)
    print(f'Corpus sampled across all {full_n:,} eligible rows: {len(selected):,}', flush=True)
    started = time.time()
    store = algorithm.prepare_indexed_substructure_store([str(corpus)], str(args.output))
    mols, ids = [], []
    library = rdSubstructLibrary.SubstructLibrary(rdSubstructLibrary.CachedMolHolder(), rdSubstructLibrary.PatternHolder())
    with corpus.open() as handle:
        for row in csv.DictReader(handle):
            mol = Chem.MolFromSmiles(row['SMILES'])
            assert mol is not None
            ids.append(row['id:ID(molecule)'])
            mols.append(mol)
            library.AddMol(mol)
    assert len(mols) == store['total'] == args.corpus_size
    rng = random.Random(args.seed)
    queries = []
    for low, high in BINS:
        pool = np.flatnonzero((store['heavy'] >= low) & (store['heavy'] <= high)).tolist()
        queries.extend(rng.sample(pool, min(args.per_bin, len(pool))))
    CONTEXT.update(store=store, mols=mols, ids=ids, library=library, output=args.output,
                   spec=dict(output_dir=str(args.output), molecule_csv_files=[str(corpus)], fingerprint_bits=2048, bucket_max=128),
                   settings=dict(candidate_cap=256, posting_scan_limit=20000, edge_cap=64, cross_only=False,
                                 mol_cache_size=512, pair_timeout_seconds=1.0))
    context = mp.get_context('fork')
    messages = context.Queue()
    pending = iter(queries)
    active, results = {}, {}
    exhausted = False
    while active or not exhausted:
        while len(active) < args.workers and not exhausted:
            index = next(pending, None)
            if index is None:
                exhausted = True
                break
            proc = context.Process(target=query_worker, args=(index, messages))
            proc.start()
            active[index] = (proc, time.monotonic())
        try:
            row = messages.get(timeout=0.05)
            index = row['index']
            results[index] = row
            if index in active:
                proc, _ = active.pop(index)
                proc.join(timeout=2)
                if proc.is_alive():
                    proc.terminate()
                    proc.join()
            if len(results) % 50 == 0:
                print(f'Queries {len(results)}/{len(queries)}, elapsed={time.time()-started:.1f}s', flush=True)
        except queue.Empty:
            pass
        for index, (proc, start) in list(active.items()):
            if time.monotonic()-start > args.query_timeout or (not proc.is_alive() and proc.exitcode):
                proc.terminate() if proc.is_alive() else None
                proc.join()
                results[index] = dict(index=index, id=ids[index], status='timeout_or_worker_failure', exitcode=proc.exitcode)
                active.pop(index)
    rows = [results[i] for i in queries]
    positive = [r for r in rows if r['status'] == 'complete' and r['truth_edges']]
    summary = dict(corpus_size=store['total'], full_release_eligible=full_n, corpus_selection='uniform without replacement across full eligible index; preserved original row order',
                   seed=args.seed, queries=len(rows), completed=sum(r['status']=='complete' for r in rows), positive_queries=len(positive),
                   incomplete=[r for r in rows if r['status'] != 'complete'], corpus_sha256=digest(corpus),
                   algorithm_source_sha256=digest(Path(algorithm.__file__)), elapsed_seconds=time.time()-started,
                   full_index_manifest=manifest, settings=CONTEXT['settings'])
    for target, found, label in [('truth_edges', 'found_truth', 'all_positive'), ('truth_top64', 'found_top64', 'ranked_top64')]:
        values = [r[found]/r[target] for r in positive]
        summary['macro_'+label+'_recall'] = float(np.mean(values)) if values else None
        summary['micro_'+label+'_recall'] = sum(r[found] for r in positive)/sum(r[target] for r in positive) if positive else None
        summary['minimum_'+label+'_recall'] = min(values) if values else None
    summary['observed_outside_truth'] = sum(r.get('observed_outside_truth',0) for r in rows)
    summary['bins'] = {}
    for low, high in BINS:
        b = [r for r in positive if low <= r['heavy_atoms'] <= high]
        summary['bins'][f'{low}-{high}'] = dict(positive_queries=len(b), macro_top64_recall=float(np.mean([r['top64_recall'] for r in b])) if b else None,
                                             macro_all_recall=float(np.mean([r['all_recall'] for r in b])) if b else None)
    (args.output/'audit.json').write_text(json.dumps(dict(summary=summary, queries=rows), indent=2)+'\n')
    print(json.dumps(summary, indent=2), flush=True)
    assert summary['completed'] == len(rows) and not summary['observed_outside_truth']


if __name__ == '__main__':
    main()
