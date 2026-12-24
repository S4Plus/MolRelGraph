#!/usr/bin/env python3
"""Audit a large containment table with compact arrays and sampled chemistry."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--edges', type=Path, required=True)
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--expected-rows', type=int, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    manifest = json.loads((args.index / 'manifest.json').read_text())
    n = manifest['total']
    offsets = np.fromfile(args.index / 'id_offsets.bin', dtype=np.uint64)
    blob = (args.index / 'id_data.bin').read_bytes()
    width = int(np.diff(offsets).max())
    ids = np.array([blob[int(a):int(b)] for a, b in zip(offsets[:-1], offsets[1:])], dtype=f'S{width}')
    del blob
    order = ids.argsort()
    sorted_ids = ids[order]
    assert not np.any(sorted_ids[1:] == sorted_ids[:-1]), 'Duplicate index IDs'
    heavy = np.fromfile(args.index / 'heavy_atoms.bin', dtype=np.uint16)
    source_degree = np.zeros(n, dtype=np.uint32)
    target_degree = np.zeros(n, dtype=np.uint32)
    keys = np.empty(args.expected_rows, dtype=np.uint64)
    rng = np.random.default_rng(20260711)
    positions = np.sort(rng.choice(args.expected_rows, 1000, replace=False))
    sample = []
    size_hist = np.zeros(65536, dtype=np.uint64)
    delta_hist = np.zeros(65536, dtype=np.uint64)
    failures = dict(missing_endpoints=0, self_loops=0, invalid_size=0, size_disagreement=0)
    count = 0
    print(f'Loaded {n:,} indexed molecule IDs', flush=True)
    for frame in pd.read_csv(args.edges, dtype=str, keep_default_na=False, chunksize=100000):
        assert len(frame.columns) == 4
        ends = []
        for col in frame.columns[:2]:
            raw = frame[col].to_numpy(dtype=f'S{width}')
            loc = np.searchsorted(sorted_ids, raw)
            valid = loc < n
            valid &= sorted_ids[np.minimum(loc, n-1)] == raw
            failures['missing_endpoints'] += int((~valid).sum())
            assert valid.all(), 'Missing endpoint; audit stopped before publication'
            ends.append(order[loc])
        src, dst = ends
        matched = pd.to_numeric(frame.iloc[:, 2], errors='raise').to_numpy(dtype=np.int64)
        query_size = pd.to_numeric(frame.iloc[:, 3], errors='raise').to_numpy(dtype=np.int64)
        failures['self_loops'] += int((src == dst).sum())
        failures['invalid_size'] += int(((matched < 1) | (query_size < 1) | (heavy[dst] <= heavy[src])).sum())
        failures['size_disagreement'] += int((query_size != heavy[src]).sum())
        np.add.at(source_degree, src, 1)
        np.add.at(target_degree, dst, 1)
        np.add.at(size_hist, query_size, 1)
        np.add.at(delta_hist, heavy[dst].astype(np.int32) - heavy[src], 1)
        keys[count:count+len(frame)] = src.astype(np.uint64) * n + dst
        selected = positions[(positions >= count) & (positions < count + len(frame))] - count
        for i in selected:
            sample.append((count + int(i), int(src[i]), int(dst[i]), int(matched[i]), int(query_size[i])))
        count += len(frame)
        if count % 2000000 == 0:
            print(f'Scanned {count:,} rows in {time.time()-started:.1f}s', flush=True)
    assert count == args.expected_rows
    keys.sort()
    failures['duplicate_directed_pairs'] = int((keys[1:] == keys[:-1]).sum())
    del keys
    smiles_offsets = np.fromfile(args.index / 'smiles_offsets.bin', dtype=np.uint64)
    smiles_blob = np.memmap(args.index / 'smiles_data.bin', dtype=np.uint8, mode='r')

    def smiles(i):
        return bytes(smiles_blob[int(smiles_offsets[i]):int(smiles_offsets[i+1])]).decode()

    checks = []
    for row, src, dst, matched, query_size in sample:
        s, t = smiles(src), smiles(dst)
        q, m = Chem.MolFromSmiles(s), Chem.MolFromSmiles(t)
        match = m.GetSubstructMatch(q) if q is not None and m is not None else ()
        passed = bool(match) and len(match) == matched and q.GetNumHeavyAtoms() == query_size and m.GetNumHeavyAtoms() > query_size
        checks.append(dict(row_zero_based=row, source_id=ids[src].decode(), target_id=ids[dst].decode(),
                           source_smiles=s, target_smiles=t, match_atoms=matched, query_heavy_atoms=query_size,
                           passed=passed))
    with (args.output / 'substructure_chemical_sample.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(checks[0]))
        writer.writeheader()
        writer.writerows(checks)
    digest = hashlib.sha256()
    with args.edges.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            digest.update(block)
    roles = dict(unique_sources=int((source_degree > 0).sum()), unique_targets=int((target_degree > 0).sum()),
                 unique_endpoints=int(((source_degree > 0) | (target_degree > 0)).sum()),
                 source_target_overlap=int(((source_degree > 0) & (target_degree > 0)).sum()))
    summary = dict(records=count, sha256=digest.hexdigest(), bytes=args.edges.stat().st_size,
                   eligible_molecules=n, roles=roles, integrity_failures=failures,
                   chemical_sample_n=len(checks), chemical_sample_passed=sum(x['passed'] for x in checks),
                   sample_seed=20260711, sample_design='Uniform rows without replacement',
                   chemistry_source='Original input SMILES preserved in the construction index',
                   full_scan_scope='CSV schema, endpoint resolution, direction, query size, global directed-pair uniqueness',
                   query_size_min=int(np.flatnonzero(size_hist)[0]), query_size_max=int(np.flatnonzero(size_hist)[-1]),
                   source_degree_max=int(source_degree.max()), elapsed_seconds=time.time()-started)
    rows = []

    def add(section, category, label, value, denominator, notes=''):
        rows.append(dict(section=section, category=category, label=label, count=int(value), denominator=denominator,
                         fraction=float(value / denominator) if denominator else '', notes=notes))

    add('overview', 'records', 'directed_edges', count, count)
    for label, value in roles.items():
        add('overview', 'molecule_roles', label, value, n)
    for value in np.flatnonzero(size_hist):
        add('distribution', 'query_heavy_atoms', str(value), size_hist[value], count)
    for label, lo, hi in [('+1', 1, 1), ('+2 to +3', 2, 3), ('+4 to +5', 4, 5), ('+6 to +10', 6, 10), ('>+10', 11, 65535)]:
        add('distribution', 'target_heavy_atom_increase', label, delta_hist[lo:hi+1].sum(), count)
    for category, degrees in [('source_out_degree', source_degree), ('target_in_degree', target_degree)]:
        active = degrees[degrees > 0]
        for label, lo, hi in [('1', 1, 1), ('2-5', 2, 5), ('6-20', 6, 20), ('21-64', 21, 64), ('>64', 65, 2**32-1)]:
            add('distribution', category, label, ((active >= lo) & (active <= hi)).sum(), len(active))
    for label, value in [('source_only', roles['unique_sources']-roles['source_target_overlap']),
                         ('both_roles', roles['source_target_overlap']),
                         ('target_only', roles['unique_targets']-roles['source_target_overlap'])]:
        add('distribution', 'endpoint_role', label, value, roles['unique_endpoints'])
    with (args.output / 'substructure_profile.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / 'substructure_audit.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2), flush=True)
    assert not any(failures.values()) and all(x['passed'] for x in checks)


if __name__ == '__main__':
    main()
