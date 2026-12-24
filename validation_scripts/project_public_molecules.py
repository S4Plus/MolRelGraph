#!/usr/bin/env python3
"""Project a public molecule table without changing the construction snapshot."""

import argparse
import csv
import hashlib
import io
import json
import os
import time
from pathlib import Path


EXCLUDED = (
    'category_label', 'collect_time', 'author', 'source_research_group',
    'public_identification', 'del_flag', 'account_name',
)
GRAPH_KEYS = ('id:ID(molecule)', 'SMILES', 'formula', 'ismiles')


class HashingReader(io.RawIOBase):
    def __init__(self, raw):
        self.raw = raw
        self.digest = hashlib.sha256()

    def readable(self):
        return True

    def readinto(self, buffer):
        count = self.raw.readinto(buffer)
        if count:
            self.digest.update(memoryview(buffer)[:count])
        return count


def key_bytes(values):
    return json.dumps(values, ensure_ascii=False, separators=(',', ':')).encode('utf-8') + b'\n'


def project(source, target, expected_sha256=None, expected_rows=None, log_interval=100000):
    source, target = Path(source), Path(target)
    if target.exists() or source.resolve() == target.resolve():
        raise ValueError('Target must be a new file separate from the input snapshot')
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + '.partial')
    if partial.exists():
        raise ValueError(f'Incomplete output already exists: {partial}')
    csv.field_size_limit(100_000_000)
    before = source.stat()
    started = time.monotonic()
    key_digest = hashlib.sha256()
    rows = 0
    coverage = {}
    with source.open('rb', buffering=0) as raw:
        hashed = HashingReader(raw)
        with io.TextIOWrapper(io.BufferedReader(hashed), encoding='utf-8-sig', newline='') as src:
            reader = csv.reader(src)
            header = next(reader)
            if len(header) != len(set(header)):
                raise ValueError('Duplicate input column names')
            missing = set(GRAPH_KEYS) - set(header)
            if missing:
                raise ValueError(f'Missing graph identity columns: {missing}')
            keep = [i for i, name in enumerate(header) if name not in EXCLUDED]
            public_header = [header[i] for i in keep]
            key_positions = [header.index(name) for name in GRAPH_KEYS]
            coverage_positions = {name: header.index(name) for name in
                                  ('SMILES', 'formula', 'inchi', 'inchikey', 'geometry') if name in header}
            coverage = dict.fromkeys(coverage_positions, 0)
            with partial.open('w', encoding='utf-8', newline='') as dst:
                writer = csv.writer(dst, lineterminator='\n')
                writer.writerow(public_header)
                for row in reader:
                    if len(row) != len(header):
                        raise ValueError(f'Ragged input row {rows + 1}')
                    writer.writerow([row[i] for i in keep])
                    key_digest.update(key_bytes([row[i] for i in key_positions]))
                    for name, position in coverage_positions.items():
                        coverage[name] += bool(row[position].strip())
                    rows += 1
                    if log_interval and rows % log_interval == 0:
                        print(f'[public projection] rows={rows:,}, elapsed={time.monotonic()-started:.1f}s', flush=True)
                dst.flush()
                os.fsync(dst.fileno())
        input_sha = hashed.digest.hexdigest()
    after = source.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('Input changed during projection')
    if expected_sha256 and input_sha != expected_sha256:
        raise ValueError('Input checksum differs from the frozen manifest')
    if expected_rows is not None and rows != expected_rows:
        raise ValueError('Input record count differs from the frozen manifest')
    print('[public projection] verifying written CSV and identity fields', flush=True)
    checked = 0
    output_keys = hashlib.sha256()
    with partial.open('rb', buffering=0) as raw:
        hashed_output = HashingReader(raw)
        with io.TextIOWrapper(io.BufferedReader(hashed_output), encoding='utf-8', newline='') as src:
            reader = csv.reader(src)
            if next(reader) != public_header:
                raise ValueError('Output header mismatch')
            key_positions = [public_header.index(name) for name in GRAPH_KEYS]
            for row in reader:
                if len(row) != len(public_header):
                    raise ValueError(f'Ragged output row {checked + 1}')
                output_keys.update(key_bytes([row[i] for i in key_positions]))
                checked += 1
    if checked != rows or key_digest.digest() != output_keys.digest():
        raise ValueError('Record count or graph identity changed in projection')
    report = {
        'source_file': source.name, 'output_file': target.name,
        'source_sha256': input_sha, 'output_sha256': hashed_output.digest.hexdigest(),
        'records': rows, 'input_columns': len(header), 'output_columns': len(public_header),
        'excluded_columns': [name for name in header if name in EXCLUDED],
        'retained_columns': public_header, 'coverage_nonempty': coverage,
        'identity_fields': list(GRAPH_KEYS), 'identity_sha256': key_digest.hexdigest(),
        'all_rows_and_identity_fields_verified': True,
        'retained_cell_policy': 'select columns by position; preserve strings and row order',
        'elapsed_seconds': round(time.monotonic() - started, 2),
    }
    partial.replace(target)
    target.with_suffix('.projection.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--target', type=Path, required=True)
    parser.add_argument('--expected-sha256')
    parser.add_argument('--expected-rows', type=int)
    args = parser.parse_args()
    print(json.dumps(project(args.source, args.target, args.expected_sha256, args.expected_rows), indent=2))


if __name__ == '__main__':
    main()
