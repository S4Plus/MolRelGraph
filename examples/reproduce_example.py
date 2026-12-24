#!/usr/bin/env python3
"""Run the fixed-input construction example from an unpacked code package."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    if output.exists():
        raise SystemExit('Choose a new output directory for a clean reproduction run.')
    output.mkdir(parents=True)
    env = os.environ.copy()
    env.pop('PYTHONPATH', None)
    env.update(PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    with (output/'run.log').open('w') as log:
        subprocess.run([sys.executable, '-m', 'product.relationship_produce.main', 'batch',
                        '--csv-file','examples/molecules.csv','--config','examples/config.json',
                        '--output-dir',str(output)], cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    names = ['molecule.csv','formula.csv','functional_group.csv','scaffold.csv',
             'molecule_formula.csv','molecule_functional_group.csv','molecule_scaffold.csv',
             'scaffold_generalization.csv','isomer.csv','replacement_edges.csv',
             'substructure.csv','similarity.csv','similarity_3d.csv','coords_from_geometry.csv']
    report = {}
    for name in names:
        path = output/name
        with path.open(newline='') as handle:
            reader=csv.reader(handle)
            header=next(reader)
            rows=list(reader)
        assert rows, f'Expected populated example table: {name}'
        canonical=json.dumps([header,sorted(rows)],ensure_ascii=True,separators=(',',':')).encode()
        report[name]=dict(records=len(rows),content_sha256=hashlib.sha256(canonical).hexdigest(),
                          raw_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    expected=root/'examples/expected.json'
    if expected.exists():
        reference=json.loads(expected.read_text())
        for name, row in report.items():
            assert row['records']==reference[name]['records'], name
            assert row['content_sha256']==reference[name]['content_sha256'], name
    (output/'reproduction.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(tables=len(report),all_populated=True,matched_expected=expected.exists(),output=str(output)),indent=2))


if __name__=='__main__':
    main()
