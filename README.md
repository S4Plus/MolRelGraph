# MolRelGraph construction and validation code

This package contains the Python source used to construct, update and validate
the MolRelGraph molecular relationship dataset. It does not contain the
released dataset.

## Licence

The code is released under the MIT License. See `LICENSE`.

## Layout

```text
product/relationship_produce/   graph-construction package
validation_scripts/             release and manuscript validation utilities
config/release_config.json      frozen relation-construction configuration
examples/                       fixed-input reproduction fixture and expected hashes
requirements.txt                pip dependencies
```

## Installation with pip

Use Python 3.10 or 3.11 in a clean virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

FAISS GPU support is optional. When unavailable, the similarity builders fall
back to CPU FAISS. Hardware-specific worker counts affect runtime but do not
change the formal definitions of released relation scores.

## Basic checks

Run these commands from the package root:

```bash
python -m product.relationship_produce.main --help
python -m unittest discover -s product/relationship_produce/tests -v
python examples/reproduce_example.py --output example_run
```

## Reproducing relation construction

The command interface and full examples are documented in
`product/relationship_produce/README.md` and
`product/relationship_produce/COMMON_COMMANDS.md`. The configuration used for
the deposited snapshot is stored at `config/release_config.json`.

The source molecular CSV is not redistributed with the code package. Pass its
location explicitly when running `batch` or `bulk-incremental` commands.

The 16-record demonstration fixture is included with fixed coordinates and a
small-data configuration. It exercises all released relation families and
compares sorted-content hashes with the reference outputs. The original
operational configuration is retained separately in `config/operational_config.json`;
`release_config.json` selects the six additional relation families described
in the paper, with replacement produced by the batch stage.

## Reproducing validation

Validation utilities are provided separately from the construction package so
that a frozen dataset can be audited without modifying it. Scripts document
their command-line arguments through `--help`.

## Citation

Complete `CITATION.cff.template` with the final authors, repository DOI and
release date before publishing the code archive.
