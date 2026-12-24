#!/usr/bin/env python3
"""Build a file-level release manifest for MolRelGraph CSV archives.

This script intentionally avoids chemistry dependencies. It counts records
and computes SHA256 checksums for expected release files. Use it after the
actual graph CSV directory is available.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path


MAIN_EXPECTED_FILES = [
    ("molecule.csv", "node", "molecule", True),
    ("formula.csv", "node", "formula", True),
    ("functional_group.csv", "node", "functional_group", True),
    ("scaffold.csv", "node", "scaffold", True),
    ("reaction_template.csv", "node", "reaction_template", True),
    ("molecule_formula.csv", "edge", "molecule_formula", True),
    ("molecule_functional_group.csv", "edge", "molecule_functional_group", True),
    ("molecule_scaffold.csv", "edge", "molecule_scaffold", True),
    ("scaffold_generalization.csv", "edge", "scaffold_generalization", True),
    ("isomer.csv", "edge", "isomer", True),
    ("replacement_edges.csv", "edge", "replacement", True),
    ("similarity.csv", "edge", "similarity", True),
    ("similarity_3d.csv", "edge", "similarity_3d", True),
    ("similarity_2d_directed.csv", "provenance", "similarity_2d_directed", False),
    ("similarity_3d_directed.csv", "provenance", "similarity_3d_directed", False),
    ("similarity_3d_failures.csv", "provenance", "similarity_3d_alignment_failure", False),
    ("similarity_2d_audit.json", "metadata", "similarity_2d_audit", False),
    ("similarity_3d_audit.json", "metadata", "similarity_3d_audit", False),
    ("substructure.csv", "edge", "substructure", True),
    ("molecule_template.csv", "edge", "molecule_template", True),
    ("template_product.csv", "edge", "template_product", True),
    ("transform.csv", "edge", "transform", True),
    ("coords_from_geometry.csv", "intermediate", "coordinate_record", False),
]

REACTION_EXPECTED_FILES = [
    ("molecules.csv", "node", "real_molecule", True),
    ("reactions.csv", "node", "real_reaction", True),
    ("reactant_of_edges.csv", "edge", "reactant_of", True),
    ("produces_edges.csv", "edge", "produces", True),
    ("transform_edges.csv", "edge", "reaction_to", True),
]

PUBLIC_MAIN_FILENAMES = {
    "molecule.csv",
    "formula.csv",
    "functional_group.csv",
    "scaffold.csv",
    "molecule_formula.csv",
    "molecule_functional_group.csv",
    "molecule_scaffold.csv",
    "scaffold_generalization.csv",
    "isomer.csv",
    "replacement_edges.csv",
    "similarity.csv",
    "similarity_3d.csv",
    "similarity_2d_directed.csv",
    "similarity_3d_directed.csv",
    "similarity_3d_failures.csv",
    "similarity_2d_audit.json",
    "similarity_3d_audit.json",
    "substructure.csv",
    "coords_from_geometry.csv",
}
PUBLIC_MAIN_EXPECTED_FILES = [
    spec for spec in MAIN_EXPECTED_FILES if spec[0] in PUBLIC_MAIN_FILENAMES
]

PROFILES = {
    "main": MAIN_EXPECTED_FILES,
    "public-main": PUBLIC_MAIN_EXPECTED_FILES,
    "reaction": REACTION_EXPECTED_FILES,
}


def count_records(path: Path) -> int:
    with path.open("rb") as fh:
        lines = sum(1 for _ in fh)
    return max(lines - 1, 0)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, help="Directory containing MolRelGraph CSV files")
    parser.add_argument("--output", required=True, help="Output manifest CSV")
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILES),
        default="main",
        help="Expected file set to audit (default: main)",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    rows = []
    for filename, category, record_type, import_to_graph in PROFILES[args.profile]:
        path = data_dir / filename
        if path.exists():
            rows.append(
                {
                    "path": filename,
                    "category": category,
                    "record_type": record_type,
                    "records": count_records(path),
                    "import_to_graph": "yes" if import_to_graph else "no",
                    "checksum_sha256": sha256_file(path),
                    "status": "present",
                }
            )
        else:
            rows.append(
                {
                    "path": filename,
                    "category": category,
                    "record_type": record_type,
                    "records": "",
                    "import_to_graph": "yes" if import_to_graph else "no",
                    "checksum_sha256": "",
                    "status": "missing",
                }
            )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "path",
                "category",
                "record_type",
                "records",
                "import_to_graph",
                "checksum_sha256",
                "status",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
