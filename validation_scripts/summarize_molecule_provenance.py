#!/usr/bin/env python3
"""Summarise source-coded provenance and field coverage in molecule.csv."""

from __future__ import annotations

import argparse
import csv
import logging
from collections import defaultdict
from pathlib import Path

import pandas as pd


GROUP_FIELDS = ["category_label", "source_research_group", "public_identification"]
COVERAGE_FIELDS = [
    "SMILES",
    "formula",
    "inchi",
    "inchikey",
    "geometry",
    "homo",
    "lumo",
    "functional",
    "basis_set",
]
READ_FIELDS = GROUP_FIELDS + ["collect_time"] + COVERAGE_FIELDS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--molecule-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunksize", type=int, default=50_000)
    parser.add_argument("--log-interval", type=int, default=500_000)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    counts: dict[tuple[str, str, str], int] = defaultdict(int)
    coverage: dict[tuple[str, str, str], dict[str, int]] = defaultdict(
        lambda: defaultdict(int)
    )
    time_min: dict[tuple[str, str, str], str] = {}
    time_max: dict[tuple[str, str, str], str] = {}
    total = 0
    next_log = args.log_interval

    reader = pd.read_csv(
        args.molecule_file,
        usecols=READ_FIELDS,
        dtype="string",
        keep_default_na=False,
        chunksize=args.chunksize,
        low_memory=False,
    )
    for chunk in reader:
        total += len(chunk)
        grouped = chunk.groupby(GROUP_FIELDS, dropna=False, sort=False)
        for key, frame in grouped:
            normalised_key = tuple(str(value) for value in key)
            counts[normalised_key] += len(frame)
            for field in COVERAGE_FIELDS:
                coverage[normalised_key][field] += int(frame[field].str.strip().ne("").sum())
            times = frame["collect_time"].str.strip()
            times = times[times.ne("")]
            if not times.empty:
                current_min = str(times.min())
                current_max = str(times.max())
                time_min[normalised_key] = min(time_min.get(normalised_key, current_min), current_min)
                time_max[normalised_key] = max(time_max.get(normalised_key, current_max), current_max)
        if total >= next_log:
            logging.info("Scanned molecule provenance: %s rows", f"{total:,}")
            next_log += args.log_interval

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        GROUP_FIELDS
        + ["records", "fraction_of_release", "collect_time_min", "collect_time_max"]
        + [f"{field}_nonempty" for field in COVERAGE_FIELDS]
        + [f"{field}_coverage" for field in COVERAGE_FIELDS]
    )
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for key in sorted(counts, key=lambda item: (-counts[item], item)):
            records = counts[key]
            row: dict[str, object] = dict(zip(GROUP_FIELDS, key))
            row.update(
                {
                    "records": records,
                    "fraction_of_release": f"{records / total:.8f}",
                    "collect_time_min": time_min.get(key, ""),
                    "collect_time_max": time_max.get(key, ""),
                }
            )
            for field in COVERAGE_FIELDS:
                value = coverage[key][field]
                row[f"{field}_nonempty"] = value
                row[f"{field}_coverage"] = f"{value / records:.8f}"
            writer.writerow(row)
    logging.info("Wrote source composition: %s", args.output)


if __name__ == "__main__":
    main()
