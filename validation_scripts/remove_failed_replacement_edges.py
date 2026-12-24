#!/usr/bin/env python3
"""Remove independently confirmed replacement round-trip failures from a release copy."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replacement-file", type=Path, required=True)
    parser.add_argument("--failure-file", type=Path, required=True)
    parser.add_argument("--audit-json", type=Path, required=True)
    args = parser.parse_args()

    failures = set()
    with args.failure_file.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            failures.add(
                (
                    row["source_id"],
                    row["target_id"],
                    row["functional_group"],
                    row["replace_atom"],
                )
            )
    if not failures:
        raise ValueError("No failed replacement edges were supplied")

    before_hash = sha256(args.replacement_file)
    temporary = args.replacement_file.with_suffix(args.replacement_file.suffix + ".correcting")
    read_records = written_records = removed_records = 0
    removed_keys = set()
    with args.replacement_file.open("r", encoding="utf-8-sig", newline="") as source, temporary.open(
        "w", encoding="utf-8", newline=""
    ) as target:
        reader = csv.DictReader(source)
        if not reader.fieldnames:
            raise ValueError("Replacement file has no header")
        writer = csv.DictWriter(target, fieldnames=reader.fieldnames, lineterminator="\n")
        writer.writeheader()
        start_col = next(name for name in reader.fieldnames if name.lstrip("\ufeff").startswith(":START_ID"))
        end_col = next(name for name in reader.fieldnames if name.lstrip("\ufeff").startswith(":END_ID"))
        for row in reader:
            read_records += 1
            key = (row[start_col], row[end_col], row["functional_group"], row["replace_atom:int"])
            if key in failures:
                removed_records += 1
                removed_keys.add(key)
                continue
            writer.writerow(row)
            written_records += 1
    if removed_keys != failures or removed_records != len(failures):
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"Expected exactly {len(failures)} unique failures, removed {removed_records} records and {len(removed_keys)} keys"
        )
    os.replace(temporary, args.replacement_file)
    audit = {
        "operation": "remove_failed_replacement_round_trips",
        "input_records": read_records,
        "removed_records": removed_records,
        "output_records": written_records,
        "before_sha256": before_hash,
        "after_sha256": sha256(args.replacement_file),
        "failure_file": str(args.failure_file.resolve()),
        "removed_edges": [
            {"source_id": source, "target_id": target, "functional_group": group, "replace_atom": position}
            for source, target, group, position in sorted(failures)
        ],
        "reason": "Independent full-corpus reconstruction produced a stereochemically different target.",
    }
    args.audit_json.parent.mkdir(parents=True, exist_ok=True)
    args.audit_json.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
