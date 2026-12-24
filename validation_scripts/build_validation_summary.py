#!/usr/bin/env python3
"""Merge MolRelGraph validation outputs into manuscript-ready tables.

Inputs are optional so the script can be run repeatedly while evidence is
accumulating. Missing evidence remains ``missing`` in the output; it is never
converted into a successful validation result.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


MOLECULE_TO_MOLECULE_FILES = {
    "isomer.csv",
    "replacement_edges.csv",
    "similarity.csv",
    "similarity_3d.csv",
    "substructure.csv",
    "transform.csv",
}

MOLECULE_TO_ENTITY_FILES = {
    "molecule_formula.csv",
    "molecule_functional_group.csv",
    "molecule_scaffold.csv",
    "molecule_template.csv",
    "template_product.csv",
}


CHEMISTRY_ITEM_TO_CHECK = {
    "visible_molecule_records_scanned": "molecule_records_scanned",
    "canonical_smiles_match_rate": "construction_smiles_regeneration",
    "formula_match_rate": "formula_regeneration",
    "duplicate_molecule_ids": "molecule_id_duplicates",
    "sampled_edge_validity:functional_group": "functional_group_substructure_match",
    "sampled_edge_validity:scaffold": "murcko_scaffold_match",
    "sampled_score_validity:similarity_2d": "similarity_2d_tanimoto",
    "sampled_edge_integrity:similarity_3d": "similarity_3d_edge_integrity",
    "sampled_edge_integrity:replacement": "replacement_edge_integrity",
    "sampled_edge_validity:substructure": "substructure_exact_match",
    "file_status:reaction_template": "reaction_template_file_status",
}


def read_csv(path: Path | None) -> list[dict[str, str]]:
    if path is None or not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def as_int(value: str) -> int:
    try:
        return int(str(value).replace(",", "").strip())
    except Exception:
        return 0


def format_count(value: int) -> str:
    return f"{value:,}"


def chemistry_by_check(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {row.get("check_name", ""): row for row in rows if row.get("check_name")}


def graph_stats(rows: list[dict[str, str]]) -> dict[str, object]:
    molecule_duplicates = None
    m2m_checked = 0
    m2m_missing = 0
    m2entity_checked = 0
    m2entity_missing = 0

    for row in rows:
        filename = row.get("file", "")
        if row.get("check_type") == "node_ids" and filename == "molecule.csv":
            molecule_duplicates = as_int(row.get("duplicates", "0"))
            continue
        if row.get("check_type") != "edge_endpoints":
            continue
        missing = as_int(row.get("missing_source", "0")) + as_int(row.get("missing_target", "0"))
        checked = as_int(row.get("records_checked", "0"))
        if filename in MOLECULE_TO_MOLECULE_FILES:
            m2m_checked += checked
            m2m_missing += missing
        elif filename in MOLECULE_TO_ENTITY_FILES:
            m2entity_checked += checked
            m2entity_missing += missing

    return {
        "molecule_duplicates": molecule_duplicates,
        "m2m_checked": m2m_checked,
        "m2m_missing": m2m_missing,
        "m2entity_checked": m2entity_checked,
        "m2entity_missing": m2entity_missing,
    }


def manifest_stats(rows: list[dict[str, str]]) -> dict[str, object]:
    if not rows:
        return {"available": False, "present": 0, "missing": 0, "checksums": 0, "records": 0}

    present = 0
    missing = 0
    checksums = 0
    records = 0
    for row in rows:
        status = row.get("status", "")
        checksum = row.get("checksum_sha256", "")
        if status == "present":
            present += 1
        elif status == "missing":
            missing += 1
        if checksum:
            checksums += 1
        records += as_int(row.get("records", row.get("expected_records", "0")))
    return {
        "available": True,
        "present": present,
        "missing": missing,
        "checksums": checksums,
        "records": records,
    }


def update_from_chemistry(row: dict[str, str], chemistry: dict[str, dict[str, str]], check_name: str) -> bool:
    check = chemistry.get(check_name)
    if not check:
        return False

    status = check.get("status", "")
    pass_rate = check.get("pass_rate", "")
    sampled = check.get("sampled_records", "")
    passed = check.get("passed", "")
    failed = check.get("failed", "")
    skipped = check.get("skipped", "")

    row["planned_sample_size"] = sampled or row.get("planned_sample_size", "")
    if pass_rate != "":
        row["result"] = f"pass_rate={pass_rate}; passed={passed}; failed={failed}; skipped={skipped}"
        row["status"] = "available" if status == "pass" else status or "available"
    else:
        row["result"] = f"passed={passed}; failed={failed}; skipped={skipped}"
        row["status"] = status or "available"
    metric_summary = check.get("metric_summary", "")
    notes = check.get("notes", "")
    if metric_summary:
        notes = f"{notes} {metric_summary}".strip()
    if notes:
        row["notes"] = notes
    return True


def update_template_rows(
    template_rows: list[dict[str, str]],
    chemistry_rows: list[dict[str, str]],
    graph_rows: list[dict[str, str]],
    manifest_rows: list[dict[str, str]],
    relation_rows: list[dict[str, str]],
) -> list[dict[str, str]]:
    chemistry = chemistry_by_check(chemistry_rows)
    chemistry.update(chemistry_by_check(relation_rows))
    graph = graph_stats(graph_rows)
    manifest = manifest_stats(manifest_rows)

    updated: list[dict[str, str]] = []
    for source in template_rows:
        row = dict(source)
        group = row.get("validation_group", "")
        item = row.get("validation_item", "")

        mapped = False
        if item in {
            "visible_molecule_records_scanned",
            "canonical_smiles_match_rate",
            "formula_match_rate",
            "duplicate_molecule_ids",
        }:
            mapped = update_from_chemistry(row, chemistry, CHEMISTRY_ITEM_TO_CHECK[item])
        elif group in {"functional_group", "scaffold", "similarity_2d", "similarity_3d", "replacement", "substructure", "reaction_template"}:
            key = f"{item}:{group}"
            mapped = update_from_chemistry(row, chemistry, CHEMISTRY_ITEM_TO_CHECK.get(key, ""))

        if not mapped and item == "duplicate_molecule_ids" and graph["molecule_duplicates"] is not None:
            duplicates = int(graph["molecule_duplicates"])
            row["result"] = format_count(duplicates)
            row["status"] = "available" if duplicates == 0 else "fail"
            row["notes"] = "From validate_graph_consistency.py node id duplicate check."
        elif item == "dangling_molecule_to_molecule_edges" and graph_rows:
            missing = int(graph["m2m_missing"])
            checked = int(graph["m2m_checked"])
            row["planned_sample_size"] = format_count(checked)
            row["result"] = f"missing_endpoints={format_count(missing)} / checked_endpoints={format_count(checked * 2)}"
            row["status"] = "available" if missing == 0 else "fail"
            row["notes"] = "Aggregated sampled or exhaustive endpoint checks for molecule-to-molecule edge files."
        elif item == "dangling_molecule_to_entity_edges" and graph_rows:
            missing = int(graph["m2entity_missing"])
            checked = int(graph["m2entity_checked"])
            row["planned_sample_size"] = format_count(checked)
            row["result"] = f"missing_endpoints={format_count(missing)} / checked_endpoints={format_count(checked * 2)}"
            row["status"] = "available" if missing == 0 else "fail"
            row["notes"] = "Aggregated sampled or exhaustive endpoint checks for molecule-to-entity/template edge files."
        elif item == "sha256_checksums" and manifest["available"]:
            missing = int(manifest["missing"])
            checksums = int(manifest["checksums"])
            present = int(manifest["present"])
            row["result"] = f"present_files={present}; missing_files={missing}; checksums={checksums}"
            row["status"] = "available" if missing == 0 and checksums == present else "fail"
            row["notes"] = "From build_release_manifest.py output."

        updated.append(row)

    return updated


def markdown_summary(rows: list[dict[str, str]]) -> str:
    lines = [
        "# Validation Summary",
        "",
        "This file is generated from MolRelGraph validation outputs. Values marked `missing` require additional release or validation evidence before submission.",
        "",
        "| Group | Item | Result | Status | Notes |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            "| {group} | {item} | {result} | {status} | {notes} |".format(
                group=row.get("validation_group", ""),
                item=row.get("validation_item", ""),
                result=(row.get("result", "") or "").replace("|", "/"),
                status=row.get("status", ""),
                notes=(row.get("notes", "") or "").replace("|", "/"),
            )
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", default="all/scientific_data_molecular_graph/tables/validation_results_template.csv")
    parser.add_argument("--graph-consistency", default="", help="Output from validate_graph_consistency.py")
    parser.add_argument("--chemistry-validation", default="", help="Output from validate_chemistry_relations.py")
    parser.add_argument("--relation-integrity", default="", help="Output from validate_relation_integrity.py")
    parser.add_argument("--release-manifest", default="", help="Output from build_release_manifest.py")
    parser.add_argument("--output", required=True, help="Output merged validation CSV")
    parser.add_argument("--markdown", default="", help="Optional Markdown summary output")
    args = parser.parse_args()

    template_path = Path(args.template)
    template_rows = read_csv(template_path)
    if not template_rows:
        raise RuntimeError(f"validation template is empty or missing: {template_path}")

    graph_rows = read_csv(Path(args.graph_consistency)) if args.graph_consistency else []
    chemistry_rows = read_csv(Path(args.chemistry_validation)) if args.chemistry_validation else []
    relation_rows = read_csv(Path(args.relation_integrity)) if args.relation_integrity else []
    manifest_rows = read_csv(Path(args.release_manifest)) if args.release_manifest else []

    rows = update_template_rows(template_rows, chemistry_rows, graph_rows, manifest_rows, relation_rows)
    fieldnames = list(template_rows[0].keys())
    write_csv(Path(args.output), rows, fieldnames)
    if args.markdown:
        markdown_path = Path(args.markdown)
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_path.write_text(markdown_summary(rows), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
