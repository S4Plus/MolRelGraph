#!/usr/bin/env python3
"""Summarise one or more completed chemistry-expert review workbooks.

Each workbook is treated as one independent reviewer. The script reads the
XLSX files with the Python standard library, so it does not require Excel or
openpyxl. Blank cells remain missing evidence and are never converted to a
positive judgement.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from itertools import combinations
from pathlib import Path


CATEGORIES = ("正确", "部分正确", "错误", "不确定")
SHEET_RELATIONS = {
    "01_二维相似": "similarity_2d",
    "02_三维相似": "similarity_3d",
    "03_单点氢取代": "replacement",
    "04_官能团匹配": "functional_group",
    "05_子结构": "substructure",
}
NS_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
NS_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
NS_PACKAGE_REL = "http://schemas.openxmlformats.org/package/2006/relationships"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def column_index(reference: str) -> int:
    letters = "".join(character for character in reference if character.isalpha())
    value = 0
    for character in letters.upper():
        value = value * 26 + ord(character) - ord("A") + 1
    return value - 1


def shared_strings(archive: zipfile.ZipFile) -> list[str]:
    try:
        root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
    except KeyError:
        return []
    return ["".join(node.itertext()) for node in root.findall(f"{{{NS_MAIN}}}si")]


def sheet_targets(archive: zipfile.ZipFile) -> list[tuple[str, str]]:
    workbook = ET.fromstring(archive.read("xl/workbook.xml"))
    relations = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
    targets = {
        relation.attrib["Id"]: relation.attrib["Target"]
        for relation in relations.findall(f"{{{NS_PACKAGE_REL}}}Relationship")
    }
    result = []
    for sheet in workbook.findall(f".//{{{NS_MAIN}}}sheet"):
        relation_id = sheet.attrib[f"{{{NS_REL}}}id"]
        target = targets[relation_id].lstrip("/")
        if not target.startswith("xl/"):
            target = f"xl/{target}"
        result.append((sheet.attrib["name"], target))
    return result


def read_sheet(archive: zipfile.ZipFile, target: str, strings: list[str]) -> list[list[str]]:
    root = ET.fromstring(archive.read(target))
    rows: list[list[str]] = []
    for row_node in root.findall(f".//{{{NS_MAIN}}}row"):
        values: dict[int, str] = {}
        for cell in row_node.findall(f"{{{NS_MAIN}}}c"):
            index = column_index(cell.attrib.get("r", "A1"))
            cell_type = cell.attrib.get("t", "")
            value_node = cell.find(f"{{{NS_MAIN}}}v")
            if cell_type == "inlineStr":
                inline = cell.find(f"{{{NS_MAIN}}}is")
                value = "" if inline is None else "".join(inline.itertext())
            elif value_node is None:
                value = ""
            elif cell_type == "s":
                value = strings[int(value_node.text or 0)]
            else:
                value = value_node.text or ""
            values[index] = value.strip()
        if values:
            rows.append([values.get(index, "") for index in range(max(values) + 1)])
    return rows


def read_workbook(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    records: dict[tuple[str, str], dict[str, str]] = {}
    with zipfile.ZipFile(path) as archive:
        strings = shared_strings(archive)
        for sheet_name, target in sheet_targets(archive):
            relation = SHEET_RELATIONS.get(sheet_name)
            if relation is None:
                continue
            rows = read_sheet(archive, target, strings)
            if not rows:
                continue
            header = {name: index for index, name in enumerate(rows[0])}
            required = {"样例编号", "专家判断", "问题说明"}
            if not required.issubset(header):
                raise ValueError(f"{path}: sheet {sheet_name} lacks {sorted(required - set(header))}")
            for row in rows[1:]:
                case_id = row[header["样例编号"]].strip() if len(row) > header["样例编号"] else ""
                judgement = row[header["专家判断"]].strip() if len(row) > header["专家判断"] else ""
                notes = row[header["问题说明"]].strip() if len(row) > header["问题说明"] else ""
                if not case_id:
                    continue
                if judgement and judgement not in CATEGORIES:
                    raise ValueError(f"{path}: invalid judgement {judgement!r} for {case_id}")
                records[(relation, case_id)] = {"judgement": judgement, "notes": notes}
    return records


def majority(values: list[str]) -> str:
    nonempty = [value for value in values if value]
    if not nonempty:
        return ""
    counts = Counter(nonempty)
    best = max(counts.values())
    winners = [category for category in CATEGORIES if counts[category] == best]
    return winners[0] if len(winners) == 1 else "无共识"


def fleiss_kappa(ratings: list[list[str]]) -> float | None:
    complete = [row for row in ratings if row and all(value in CATEGORIES for value in row)]
    if not complete or len(complete[0]) < 2:
        return None
    reviewer_count = len(complete[0])
    if any(len(row) != reviewer_count for row in complete):
        return None
    category_totals = Counter(value for row in complete for value in row)
    total_ratings = len(complete) * reviewer_count
    proportions = {category: category_totals[category] / total_ratings for category in CATEGORIES}
    expected = sum(value * value for value in proportions.values())
    observed_rows = []
    for row in complete:
        counts = Counter(row)
        observed_rows.append(
            (sum(count * count for count in counts.values()) - reviewer_count)
            / (reviewer_count * (reviewer_count - 1))
        )
    observed = sum(observed_rows) / len(observed_rows)
    if math.isclose(expected, 1.0):
        return 1.0 if math.isclose(observed, 1.0) else None
    return (observed - expected) / (1.0 - expected)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reviewer_names: list[str] = []
    reviews: list[dict[tuple[str, str], dict[str, str]]] = []
    for path in args.workbook:
        reviewer_names.append(path.stem)
        reviews.append(read_workbook(path))
    all_cases = sorted(set().union(*(set(review) for review in reviews)))

    details: list[dict[str, str]] = []
    for relation, case_id in all_cases:
        judgements = [review.get((relation, case_id), {}).get("judgement", "") for review in reviews]
        notes = [review.get((relation, case_id), {}).get("notes", "") for review in reviews]
        row = {
            "relation": relation,
            "case_id": case_id,
            "completed_reviews": str(sum(bool(value) for value in judgements)),
            "consensus": majority(judgements),
        }
        for reviewer, judgement, note in zip(reviewer_names, judgements, notes):
            row[f"{reviewer}_judgement"] = judgement
            row[f"{reviewer}_notes"] = note
        details.append(row)

    summary_rows: list[dict[str, object]] = []
    for relation in [*SHEET_RELATIONS.values(), "overall"]:
        selected = details if relation == "overall" else [row for row in details if row["relation"] == relation]
        consensus_values = [row["consensus"] for row in selected if row["consensus"] in CATEGORIES]
        counts = Counter(consensus_values)
        completed = len(consensus_values)
        summary_rows.append(
            {
                "relation": relation,
                "cases": len(selected),
                "cases_with_consensus": completed,
                "correct": counts["正确"],
                "partially_correct": counts["部分正确"],
                "incorrect": counts["错误"],
                "uncertain": counts["不确定"],
                "strict_correct_rate": counts["正确"] / completed if completed else "",
                "acceptable_rate": (counts["正确"] + counts["部分正确"]) / completed if completed else "",
            }
        )

    ratings = []
    for relation, case_id in all_cases:
        ratings.append([review.get((relation, case_id), {}).get("judgement", "") for review in reviews])
    pairwise = []
    for left, right in combinations(range(len(reviews)), 2):
        comparable = [row for row in ratings if row[left] and row[right]]
        agreement = (
            sum(row[left] == row[right] for row in comparable) / len(comparable)
            if comparable
            else None
        )
        pairwise.append(
            {
                "reviewer_a": reviewer_names[left],
                "reviewer_b": reviewer_names[right],
                "comparable_cases": len(comparable),
                "exact_agreement": agreement,
            }
        )

    detail_fields = ["relation", "case_id", "completed_reviews", "consensus"]
    for reviewer in reviewer_names:
        detail_fields.extend([f"{reviewer}_judgement", f"{reviewer}_notes"])
    with (args.output_dir / "expert_review_consensus.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=detail_fields)
        writer.writeheader()
        writer.writerows(details)
    with (args.output_dir / "expert_review_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    result = {
        "reviewers": reviewer_names,
        "workbooks": [str(path.resolve()) for path in args.workbook],
        "case_count": len(all_cases),
        "completed_rating_count": sum(bool(value) for row in ratings for value in row),
        "fleiss_kappa_complete_cases": fleiss_kappa(ratings),
        "pairwise_agreement": pairwise,
        "summary": summary_rows,
        "interpretation": "Blank expert fields are missing evidence. Automated RDKit checks are not included as reviewer ratings.",
    }
    (args.output_dir / "expert_review_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
