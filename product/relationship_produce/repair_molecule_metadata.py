from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import tempfile
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from .io_utils import INPUT_COLUMN_ALIASES


def _find_column(columns, candidates):
    return next((col for col in candidates if col in columns), None)


def _source_columns(source_csv, include_geometry=True):
    columns = list(pd.read_csv(source_csv, nrows=0).columns)
    id_col = _find_column(columns, INPUT_COLUMN_ALIASES["id:ID(molecule)"])
    smiles_col = _find_column(columns, INPUT_COLUMN_ALIASES["SMILES"])
    if id_col is None:
        raise ValueError("源 CSV 缺少分子 ID 列")
    if smiles_col is None:
        raise ValueError("源 CSV 缺少 SMILES 列")

    selected = [col for col in columns if include_geometry or col != "geometry"]
    normalized = []
    for col in selected:
        if col == id_col:
            normalized.append("id:ID(molecule)")
        elif col == smiles_col:
            normalized.append("SMILES")
        else:
            normalized.append(col)
    return selected, normalized, id_col, smiles_col


def _safe_value(value):
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    return str(value)


def _build_source_extra_index(source_csv, extra_columns, source_usecols, normalized_columns, id_col, sqlite_path, batch_size):
    conn = sqlite3.connect(sqlite_path)
    conn.execute("DROP TABLE IF EXISTS source_extra")
    conn.execute("CREATE TABLE source_extra(id TEXT PRIMARY KEY, row_json TEXT)")

    extra_indices = [normalized_columns.index(col) for col in extra_columns]
    total = 0
    inserted = 0
    duplicates = 0

    try:
        for chunk in tqdm(
            pd.read_csv(source_csv, chunksize=batch_size, usecols=source_usecols, dtype=str, keep_default_na=False),
            desc="索引源CSV额外列",
            unit="chunk",
        ):
            rename_map = {}
            for src, normalized in zip(source_usecols, normalized_columns):
                if src != normalized:
                    rename_map[src] = normalized
            if rename_map:
                chunk = chunk.rename(columns=rename_map)

            rows = []
            for row in chunk.itertuples(index=False, name=None):
                total += 1
                mol_id = _safe_value(row[normalized_columns.index("id:ID(molecule)")]).strip()
                if not mol_id:
                    continue
                values = [_safe_value(row[idx]) for idx in extra_indices]
                rows.append((mol_id, json.dumps(values, ensure_ascii=False)))

            before = conn.total_changes
            conn.executemany("INSERT OR IGNORE INTO source_extra(id, row_json) VALUES (?, ?)", rows)
            conn.commit()
            inserted_now = conn.total_changes - before
            inserted += inserted_now
            duplicates += max(0, len(rows) - inserted_now)

        print(
            f"[repair_molecule_metadata] 源CSV索引完成: rows={total}, "
            f"inserted={inserted}, duplicate_ids={duplicates}"
        )
        return conn
    except Exception:
        conn.close()
        raise


def _fetch_extra_rows(conn, ids):
    result = {}
    ids = [str(x) for x in ids]
    for start in range(0, len(ids), 900):
        batch = ids[start:start + 900]
        placeholders = ",".join(["?"] * len(batch))
        for mol_id, row_json in conn.execute(
            f"SELECT id, row_json FROM source_extra WHERE id IN ({placeholders})",
            batch,
        ):
            result[mol_id] = json.loads(row_json)
    return result


def repair_molecule_csv(
    source_csv,
    molecule_csv,
    output_csv,
    batch_size=50000,
    include_geometry=True,
    tmp_dir=None,
):
    source_usecols, normalized_columns, id_col, _ = _source_columns(source_csv, include_geometry=include_geometry)
    molecule_header = list(pd.read_csv(molecule_csv, nrows=0).columns)
    extra_columns = [
        col for col in normalized_columns
        if col not in molecule_header and col not in {"id:ID(molecule)", "SMILES"}
    ]
    output_columns = molecule_header + extra_columns

    tmp_root = tmp_dir or tempfile.gettempdir()
    sqlite_fd, sqlite_path = tempfile.mkstemp(prefix="molecule_metadata_", suffix=".sqlite", dir=tmp_root)
    os.close(sqlite_fd)
    conn = None
    try:
        conn = _build_source_extra_index(
            source_csv,
            extra_columns,
            source_usecols,
            normalized_columns,
            id_col,
            sqlite_path,
            batch_size,
        )

        total = 0
        matched = 0
        print(
            "[repair_molecule_metadata] 开始写出修复后的 molecule.csv: "
            f"extra_columns={len(extra_columns)}, output={output_csv}"
        )
        header = True
        for chunk in tqdm(
            pd.read_csv(molecule_csv, chunksize=batch_size, dtype=str, keep_default_na=False),
            desc="回填molecule额外列",
            unit="chunk",
        ):
            if "id:ID(molecule)" not in chunk.columns:
                raise ValueError("molecule.csv 缺少 id:ID(molecule) 列")
            for col in extra_columns:
                chunk[col] = ""

            ids = [str(x).strip() for x in chunk["id:ID(molecule)"]]
            extra_map = _fetch_extra_rows(conn, ids) if extra_columns else {}
            for row_idx, mol_id in enumerate(ids):
                values = extra_map.get(mol_id)
                if values is None:
                    continue
                matched += 1
                for col, value in zip(extra_columns, values):
                    chunk.iat[row_idx, chunk.columns.get_loc(col)] = value

            chunk = chunk.reindex(columns=output_columns)
            chunk.to_csv(output_csv, mode="w" if header else "a", header=header, index=False)
            header = False
            total += len(chunk)
            print(f"[repair_molecule_metadata] 已写入 {total} 行, matched={matched}")

        return {"rows": total, "matched": matched, "extra_columns": extra_columns, "output_csv": output_csv}
    finally:
        if conn is not None:
            conn.close()
        try:
            os.remove(sqlite_path)
        except OSError:
            pass


def main():
    parser = argparse.ArgumentParser(description="用原始输入CSV的额外列回填已有 molecule.csv")
    parser.add_argument("--source-csv", required=True, help="原始输入 CSV，需包含 ID/SMILES 及需要保留的额外列")
    parser.add_argument("--molecule-csv", required=True, help="已生成的 molecule.csv")
    parser.add_argument("--output-csv", default=None, help="输出文件；默认生成 molecule.with_metadata.csv")
    parser.add_argument("--batch-size", type=int, default=50000, help="流式处理批大小")
    parser.add_argument("--exclude-geometry", action="store_true", help="默认保留 geometry；如不想写入 molecule.csv 可开启此项")
    parser.add_argument("--in-place", action="store_true", help="原地替换 molecule.csv，并保留 .bak 备份")
    parser.add_argument("--tmp-dir", default=None, help="SQLite 临时索引目录")
    args = parser.parse_args()

    molecule_csv = os.path.realpath(args.molecule_csv)
    if args.in_place:
        output_csv = molecule_csv + ".tmp_with_metadata"
    else:
        output_csv = args.output_csv or str(Path(molecule_csv).with_name(Path(molecule_csv).stem + ".with_metadata.csv"))
        output_csv = os.path.realpath(output_csv)

    stats = repair_molecule_csv(
        source_csv=os.path.realpath(args.source_csv),
        molecule_csv=molecule_csv,
        output_csv=output_csv,
        batch_size=args.batch_size,
        include_geometry=not args.exclude_geometry,
        tmp_dir=args.tmp_dir,
    )

    if args.in_place:
        backup = molecule_csv + ".bak"
        shutil.move(molecule_csv, backup)
        shutil.move(output_csv, molecule_csv)
        stats["backup"] = backup
        stats["output_csv"] = molecule_csv

    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
