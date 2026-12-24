from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import sqlite3
import time
from pathlib import Path

from rdkit import Chem

from .constants import CSV_HEADERS
from .io_utils import INPUT_COLUMN_ALIASES, get_output_file_paths


FILTERED_INPUT_FILENAME = "_bulk_incremental_filtered_input.csv"
FILTER_STATS_FILENAME = "bulk_incremental_filter_stats.json"
PROMOTION_MANIFEST_FILENAME = "incremental_promotions.json"
COORDS_FILENAME = "coords_from_geometry.csv"
NODE_FILE_KEYS = {
    "molecules",
    "atoms",
    "scaffold_nodes",
    "functional_group_nodes",
    "formula_nodes",
    "reaction_template_nodes",
}
MOLECULE_SELF_LOOP_EDGE_KEYS = {
    "replacement",
    "isomer_edges",
    "similarity_edges",
    "similarity_directed_edges",
    "similarity_3d_edges",
    "similarity_3d_directed_edges",
    "similarity_3d_failures",
    "complete_similarity_edges",
    "complete_similarity_3d_edges",
    "substructure_edges",
    "transform_edges",
}
PROMOTE_NODE_LOG_ROWS = 100000
PROMOTE_EDGE_LOG_ROWS = 5000000
PROMOTE_EDGE_LOG_BYTES = 1024 * 1024 * 1024


def prepare_bulk_incremental_input(old_output_dir: str, new_csv_file: str, incremental_output_dir: str) -> dict:
    """Filter already-known IDs before computing incremental relationships."""
    os.makedirs(incremental_output_dir, exist_ok=True)
    baseline_molecules = get_output_file_paths(old_output_dir)["molecules"]
    filtered_csv = os.path.join(incremental_output_dir, FILTERED_INPUT_FILENAME)
    sqlite_path = os.path.join(incremental_output_dir, ".bulk_incremental_ids.sqlite")

    if os.path.realpath(new_csv_file) == os.path.realpath(filtered_csv):
        raise ValueError("新增 CSV 不能直接使用增量目录中的内部过滤文件")

    print("[bulk-filter] 开始建立历史分子 ID 索引")
    conn = _open_sqlite(sqlite_path)
    try:
        conn.execute("DROP TABLE IF EXISTS baseline_molecules")
        conn.execute("DROP TABLE IF EXISTS accepted_molecules")
        conn.execute("CREATE TABLE baseline_molecules(id TEXT PRIMARY KEY, smiles TEXT, ismiles TEXT)")
        conn.execute("CREATE TABLE accepted_molecules(id TEXT PRIMARY KEY, smiles TEXT)")
        _index_baseline_molecules(conn, baseline_molecules)

        stats = {
            "input_rows": 0,
            "accepted_rows": 0,
            "skipped_existing_same_molecule": 0,
            "skipped_duplicate_in_new_batch": 0,
            "filtered_csv": filtered_csv,
        }
        _filter_new_input(conn, new_csv_file, filtered_csv, stats)
        _write_json(os.path.join(incremental_output_dir, FILTER_STATS_FILENAME), stats)
        print(
            "[bulk-filter] 完成: "
            f"input={stats['input_rows']}, accepted={stats['accepted_rows']}, "
            f"skip_existing={stats['skipped_existing_same_molecule']}, "
            f"skip_duplicate={stats['skipped_duplicate_in_new_batch']}"
        )
        return stats
    finally:
        conn.close()
        _remove_sqlite_files(sqlite_path)


def promote_incremental_output(baseline_output_dir: str, incremental_output_dir: str) -> dict:
    """Append a completed incremental package into the maintained baseline."""
    baseline_dir = os.path.realpath(baseline_output_dir)
    incremental_dir = os.path.realpath(incremental_output_dir)
    if baseline_dir == incremental_dir:
        raise ValueError("基线目录和增量目录不能相同")

    baseline_files = get_output_file_paths(baseline_dir)
    incremental_files = get_output_file_paths(incremental_dir)
    if not _has_data_rows(incremental_files["molecules"]):
        raise ValueError(f"增量目录缺少有效 molecule.csv: {incremental_files['molecules']}")

    fingerprint = _package_fingerprint(incremental_dir)
    manifest_path = os.path.join(baseline_dir, PROMOTION_MANIFEST_FILENAME)
    manifest = _read_manifest(manifest_path)
    if any(item.get("fingerprint") == fingerprint for item in manifest["promotions"]):
        print(f"[promote] 该增量包已经合并，跳过重复执行: fingerprint={fingerprint}")
        return {"already_promoted": True, "fingerprint": fingerprint, "files": {}}

    sqlite_path = os.path.join(incremental_dir, ".promote_baseline.sqlite")
    conn = _open_sqlite(sqlite_path)
    original_sizes: dict[str, int | None] = {}
    file_stats: dict[str, dict] = {}
    skipped_molecule_ids: set[str] = set()
    try:
        print("[promote] 第一步：校验并合并节点 CSV")
        for key in NODE_FILE_KEYS:
            stat = _merge_node_csv(
                conn,
                key,
                baseline_files[key],
                incremental_files[key],
                original_sizes,
                skipped_molecule_ids,
            )
            file_stats[os.path.basename(baseline_files[key])] = stat

        print("[promote] 第二步：追加关系 CSV")
        for key in CSV_HEADERS:
            if key in NODE_FILE_KEYS:
                continue
            stat = _append_csv(
                key,
                baseline_files[key],
                incremental_files[key],
                original_sizes,
            )
            file_stats[os.path.basename(baseline_files[key])] = stat

        print("[promote] 第三步：合并3D坐标")
        coords_stat = _append_coords(
            os.path.join(baseline_dir, COORDS_FILENAME),
            os.path.join(incremental_dir, COORDS_FILENAME),
            original_sizes,
            skipped_molecule_ids,
        )
        file_stats[COORDS_FILENAME] = coords_stat

        stale_indexes = _invalidate_indexes(baseline_dir)
        promotion = {
            "fingerprint": fingerprint,
            "incremental_dir": os.path.basename(incremental_dir),
            "promoted_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stale_indexes": stale_indexes,
            "files": file_stats,
        }
        manifest["promotions"].append(promotion)
        _write_json(manifest_path, manifest)
        print(
            "[promote] 基线合并完成: "
            f"baseline={baseline_output_dir}, incremental={incremental_output_dir}, "
            f"stale_indexes={stale_indexes or 'none'}"
        )
        return promotion
    except Exception:
        print("[promote] 合并失败，正在回滚已追加的基线文件")
        _rollback_files(original_sizes)
        raise
    finally:
        conn.close()
        _remove_sqlite_files(sqlite_path)


def _index_baseline_molecules(conn: sqlite3.Connection, molecule_csv: str) -> None:
    inserted = 0
    with open(molecule_csv, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mol_id = str(row.get("id:ID(molecule)", "")).strip()
            if not mol_id:
                continue
            smiles = str(row.get("SMILES", "")).strip()
            ismiles = str(row.get("ismiles", "")).strip()
            existing = conn.execute("SELECT smiles, ismiles FROM baseline_molecules WHERE id = ?", (mol_id,)).fetchone()
            if existing is not None:
                _ensure_same_molecule(mol_id, smiles, existing[0], existing[1], "历史基线内部")
                continue
            conn.execute("INSERT INTO baseline_molecules(id, smiles, ismiles) VALUES (?, ?, ?)", (mol_id, smiles, ismiles))
            inserted += 1
            if inserted % 100000 == 0:
                conn.commit()
                print(f"[bulk-filter] 已索引历史分子: {inserted}")
    conn.commit()
    print(f"[bulk-filter] 历史分子 ID 索引完成: {inserted}")


def _filter_new_input(conn: sqlite3.Connection, source_csv: str, filtered_csv: str, stats: dict) -> None:
    with open(source_csv, "r", encoding="utf-8", newline="") as src, open(
        filtered_csv, "w", encoding="utf-8", newline=""
    ) as dst:
        reader = csv.DictReader(src)
        if not reader.fieldnames:
            raise ValueError(f"新增 CSV 缺少表头: {source_csv}")
        id_col = _first_present_column(reader.fieldnames, INPUT_COLUMN_ALIASES["id:ID(molecule)"])
        smiles_col = _first_present_column(reader.fieldnames, INPUT_COLUMN_ALIASES["SMILES"])
        if not id_col or not smiles_col:
            raise ValueError("新增 CSV 必须包含分子 ID 和 SMILES 列")

        writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            stats["input_rows"] += 1
            mol_id = str(row.get(id_col, "")).strip()
            smiles = str(row.get(smiles_col, "")).strip()
            if not mol_id:
                raise ValueError(f"新增 CSV 第 {stats['input_rows']} 行缺少分子 ID")

            baseline = conn.execute(
                "SELECT smiles, ismiles FROM baseline_molecules WHERE id = ?",
                (mol_id,),
            ).fetchone()
            if baseline is not None:
                _ensure_same_molecule(mol_id, smiles, baseline[0], baseline[1], "历史基线")
                stats["skipped_existing_same_molecule"] += 1
                continue

            accepted = conn.execute("SELECT smiles FROM accepted_molecules WHERE id = ?", (mol_id,)).fetchone()
            if accepted is not None:
                _ensure_same_molecule(mol_id, smiles, accepted[0], "", "新增批次")
                stats["skipped_duplicate_in_new_batch"] += 1
                continue

            writer.writerow(row)
            conn.execute("INSERT INTO accepted_molecules(id, smiles) VALUES (?, ?)", (mol_id, smiles))
            stats["accepted_rows"] += 1
            if stats["input_rows"] % 100000 == 0:
                conn.commit()
                print(
                    f"[bulk-filter] 已扫描新增分子: {stats['input_rows']}, "
                    f"保留: {stats['accepted_rows']}, "
                    f"跳过: {stats['skipped_existing_same_molecule'] + stats['skipped_duplicate_in_new_batch']}"
                )
        conn.commit()


def _merge_node_csv(
    conn: sqlite3.Connection,
    file_key: str,
    baseline_csv: str,
    incremental_csv: str,
    original_sizes: dict[str, int | None],
    skipped_molecule_ids: set[str],
) -> dict:
    if not _has_data_rows(incremental_csv):
        return {"appended": 0, "skipped_existing": 0}

    file_name = os.path.basename(baseline_csv)
    table = "node_" + hashlib.sha256(file_key.encode("utf-8")).hexdigest()[:12]
    conn.execute(f"DROP TABLE IF EXISTS {table}")
    conn.execute(f"CREATE TABLE {table}(id TEXT PRIMARY KEY, row_json TEXT)")
    _ensure_baseline_file(baseline_csv, incremental_csv, original_sizes)

    print(
        "[promote] 节点文件开始: "
        f"{file_name}, baseline_size={_format_bytes(os.path.getsize(baseline_csv))}, "
        f"incremental_size={_format_bytes(os.path.getsize(incremental_csv))}"
    )
    indexed = 0
    index_start = time.time()
    with open(baseline_csv, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if row:
                conn.execute(f"INSERT OR IGNORE INTO {table}(id, row_json) VALUES (?, ?)", (row[0], json.dumps(row)))
                indexed += 1
                if indexed % PROMOTE_NODE_LOG_ROWS == 0:
                    conn.commit()
                    elapsed = max(time.time() - index_start, 1e-6)
                    print(
                        "[promote] 节点baseline索引进度: "
                        f"{file_name}, indexed={indexed}, rate={indexed/elapsed:.1f} row/s, "
                        f"elapsed={elapsed/60:.1f} min"
                    )
    conn.commit()
    print(
        "[promote] 节点baseline索引完成: "
        f"{file_name}, indexed={indexed}, elapsed={(time.time() - index_start)/60:.1f} min"
    )

    appended = 0
    skipped = 0
    scanned = 0
    append_start = time.time()
    with open(incremental_csv, "r", encoding="utf-8", newline="") as src, open(
        baseline_csv, "a", encoding="utf-8", newline=""
    ) as dst:
        reader = csv.reader(src)
        writer = csv.writer(dst)
        next(reader, None)
        for row in reader:
            if not row:
                continue
            scanned += 1
            existing = conn.execute(f"SELECT row_json FROM {table} WHERE id = ?", (row[0],)).fetchone()
            if existing is not None:
                existing_row = json.loads(existing[0])
                if file_key == "molecules":
                    _ensure_same_molecule(row[0], _row_value(row, 1), _row_value(existing_row, 1), "", "基线合并")
                    skipped_molecule_ids.add(row[0])
                elif not _node_rows_compatible(file_key, existing_row, row):
                    raise ValueError(f"节点 ID 冲突: file={os.path.basename(baseline_csv)}, id={row[0]}")
                skipped += 1
                continue
            writer.writerow(row)
            conn.execute(f"INSERT INTO {table}(id, row_json) VALUES (?, ?)", (row[0], json.dumps(row)))
            appended += 1
            if scanned % PROMOTE_NODE_LOG_ROWS == 0:
                conn.commit()
                elapsed = max(time.time() - append_start, 1e-6)
                print(
                    "[promote] 节点增量合并进度: "
                    f"{file_name}, scanned={scanned}, appended={appended}, skipped={skipped}, "
                    f"rate={scanned/elapsed:.1f} row/s, elapsed={elapsed/60:.1f} min"
                )
        dst.flush()
        os.fsync(dst.fileno())
    conn.commit()
    print(
        "[promote] 节点文件完成: "
        f"{file_name}, scanned={scanned}, appended={appended}, skipped={skipped}, "
        f"elapsed={(time.time() - append_start)/60:.1f} min"
    )
    return {"appended": appended, "skipped_existing": skipped}


def _append_csv(file_key: str, baseline_csv: str, incremental_csv: str, original_sizes: dict[str, int | None]) -> dict:
    if not _has_data_rows(incremental_csv):
        return {"appended": 0, "skipped_self_loops": 0}
    _ensure_baseline_file(baseline_csv, incremental_csv, original_sizes)
    _ensure_matching_headers(baseline_csv, incremental_csv)
    appended, skipped_self_loops = _append_without_header(
        baseline_csv,
        incremental_csv,
        skip_self_loops=file_key in MOLECULE_SELF_LOOP_EDGE_KEYS,
    )
    print(
        f"[promote] 关系文件完成: {os.path.basename(baseline_csv)}, "
        f"appended={appended}, skipped_self_loops={skipped_self_loops}"
    )
    return {"appended": appended, "skipped_self_loops": skipped_self_loops}


def _append_coords(baseline_csv: str, incremental_csv: str, original_sizes: dict[str, int | None], skipped_ids: set[str]) -> dict:
    if not _has_data_rows(incremental_csv):
        return {"appended": 0, "skipped_existing_molecule": 0}
    _ensure_baseline_file(baseline_csv, incremental_csv, original_sizes)
    _ensure_matching_headers(baseline_csv, incremental_csv)
    if not skipped_ids:
        appended, _ = _append_without_header(baseline_csv, incremental_csv)
        print(f"[promote] 3D坐标完成: appended={appended}, skipped=0")
        return {"appended": appended, "skipped_existing_molecule": 0}

    appended = 0
    skipped = 0
    scanned = 0
    start = time.time()
    file_name = os.path.basename(baseline_csv)
    print(
        "[promote] 3D坐标开始: "
        f"{file_name}, incremental_size={_format_bytes(os.path.getsize(incremental_csv))}, "
        f"skip_ids={len(skipped_ids)}"
    )
    with open(incremental_csv, "r", encoding="utf-8", newline="") as src, open(
        baseline_csv, "a", encoding="utf-8", newline=""
    ) as dst:
        reader = csv.reader(src)
        writer = csv.writer(dst)
        next(reader, None)
        for row in reader:
            if not row:
                continue
            scanned += 1
            if row[0] in skipped_ids:
                skipped += 1
                continue
            writer.writerow(row)
            appended += 1
            if scanned % PROMOTE_EDGE_LOG_ROWS == 0:
                elapsed = max(time.time() - start, 1e-6)
                print(
                    "[promote] 3D坐标进度: "
                    f"scanned={scanned}, appended={appended}, skipped={skipped}, "
                    f"rate={scanned/elapsed:.1f} row/s, elapsed={elapsed/60:.1f} min"
                )
        dst.flush()
        os.fsync(dst.fileno())
    print(f"[promote] 3D坐标完成: appended={appended}, skipped={skipped}, elapsed={(time.time() - start)/60:.1f} min")
    return {"appended": appended, "skipped_existing_molecule": skipped}


def _ensure_baseline_file(baseline_csv: str, incremental_csv: str, original_sizes: dict[str, int | None]) -> None:
    if baseline_csv in original_sizes:
        return
    os.makedirs(os.path.dirname(baseline_csv), exist_ok=True)
    original_sizes[baseline_csv] = os.path.getsize(baseline_csv) if os.path.exists(baseline_csv) else None
    if not os.path.exists(baseline_csv):
        with open(incremental_csv, "r", encoding="utf-8", newline="") as src, open(
            baseline_csv, "w", encoding="utf-8", newline=""
        ) as dst:
            header = src.readline()
            dst.write(header)
            dst.flush()
            os.fsync(dst.fileno())


def _ensure_matching_headers(baseline_csv: str, incremental_csv: str) -> None:
    with open(baseline_csv, "r", encoding="utf-8", newline="") as baseline_handle:
        baseline_header = baseline_handle.readline().rstrip("\r\n")
    with open(incremental_csv, "r", encoding="utf-8", newline="") as incremental_handle:
        incremental_header = incremental_handle.readline().rstrip("\r\n")
    if baseline_header != incremental_header:
        raise ValueError(
            "增量文件与基线CSV表头不一致，拒绝追加以避免损坏数据: "
            f"baseline={baseline_csv}, incremental={incremental_csv}, "
            f"baseline_header={baseline_header!r}, incremental_header={incremental_header!r}"
        )


def _append_without_header(baseline_csv: str, incremental_csv: str, skip_self_loops: bool = False) -> tuple[int, int]:
    appended = 0
    skipped_self_loops = 0
    file_name = os.path.basename(baseline_csv)
    start = time.time()
    print(
        "[promote] 关系追加开始: "
        f"{file_name}, incremental_size={_format_bytes(os.path.getsize(incremental_csv))}, "
        f"skip_self_loops={skip_self_loops}"
    )
    if not skip_self_loops:
        with open(incremental_csv, "rb") as src, open(baseline_csv, "ab") as dst:
            src.readline()
            bytes_copied = 0
            next_log_bytes = PROMOTE_EDGE_LOG_BYTES
            while True:
                chunk = src.read(16 * 1024 * 1024)
                if not chunk:
                    break
                dst.write(chunk)
                bytes_copied += len(chunk)
                appended += chunk.count(b"\n")
                if bytes_copied >= next_log_bytes:
                    elapsed = max(time.time() - start, 1e-6)
                    print(
                        "[promote] 关系追加进度: "
                        f"{file_name}, copied={_format_bytes(bytes_copied)}, appended~={appended}, "
                        f"throughput={_format_bytes(bytes_copied/elapsed)}/s, elapsed={elapsed/60:.1f} min"
                    )
                    next_log_bytes += PROMOTE_EDGE_LOG_BYTES
            dst.flush()
            os.fsync(dst.fileno())
        print(f"[promote] 关系追加写入完成: {file_name}, appended={appended}, elapsed={(time.time() - start)/60:.1f} min")
        return appended, skipped_self_loops

    scanned = 0
    with open(incremental_csv, "r", encoding="utf-8", newline="") as src, open(
        baseline_csv, "a", encoding="utf-8", newline=""
    ) as dst:
        reader = csv.reader(src)
        writer = csv.writer(dst)
        next(reader, None)
        for row in reader:
            if row:
                scanned += 1
                if skip_self_loops and len(row) >= 2 and row[0] == row[1]:
                    skipped_self_loops += 1
                    continue
                writer.writerow(row)
                appended += 1
                if scanned % PROMOTE_EDGE_LOG_ROWS == 0:
                    elapsed = max(time.time() - start, 1e-6)
                    print(
                        "[promote] 关系追加进度: "
                        f"{file_name}, scanned={scanned}, appended={appended}, "
                        f"skipped_self_loops={skipped_self_loops}, rate={scanned/elapsed:.1f} row/s, "
                        f"elapsed={elapsed/60:.1f} min"
                    )
        dst.flush()
        os.fsync(dst.fileno())
    print(
        "[promote] 关系追加写入完成: "
        f"{file_name}, scanned={scanned}, appended={appended}, "
        f"skipped_self_loops={skipped_self_loops}, elapsed={(time.time() - start)/60:.1f} min"
    )
    return appended, skipped_self_loops


def _format_bytes(num_bytes: float) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{value:.1f}{unit}"
        value /= 1024.0


def _node_rows_compatible(file_key: str, existing_row: list[str], new_row: list[str]) -> bool:
    """Return whether duplicate node IDs can be treated as the same graph node.

    Some node files contain derived attributes. For example the same scaffold
    SMILES may appear as a concrete scaffold in one batch and as a generic
    scaffold in another batch. The graph identity is still the scaffold ID, so
    promotion should not fail just because the derived is_generic flag differs.
    """
    if existing_row == new_row:
        return True
    if not existing_row or not new_row or existing_row[0] != new_row[0]:
        return False
    if file_key == "scaffold_nodes":
        return _row_value(existing_row, 1) == _row_value(new_row, 1)
    if file_key == "formula_nodes":
        return _row_value(existing_row, 1) == _row_value(new_row, 1)
    return False


def _invalidate_indexes(baseline_dir: str) -> str | None:
    index_dir = os.path.join(baseline_dir, "indexes")
    if not os.path.isdir(index_dir):
        return None
    stale_root = os.path.join(baseline_dir, "stale_indexes")
    os.makedirs(stale_root, exist_ok=True)
    suffix = time.strftime("%Y%m%d_%H%M%S")
    stale_dir = os.path.join(stale_root, f"indexes_{suffix}")
    counter = 1
    while os.path.exists(stale_dir):
        counter += 1
        stale_dir = os.path.join(stale_root, f"indexes_{suffix}_{counter}")
    shutil.move(index_dir, stale_dir)
    print(f"[promote] 已将旧索引标记为失效: {stale_dir}")
    return os.path.relpath(stale_dir, baseline_dir)


def _rollback_files(original_sizes: dict[str, int | None]) -> None:
    for path, size in original_sizes.items():
        try:
            if size is None:
                if os.path.exists(path):
                    os.remove(path)
            else:
                with open(path, "r+b") as f:
                    f.truncate(size)
        except Exception as exc:
            print(f"[promote] 回滚失败，需要人工检查: file={path}, error={exc}")


def _ensure_same_molecule(mol_id: str, new_smiles: str, existing_smiles: str, existing_ismiles: str, source: str) -> None:
    new_identity = _canonical_smiles(new_smiles)
    existing_identity = _canonical_smiles(existing_smiles)
    if not existing_identity:
        existing_identity = str(existing_ismiles or "").strip()
    if not new_identity or not existing_identity or new_identity != existing_identity:
        raise ValueError(
            f"分子 ID 冲突: id={mol_id}, source={source}, "
            f"existing_smiles={existing_smiles}, new_smiles={new_smiles}"
        )


def _canonical_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(str(smiles or "").strip())
    return Chem.MolToSmiles(mol, canonical=True) if mol is not None else ""


def _first_present_column(columns: list[str], candidates: list[str]) -> str | None:
    return next((name for name in candidates if name in columns), None)


def _row_value(row: list[str], index: int) -> str:
    return row[index] if index < len(row) else ""


def _open_sqlite(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def _remove_sqlite_files(path: str) -> None:
    for candidate in (path, path + "-wal", path + "-shm"):
        try:
            if os.path.exists(candidate):
                os.remove(candidate)
        except Exception as exc:
            print(f"[cleanup] 临时 SQLite 文件删除失败，可人工清理: file={candidate}, error={exc}")


def _has_data_rows(path: str) -> bool:
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return False
    with open(path, "r", encoding="utf-8", newline="") as f:
        f.readline()
        return bool(f.readline())


def _package_fingerprint(incremental_dir: str) -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(incremental_dir).glob("*.csv")):
        stat = path.stat()
        digest.update(path.name.encode("utf-8"))
        digest.update(str(stat.st_size).encode("ascii"))
        with path.open("rb") as f:
            digest.update(f.read(65536))
            if stat.st_size > 65536:
                f.seek(max(0, stat.st_size - 65536))
                digest.update(f.read(65536))
    return digest.hexdigest()


def _read_manifest(path: str) -> dict:
    if not os.path.exists(path):
        return {"promotions": []}
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict) or not isinstance(payload.get("promotions"), list):
        raise ValueError(f"基线合并记录格式错误: {path}")
    return payload


def _write_json(path: str, payload: dict) -> None:
    temp_path = path + ".tmp"
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp_path, path)
