import gc
import csv
import json
import os

import pandas as pd
from tqdm import tqdm

from .chemistry_utils import get_ismiles
from .constants import CSV_HEADERS


INPUT_COLUMN_ALIASES = {
    "id:ID(molecule)": ["id:ID(molecule)", "ID", "unique_identification", "pic_id", "molecule_id", "id"],
    "SMILES": ["SMILES", "canonical_smiles", "smiles", "ismiles"],
}


def normalize_input_columns(chunk):
    rename_map = {}
    missing_targets = []

    for target, candidates in INPUT_COLUMN_ALIASES.items():
        matched = next((col for col in candidates if col in chunk.columns), None)
        if matched is None:
            missing_targets.append(f"{target} ({'/'.join(candidates)})")
            continue
        if matched != target:
            rename_map[matched] = target

    if missing_targets:
        raise ValueError(f"CSV文件缺少必要的列: {', '.join(missing_targets)}")

    if rename_map:
        chunk = chunk.rename(columns=rename_map)
    return chunk


def csv_has_column(csv_file, column_name):
    try:
        header = pd.read_csv(csv_file, nrows=0)
    except Exception:
        return False
    return column_name in header.columns


def normalize_smiles_value(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    return str(value).strip()


def _input_csv_usecols(include_geometry=False, preserve_extra_columns=False):
    if preserve_extra_columns:
        return None

    selected = set()
    for candidates in INPUT_COLUMN_ALIASES.values():
        selected.update(candidates)
    if include_geometry:
        selected.add("geometry")
    return lambda col: col in selected


def stream_input_chunks(
    csv_file,
    batch_size=10000,
    include_geometry=False,
    preserve_extra_columns=False,
    log_prefix="stream_input_chunks",
):
    chunk_index = 0
    total_rows = 0
    print(f"开始流式读取输入CSV: {csv_file}, chunksize={batch_size}")
    for chunk in pd.read_csv(
        csv_file,
        chunksize=batch_size,
        usecols=_input_csv_usecols(include_geometry=include_geometry, preserve_extra_columns=preserve_extra_columns),
    ):
        chunk_index += 1
        chunk = normalize_input_columns(chunk)
        chunk["SMILES"] = chunk["SMILES"].map(normalize_smiles_value)
        total_rows += len(chunk)
        print(f"[{log_prefix}] 已读取第 {chunk_index} 批, 当前批 {len(chunk)} 行, 累计 {total_rows} 行")
        yield chunk, chunk_index, total_rows
    print(f"输入CSV处理完成: 总批次 {chunk_index}, 总行数 {total_rows}")


def process_csv_file(csv_file, batch_size=10000):
    try:
        for chunk, chunk_index, _ in stream_input_chunks(
            csv_file,
            batch_size=batch_size,
            include_geometry=False,
            preserve_extra_columns=True,
            log_prefix="process_csv_file",
        ):
            formulas = []
            ismiles_list = []
            for smiles in chunk["SMILES"]:
                try:
                    from rdkit import Chem
                    from rdkit.Chem import rdMolDescriptors

                    mol = Chem.MolFromSmiles(smiles)
                    if mol:
                        formula = rdMolDescriptors.CalcMolFormula(mol)
                        ismiles = get_ismiles(mol)
                        formulas.append(formula)
                        ismiles_list.append(ismiles)
                    else:
                        formulas.append("")
                        ismiles_list.append("")
                except Exception:
                    formulas.append("")
                    ismiles_list.append("")

            chunk["formula"] = formulas
            chunk["ismiles"] = ismiles_list
            print(f"[process_csv_file] 第 {chunk_index} 批已完成 formula/ismiles 计算")
            yield chunk

            gc.collect()

    except Exception as e:
        print(f"处理CSV文件时出错: {e}")
        return None


def extract_geometry_to_coords_csv(csv_file, coords_file, batch_size=10000):
    os.makedirs(os.path.dirname(coords_file), exist_ok=True)

    total_written = 0
    usable_molecules = 0
    chunk_index = 0
    total_rows = 0

    with open(coords_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["molecule_id", "atom_index", "x", "y", "z"])

        for chunk, chunk_index, total_rows in tqdm(
            stream_input_chunks(csv_file, batch_size=batch_size, include_geometry=True, log_prefix="extract_geometry_input"),
            desc="提取geometry坐标",
        ):
            if "geometry" not in chunk.columns:
                raise ValueError("输入CSV缺少 geometry 列，无法自动提取3D坐标")

            for mol_id, geometry_raw in chunk[["id:ID(molecule)", "geometry"]].itertuples(index=False, name=None):
                if not isinstance(geometry_raw, str) or not geometry_raw:
                    continue
                try:
                    geometry = json.loads(geometry_raw)
                except Exception:
                    continue

                positions = []
                if isinstance(geometry, dict):
                    positions = geometry.get("atomic_positions") or []
                elif isinstance(geometry, list):
                    positions = geometry

                if not isinstance(positions, list) or not positions:
                    continue

                wrote_current = 0
                for atom_index, atom in enumerate(positions):
                    if not isinstance(atom, dict):
                        continue
                    try:
                        x = float(atom["x"])
                        y = float(atom["y"])
                        z = float(atom["z"])
                    except Exception:
                        continue
                    writer.writerow([str(mol_id), atom_index, x, y, z])
                    total_written += 1
                    wrote_current += 1

                if wrote_current > 0:
                    usable_molecules += 1

            print(
                f"[extract_geometry] 第 {chunk_index} 批完成, 当前批 {len(chunk)} 行, "
                f"累计分子 {total_rows}, 可用3D分子 {usable_molecules}, 坐标行 {total_written}"
            )

    return {"coords_rows": total_written, "usable_molecules": usable_molecules, "coords_file": coords_file}


def save_dataframe_chunks(df_chunks, filepath):
    header = True

    if isinstance(df_chunks, pd.DataFrame):
        df_chunks.to_csv(filepath, index=False)
        return

    chunk_index = 0
    total_rows = 0
    print(f"开始写出CSV: {filepath}")
    for chunk in tqdm(df_chunks, desc=f"保存数据到 {os.path.basename(filepath)}"):
        if chunk is None or len(chunk) == 0:
            continue
        chunk_index += 1
        total_rows += len(chunk)
        chunk.to_csv(filepath, mode="a" if not header else "w", header=header, index=False)
        header = False
        print(f"[save_dataframe_chunks] 已写入第 {chunk_index} 批, 当前批 {len(chunk)} 行, 累计 {total_rows} 行")
        gc.collect()
    print(f"CSV写出完成: {filepath}, 总批次 {chunk_index}, 总行数 {total_rows}")


def get_output_file_paths(output_dir):
    os.makedirs(output_dir, exist_ok=True)

    return {
        "molecules": os.path.join(output_dir, "molecule.csv"),
        "atoms": os.path.join(output_dir, "atom.csv"),
        "contain_edges": os.path.join(output_dir, "contain.csv"),
        "bond_edges": os.path.join(output_dir, "bond.csv"),
        "replacement": os.path.join(output_dir, "replacement_edges.csv"),
        "scaffold_nodes": os.path.join(output_dir, "scaffold.csv"),
        "functional_group_nodes": os.path.join(output_dir, "functional_group.csv"),
        "formula_nodes": os.path.join(output_dir, "formula.csv"),
        "molecule_scaffold_edges": os.path.join(output_dir, "molecule_scaffold.csv"),
        "scaffold_generalization_edges": os.path.join(output_dir, "scaffold_generalization.csv"),
        "molecule_functional_group_edges": os.path.join(output_dir, "molecule_functional_group.csv"),
        "molecule_formula_edges": os.path.join(output_dir, "molecule_formula.csv"),
        "isomer_edges": os.path.join(output_dir, "isomer.csv"),
        "similarity_edges": os.path.join(output_dir, "similarity.csv"),
        "similarity_directed_edges": os.path.join(output_dir, "similarity_2d_directed.csv"),
        "similarity_audit_json": os.path.join(output_dir, "similarity_2d_audit.json"),
        "similarity_3d_edges": os.path.join(output_dir, "similarity_3d.csv"),
        "similarity_3d_directed_edges": os.path.join(output_dir, "similarity_3d_directed.csv"),
        "similarity_3d_failures": os.path.join(output_dir, "similarity_3d_failures.csv"),
        "similarity_3d_audit_json": os.path.join(output_dir, "similarity_3d_audit.json"),
        "complete_similarity_edges": os.path.join(output_dir, "complete_similarity.csv"),
        "complete_similarity_3d_edges": os.path.join(output_dir, "complete_similarity_3d.csv"),
        "substructure_edges": os.path.join(output_dir, "substructure.csv"),
        "reaction_template_nodes": os.path.join(output_dir, "reaction_template.csv"),
        "molecule_template_edges": os.path.join(output_dir, "molecule_template.csv"),
        "template_product_edges": os.path.join(output_dir, "template_product.csv"),
        "transform_edges": os.path.join(output_dir, "transform.csv"),
        "relation_timing_json": os.path.join(output_dir, "relation_timing.json"),
    }


def create_csv_writers(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    output_files = get_output_file_paths(output_dir)

    for file_type, header in CSV_HEADERS.items():
        with open(output_files[file_type], "w") as f:
            f.write(header)

    return output_files


def reset_csv_files_with_headers(output_files, file_keys):
    for file_key in file_keys:
        header = CSV_HEADERS.get(file_key)
        if header is None or file_key not in output_files:
            continue
        with open(output_files[file_key], "w") as f:
            f.write(header)


def ensure_csv_files_with_headers(output_files, file_keys):
    for file_key in file_keys:
        header = CSV_HEADERS.get(file_key)
        if header is None or file_key not in output_files:
            continue
        path = output_files[file_key]
        if os.path.exists(path) and os.path.getsize(path) > 0:
            continue
        with open(path, "w") as f:
            f.write(header)


def write_relation_timing_json(output_json_path, timing_payload):
    try:
        with open(output_json_path, "w") as f:
            json.dump(timing_payload, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"写入关系耗时JSON失败: {e}")


def read_existing_column_values(filepath, column_name):
    if not os.path.exists(filepath) or os.path.getsize(filepath) == 0:
        return set()

    values = set()
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if column_name not in (reader.fieldnames or []):
                return values
            for row in reader:
                value = str(row.get(column_name, "")).strip()
                if value:
                    values.add(value)
    except Exception:
        return set()
    return values


def append_molecule_row(filepath, mol_id, smiles, formula, ismiles):
    with open(filepath, "a", encoding="utf-8") as f:
        f.write(f"{mol_id},{smiles},{formula},{ismiles}\n")
