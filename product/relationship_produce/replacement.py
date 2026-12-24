import gc
import multiprocessing
import os
import time
from typing import Iterator, Optional

import pandas as pd
from rdkit import Chem
from tqdm import tqdm

from .chemistry_utils import (
    get_exact_atom_count,
    get_heavy_atom_index_map,
    get_replaceable_h_positions,
    replace_hydrogen,
)
from .constants import COMMON_FUNCTIONAL_GROUPS
from .io_utils import normalize_smiles_value, stream_input_chunks
from .memory_monitor import get_peak_memory, monitor_memory_usage

REPLACEMENT_CANONICAL_SMILES_SET = None
REPLACEMENT_SMILES_TO_ID = None
REPLACEMENT_FUNCTIONAL_GROUPS = None


def _init_replacement_worker(canonical_smiles_set, smiles_to_id, functional_groups):
    global REPLACEMENT_CANONICAL_SMILES_SET, REPLACEMENT_SMILES_TO_ID, REPLACEMENT_FUNCTIONAL_GROUPS
    REPLACEMENT_CANONICAL_SMILES_SET = canonical_smiles_set
    REPLACEMENT_SMILES_TO_ID = smiles_to_id
    REPLACEMENT_FUNCTIONAL_GROUPS = functional_groups


def process_molecule_optimized(args):
    start_time = time.time()

    if len(args) == 2:
        orig_smiles, mol_id = args
        canonical_smiles_set = REPLACEMENT_CANONICAL_SMILES_SET
        smiles_to_id = REPLACEMENT_SMILES_TO_ID
        functional_groups = REPLACEMENT_FUNCTIONAL_GROUPS
    else:
        orig_smiles, mol_id, canonical_smiles_set, smiles_to_id, functional_groups = args

    mol = Chem.MolFromSmiles(orig_smiles)
    if mol is None:
        return [], 0.0

    orig_heavy_atom_map = get_heavy_atom_index_map(mol)
    replacements = []
    h_positions = get_replaceable_h_positions(mol)

    if not h_positions:
        return [], time.time() - start_time

    orig_canonical_smiles = Chem.MolToSmiles(mol, canonical=True)

    current_fg_targets = set()
    for fg_smiles, fg_mol, fg_formula in functional_groups:
        current_fg_targets.clear()

        for atom_idx in h_positions:
            if atom_idx not in orig_heavy_atom_map:
                continue

            new_mol, source_atom_idx, _ = replace_hydrogen(mol, atom_idx, fg_mol)
            if new_mol is None or source_atom_idx == -1:
                continue

            try:
                from_index = orig_heavy_atom_map.get(source_atom_idx, -1) + 1
                if from_index == 0:
                    continue

                new_smiles = Chem.MolToSmiles(new_mol, canonical=True)
                if new_smiles in current_fg_targets:
                    continue

                if new_smiles in canonical_smiles_set and new_smiles != orig_canonical_smiles:
                    target_id = smiles_to_id.get(new_smiles)
                    if target_id:
                        replacements.append((mol_id, target_id, fg_smiles, fg_formula, from_index))
                        current_fg_targets.add(new_smiles)
            except Exception:
                continue

    return replacements, time.time() - start_time


def _within_heavy_atom_limit(mol, limit_heavy_atom_num):
    if mol is None:
        return False
    if limit_heavy_atom_num is None:
        return True
    return mol.GetNumHeavyAtoms() < limit_heavy_atom_num


def find_efficient_h_replacements_stream(
    molecules_df,
    output_dir,
    output_files,
    n_processes=None,
    batch_size=1000,
    limit_heavy_atom_num=10,
    checkpoint_file=None,
    csv_file: Optional[str] = None,
    csv_read_batch_size=10000,
):
    print("开始高效寻找氢替换关系（流处理优化版）...")

    processed_molecules = set()
    if checkpoint_file and os.path.exists(checkpoint_file):
        try:
            with open(checkpoint_file, "r") as f:
                processed_molecules = {line.strip() for line in f.readlines() if line.strip()}
            print(f"从检查点文件加载了 {len(processed_molecules)} 个已处理的分子ID")
        except Exception as e:
            print(f"读取检查点文件时出错: {e}")

    if checkpoint_file:
        checkpoint_dir = os.path.dirname(checkpoint_file)
        if checkpoint_dir and not os.path.exists(checkpoint_dir):
            os.makedirs(checkpoint_dir, exist_ok=True)

    print("准备官能团...")
    functional_groups = []
    for fg_smiles in COMMON_FUNCTIONAL_GROUPS:
        fg_mol = Chem.MolFromSmiles(fg_smiles)
        if fg_mol:
            functional_groups.append((fg_smiles, fg_mol, get_exact_atom_count(fg_smiles)))

    found_replacements = 0
    total_molecules = 0
    skipped_molecules = 0
    invalid_molecule_rows = 0
    invalid_molecule_id_rows = 0
    total_process_time = 0.0
    max_process_time = 0.0

    smiles_to_id = {}
    canonical_smiles_set = set()
    scanned_rows_index = 0
    scanned_rows_process = 0

    def iter_chunks() -> Iterator[pd.DataFrame]:
        # Prefer re-reading from csv_file so we can do two-pass processing without materializing all chunks in memory.
        if csv_file:
            for chunk, _, _ in stream_input_chunks(
                csv_file,
                batch_size=csv_read_batch_size,
                include_geometry=False,
                log_prefix="replacement_input",
            ):
                if chunk is not None and len(chunk) > 0:
                    yield chunk
            return

        if isinstance(molecules_df, pd.DataFrame):
            yield molecules_df
            return

        if molecules_df is None:
            raise ValueError("molecules_df 与 csv_file 不能同时为空")

        for chunk in molecules_df:
            if chunk is not None and len(chunk) > 0:
                yield chunk

    for chunk in tqdm(iter_chunks(), desc="构建索引"):
        scanned_rows_index += len(chunk)
        for _, row in chunk.iterrows():
            mol_id = row["id:ID(molecule)"]
            smiles = normalize_smiles_value(row["SMILES"])
            if not smiles:
                invalid_molecule_rows += 1
                continue
            mol = Chem.MolFromSmiles(smiles)
            if mol:
                canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
                smiles_to_id[canonical_smiles] = mol_id
                canonical_smiles_set.add(canonical_smiles)
                total_molecules += 1
            else:
                invalid_molecule_rows += 1

    gc.collect()

    print(f"索引中有 {total_molecules} 个有效分子")
    print(f"当前内存使用: {monitor_memory_usage():.2f} MB, 峰值: {get_peak_memory():.2f} MB")

    if total_molecules == 0:
        print("没有可处理的有效分子，退出替换关系计算")
        return 0

    start_time = time.time()

    if n_processes is None:
        n_processes = min(multiprocessing.cpu_count(), 8)

    print(f"使用 {n_processes} 个进程并行处理...")

    now_process_molecule = 0
    with open(output_files["replacement"], "a") as f:
        def update_checkpoint():
            if checkpoint_file:
                try:
                    temp_checkpoint_file = f"{checkpoint_file}.temp"
                    with open(temp_checkpoint_file, "w") as cf:
                        for mol_id in sorted(processed_molecules):
                            cf.write(f"{mol_id}\n")
                    os.replace(temp_checkpoint_file, checkpoint_file)
                    print(f"更新检查点文件: {len(processed_molecules)} 个已处理分子")
                except Exception as e:
                    print(f"更新检查点文件时出错: {e}")

        try:
            with multiprocessing.Pool(
                processes=n_processes,
                initializer=_init_replacement_worker,
                initargs=(canonical_smiles_set, smiles_to_id, functional_groups),
            ) as pool:
                for chunk in tqdm(iter_chunks(), desc="处理分子批次"):
                    scanned_rows_process += len(chunk)
                    for i in range(0, len(chunk), batch_size):
                        batch_tasks = []
                        sub_chunk = chunk.iloc[i : i + batch_size]

                        for _, row in sub_chunk.iterrows():
                            mol_id = str(row["id:ID(molecule)"]).strip()
                            if not mol_id:
                                invalid_molecule_id_rows += 1
                                skipped_molecules += 1
                                continue

                            if mol_id in processed_molecules:
                                skipped_molecules += 1
                                continue

                            smiles = normalize_smiles_value(row["SMILES"])
                            if not smiles:
                                invalid_molecule_rows += 1
                                continue
                            mol = Chem.MolFromSmiles(smiles)
                            if _within_heavy_atom_limit(mol, limit_heavy_atom_num):
                                canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
                                batch_tasks.append((canonical_smiles, mol_id))
                            elif mol is None:
                                invalid_molecule_rows += 1

                        if not batch_tasks:
                            continue

                        batch_results = pool.map(process_molecule_optimized, batch_tasks)

                        for idx, result_tuple in enumerate(batch_results):
                            result_list, process_time = result_tuple
                            mol_id = batch_tasks[idx][1]

                            total_process_time += process_time
                            max_process_time = max(max_process_time, process_time)

                            for source_id, target_id, fg_smiles, fg_formula, replace_atom in result_list:
                                if isinstance(replace_atom, int) and replace_atom > 0:
                                    f.write(f"{source_id},{target_id},{fg_smiles},{fg_formula},{replace_atom}\n")
                                    found_replacements += 1

                            processed_molecules.add(str(mol_id))

                        now_process_molecule += len(batch_tasks)
                        del batch_tasks
                        del batch_results
                        gc.collect()

                        memory_mb = monitor_memory_usage()
                        avg_compute_time = total_process_time / max(1, now_process_molecule) * 1000
                        avg_wall_time = (time.time() - start_time) / max(1, now_process_molecule) * 1000

                        print(
                            f"内存使用: {memory_mb:.1f} MB, 峰值: {get_peak_memory():.1f} MB, 替换关系数: {found_replacements}"
                        )
                        print(
                            f"处理时间: 纯计算平均 {avg_compute_time:.2f} ms/分子, "
                            f"wall平均 {avg_wall_time:.2f} ms/分子, 最长 {max_process_time*1000:.2f} ms"
                        )
                        print(
                            f"已扫描输入(第二遍): {scanned_rows_process}, 已处理候选: {now_process_molecule}, "
                            f"已跳过: {skipped_molecules}, 总进度: {(now_process_molecule+skipped_molecules)/total_molecules*100:.2f}%"
                        )

                        if now_process_molecule % 100 == 0 or i + batch_size >= len(chunk):
                            update_checkpoint()

        except KeyboardInterrupt:
            print("\n检测到用户中断，保存检查点后退出...")
            update_checkpoint()
            return found_replacements
        except Exception as e:
            print(f"\n处理过程中出现错误: {e}")
            update_checkpoint()
            raise

    elapsed_time = time.time() - start_time
    print(f"总共处理了 {now_process_molecule} 个分子，跳过了 {skipped_molecules} 个已处理的分子")
    print(f"无效分子行: {invalid_molecule_rows}, 无效ID行: {invalid_molecule_id_rows}")
    print(f"找到的分子替换关系数: {found_replacements:,}")
    print(f"已保存替换关系到 {output_files['replacement']}")
    print(f"处理耗时: {elapsed_time:.2f} 秒, 平均每分子 {total_process_time/max(1,now_process_molecule)*1000:.2f} ms")

    return found_replacements


def find_incremental_h_replacements(existing_records, new_record, output_files, limit_heavy_atom_num=10):
    start_time = time.time()
    print("开始增量寻找氢替换关系...")

    functional_groups = []
    for fg_smiles in COMMON_FUNCTIONAL_GROUPS:
        fg_mol = Chem.MolFromSmiles(fg_smiles)
        if fg_mol:
            functional_groups.append((fg_smiles, fg_mol, get_exact_atom_count(fg_smiles)))

    smiles_to_id = {rec["canonical_smiles"]: rec["mol_id"] for rec in existing_records}
    canonical_smiles_set = set(smiles_to_id.keys())
    smiles_to_id[new_record["canonical_smiles"]] = new_record["mol_id"]
    canonical_smiles_set.add(new_record["canonical_smiles"])

    replacement_edges = []

    if _within_heavy_atom_limit(new_record["mol"], limit_heavy_atom_num):
        direct_edges, _ = process_molecule_optimized(
            (
                new_record["canonical_smiles"],
                new_record["mol_id"],
                canonical_smiles_set,
                smiles_to_id,
                functional_groups,
            )
        )
        replacement_edges.extend(direct_edges)

    for rec in existing_records:
        mol = rec["mol"]
        if not _within_heavy_atom_limit(mol, limit_heavy_atom_num):
            continue
        candidate_edges, _ = process_molecule_optimized(
            (
                rec["canonical_smiles"],
                rec["mol_id"],
                canonical_smiles_set,
                smiles_to_id,
                functional_groups,
            )
        )
        for edge in candidate_edges:
            if edge[1] == new_record["mol_id"]:
                replacement_edges.append(edge)

    dedup_edges = []
    seen = set()
    for edge in replacement_edges:
        if edge not in seen:
            seen.add(edge)
            dedup_edges.append(edge)

    with open(output_files["replacement"], "a") as f:
        for source_id, target_id, fg_smiles, fg_formula, replace_atom in dedup_edges:
            f.write(f"{source_id},{target_id},{fg_smiles},{fg_formula},{replace_atom}\n")

    elapsed_time = time.time() - start_time
    print(f"增量替换关系数: {len(dedup_edges)}")
    print(f"增量替换关系耗时: {elapsed_time:.2f} 秒")
    return {
        "duration_seconds": round(elapsed_time, 4),
        "counts": {"replacement_edges": len(dedup_edges)},
    }
