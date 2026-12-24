from __future__ import annotations

import multiprocessing
import os
import time

from .chemistry_utils import get_ismiles
from .core.config import RuntimeConfig, with_runtime_overrides
from .core.output import resolve_relation_file_keys
from .core.records import build_molecule_record, load_molecule_records
from .io_utils import (
    append_molecule_row,
    create_csv_writers,
    csv_has_column,
    ensure_csv_files_with_headers,
    extract_geometry_to_coords_csv,
    get_output_file_paths,
    process_csv_file,
    reset_csv_files_with_headers,
    save_dataframe_chunks,
    write_relation_timing_json,
)
from .memory_monitor import get_peak_memory, monitor_memory_usage, start_memory_monitor, stop_memory_monitor
from .edge_generators import rebuild_similarity_2d_index, rebuild_similarity_3d_index
from .bulk_incremental import generate_bulk_cross_relationships
from .baseline_merge import prepare_bulk_incremental_input, promote_incremental_output
from .relationships import generate_additional_relationships, generate_incremental_additional_relationships
from .replacement import find_efficient_h_replacements_stream, find_incremental_h_replacements


def run_additional_relationships_only(output_dir, config: RuntimeConfig):
    start_memory_monitor()
    runtime_config = _maybe_attach_existing_output_coords(output_dir, config)
    output_files = get_output_file_paths(output_dir)
    molecule_csv = output_files["molecules"]

    if not os.path.exists(molecule_csv) or os.path.getsize(molecule_csv) == 0:
        print(f"错误: 找不到可复用的分子文件 {molecule_csv}，请先执行全量流程生成该文件")
        stop_memory_monitor()
        return False

    relation_file_keys = resolve_relation_file_keys(config.selected_additional_relations)
    # Substructure parts are resumable. Keep the last completed relation visible
    # until all new parts have been merged and atomically published.
    reset_file_keys = [key for key in relation_file_keys if key != "substructure_edges"]
    reset_csv_files_with_headers(output_files, reset_file_keys)
    if "substructure_edges" in relation_file_keys:
        ensure_csv_files_with_headers(output_files, ["substructure_edges"])
    selected_relations = set(config.selected_additional_relations or {"similarity", "similarity_3d"})
    if "similarity" in selected_relations and os.path.exists(output_files["similarity_audit_json"]):
        os.remove(output_files["similarity_audit_json"])
    if "similarity_3d" in selected_relations and os.path.exists(output_files["similarity_3d_audit_json"]):
        os.remove(output_files["similarity_3d_audit_json"])

    print("仅执行增强关系阶段（复用 molecule.csv）...")
    if runtime_config.selected_additional_relations:
        print(f"将执行指定关系: {', '.join(runtime_config.selected_additional_relations)}")

    additional_timing = generate_additional_relationships(output_files, runtime_config)
    timing_report = {
        "mode": "only_additional_relationships",
        "step_relation_timing": {"additional_relationships": additional_timing or {}},
        "memory": {"peak_mb": round(get_peak_memory(), 2)},
    }
    write_relation_timing_json(output_files["relation_timing_json"], timing_report)
    peak_memory = stop_memory_monitor()
    print(f"仅增强关系阶段完成，内存峰值: {peak_memory:.2f} MB")
    return True


def run_batch_pipeline(csv_file, output_dir, config: RuntimeConfig):
    start_memory_monitor()
    relation_timing_report = {"step_relation_timing": {}}
    output_files = create_csv_writers(output_dir)
    worker_count = _resolve_worker_count(config.processing.cpu_percent)
    runtime_config = _maybe_prepare_embedded_3d_coords(csv_file, output_dir, config)
    checkpoint_file = _resolve_checkpoint_file(runtime_config.processing.checkpoint_file, output_dir)
    print(f"运行模式: batch")
    print(f"输入文件: {csv_file}")
    print(f"输出目录: {output_dir}")
    print(f"replacement 进程数: {worker_count}")
    print(f"增强关系集合: {list(runtime_config.selected_additional_relations or [])}")

    print("第一步：正在处理CSV文件...")
    molecules_chunks = process_csv_file(csv_file, batch_size=runtime_config.processing.csv_batch_size)

    print("保存分子数据...")
    save_dataframe_chunks(molecules_chunks, output_files["molecules"])
    print(f"步骤1完成，当前内存使用: {monitor_memory_usage():.2f} MB, 峰值: {get_peak_memory():.2f} MB")

    print("\n第三步：计算分子间的氢替换关系...")
    replacement_start = time.time()
    find_efficient_h_replacements_stream(
        None,
        output_dir,
        output_files,
        n_processes=worker_count,
        batch_size=max(1, runtime_config.processing.csv_batch_size // 10),
        limit_heavy_atom_num=runtime_config.replacement.limit_heavy_atom_num,
        checkpoint_file=checkpoint_file,
        csv_file=csv_file,
        csv_read_batch_size=runtime_config.processing.csv_batch_size,
    )
    relation_timing_report["step_relation_timing"]["replacement"] = {
        "duration_seconds": round(time.time() - replacement_start, 4)
    }

    print(f"步骤3完成，当前内存使用: {monitor_memory_usage():.2f} MB, 峰值: {get_peak_memory():.2f} MB")
    print("\n第四步：生成增强关系...")
    additional_timing = generate_additional_relationships(output_files, runtime_config)
    relation_timing_report["step_relation_timing"]["additional_relationships"] = additional_timing or {}
    relation_timing_report["memory"] = {"peak_mb": round(get_peak_memory(), 2)}
    write_relation_timing_json(output_files["relation_timing_json"], relation_timing_report)
    print(f"关系耗时统计已保存到: {output_files['relation_timing_json']}")

    peak_memory = stop_memory_monitor()
    print("\n处理流程完成")
    print(f"内存峰值: {peak_memory:.2f} MB")
    return True


def run_incremental_relationships(output_dir, molecule_id, smiles, config: RuntimeConfig | None = None):
    runtime_config = config or RuntimeConfig()
    start_memory_monitor()
    output_files = get_output_file_paths(output_dir)
    molecule_csv = output_files["molecules"]

    if not os.path.exists(molecule_csv) or os.path.getsize(molecule_csv) == 0:
        print(f"错误: 找不到可复用的分子文件 {molecule_csv}，请先执行全量流程生成该文件")
        stop_memory_monitor()
        return False

    existing_records = load_molecule_records(molecule_csv)
    existing_ids = {rec["mol_id"] for rec in existing_records}
    if str(molecule_id) in existing_ids:
        print(f"错误: 分子ID已存在于当前库中: {molecule_id}")
        stop_memory_monitor()
        return False

    new_record = build_molecule_record(molecule_id, smiles)
    new_record["ismiles"] = get_ismiles(new_record["mol"])
    append_molecule_row(output_files["molecules"], new_record["mol_id"], new_record["smiles"], new_record["formula"], new_record["ismiles"])

    replacement_timing = find_incremental_h_replacements(
        existing_records=existing_records,
        new_record=new_record,
        output_files=output_files,
        limit_heavy_atom_num=runtime_config.replacement.limit_heavy_atom_num,
    )

    relation_timing = generate_incremental_additional_relationships(
        output_files=output_files,
        existing_records=existing_records,
        new_record=new_record,
        config=runtime_config,
    )

    timing_report = {
        "mode": "incremental",
        "molecule_id": str(molecule_id),
        "step_relation_timing": {
            "replacement": replacement_timing or {},
            "additional_relationships": relation_timing or {},
        },
        "memory": {"peak_mb": round(get_peak_memory(), 2)},
    }
    write_relation_timing_json(output_files["relation_timing_json"], timing_report)
    peak_memory = stop_memory_monitor()
    print(f"增量关系生成完成，内存峰值: {peak_memory:.2f} MB")
    return True


def run_bulk_incremental_relationships(
    old_output_dir,
    new_csv_file,
    incremental_output_dir,
    config: RuntimeConfig,
    skip_new_batch=False,
    skip_cross_replacement=False,
    merge_into_baseline=False,
):
    print("运行模式: bulk-incremental")
    print(f"旧库输出目录: {old_output_dir}")
    print(f"新批次输入CSV: {new_csv_file}")
    print(f"增量输出目录: {incremental_output_dir}")
    print(f"增强关系集合: {list(config.selected_additional_relations or [])}")

    old_molecule_csv = get_output_file_paths(old_output_dir)["molecules"]
    if not os.path.exists(old_molecule_csv) or os.path.getsize(old_molecule_csv) == 0:
        print(f"错误: 找不到旧库 molecule.csv: {old_molecule_csv}")
        return False

    if not skip_new_batch:
        print("\n[bulk-incremental] 第零步：过滤已存在或重复的分子 ID")
        filter_stats = prepare_bulk_incremental_input(old_output_dir, new_csv_file, incremental_output_dir)
        if filter_stats["accepted_rows"] == 0:
            print("[bulk-incremental] 新批次没有需要新增的分子，任务结束")
            return True
        filtered_new_csv = filter_stats["filtered_csv"]
        print("\n[bulk-incremental] 第一步：生成新批次内部节点和关系")
        ok = run_batch_pipeline(filtered_new_csv, incremental_output_dir, config)
        if not ok:
            return False
    else:
        new_molecule_csv = get_output_file_paths(incremental_output_dir)["molecules"]
        if not os.path.exists(new_molecule_csv) or os.path.getsize(new_molecule_csv) == 0:
            print(f"错误: --skip-new-batch 已启用，但找不到新批次 molecule.csv: {new_molecule_csv}")
            return False
        print("[bulk-incremental] 跳过新批次 batch，直接复用已有增量输出目录")

    print("\n[bulk-incremental] 第二步：生成 old-new 跨批次关系")
    start_memory_monitor()
    cross_timing = generate_bulk_cross_relationships(
        old_output_dir=old_output_dir,
        incremental_output_dir=incremental_output_dir,
        config=config,
        skip_cross_replacement=skip_cross_replacement,
    )
    output_files = get_output_file_paths(incremental_output_dir)
    timing_report = {
        "mode": "bulk_incremental",
        "old_output_dir": old_output_dir,
        "new_csv_file": new_csv_file,
        "incremental_output_dir": incremental_output_dir,
        "skip_new_batch": bool(skip_new_batch),
        "skip_cross_replacement": bool(skip_cross_replacement),
        "merge_into_baseline": bool(merge_into_baseline),
        "step_relation_timing": {"bulk_cross_relationships": cross_timing or {}},
        "memory": {"peak_mb": round(get_peak_memory(), 2)},
    }
    write_relation_timing_json(output_files["relation_timing_json"], timing_report)
    peak_memory = stop_memory_monitor()
    print(f"批量增量完成，内存峰值: {peak_memory:.2f} MB")
    print(f"增量结果目录: {incremental_output_dir}")
    if merge_into_baseline:
        print("\n[bulk-incremental] 第三步：将增量结果合并到持续维护的基线目录")
        promote_incremental_output(old_output_dir, incremental_output_dir)
    return True


def run_promote_incremental_output(baseline_output_dir, incremental_output_dir):
    print("运行模式: promote-incremental")
    print(f"基线目录: {baseline_output_dir}")
    print(f"增量目录: {incremental_output_dir}")
    promote_incremental_output(baseline_output_dir, incremental_output_dir)
    return True


def run_replacement_only(csv_file, output_dir, config: RuntimeConfig):
    start_memory_monitor()
    output_files = create_csv_writers(output_dir)
    worker_count = _resolve_worker_count(config.processing.cpu_percent)
    checkpoint_file = _resolve_checkpoint_file(config.processing.checkpoint_file, output_dir)
    print(f"运行模式: replacement")
    print(f"输入文件: {csv_file}")
    print(f"输出目录: {output_dir}")
    print(f"replacement 进程数: {worker_count}")

    find_efficient_h_replacements_stream(
        None,
        output_dir,
        output_files,
        n_processes=worker_count,
        batch_size=max(1, config.processing.csv_batch_size // 10),
        limit_heavy_atom_num=config.replacement.limit_heavy_atom_num,
        checkpoint_file=checkpoint_file,
        csv_file=csv_file,
        csv_read_batch_size=config.processing.csv_batch_size,
    )

    timing_report = {
        "mode": "replacement_only",
        "memory": {"peak_mb": round(get_peak_memory(), 2)},
    }
    write_relation_timing_json(output_files["relation_timing_json"], timing_report)
    peak_memory = stop_memory_monitor()
    print(f"仅替换关系生成完成，内存峰值: {peak_memory:.2f} MB")
    return True


def run_resume_pipeline(csv_file, output_dir, config: RuntimeConfig):
    start_memory_monitor()
    relation_timing_report = {"step_relation_timing": {}}
    output_files = get_output_file_paths(output_dir)
    molecule_csv = output_files["molecules"]

    if not os.path.exists(molecule_csv) or os.path.getsize(molecule_csv) == 0:
        print(f"错误: 找不到可复用的分子文件 {molecule_csv}，请先完成第1步生成该文件")
        stop_memory_monitor()
        return False

    worker_count = _resolve_worker_count(config.processing.cpu_percent)
    runtime_config = _maybe_prepare_embedded_3d_coords(csv_file, output_dir, config)
    checkpoint_file = _resolve_checkpoint_file(runtime_config.processing.checkpoint_file, output_dir)
    relation_file_keys = resolve_relation_file_keys(runtime_config.selected_additional_relations)

    print("运行模式: resume")
    print(f"输入文件: {csv_file}")
    print(f"输出目录: {output_dir}")
    print(f"复用分子文件: {molecule_csv}")
    print(f"replacement 进程数: {worker_count}")
    print(f"增强关系集合: {list(runtime_config.selected_additional_relations or [])}")

    if checkpoint_file and os.path.exists(checkpoint_file):
        print(f"检测到 replacement 检查点，将从检查点继续: {checkpoint_file}")
        ensure_csv_files_with_headers(output_files, ["replacement"])
    else:
        print("未检测到 replacement 检查点，将从头重跑 replacement，但复用已有 molecule.csv")
        reset_csv_files_with_headers(output_files, ["replacement"])

    print("\n第三步：继续计算分子间的氢替换关系...")
    replacement_start = time.time()
    find_efficient_h_replacements_stream(
        None,
        output_dir,
        output_files,
        n_processes=worker_count,
        batch_size=max(1, runtime_config.processing.csv_batch_size // 10),
        limit_heavy_atom_num=runtime_config.replacement.limit_heavy_atom_num,
        checkpoint_file=checkpoint_file,
        csv_file=csv_file,
        csv_read_batch_size=runtime_config.processing.csv_batch_size,
    )
    relation_timing_report["step_relation_timing"]["replacement"] = {
        "duration_seconds": round(time.time() - replacement_start, 4)
    }

    print(f"步骤3完成，当前内存使用: {monitor_memory_usage():.2f} MB, 峰值: {get_peak_memory():.2f} MB")
    print("\n第四步：重跑增强关系...")
    reset_csv_files_with_headers(output_files, relation_file_keys)
    additional_timing = generate_additional_relationships(output_files, runtime_config)
    relation_timing_report["step_relation_timing"]["additional_relationships"] = additional_timing or {}
    relation_timing_report["memory"] = {"peak_mb": round(get_peak_memory(), 2)}
    write_relation_timing_json(output_files["relation_timing_json"], relation_timing_report)
    print(f"关系耗时统计已保存到: {output_files['relation_timing_json']}")

    peak_memory = stop_memory_monitor()
    print("\n恢复流程完成")
    print(f"内存峰值: {peak_memory:.2f} MB")
    return True


def rebuild_indexes_only(output_dir, config: RuntimeConfig, index_names=None):
    start_memory_monitor()
    runtime_config = _maybe_attach_existing_output_coords(output_dir, config)
    output_files = get_output_file_paths(output_dir)
    molecule_csv = output_files["molecules"]

    if not os.path.exists(molecule_csv) or os.path.getsize(molecule_csv) == 0:
        print(f"错误: 找不到可复用的分子文件 {molecule_csv}，请先执行全量流程生成该文件")
        stop_memory_monitor()
        return False

    records = load_molecule_records(molecule_csv)
    if not records:
        print("错误: molecule.csv 中没有可用分子记录")
        stop_memory_monitor()
        return False

    selected = _normalize_index_names(index_names)
    print(f"开始重建索引: {', '.join(selected)}")
    timing_report = {"mode": "rebuild_indexes", "indexes": {}}

    if "similarity" in selected:
        timing_report["indexes"]["similarity"] = rebuild_similarity_2d_index(
            records,
            output_dir,
            fingerprint_bits=runtime_config.additional_relationships.similarity_2d.fingerprint_bits,
        )

    if "similarity_3d" in selected:
        timing_report["indexes"]["similarity_3d"] = rebuild_similarity_3d_index(
            records,
            output_dir,
            coords_file=runtime_config.additional_relationships.similarity_3d.coords_file,
        )

    timing_report["memory"] = {"peak_mb": round(get_peak_memory(), 2)}
    write_relation_timing_json(output_files["relation_timing_json"], timing_report)
    peak_memory = stop_memory_monitor()
    print(f"索引重建完成，内存峰值: {peak_memory:.2f} MB")
    return True


def _resolve_worker_count(cpu_percent: float) -> int:
    return max(1, int(multiprocessing.cpu_count() * cpu_percent))


def _resolve_checkpoint_file(checkpoint_file: str | None, output_dir: str) -> str | None:
    if not checkpoint_file:
        return None
    if os.path.isabs(checkpoint_file):
        return checkpoint_file
    return os.path.join(output_dir, checkpoint_file)


def _maybe_prepare_embedded_3d_coords(csv_file, output_dir, config: RuntimeConfig) -> RuntimeConfig:
    active_relations = set(config.selected_additional_relations or ())
    if "similarity_3d" not in active_relations and "complete_similarity_3d" not in active_relations:
        return config

    attached_config = _maybe_attach_existing_output_coords(output_dir, config)
    if attached_config is not config:
        return attached_config

    if not csv_has_column(csv_file, "geometry"):
        print("未提供单独的3D坐标文件，且输入CSV不包含 geometry 列，跳过自动提取3D坐标")
        return config

    coords_file = os.path.join(output_dir, "coords_from_geometry.csv")
    print(f"检测到输入CSV内嵌 geometry，正在提取3D坐标到: {coords_file}")
    stats = extract_geometry_to_coords_csv(csv_file, coords_file, batch_size=config.processing.csv_batch_size)
    print(f"3D坐标提取完成，可用分子数: {stats['usable_molecules']}, 坐标行数: {stats['coords_rows']}")

    return with_runtime_overrides(
        config,
        similarity_3d_coords_file=coords_file,
        complete_similarity_3d_coords_file=coords_file,
    )


def _maybe_attach_existing_output_coords(output_dir: str, config: RuntimeConfig) -> RuntimeConfig:
    active_relations = set(config.selected_additional_relations or ())
    if "similarity_3d" not in active_relations and "complete_similarity_3d" not in active_relations:
        return config

    similarity_3d_file = config.additional_relationships.similarity_3d.coords_file
    complete_similarity_3d_file = config.additional_relationships.complete_similarity_3d.coords_file
    if similarity_3d_file or complete_similarity_3d_file:
        return config

    coords_file = os.path.join(output_dir, "coords_from_geometry.csv")
    if not os.path.exists(coords_file) or os.path.getsize(coords_file) == 0:
        return config

    print(f"检测到已有3D坐标文件，直接复用: {coords_file}")
    return with_runtime_overrides(
        config,
        similarity_3d_coords_file=coords_file,
        complete_similarity_3d_coords_file=coords_file,
    )


def _normalize_index_names(index_names):
    if not index_names:
        return ["similarity", "similarity_3d"]
    if isinstance(index_names, str):
        raw = [x.strip() for x in index_names.split(",") if x.strip()]
    else:
        raw = [str(x).strip() for x in index_names if str(x).strip()]
    if not raw or "all" in raw:
        return ["similarity", "similarity_3d"]
    valid = {"similarity", "similarity_3d"}
    invalid = [name for name in raw if name not in valid]
    if invalid:
        raise ValueError(f"不支持的索引名称: {', '.join(invalid)}；可选: all, similarity, similarity_3d")
    dedup = []
    seen = set()
    for name in raw:
        if name not in seen:
            seen.add(name)
            dedup.append(name)
    return dedup
