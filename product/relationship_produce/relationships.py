from __future__ import annotations

import os
import time

from .constants import ADDITIONAL_RELATION_NAMES
from .core.config import RuntimeConfig
from .core.records import load_molecule_records
from .edge_generators import EDGE_REGISTRY


def _active_relations(config: RuntimeConfig) -> list[str]:
    if config.selected_additional_relations is None:
        return list(ADDITIONAL_RELATION_NAMES)
    return list(config.selected_additional_relations)


def generate_additional_relationships(output_files, config: RuntimeConfig):
    molecule_csv = output_files["molecules"]
    if not os.path.exists(molecule_csv):
        print(f"跳过增强关系生成：找不到分子文件 {molecule_csv}")
        return None

    active_relations = _active_relations(config)
    substructure_mode = config.additional_relationships.substructure_index_mode
    print("\n第四步：生成增强关系...")
    print(f"本次执行关系: {', '.join(active_relations)}")

    start_time = time.time()
    relation_timing = {}
    records = None
    generator_context = {
        "output_files": output_files,
        "config": config.additional_relationships,
        "output_dir": os.path.dirname(molecule_csv),
        "molecule_csv": molecule_csv,
    }

    for relation_name in active_relations:
        generator = EDGE_REGISTRY.get(relation_name)
        if generator is None:
            continue
        streaming_relation = relation_name in {"similarity", "similarity_3d"} or (
            relation_name == "substructure" and substructure_mode == "indexed"
        )
        if not streaming_relation:
            if records is None:
                records = load_molecule_records(molecule_csv)
                if not records:
                    print("没有可用分子记录，跳过增强关系生成")
                    return None
                print(f"增强关系构建基于 {len(records)} 个有效分子")
            generator_context["records"] = records
        relation_start = time.time()
        print(f"[additional] 开始生成关系: {relation_name}")
        relation_timing[relation_name] = generator.batch_fn(generator_context)
        print(
            f"[additional] 关系完成: {relation_name}, "
            f"耗时 {time.time() - relation_start:.2f} 秒, 统计 {relation_timing[relation_name]}"
        )

    elapsed = time.time() - start_time
    relation_timing["total_additional_relationships"] = {"duration_seconds": round(elapsed, 4)}
    print(f"增强关系生成完成，耗时 {elapsed:.2f} 秒")
    return relation_timing


def generate_incremental_additional_relationships(output_files, existing_records, new_record, config: RuntimeConfig):
    active_relations = _active_relations(config)
    start_time = time.time()
    relation_timing = {}
    generator_context = {
        "existing_records": existing_records,
        "new_record": new_record,
        "output_files": output_files,
        "config": config.additional_relationships,
        "output_dir": os.path.dirname(output_files["molecules"]),
    }

    for relation_name in active_relations:
        generator = EDGE_REGISTRY.get(relation_name)
        if generator is None:
            continue
        relation_start = time.time()
        print(f"[incremental additional] 开始生成关系: {relation_name}")
        relation_timing[relation_name] = generator.incremental_fn(generator_context)
        print(
            f"[incremental additional] 关系完成: {relation_name}, "
            f"耗时 {time.time() - relation_start:.2f} 秒, 统计 {relation_timing[relation_name]}"
        )

    elapsed = time.time() - start_time
    relation_timing["total_additional_relationships"] = {"duration_seconds": round(elapsed, 4)}
    return relation_timing
