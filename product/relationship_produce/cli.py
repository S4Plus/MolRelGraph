import argparse
import sys

from rdkit import rdBase

from .core.config import load_runtime_config, override_selected_relations
from .logging_utils import configure_run_logging
from .memory_monitor import monitor_memory_usage, set_monitor_interval
from .pipeline import (
    rebuild_indexes_only,
    run_additional_relationships_only,
    run_batch_pipeline,
    run_bulk_incremental_relationships,
    run_incremental_relationships,
    run_promote_incremental_output,
    run_replacement_only,
    run_resume_pipeline,
)

rdBase.DisableLog("rdApp.warning")
rdBase.DisableLog("rdApp.error")


def build_parser():
    parser = argparse.ArgumentParser(description="基于配置文件构建分子关系图")
    subparsers = parser.add_subparsers(dest="command", required=True)

    batch = subparsers.add_parser("batch", help="全量生成分子与关系")
    batch.add_argument("--csv-file", required=True, help="输入CSV文件路径，包含 ID 和 SMILES 列")
    batch.add_argument("--output-dir", required=True, help="输出目录")
    batch.add_argument("--config", default=None, help="运行配置文件，支持 .json/.toml/.yaml")
    batch.add_argument("--relations", default=None, help="覆盖配置中的增强关系集合，逗号分隔，或 all")
    batch.add_argument("--log-file", default=None, help="日志文件路径，默认输出到 output-dir/relationship_produce.log")

    resume = subparsers.add_parser("resume", help="复用已有 molecule.csv，从 replacement 和增强关系继续")
    resume.add_argument("--csv-file", required=True, help="原始输入CSV文件路径，replacement 和 3D 提取仍需使用")
    resume.add_argument("--output-dir", required=True, help="已有输出目录，目录下需存在 molecule.csv")
    resume.add_argument("--config", default=None, help="运行配置文件，支持 .json/.toml/.yaml")
    resume.add_argument("--relations", default=None, help="覆盖配置中的增强关系集合，逗号分隔，或 all")
    resume.add_argument("--log-file", default=None, help="日志文件路径，默认输出到 output-dir/relationship_produce.log")

    additional = subparsers.add_parser("additional", help="仅重跑增强关系")
    additional.add_argument("--output-dir", required=True, help="已有输出目录")
    additional.add_argument("--config", default=None, help="运行配置文件，支持 .json/.toml/.yaml")
    additional.add_argument("--relations", default=None, help="覆盖配置中的增强关系集合，逗号分隔，或 all")
    additional.add_argument("--log-file", default=None, help="日志文件路径，默认输出到 output-dir/relationship_produce.log")

    incremental = subparsers.add_parser("incremental", help="对单个分子执行增量关系生成")
    incremental.add_argument("--id", required=True, help="新分子 ID")
    incremental.add_argument("--smiles", required=True, help="新分子 SMILES")
    incremental.add_argument("--output-dir", required=True, help="已有输出目录")
    incremental.add_argument("--config", default=None, help="运行配置文件，支持 .json/.toml/.yaml")
    incremental.add_argument("--relations", default=None, help="覆盖配置中的增强关系集合，逗号分隔，或 all")
    incremental.add_argument("--log-file", default=None, help="日志文件路径，默认输出到 output-dir/relationship_produce.log")

    bulk_incremental = subparsers.add_parser("bulk-incremental", help="对一批新分子执行批量增量维护")
    bulk_incremental.add_argument("--old-output-dir", required=True, help="旧库输出目录，目录下需存在 molecule.csv")
    bulk_incremental.add_argument("--new-csv-file", required=True, help="新批次输入CSV文件路径")
    bulk_incremental.add_argument("--incremental-output-dir", required=True, help="增量输出目录")
    bulk_incremental.add_argument("--config", default=None, help="运行配置文件，支持 .json/.toml/.yaml")
    bulk_incremental.add_argument("--relations", default=None, help="覆盖配置中的增强关系集合，逗号分隔，或 all")
    bulk_incremental.add_argument("--skip-new-batch", action="store_true", help="跳过新批次 batch，复用已有 incremental-output-dir")
    bulk_incremental.add_argument("--skip-cross-replacement", action="store_true", help="跳过 old-new replacement 跨批次边")
    bulk_incremental.add_argument("--merge-into-baseline", action="store_true", help="关系生成成功后，将增量 CSV 合并到 old-output-dir")
    bulk_incremental.add_argument("--log-file", default=None, help="日志文件路径，默认输出到 incremental-output-dir/relationship_produce.log")

    promote_incremental = subparsers.add_parser("promote-incremental", help="将已完成的增量 CSV 合并到持续维护的基线目录")
    promote_incremental.add_argument("--baseline-output-dir", required=True, help="持续维护的基线目录")
    promote_incremental.add_argument("--incremental-output-dir", required=True, help="已完成关系生成的增量输出目录")
    promote_incremental.add_argument("--log-file", default=None, help="日志文件路径，默认输出到 baseline-output-dir/relationship_produce.log")

    replacement = subparsers.add_parser("replacement", help="仅生成 replacement 关系")
    replacement.add_argument("--csv-file", required=True, help="输入CSV文件路径，包含 ID 和 SMILES 列")
    replacement.add_argument("--output-dir", required=True, help="输出目录")
    replacement.add_argument("--config", default=None, help="运行配置文件，支持 .json/.toml/.yaml")
    replacement.add_argument("--log-file", default=None, help="日志文件路径，默认输出到 output-dir/relationship_produce.log")

    indexes = subparsers.add_parser("indexes", help="仅重建索引文件，不重写关系文件")
    indexes.add_argument("--output-dir", required=True, help="已有输出目录")
    indexes.add_argument("--config", default=None, help="运行配置文件，支持 .json/.toml/.yaml")
    indexes.add_argument("--index-names", default="all", help="要重建的索引，逗号分隔：all, similarity, similarity_3d")
    indexes.add_argument("--log-file", default=None, help="日志文件路径，默认输出到 output-dir/relationship_produce.log")

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    configure_run_logging(_resolve_log_output_dir(args), args.command, getattr(args, "log_file", None))
    config = _resolve_runtime_config(args)

    set_monitor_interval(config.processing.monitor_interval)
    print(f"开始处理，初始内存使用: {monitor_memory_usage():.1f} MB")

    if args.command == "batch":
        ok = run_batch_pipeline(args.csv_file, args.output_dir, config)
    elif args.command == "resume":
        ok = run_resume_pipeline(args.csv_file, args.output_dir, config)
    elif args.command == "additional":
        ok = run_additional_relationships_only(args.output_dir, config)
    elif args.command == "incremental":
        ok = run_incremental_relationships(args.output_dir, args.id, args.smiles, config)
    elif args.command == "bulk-incremental":
        ok = run_bulk_incremental_relationships(
            args.old_output_dir,
            args.new_csv_file,
            args.incremental_output_dir,
            config,
            skip_new_batch=args.skip_new_batch,
            skip_cross_replacement=args.skip_cross_replacement,
            merge_into_baseline=args.merge_into_baseline,
        )
    elif args.command == "promote-incremental":
        ok = run_promote_incremental_output(args.baseline_output_dir, args.incremental_output_dir)
    elif args.command == "replacement":
        ok = run_replacement_only(args.csv_file, args.output_dir, config)
    elif args.command == "indexes":
        ok = rebuild_indexes_only(args.output_dir, config, args.index_names)
    else:
        parser.error(f"未知命令: {args.command}")
        return

    if not ok:
        sys.exit(1)


def _resolve_runtime_config(args):
    config = load_runtime_config(getattr(args, "config", None))
    relation_override = getattr(args, "relations", None)
    if relation_override is not None:
        config = override_selected_relations(config, relation_override)
    return config


def _resolve_log_output_dir(args):
    if args.command == "promote-incremental":
        return args.baseline_output_dir
    return (
        getattr(args, "output_dir", None)
        or getattr(args, "incremental_output_dir", None)
        or getattr(args, "baseline_output_dir", None)
        or getattr(args, "old_output_dir", None)
        or "."
    )


if __name__ == "__main__":
    main()
