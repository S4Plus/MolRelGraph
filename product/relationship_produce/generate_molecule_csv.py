from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from .io_utils import process_csv_file, save_dataframe_chunks


def resolve_output_csv(output_csv: str | None, output_dir: str | None) -> str:
    if output_csv and output_dir:
        raise ValueError("--output-csv 和 --output-dir 只能指定一个")
    if output_csv:
        return os.path.realpath(output_csv)
    if output_dir:
        return os.path.realpath(os.path.join(output_dir, "molecule.csv"))
    raise ValueError("必须指定 --output-csv 或 --output-dir")


def generate_molecule_csv(csv_file: str, output_csv: str, batch_size: int, backup_existing: bool = False) -> dict:
    csv_file = os.path.realpath(csv_file)
    output_csv = os.path.realpath(output_csv)
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    backup_path = None
    if os.path.exists(output_csv) and backup_existing:
        backup_path = output_csv + ".bak"
        shutil.copy2(output_csv, backup_path)
        print(f"[generate_molecule_csv] 已备份旧 molecule.csv: {backup_path}")

    chunks = process_csv_file(csv_file, batch_size=batch_size)
    save_dataframe_chunks(chunks, output_csv)

    return {
        "source_csv": csv_file,
        "output_csv": output_csv,
        "backup": backup_path,
        "batch_size": batch_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="从源 CSV 重新生成 molecule.csv，只写分子节点表，不生成任何关系文件"
    )
    parser.add_argument("--csv-file", required=True, help="源 CSV，需包含 ID/SMILES，其他列会原样保留")
    parser.add_argument("--output-dir", default=None, help="输出目录；实际写入 output-dir/molecule.csv")
    parser.add_argument("--output-csv", default=None, help="直接指定输出 molecule.csv 路径")
    parser.add_argument("--batch-size", type=int, default=50000, help="流式处理批大小")
    parser.add_argument("--backup-existing", action="store_true", help="覆盖前备份已有 molecule.csv 为 .bak")
    args = parser.parse_args()

    output_csv = resolve_output_csv(args.output_csv, args.output_dir)
    stats = generate_molecule_csv(
        csv_file=args.csv_file,
        output_csv=output_csv,
        batch_size=args.batch_size,
        backup_existing=args.backup_existing,
    )
    print("[generate_molecule_csv] 完成")
    for key, value in stats.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
