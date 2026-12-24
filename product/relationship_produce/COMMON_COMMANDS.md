# relationship_produce 常用命令

本文档只保存常用执行命令。默认已经激活正确 Python 环境，不在命令中写 `conda run`。

## 1. 查看帮助

```bash
python -m product.relationship_produce.main --help
python -m product.relationship_produce.main bulk-incremental --help
python -m product.relationship_produce.main promote-incremental --help
```

## 2. 全量建立

适用于从原始 CSV 全量生成分子节点、replacement 和增强关系。

```bash
nohup python -m product.relationship_produce.main batch \
  --csv-file product/new_file.csv \
  --output-dir product/output_large \
  --config product/relationship_produce/config.large.json \
  --relations scaffold,functional_group,formula_isomer,substructure,similarity,similarity_3d,reaction_template \
  --log-file product/output_large/batch.log \
  > product/output_large/batch.nohup.log 2>&1 &
```

查看日志：

```bash
tail -f product/output_large/batch.log
```

## 3. 只重跑增强关系

复用已有 `molecule.csv`，只重跑指定关系。

```bash
nohup python -m product.relationship_produce.main additional \
  --output-dir product/output_large \
  --config product/relationship_produce/config.large.json \
  --relations similarity,similarity_3d,reaction_template \
  --log-file product/output_large/additional.log \
  > product/output_large/additional.nohup.log 2>&1 &
```

## 4. 只跑 replacement

```bash
nohup python -m product.relationship_produce.main replacement \
  --csv-file product/new_file.csv \
  --output-dir product/output_large \
  --config product/relationship_produce/config.large.json \
  --log-file product/output_large/replacement.log \
  > product/output_large/replacement.nohup.log 2>&1 &
```

## 5. replacement 中断后恢复

复用已有 `molecule.csv` 和检查点继续。

```bash
nohup python -m product.relationship_produce.main resume \
  --csv-file product/new_file.csv \
  --output-dir product/output_large \
  --config product/relationship_produce/config.large.json \
  --relations scaffold,functional_group,formula_isomer,similarity,similarity_3d,reaction_template \
  --log-file product/output_large/resume.log \
  > product/output_large/resume.nohup.log 2>&1 &
```

## 6. 批量增量更新

推荐用于新增一批大 CSV。生成本次增量目录，并在成功后合并回基线目录，供下一批增量继续使用。

```bash
mkdir -p product/output_incremental_20260601

nohup python -m product.relationship_produce.main bulk-incremental \
  --old-output-dir product/output_large \
  --new-csv-file product/incremental/20260601/new_file.csv \
  --incremental-output-dir product/output_incremental_20260601 \
  --config product/relationship_produce/config.large.json \
  --relations scaffold,functional_group,formula_isomer,substructure,similarity,similarity_3d,reaction_template \
  --merge-into-baseline \
  --log-file product/output_incremental_20260601/bulk_incremental.log \
  > product/output_incremental_20260601/bulk_incremental.nohup.log 2>&1 &
```

查看日志：

```bash
tail -f product/output_incremental_20260601/bulk_incremental.log
```

## 7. 增量更新时跳过 substructure

当子结构关系太慢或内存压力过高时，先跳过 `substructure`，完成其他关系和基线合并。

```bash
nohup python -m product.relationship_produce.main bulk-incremental \
  --old-output-dir product/output_large \
  --new-csv-file product/incremental/20260601/new_file.csv \
  --incremental-output-dir product/output_incremental_20260601 \
  --config product/relationship_produce/config.large.json \
  --relations scaffold,functional_group,formula_isomer,similarity,similarity_3d,reaction_template \
  --merge-into-baseline \
  --log-file product/output_incremental_20260601/bulk_incremental_no_substructure.log \
  > product/output_incremental_20260601/bulk_incremental_no_substructure.nohup.log 2>&1 &
```

## 8. 单独补跑 substructure

前提：对应输出目录中存在 `molecule.csv`。当前独立索引模式不依赖 `similarity.csv` 或任何其他关系文件。

新批次内部子结构：

```bash
nohup python -m product.relationship_produce.main additional \
  --output-dir product/output_incremental_20260601 \
  --config product/relationship_produce/config.large.json \
  --relations substructure \
  --log-file product/output_incremental_20260601/substructure.log \
  > product/output_incremental_20260601/substructure.nohup.log 2>&1 &
```

old-new 跨批次子结构：

```bash
nohup python -m product.relationship_produce.main bulk-incremental \
  --old-output-dir product/output_large \
  --new-csv-file product/incremental/20260601/new_file.csv \
  --incremental-output-dir product/output_incremental_20260601 \
  --config product/relationship_produce/config.large.json \
  --relations substructure \
  --skip-new-batch \
  --skip-cross-replacement \
  --log-file product/output_incremental_20260601/substructure_cross.log \
  > product/output_incremental_20260601/substructure_cross.nohup.log 2>&1 &
```

紧凑索引和断点结果在：

```text
product/output_incremental_20260601/substructure_parts/
product/output_incremental_20260601/indexes/substructure_indexed/
```

中断后重跑同一条命令会复用完整索引和已有 part 精确匹配任务。

## 9. 已完成增量目录后单独合并基线

```bash
python -m product.relationship_produce.main promote-incremental \
  --baseline-output-dir product/output_large \
  --incremental-output-dir product/output_incremental_20260601 \
  --log-file product/output_large/promote_incremental_20260601.log
```

合并后旧 `indexes/` 会移动到 `stale_indexes/`，下一批如需复用索引应重建。

## 10. 重建索引

重建全部索引：

```bash
nohup python -m product.relationship_produce.main indexes \
  --output-dir product/output_large \
  --config product/relationship_produce/config.large.json \
  --index-names all \
  --log-file product/output_large/rebuild_indexes.log \
  > product/output_large/rebuild_indexes.nohup.log 2>&1 &
```

只重建 2D：

```bash
python -m product.relationship_produce.main indexes \
  --output-dir product/output_large \
  --config product/relationship_produce/config.large.json \
  --index-names similarity
```

只重建 3D：

```bash
python -m product.relationship_produce.main indexes \
  --output-dir product/output_large \
  --config product/relationship_produce/config.large.json \
  --index-names similarity_3d
```

## 11. 只跑 2D 相似度

该命令会重建并覆盖 `similarity_2d_directed.csv`、`similarity.csv` 和 `similarity_2d_audit.json`，不会重跑其他关系。

```bash
nohup python -m product.relationship_produce.main additional \
  --output-dir product/output_large \
  --config product/relationship_produce/config.large.json \
  --relations similarity \
  --log-file product/output_large/similarity.log \
  > product/output_large/similarity.nohup.log 2>&1 &
```

## 12. 只跑 3D 相似度

前提：`output_dir` 下已有 `coords_from_geometry.csv`，或者配置中提供了 `similarity_3d.coords_file`。
该命令会重建并覆盖 `similarity_3d_directed.csv`、`similarity_3d.csv`、`similarity_3d_failures.csv` 和 `similarity_3d_audit.json`，不会重跑其他关系。

```bash
nohup python -m product.relationship_produce.main additional \
  --output-dir product/output_large \
  --config product/relationship_produce/config.large.json \
  --relations similarity_3d \
  --log-file product/output_large/similarity_3d.log \
  > product/output_large/similarity_3d.nohup.log 2>&1 &
```

完成后检查审计结果：

```bash
python -m json.tool product/output_large/similarity_2d_audit.json
python -m json.tool product/output_large/similarity_3d_audit.json
```

两个审计文件中的 `directed_identity_check` 必须为 `true`，`score_conflicts` 应为 `0`。3D 的失败候选保留在 `similarity_3d_failures.csv`，不会混入 shape 边。

500 万级数据的默认大规模配置采用 `candidate_pool_size=32`、`top_k=32` 和 `shape_workers=40`：USR Top-32 候选全部执行 O3A/ShapeTanimoto，并在成功候选中保留最多 32 条。不要与高 CPU 占用的 2D 查询阶段同时运行；应在 2D 完成后单独运行 3D。

## 13. 日志和进度查看

查看日志：

```bash
tail -f product/output_incremental_20260601/bulk_incremental.log
```

查看后台任务：

```bash
jobs -l
ps -ef | grep product.relationship_produce.main | grep -v grep
```

查看输出行数：

```bash
wc -l product/output_incremental_20260601/*.csv
```

查看是否进入 old-new 跨批次阶段：

```bash
grep -E "第二步：生成 old-new|substructure_cross|similarity_cross|similarity_3d_cross" \
  product/output_incremental_20260601/bulk_incremental.log
```

## 14. 注意事项

- `--skip-new-batch` 表示复用已有增量目录，只补 old-new 跨批次边。
- 已经生成了 `molecule.csv` 后，不要去掉 `--skip-new-batch` 重新跑同一个增量目录，否则可能覆盖已有结果。
- `--merge-into-baseline` 只应在增量关系生成成功后使用。
- `substructure` 大规模任务使用 `config.large.json` 中的 `similarity` 模式；应先完成对应的2D `similarity.csv`。
- 不要导入 `coords_from_geometry.csv`、`indexes/`、`cross_indexes/`、日志文件到图数据库。
