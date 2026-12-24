# relationship_produce

基于分子 `SMILES` 数据生成分子节点与分子间关系，并导出为适合图数据库导入的 CSV 文件。

当前入口规则：

- 全量建立、只重跑增强关系、只生成 replacement、增量更新，用不同的 CLI 子命令区分
- 配置文件只负责关系参数、阈值、3D 坐标文件、反应模板文件、批处理参数
- 增量模式保留 `--id`、`--smiles` 这类便利参数

## 1. 运行模式

- `batch`：全量生成 `molecule`、`replacement` 和增强关系
- `resume`：复用已有 `molecule.csv`，从 `replacement` 和增强关系继续
- `additional`：只重跑增强关系，复用已有 `molecule.csv`
- `incremental`：对单个新分子生成其与现有分子的关系
- `bulk-incremental`：对一批新分子做批量增量维护，生成新批次内部关系和 old-new 跨批次关系
- `promote-incremental`：将已完成的增量目录合并到持续维护的基线目录，供下一批增量继续使用
- `replacement`：只生成 `replacement` 关系
- `indexes`：只重建索引文件，不重写关系 CSV

## 2. 关系名称

下面这些名称就是配置文件 `selected_additional_relations` 和 CLI `--relations` 可以使用的名字：

- `scaffold`
- `functional_group`
- `formula_isomer`
- `substructure`
- `similarity`
- `similarity_3d`
- `complete_similarity`
- `complete_similarity_3d`
- `reaction_template`

补充说明：

- `replacement` 不是增强关系，不放在 `selected_additional_relations` 里，它在 `batch` 模式默认执行，在 `replacement` 模式单独执行
- `bulk-incremental` 中，`replacement` 的 old-new 跨批次边默认会生成，不需要写进 `--relations`
- 如果要执行全部增强关系，可以不写 `selected_additional_relations`，或者命令行使用 `--relations all`

各关系名称对应的含义和输出文件如下：

- `replacement`
  说明：基于氢替换逻辑生成分子到分子的替换关系
  输出：`replacement_edges.csv`
  备注：`replacement.limit_heavy_atom_num` 设为 `null` 或 `0` 时表示不限制重原子数，所有分子都会参与 replacement 计算
- `scaffold`
  说明：生成骨架节点、分子到骨架边、骨架泛化边
  输出：`scaffold.csv`、`molecule_scaffold.csv`、`scaffold_generalization.csv`
- `functional_group`
  说明：生成官能团节点、分子到官能团边
  输出：`functional_group.csv`、`molecule_functional_group.csv`
- `formula_isomer`
  说明：生成分子式节点、分子到分子式边、同分异构边
  输出：`formula.csv`、`molecule_formula.csv`、`isomer.csv`
- `substructure`
  说明：生成分子到分子的子结构包含关系
  输出：`substructure.csv`
- `similarity`
  说明：FAISS 召回扩大候选池，对候选精算 Morgan Tanimoto 并重排，再为每个源分子保留 Top-K
  输出：`similarity_2d_directed.csv`（有向 source Top-K）、`similarity.csv`（无向并集）、`similarity_2d_audit.json`
  备注：当前已支持流式分块构建与查询；对超大数据集建议单独执行 `--relations similarity`。如果环境安装的是 GPU FAISS，可在 `additional_relationships.similarity_2d.use_gpu=true` 时优先使用 GPU
- `similarity_3d`
  说明：USR FAISS 召回扩大候选池，O3A 对齐后按 ShapeTanimoto 重排，依赖额外的 3D 坐标输入
  输出：`similarity_3d_directed.csv`（有向 source Top-K）、`similarity_3d.csv`（无向并集）、`similarity_3d_failures.csv`、`similarity_3d_audit.json`
- `complete_similarity`
  说明：生成全量两两精算的 2D 相似度关系，不做近邻召回
  输出：`complete_similarity.csv`
- `complete_similarity_3d`
  说明：生成全量两两精算的 3D 相似度关系，不做近邻召回或 USR 预过滤
  输出：`complete_similarity_3d.csv`
- `reaction_template`
  说明：基于反应模板生成模板节点、模板相关边和 transform 边
  输出：`reaction_template.csv`、`molecule_template.csv`、`template_product.csv`、`transform.csv`

## 3. 环境依赖

如果你只想跑当前这套分子关系构建，推荐直接使用仓库里提供的完整环境文件：

```bash
conda env create -f product/relationship_produce/environment.relationship.yml
conda activate che-relationship
```

创建完成后建议先做一次最小验证：

```bash
python -m product.relationship_produce.main --help
```

如果你不用 conda，只想用 `pip`，建议先准备一个 Python 3.10 虚拟环境，再安装：

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r product/relationship_produce/requirements.relationship.txt
python -m pip install rdkit
```

说明：

- `rdkit` 是这套流程最关键的依赖，但不同平台的 pip 轮子可用性不完全一致，所以单独列出来
- Linux x86_64 上通常可以直接 `pip install rdkit`
- 如果 `rdkit` 安装失败，优先检查 Python 版本是否为 `3.10`
- `faiss-cpu` 在部分机器上可能因为底层指令集或平台限制安装失败，失败后删掉它也能跑，只是相似度会变慢

如果你已经有现成环境，也可以继续复用。历史上常见的是已有环境 `pretrain`：

```bash
conda activate pretrain
```

核心依赖：

- `python`
- `rdkit`
- `pandas`
- `numpy`
- `tqdm`
- 可选：`faiss`
- 可选：`pyyaml`，仅在读取 YAML 配置时需要
- 可选：`tomli`，仅在 Python 3.11 以下读取 TOML 配置时需要

说明：

- 没有 `faiss` 时，相似度逻辑会自动回退到非 FAISS 路径
- 当前 `pretrain` 环境推荐直接使用 `.json` 配置文件
- 新环境推荐优先使用 [environment.relationship.yml](/home/d1/recovery/wxd/che/product/relationship_produce/environment.relationship.yml:1)

## 4. 需要准备哪些输入数据

不同关系依赖的输入不同。最基础的是分子 CSV，3D 相似度和反应模板关系还需要额外文件。

### 4.1 批量模式输入分子 CSV

批量模式必须提供一个包含 `ID` 和 `SMILES` 两列的 CSV。

最小示例：

```csv
ID,SMILES
M1,CCO
M2,CCN
M3,c1ccccc1
```

要求：

- 必须包含列 `ID`
- 必须包含列 `SMILES`
- `ID` 应当唯一
- `SMILES` 必须是 RDKit 可解析的合法分子表达

兼容列名：

- 分子 ID 列除了 `ID` 之外，也支持 `unique_identification`、`pic_id`、`molecule_id`、`id`
- SMILES 列除了 `SMILES` 之外，也支持 `canonical_smiles`、`smiles`、`ismiles`

说明：

- 程序会把输入 `ID` 转成输出中的 `id:ID(molecule)`
- 程序会自动计算 `formula` 和 `ismiles`
- `molecule.csv` 会保留输入 CSV 中的其他原始属性列，包括 `geometry`
- 如果输入 CSV 中存在 `geometry`，程序仍会在需要 3D 时额外拆分为 `coords_from_geometry.csv`

如果已有旧版 `molecule.csv` 只有 `id:ID(molecule),SMILES,formula,ismiles`，可以用原始输入 CSV 回填额外属性列：

```bash
python -m product.relationship_produce.repair_molecule_metadata \
  --source-csv product/new_file.csv \
  --molecule-csv product/output_large/molecule.csv \
  --output-csv product/output_large/molecule.with_metadata.csv
```

如果不想把 `geometry` 写入 `molecule.csv`，可额外加 `--exclude-geometry`。

确认结果后可以原地替换，并自动保留 `.bak` 备份：

```bash
python -m product.relationship_produce.repair_molecule_metadata \
  --source-csv product/new_file.csv \
  --molecule-csv product/output_large/molecule.csv \
  --in-place
```

### 4.5 超大 CSV 的处理建议

如果输入已经达到多 GB 甚至十几 GB，建议不要直接把全部关系一起跑。

原因：

- `replacement` 会对输入做两遍扫描，数据越大 I/O 时间越长
- `similarity`、`similarity_3d` 和默认的 `substructure_index_mode=indexed` 均采用流式或 memmap 索引；`substructure` 只读取 `molecule.csv`，不依赖任何其他关系文件
- `complete_similarity` 和 `complete_similarity_3d` 属于全量两两计算，分子数一大后时间复杂度会迅速失控

推荐分阶段执行：

1. 第一阶段只生成 `molecule + replacement`
2. 第二阶段只跑较稳妥的增强关系，如 `scaffold,functional_group,formula_isomer`
3. `similarity` / `similarity_3d` / `substructure` / `reaction_template` 单独评估后再跑
4. 不建议在超大数据集上直接运行 `complete_similarity` 或 `complete_similarity_3d`

### 4.6 批量增量维护

如果旧库已经完成，例如旧库输出在：

```text
product/output_large
```

后续又来了一个很大的新批次，例如 500w 新分子：

```text
product/incremental/20260601/new_file.csv
```

不要用 `incremental --id --smiles` 一条条跑。单分子增量只适合少量临时补录。

执行前确认：

- 已经激活包含 RDKit、FAISS 等依赖的 Python 环境，命令中不需要再写 `conda run`
- 新批次分子 ID 不能和旧库已有分子 ID 重复
- 如果要生成 `similarity_3d`，新批次必须提供 3D 坐标：输入 CSV 中包含可提取的 geometry 数据，或者配置中提供坐标文件
- `--old-output-dir` 必须指向当前完整基线目录，而不是最初创建后从未合并增量数据的旧目录

首次追加新批次时执行：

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

查看进度：

```bash
tail -f product/output_incremental_20260601/bulk_incremental.log
```

执行逻辑：

- 第零步：扫描新批次 ID。已经存在于基线且标准化 SMILES 一致的分子会被跳过；同一 ID 对应不同分子时立即报错。
- 第一步：对过滤后的新批次单独执行 `batch`，生成新分子的 `molecule.csv`、新批次内部 `replacement`、新批次内部增强关系。
- 第二步：追加生成 old-new 跨批次边，输出仍写入 `product/output_incremental_20260601`。
- 第三步：如果指定 `--merge-into-baseline`，将增量结果合并回 `product/output_large`，供下一批增量继续使用。
- 第四步：导入图数据库时，只需要导入增量输出目录中的 CSV，不需要重新导入旧库全量 CSV。

当前 `bulk-incremental` 会生成的跨批次关系：

- `replacement_cross`：旧分子和新分子之间的氢替换关系，默认执行。
- `formula_isomer_cross`：旧分子和新分子之间的同分异构关系。
- `substructure_cross`：旧分子和新分子之间的子结构包含关系。
- `similarity_cross`：新分子查询旧库 2D FAISS 索引，生成 old-new 2D 相似边。
- `similarity_3d_cross`：新分子查询旧库 3D USR/FAISS 索引，并做 shape 精算，生成 old-new 3D 相似边。

说明：

- `scaffold`、`functional_group`、`molecule_formula` 这类新分子自身属性边由新批次 `batch` 直接生成，不需要额外跨批次计算。
- `reaction_template` 的新批次内部模板边会由新批次 `batch` 生成；old-new 跨批次反应组合可能出现组合爆炸，当前 `bulk-incremental` 不默认追加。
- `complete_similarity` 和 `complete_similarity_3d` 是全量两两精算关系，不建议在 500w 级别增量中自动做 old-new 全交叉。
- 新批次分子 ID 不能和旧库已有分子 ID 重复，否则导入图数据库时会覆盖或冲突。

如果任务中断，但新批次内部关系已经生成完成，只想补 old-new 跨批次边：

```bash
nohup python -m product.relationship_produce.main bulk-incremental \
  --old-output-dir product/output_large \
  --new-csv-file product/incremental/20260601/new_file.csv \
  --incremental-output-dir product/output_incremental_20260601 \
  --config product/relationship_produce/config.large.json \
  --relations similarity,similarity_3d,substructure,formula_isomer \
  --skip-new-batch \
  --log-file product/output_incremental_20260601/bulk_cross_only.log \
  > product/output_incremental_20260601/bulk_cross_only.nohup.log 2>&1 &
```

如果暂时不需要 old-new `replacement`，可以加：

```bash
--skip-cross-replacement
```

#### 4.6.1 连续多批次增量的基线维护

第一次增量完成并导入图数据库后，如果后续还有第二批、第三批数据，不能一直把最初的 `product/output_large` 作为 `--old-output-dir`。

例如：

```text
初始基线 A
  + 第一批增量 B
  + 第二批增量 C
```

计算第二批增量 C 时，旧库基线必须已经包含 `A + B`。否则只会计算 `A-C` 跨批次边，漏掉 `B-C` 跨批次边。

当前代码提供两种基线提升方式：

- 推荐方式：执行 `bulk-incremental` 时增加 `--merge-into-baseline`，关系生成成功后自动合并。
- 补救方式：如果增量关系已经完成但当时没有自动合并，单独执行：

```bash
python -m product.relationship_produce.main promote-incremental \
  --baseline-output-dir product/output_large \
  --incremental-output-dir product/output_incremental_20260601 \
  --log-file product/output_large/promote_incremental.log
```

基线提升会：

- 合并全部节点和边 CSV
- 对节点 ID 去重；同一分子 ID 对应不同 SMILES 时立即报错
- 合并 `coords_from_geometry.csv`
- 将旧 `indexes/` 移动到 `stale_indexes/`，防止下一批误用缺少新增分子的旧 3D 索引
- 写入 `incremental_promotions.json`，防止同一个增量包被重复合并
- 发生错误时将已经追加的基线文件截断回滚

连续增量上线时需要维护一个持续更新的基线目录，至少保证：

- 基线 `molecule.csv` 包含所有已经入库的分子
- 2D 相似度索引包含所有已经入库的分子
- 3D 相似度索引及其坐标元数据包含所有需要参与 3D 检索的分子
- 下一次执行时，`--old-output-dir` 指向该完整基线目录

#### 4.6.2 增量 CSV 导入 NebulaGraph 的边界

`bulk-incremental` 负责生成增量节点和增量边 CSV。导入图数据库时，只导入本次 `--incremental-output-dir` 中的文件，不需要重新导入历史全量 CSV。

仓库外层现有示例脚本 `nebulagraph_delivery/incremental_maintenance.py` 只覆盖以下基础增量文件：

- 分子节点
- 2D 相似度边
- 3D 相似度边
- replacement 边
- isomer 边

该示例脚本当前读取 `molecule_delta.csv`、`similarity_delta.csv`、`similarity_3d_delta.csv`、`replacement_delta.csv`、`isomer_delta.csv`。而 `bulk-incremental` 输出的是标准关系文件名 `molecule.csv`、`similarity.csv`、`similarity_3d.csv`、`replacement_edges.csv`、`isomer.csv`。正式接入前，需要在导入层完成文件名映射或扩展导入脚本，不能直接把增量输出目录交给示例脚本后假设全部文件都会入库。

如果需要完整导入本次生成的全部关系，还需要在导入层补充以下 CSV 的处理逻辑：

- `formula.csv`、`molecule_formula.csv`
- `functional_group.csv`、`molecule_functional_group.csv`
- `scaffold.csv`、`molecule_scaffold.csv`、`scaffold_generalization.csv`
- `substructure.csv`
- `reaction_template.csv`、`molecule_template.csv`、`template_product.csv`、`transform.csv`

建议命令：

```bash
python -m product.relationship_produce.main batch \
  --csv-file product/new_file.csv \
  --output-dir product/output_large \
  --config product/relationship_produce/config.example.json \
  --relations scaffold,functional_group,formula_isomer
```

如果要先只建立替换关系：

```bash
python -m product.relationship_produce.main replacement \
  --csv-file product/new_file.csv \
  --output-dir product/output_large \
  --config product/relationship_produce/config.example.json
```

如果任务在 `replacement` 阶段中断，但 `output_dir/molecule.csv` 已经生成，可以直接恢复，不必重跑第1步：

```bash
python -m product.relationship_produce.main resume \
  --csv-file product/new_file.csv \
  --output-dir product/output_large \
  --config product/relationship_produce/config.large.json
```

说明：

- `resume` 会复用已有 `molecule.csv`
- 如果存在 `output_dir/replacement.checkpoint`，会尝试从该检查点继续 `replacement`
- 增强关系会重新生成，以避免中断后留下半截结果

### 4.2 增量模式输入

增量模式通过命令行直接输入单个分子：

- `--id`：新分子 ID
- `--smiles`：新分子 SMILES
- `--output-dir`：已有输出目录

要求：

- `output_dir/molecule.csv` 必须已经存在
- 新分子 ID 不能和现有分子重复
- 如果要增量生成 `similarity_3d`，3D 坐标文件中必须包含这个新分子的坐标

### 4.3 3D 坐标 CSV

如果配置里启用了 `similarity_3d`，需要提供 3D 坐标 CSV。

必须包含以下列：

- `molecule_id` 或 `id:ID(molecule)` 或 `ID` 或 `id`
- `atom_index`
- `x`
- `y`
- `z`

示例：

```csv
molecule_id,atom_index,x,y,z
M1,0,0.123,1.024,-0.553
M1,1,-0.331,0.443,0.228
M2,0,1.203,-0.883,0.772
```

要求：

- 同一个分子应有多行，每一行对应一个原子坐标
- `atom_index` 应与该分子的原子顺序一致
- 坐标应与输入 `SMILES` 能对应上，否则 3D 相似度结果不可信

补充说明：

- `batch` 模式下，如果没有单独配置 `coords_file`，但输入分子 CSV 自带 `geometry` 列，程序会自动提取为 `output_dir/coords_from_geometry.csv`
- 当前自动提取支持 `geometry` 为 JSON，且原子列表位于 `atomic_positions`

### 4.4 反应模板 CSV

如果配置里启用了 `reaction_template`，需要提供模板 CSV。

必需列：

- `template_id`
- `reaction_smarts`

可选列：

- `prior`
- `reaction_class`
- `source`

示例：

```csv
template_id,reaction_smarts,prior,reaction_class,source
T1,[C:1]=[O:2]>>[C:1][O:2],0.8,reduction,custom
T2,[N:1][C:2]=[O:3]>>[N:1][C:2][O:3],0.6,amide_reduction,custom
```

要求：

- `template_id` 必须唯一
- `reaction_smarts` 必须能被 RDKit 解析
- `prior` 如果存在，建议是 `0.0` 到 `1.0`

## 5. 配置文件怎么写

推荐直接复制 [config.example.json](/home/d1/recovery/wxd/che/product/relationship_produce/config.example.json:1) 再修改。

配置分为四块：

- 顶层 `selected_additional_relations`
- `processing`
- `replacement`
- `additional_relationships`

### 5.1 完整配置示例

```json
{
  "selected_additional_relations": [
    "scaffold",
    "functional_group",
    "formula_isomer",
    "substructure",
    "similarity",
    "similarity_3d",
    "complete_similarity",
    "complete_similarity_3d",
    "reaction_template"
  ],
  "processing": {
    "cpu_percent": 0.9,
    "csv_batch_size": 10000,
    "monitor_interval": 1.0,
    "checkpoint_file": null
  },
  "replacement": {
    "limit_heavy_atom_num": 10
  },
  "additional_relationships": {
    "substructure_index_mode": "indexed",
    "substructure_workers": 16,
    "substructure_query_batch_size": 512,
    "substructure_mol_cache_size": 50000,
    "substructure_index_batch_size": 5000,
    "substructure_heavy_bucket_max": 128,
    "substructure_candidate_cap": 256,
    "substructure_edge_cap": 64,
    "substructure_posting_scan_limit": 20000,
    "substructure_pair_timeout_seconds": 1.0,
    "fingerprint_bits": 2048,
    "reaction_template_file": "/path/to/reaction_templates.csv",
    "reaction_score_threshold": 0.6,
    "max_products_per_template": 20,
    "max_reactant_candidates_per_slot": 300,
    "max_reactant_combinations_per_template": 200,
    "reaction_workers": 1,
    "reaction_source_batch_size": 64,
    "similarity_2d": {
      "threshold": 0.8,
      "top_k": 64,
      "fingerprint_bits": 2048,
      "mode": "faiss",
      "ann_vector_mode": "morgan",
      "ann_dim": 128,
      "simhash_seed": 13,
      "probe_bits": 8,
      "max_posting": 3000
    },
    "similarity_3d": {
      "coords_file": "/path/to/coords.csv",
      "threshold": 0.75,
      "top_k": 48,
      "usr_prefilter": 0.88,
      "max_shape_per_source": 8
    },
    "complete_similarity_2d": {
      "threshold": 0.8,
      "fingerprint_bits": 2048
    },
    "complete_similarity_3d": {
      "coords_file": "/path/to/coords.csv",
      "threshold": 0.75
    }
  }
}
```

### 5.2 顶层字段

- `selected_additional_relations`
  说明：要执行哪些增强关系
  类型：字符串数组，或者不写
  可选值：`scaffold`、`functional_group`、`formula_isomer`、`substructure`、`similarity`、`similarity_3d`、`complete_similarity`、`complete_similarity_3d`、`reaction_template`
  不写时：默认执行全部增强关系

### 5.3 `processing` 字段

- `processing.cpu_percent`
  说明：replacement 阶段使用 CPU 的比例
  示例：`0.9`
- `processing.csv_batch_size`
  说明：批量读取和处理 CSV 的 batch size
  示例：`10000`
- `processing.monitor_interval`
  说明：内存监控采样间隔，单位秒
  示例：`1.0`
- `processing.checkpoint_file`
  说明：replacement 阶段检查点文件路径
  示例：`null` 或 `"/path/to/checkpoint.json"`

### 5.4 `replacement` 字段

- `replacement.limit_heavy_atom_num`
  说明：允许参与 replacement 计算的最大重原子数
  分子越大，replacement 越慢

### 5.5 `additional_relationships` 字段

- `additional_relationships.substructure_index_mode`
  说明：默认且推荐值为 `indexed`。该模式仅从 `molecule.csv` 构建独立 PatternFingerprint 倒排索引，不读取 `similarity.csv` 或其他关系文件。
- `additional_relationships.substructure_mol_cache_size`
  说明：每个精确匹配进程缓存的 RDKit 分子数量，默认 `50000`。
- `additional_relationships.substructure_index_batch_size`
  说明：构建紧凑分子索引时每批读取的记录数，默认 `5000`。它主要影响临时内存和索引吞吐量。
- `additional_relationships.substructure_heavy_bucket_max`
  说明：重原子分桶上限，超过该值的分子进入最后一个桶；默认 `128`。候选阶段仍逐条核验真实重原子数。
- `additional_relationships.substructure_candidate_cap`
  说明：每个 query 进入 RDKit 精确匹配的全局候选上限，默认 `256`。增大可提高召回，降低可缩短时间；所有写出的边仍是精确真阳性。
- `additional_relationships.substructure_edge_cap`
  说明：每个 query 最多发布的子结构边数，默认 `64`，用于控制常见小结构对应的边爆炸。
- `additional_relationships.substructure_posting_scan_limit`
  说明：每个 query 最多扫描的倒排 posting 数，默认 `20000`。超长 posting 使用覆盖全区间的确定性均匀抽样，而不是只保留低 ID 记录。
- `additional_relationships.substructure_pair_timeout_seconds`
  说明：单个 RDKit 精确子图匹配的超时秒数，默认 `1.0`；超时会记录到审计统计并跳过该 query 的剩余候选，避免病理结构拖死整个任务。
- `additional_relationships.substructure_query_batch_size`
  说明：每个可断点恢复任务包含的 query 数，默认 `512`。
- `additional_relationships.substructure_workers`
  说明：精确匹配进程数；`-1` 表示使用全部逻辑 CPU。大规模任务建议显式设置，避免与同机任务争抢资源。
- `additional_relationships.substructure_log_interval_chunks`
  说明：每完成多少个 query 分片输出一次进度、吞吐量、ETA、内存和截断统计。
- `additional_relationships.fingerprint_bits`
  说明：统一的指纹维度
- `additional_relationships.reaction_template_file`
  说明：反应模板 CSV 路径
- `additional_relationships.reaction_score_threshold`
  说明：反应转化边的最小置信度
- `additional_relationships.max_products_per_template`
  说明：每个模板对单分子保留的最大产物数
- `additional_relationships.max_reactant_candidates_per_slot`
  说明：多反应物模板每个位点保留的候选分子数
- `additional_relationships.max_reactant_combinations_per_template`
  说明：每个模板最多枚举的反应物组合数
- `additional_relationships.reaction_workers`
  说明：反应模板关系构建进程数
- `additional_relationships.reaction_source_batch_size`
  说明：反应模板计算时每个任务处理的 source 分子数量

`substructure_index_mode=indexed` 会生成：

```text
indexes/substructure_indexed/
substructure_parts/independent_inverted_v1_<run_id>/
```

索引目录保存 packed PatternFingerprint、重原子数、环数、元素计数、ID/SMILES 随机访问数据和 CSR posting。part 目录保存每批结果及 JSON 统计；中断后重跑相同命令会复用完整索引和已完成 part。最终输出仍为原有四列 `substructure.csv`。该层是有界召回图而非穷举 containment 图，因此缺少边不能作为“不存在子结构关系”的负证据。

可在可管理的语料上用严格穷举结果审计当前工作点的召回率：

```bash
python product/relationship_produce/scripts/benchmark_substructure_recall.py \
  --molecule-csv product/output_sample/molecule.csv \
  --substructure-csv product/output_sample/substructure.csv \
  --index-output-dir product/output_sample \
  --output product/output_sample/substructure_recall_audit.json \
  --sample-per-bin 100 \
  --workers 16
```

### 5.6 `additional_relationships.similarity_2d` 字段

- `threshold`
  说明：2D 相似度阈值
- `top_k`
  说明：精确 Tanimoto 重排后，每个源分子最终最多保留的关系数
- `candidate_pool_size`
  说明：FAISS 为每个源分子召回的初始候选数；必须不小于 `top_k`，增大通常提高召回质量，但增加精确 Tanimoto 计算量
- `fingerprint_bits`
  说明：Morgan 指纹维度
- `mode`
  说明：当前仅支持 `faiss`
- `ann_vector_mode`
  说明：2D FAISS 召回向量模式；`morgan` 使用 2048 维 Morgan 指纹归一化向量，召回更直接但慢；`simhash` 将 Morgan 指纹压缩为低维 SimHash 向量，速度优先
- `ann_dim`
  说明：`ann_vector_mode=simhash` 时的低维召回向量维度，常用 `64`、`128`、`256`；维度越低越快，但越可能漏召回
- `simhash_seed`
  说明：SimHash 随机投影种子；改变该值会改变召回索引，需要重建 2D FAISS 索引
- `reuse_prepared_index`
  说明：是否复用已生成的 2D packed 指纹文件：`indexes/similarity_2d_packed.bin`、`indexes/similarity_2d_counts.bin`、`indexes/similarity_2d_ids.json`
- `reuse_faiss_index`
  说明：是否在 `reuse_prepared_index=true` 时优先读取已保存的 `indexes/similarity_2d.faiss.index`；`ann_vector_mode=simhash` 时重建 128 维 FAISS 通常很快，共享存储上可设为 `false` 以避免读取大索引文件
- `faiss_index_type`
  说明：2D FAISS 索引类型；`flat` 为精确全库扫描，`ivf` 为 ANN 候选召回，适合百万级以上 CPU/GPU 加速
- `ivf_nlist`
  说明：`faiss_index_type=ivf` 时的聚类桶数量；越大召回桶越细，训练和索引开销也更高
- `ivf_nprobe`
  说明：`faiss_index_type=ivf` 时每个 query 搜索的桶数量；越大召回更充分但更慢
- `ivf_train_size`
  说明：`faiss_index_type=ivf` 时用于训练 IVF 索引的最大向量数量
- `ivf_train_seed`
  说明：从全库均匀抽取 IVF 训练向量以及 FAISS 聚类时使用的固定随机种子；改变后需要重建索引
- `probe_bits`
  说明：非 FAISS 回退路径使用的 probe bits
- `max_posting`
  说明：非 FAISS 回退路径使用的 posting 上限
- `tanimoto_workers`
  说明：2D FAISS 召回后精确 Tanimoto 过滤的进程数；FAISS 索引仍保留在主进程，不会被每个 worker 复制
- `tanimoto_task_batch_size`
  说明：每个 Tanimoto worker 任务包含的 query 分子数；过大可能增加进程间传输开销
- `pair_partition_count`
  说明：将有向 Top-K 归并为无向 pair 视图时使用的磁盘哈希分区数；增大可降低单分区内存，但产生更多临时文件
- `pair_max_open_files`
  说明：pair 归并阶段同时打开的最大临时文件数
- `persist_index`
  说明：是否保存当前流式 2D FAISS 索引；如果后续 `reuse_faiss_index=true`，可跳过 `加载复用2D指纹到FAISS` 阶段

说明：`flat` 模式不是 ANN，会对全部召回向量做精确内积扫描；`ivf` 模式才是 ANN 召回。两种模式都会先召回 `candidate_pool_size` 个候选，再计算精确 Morgan Tanimoto、按精确分数重排并保留最终 `top_k`。`ann_vector_mode=simhash` 时，FAISS 只负责低维近似召回，边上的 `similarity` 是精确 Morgan Tanimoto；该模式不保证得到全库精确 Top-K，也不表示完整阈值图。

`similarity_2d_directed.csv` 保留每个 source 的查询语义、ANN rank、精确重排 rank、代理分数以及交集/并集 popcount。`similarity.csv` 是所有有向结果规范化后的无向并集，不会使用 ID 大小过滤单向候选，并保持原有三列表头以兼容现有图数据库导入流程。方向互惠统计保存在 `similarity_2d_audit.json` 中。

2D 查询阶段会输出每个 query batch 的分段耗时：

```text
batch_time=..., dense=..., faiss=..., task=..., tanimoto=...
```

其中 `faiss` 是 IVF 查询耗时，`tanimoto` 是候选精确 Tanimoto 过滤耗时。

### 5.7 `additional_relationships.similarity_3d` 字段

- `coords_file`
  说明：3D 坐标 CSV 路径
- `threshold`
  说明：3D shape 相似度阈值
- `top_k`
  说明：ShapeTanimoto 重排后，每个源分子最终最多保留的关系数
- `candidate_pool_size`
  说明：USR FAISS 为每个源分子召回并进入 O3A/shape 精算的候选数；必须不小于 `top_k`
- `usr_prefilter`
  说明：USR 预过滤阈值
- `max_shape_per_source`
  说明：旧配置兼容字段；新版由 `candidate_pool_size` 控制精算量、由 `top_k` 控制最终保留量
- `faiss_index_type`
  说明：3D USR 向量 FAISS 索引类型；`flat` 为 12 维 USR 精确全库扫描，`ivf` 为 ANN 候选召回，适合后续大规模增量更新
- `ivf_nlist`
  说明：`faiss_index_type=ivf` 时的聚类桶数量
- `ivf_nprobe`
  说明：`faiss_index_type=ivf` 时每个 query 搜索的桶数量；越大召回越稳但越慢
- `ivf_train_size`
  说明：`faiss_index_type=ivf` 时用于训练 IVF 索引的最大 USR 向量数量
- `ivf_train_seed`
  说明：从全部 USR 向量均匀抽取 IVF 训练样本以及 FAISS 聚类时使用的固定随机种子
- `shape_workers`
  说明：3D shape 精算使用的进程数；只并行 RDKit O3A/ShapeTanimoto，不会让每个 worker 复制 FAISS 索引
- `shape_task_batch_size`
  说明：提交给 shape worker 的 source 分子任务批大小；过大可能增加进程间传输和内存峰值
- `pair_partition_count`
  说明：有向 3D Top-K 归并为无向 pair 视图时使用的磁盘哈希分区数
- `pair_max_open_files`
  说明：pair 归并阶段同时打开的最大临时文件数

说明：3D 的最终 `shape_similarity` 由 RDKit O3A 对齐后的 ShapeTanimoto 精算得到；`ivf` 只改变进入精算的 USR 候选集合。O3A 对齐失败时不会再用原始坐标计算不可比较的 shape 分数，而是写入 `similarity_3d_failures.csv`。成功边的 `alignment_method` 固定标记为 `usr_o3a_shape`。

`similarity_3d_directed.csv` 保留每个 source 经 shape 重排后的 Top-K；`similarity_3d.csv` 是无向并集并保留双向召回标志。`similarity_3d_audit.json` 汇总 shape 精算数、O3A 成败数、互惠/非互惠 pair、分数分布和计数恒等式。

新版相似度文件与旧版简化表头不兼容。`promote-incremental` 和 `--merge-into-baseline` 会校验新旧 CSV 表头；不一致时直接终止并回滚，不会把不同列结构静默追加到同一个文件。

64 核机器建议先使用：

```bash
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
```

并设置：

```json
"shape_workers": 24,
"shape_task_batch_size": 1000
```

### 5.8 `additional_relationships.complete_similarity_2d` 字段

- `threshold`
  说明：全量两两 2D 相似度阈值
- `fingerprint_bits`
  说明：Morgan 指纹维度

### 5.9 `additional_relationships.complete_similarity_3d` 字段

- `coords_file`
  说明：全量两两 3D 相似度使用的坐标文件
- `threshold`
  说明：全量两两 3D 形状相似度阈值

### 5.10 最常见的配置组合

只做 2D 相关关系：

```json
{
  "selected_additional_relations": ["scaffold", "functional_group", "formula_isomer", "substructure", "similarity"]
}
```

做 3D 相似度：

```json
{
  "selected_additional_relations": ["similarity_3d"],
  "additional_relationships": {
    "similarity_3d": {
      "coords_file": "/path/to/coords.csv"
    }
  }
}
```

做反应模板关系：

```json
{
  "selected_additional_relations": ["reaction_template"],
  "additional_relationships": {
    "reaction_template_file": "/path/to/reaction_templates.csv"
  }
}
```

做全量两两 2D / 3D 相似度：

```json
{
  "selected_additional_relations": ["complete_similarity", "complete_similarity_3d"],
  "additional_relationships": {
    "complete_similarity_2d": {
      "threshold": 0.8,
      "fingerprint_bits": 2048
    },
    "complete_similarity_3d": {
      "coords_file": "/path/to/coords.csv",
      "threshold": 0.75
    }
  }
}
```

## 6. CLI 用法

以下命令均假定已经激活目标 Python 环境，不绑定具体 conda 环境名称。

查看帮助：

```bash
python -m product.relationship_produce.main --help
```

全量生成：

```bash
python -m product.relationship_produce.main batch \
  --csv-file product/new_file.csv \
  --output-dir product/output_large \
  --config product/relationship_produce/config.large.json
```

只重跑增强关系：

```bash
python -m product.relationship_produce.main additional \
  --output-dir product/output_large \
  --config product/relationship_produce/config.large.json
```

临时覆盖配置里的关系集合：

```bash
python -m product.relationship_produce.main additional \
  --output-dir product/output_large \
  --config product/relationship_produce/config.large.json \
  --relations similarity,scaffold
```

或者：

```bash
python -m product.relationship_produce.main additional \
  --output-dir product/output_large \
  --config product/relationship_produce/config.large.json \
  --relations all
```

增量生成：

```bash
python -m product.relationship_produce.main incremental \
  --id M1001 \
  --smiles "CCOC" \
  --output-dir product/output_large \
  --config product/relationship_produce/config.large.json
```

批量增量维护：

```bash
python -m product.relationship_produce.main bulk-incremental \
  --old-output-dir product/output_large \
  --new-csv-file product/incremental/20260601/new_file.csv \
  --incremental-output-dir product/output_incremental_20260601 \
  --config product/relationship_produce/config.large.json \
  --relations scaffold,functional_group,formula_isomer,substructure,similarity,similarity_3d,reaction_template \
  --merge-into-baseline
```

只补跨批次边：

```bash
python -m product.relationship_produce.main bulk-incremental \
  --old-output-dir product/output_large \
  --new-csv-file product/incremental/20260601/new_file.csv \
  --incremental-output-dir product/output_incremental_20260601 \
  --config product/relationship_produce/config.large.json \
  --relations similarity,similarity_3d,substructure,formula_isomer \
  --skip-new-batch
```

将已经生成完成的增量目录提升为新基线：

```bash
python -m product.relationship_produce.main promote-incremental \
  --baseline-output-dir product/output_large \
  --incremental-output-dir product/output_incremental_20260601
```

只生成 replacement：

```bash
python -m product.relationship_produce.main replacement \
  --csv-file product/new_file.csv \
  --output-dir product/output_large \
  --config product/relationship_produce/config.large.json
```

只重建索引文件：

```bash
python -m product.relationship_produce.main indexes \
  --output-dir product/output_large \
  --config product/relationship_produce/config.large.json
```

只重建 2D 索引：

```bash
python -m product.relationship_produce.main indexes \
  --output-dir product/output_large \
  --config product/relationship_produce/config.large.json \
  --index-names similarity
```

只重建 3D 索引：

```bash
python -m product.relationship_produce.main indexes \
  --output-dir product/output_large \
  --config product/relationship_produce/config.large.json \
  --index-names similarity_3d
```

## 7. 输出目录

运行后会在 `output_dir` 下生成：

- `molecule.csv`
- `replacement_edges.csv`
- `scaffold.csv`
- `molecule_scaffold.csv`
- `scaffold_generalization.csv`
- `functional_group.csv`
- `molecule_functional_group.csv`
- `formula.csv`
- `molecule_formula.csv`
- `isomer.csv`
- `similarity.csv`
- `similarity_2d_directed.csv`
- `similarity_2d_audit.json`
- `similarity_3d.csv`
- `similarity_3d_directed.csv`
- `similarity_3d_failures.csv`
- `similarity_3d_audit.json`
- `complete_similarity.csv`
- `complete_similarity_3d.csv`
- `substructure.csv`
- `reaction_template.csv`
- `molecule_template.csv`
- `template_product.csv`
- `transform.csv`
- `relation_timing.json`

以及索引目录：

- `indexes/similarity_2d_ids.json`
- `indexes/similarity_2d_vectors.npy`
- `indexes/similarity_2d.faiss`
- `indexes/similarity_2d_packed.bin`
- `indexes/similarity_2d_counts.bin`
- `indexes/similarity_2d.faiss.index`
- `indexes/similarity_2d.faiss.meta.json`
- `indexes/similarity_3d_ids.json`
- `indexes/similarity_3d_vectors.npy`
- `indexes/similarity_3d.faiss`

## 8. 当前代码结构

- `core/`：配置、记录加载、输出和索引存储
- `edge_generators/`：各类增强关系生成器
- `edge_generators/registry.py`：关系注册表
- `relationships.py`：增强关系调度
- `pipeline.py`：批量、增量、仅增强、仅 replacement 入口

## 9. 已知限制

- 如果环境中没有安装 `faiss`，相似度计算会自动回退
- `reaction_template` 增量模式在数据量很大时耗时仍可能偏高
- 当前主要依赖命令行回归验证，自动化测试还不完整
