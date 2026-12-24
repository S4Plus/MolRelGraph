# 分子关系构建算法优化报告

本文档说明 `relationship_produce` 在大规模分子关系构建过程中的主要算法演进。报告按关系类型和处理阶段展开，描述每一类算法从朴素方案到当前实现的优化路径，包括原始问题、优化原因、优化方法、复杂度变化、解决效果和仍需注意的问题。

文中 `V0` 表示理论上的朴素基线方案，不一定在当前代码中完整保留；`V1/V2/V3` 表示后续实现或工程化优化阶段。

## 1. 总体背景

当前任务是基于数百万级分子数据生成图数据库导入文件，核心节点为 `molecule`，核心边包括：

- `replacement`：氢替换/取代基扩展关系。
- `similarity`：2D 分子指纹相似关系。
- `similarity_3d`：3D 形状相似关系。
- `substructure`：子结构包含关系。
- `isomer`：同分异构关系。
- `molecule_formula`：分子到分子式归属关系。
- `molecule_functional_group`：分子到官能团归属关系。
- `molecule_scaffold`：分子到骨架归属关系。
- `reaction_template` / `transform`：基于反应模板的模拟反应关系。
- `real_reaction` 相关边：外部真实反应网络关系。

在百万到千万级分子规模下，任何需要两两比较的算法都会迅速变成不可执行的任务。以 5,000,000 个分子为例：

```text
两两分子对数量约为 N * (N - 1) / 2
N = 5,000,000
分子对数量约为 12,499,997,500,000，即约 12.5 万亿对
```

如果每次比较只需要 0.1 ms，总耗时也会达到：

```text
12.5 万亿 * 0.1 ms = 1.25e12 ms
约 39.6 年
```

因此当前系统的核心优化方向是：

- 避免全量两两比较。
- 将关系构建转化为索引查找、候选召回、精算过滤。
- 使用流式读取减少一次性内存占用。
- 对可独立处理的分子或查询分块并行。
- 对超大中间结构增加内存保护和失败回退。
- 对长时间任务增加日志、进度、checkpoint 和可单独重跑能力。

## 2. 输入数据处理与分子标准化优化

### V0：一次性读取完整 CSV

最直接的方案是使用 `pandas.read_csv` 一次性读取全部输入，然后在内存中构建所有分子对象、标准化 SMILES、分子式、3D 坐标和中间索引。

该方案的问题：

- 输入文件达到数百万行时，DataFrame 本身会占用大量内存。
- 如果 CSV 中包含 3D 坐标列，行数可能远高于分子数，内存进一步放大。
- 后续关系构建还会叠加 RDKit `Mol` 对象、指纹、索引、候选列表，极易爆内存。
- 程序中断后，已经完成的中间计算不容易复用。

### V1：分块读取与流式预处理

优化方式：

- 使用 `chunksize` 分块读取 CSV。
- 每批计算 `formula`、`ismiles`、canonical SMILES 等字段。
- 3D 坐标不在普通 molecule 流程中展开，单独进入 3D 相似度处理流程。
- 对无效 SMILES、空值、NaN、非字符串值统一过滤。

解决的问题：

- 避免输入阶段一次性读入全部数据。
- 脏数据不会导致整个任务中断。
- 分块日志可以显示读取批次、累计行数和当前阶段。

### V2：规范化 SMILES 类型清洗

原始问题：

在 CSV 中，`SMILES` 字段可能出现空值、NaN 或被 pandas 解析成 `float`。如果直接传给：

```python
Chem.MolFromSmiles(smiles)
```

会触发类型错误。

优化方式：

- 增加 `normalize_smiles_value`。
- 对输入值做空值判断、字符串转换和 strip。
- 无效值直接跳过，不进入 RDKit。

解决的问题：

- 单条异常数据不再导致全流程失败。
- 日志中统计无效行数量，便于数据质量检查。

## 3. replacement 氢替换关系算法优化

### 3.1 V0：分子两两比较基线方案

朴素做法是对任意两个分子 `A` 和 `B` 判断是否存在一种官能团替换，使得 `A -> B` 成立。

理论流程：

```text
for A in molecules:
  for B in molecules:
    判断 B 是否可以由 A 的某个 H 位点替换官能团得到
```

复杂度：

```text
O(N^2 * C)
```

其中 `N` 是分子数，`C` 是单对分子结构判断成本。

该方案不可行的原因：

- 5 百万分子对应约 12.5 万亿对。
- 每对分子还需要结构级判断，不是简单字符串比较。
- 绝大多数分子对没有 replacement 关系，计算浪费极大。

### 3.2 V1：生成式 replacement

核心思想从“比较两个分子是否存在替换关系”改为“从源分子生成可能产物，然后查产物是否存在于库中”。

算法流程：

```text
1. 对全库分子建立 canonical_smiles -> molecule_id 的哈希索引。
2. 对每个源分子，找到可替换 H 的位置。
3. 枚举常见官能团。
4. 在每个可替换位置上执行 replace_hydrogen。
5. 对生成的新分子做 canonical SMILES。
6. 用哈希集合 O(1) 判断生成物是否存在于库中。
7. 如果存在，写出 source -> target replacement 边。
```

复杂度变化：

```text
V0: O(N^2 * C)
V1: O(N * H * G * R)
```

其中：

- `H` 是单个分子的可替换 H 位点数。
- `G` 是官能团数量。
- `R` 是一次替换和 canonical 化成本。

由于 `H` 和 `G` 相对有限，复杂度从两两分子对降低为按分子生成候选。

解决的问题：

- 不再需要遍历所有分子对。
- 通过 canonical SMILES 哈希索引快速判断目标分子是否存在。
- replacement 关系构建由不可执行变为可执行。

### 3.3 V2：多进程加速

replacement 中每个源分子的替换枚举相互独立，适合并行。

优化方式：

- 主进程构建：
  - `canonical_smiles_set`
  - `smiles_to_id`
  - `functional_groups`
- worker 进程只处理分子批次。
- 每个 worker 返回该分子的 replacement 边。
- 主进程统一写 CSV。

解决的问题：

- 单核 RDKit 替换和 canonical 化速度不足。
- 多进程能并行利用 CPU，提高吞吐。

### 3.4 V3：流式两遍处理

原始问题：

replacement 需要全库目标集合，否则无法判断生成物是否在库中。如果直接把完整输入和所有中间对象放进内存，会占用过高。

优化方式：

- 第一遍流式扫描 CSV，只构建轻量级索引：
  - canonical SMILES 集合。
  - canonical SMILES 到 molecule_id 的映射。
- 第二遍流式扫描 CSV，按批生成 replacement。
- 每批处理完成后释放临时变量并 `gc.collect()`。

解决的问题：

- 避免持有完整输入 DataFrame。
- 保留 replacement 所必需的全局查找能力。

### 3.5 V4：checkpoint 断点续跑

原始问题：

replacement 任务运行时间长，如果中断或异常退出，重新从头跑会浪费大量时间。

优化方式：

- 增加 checkpoint 文件。
- 每处理一批分子，将已处理 molecule_id 写入 checkpoint。
- 重新运行时加载 checkpoint，跳过已处理分子。

解决的问题：

- 程序中断后可从接近中断位置继续。
- 降低长任务失败成本。

### 3.6 V5：去掉重原子数限制

早期为了控制计算量，replacement 可以配置 `limit_heavy_atom_num`，只处理较小分子。

问题：

- 大分子不参与 replacement，图关系不完整。
- 对全量建图场景，会导致部分分子缺少 replacement 边。

优化方式：

- 将 `replacement.limit_heavy_atom_num` 设置为 `null`。
- `_within_heavy_atom_limit` 在 limit 为 `None` 时对所有分子返回 true。

结果：

- 所有有效分子都参与 replacement。
- 计算量增加，但关系完整性提高。

## 4. 2D similarity 相似度算法优化

### 4.1 V0：全量 Tanimoto 两两精算

朴素方案：

```text
1. 为每个分子计算 Morgan fingerprint。
2. 对所有分子对计算 Tanimoto similarity。
3. similarity >= threshold 时写边。
```

复杂度：

```text
O(N^2 * F)
```

其中 `F` 是指纹比较成本。

问题：

- 5 百万分子对应约 12.5 万亿次比较。
- 指纹矩阵和结果边都可能很大。
- 即使单次 Tanimoto 很快，总体仍不可接受。

### 4.2 V1：FAISS topK 召回

优化思路：

将二进制指纹转换为归一化向量，用内积近邻搜索获得候选 topK，再对候选做 Tanimoto 精算。

流程：

```text
1. 计算 Morgan fingerprint。
2. 转换为 dense binary vector。
3. 按向量 L2 norm 归一化。
4. 使用 FAISS IndexFlatIP 召回 topK。
5. 对 topK 候选重新计算精确 Tanimoto。
6. 超过阈值则写 similarity 边。
```

复杂度变化：

```text
V0: O(N^2)
V1: O(N * topK * exact_tanimoto)
```

解决的问题：

- 避免全量两两精算。
- topK 候选数可配置。
- 输出边数量受阈值和 topK 控制。

### 4.3 V2：流式构建与 memmap 存储

原始问题：

即使使用 FAISS，若一次性将所有指纹 dense vector 保存在内存中，内存仍可能过高。

优化方式：

- 分批读取 `molecule.csv`。
- 每批计算：
  - packed binary fingerprint。
  - bit count。
  - normalized dense vector。
- packed fingerprint 和 bit count 写入磁盘 memmap 文件：
  - `similarity_2d_packed.bin`
  - `similarity_2d_counts.bin`
  - `similarity_2d_ids.json`
- FAISS 索引只持有检索所需向量。
- 精算阶段按 `query_batch_size` 分批读取 packed 数据。

解决的问题：

- 降低 Python 对象和 DataFrame 常驻内存。
- 精确 Tanimoto 使用 packed bit 运算，速度更快。
- 关系边流式写出，不在内存里累计。

### 4.4 V3：GPU FAISS 支持

原始问题：

CPU FAISS 在百万级向量 topK 查询中仍可能耗时较长。

优化方式：

- 配置 `use_gpu`、`gpu_device`、`gpu_use_float16`。
- 如果环境支持 GPU FAISS，使用 `faiss.index_cpu_to_gpu`。
- 如果 GPU FAISS 不可用，自动回退 CPU。

解决的问题：

- 在支持 GPU 的环境中提高 topK 检索速度。
- 不强依赖 GPU，保证 CPU 环境仍可运行。

### 4.5 V4：索引持久化开关

原始问题：

保存完整 2D dense 向量索引会占用大量磁盘和时间，不是每次都需要。

优化方式：

- 增加 `persist_index` 配置。
- 默认不持久化完整 dense 向量索引。
- 需要增量或调试时再开启。

解决的问题：

- 减少默认执行的磁盘写入。
- 保持全量构建流程更轻量。

## 5. 3D similarity 形状相似算法优化

### 5.1 V0：全量 3D shape 两两精算

朴素方案：

```text
1. 为每个分子构建 3D conformer。
2. 对所有分子对做 3D 对齐。
3. 计算 ShapeTanimoto。
4. 超过阈值写边。
```

复杂度：

```text
O(N^2 * A)
```

其中 `A` 是 3D 对齐和 shape 计算成本。

该方案比 2D 全量更不可行，因为 3D shape 精算远慢于指纹比较。

### 5.2 V1：USR 向量预筛选

优化思路：

USR 是 12 维 3D 形状描述符，可以快速表示分子空间形状。先用 USR 做近邻召回，再对少量候选做 shape 精算。

流程：

```text
1. 从 3D 坐标构建 RDKit 3D molecule。
2. 计算 RDKit GetUSR 12 维向量。
3. 对 USR 向量归一化。
4. 使用 FAISS topK 召回候选。
5. 对候选执行 O3A/ShapeTanimoto 精算。
6. 写出 shape_similarity 和 usr_similarity。
```

复杂度变化：

```text
V0: O(N^2 * shape)
V1: O(N * topK * shape)
```

解决的问题：

- 3D 精算次数从两两级别降低到 topK 级别。
- USR 召回可以快速找到形状近邻。

### 5.3 V2：3D 坐标流式解析

原始问题：

3D 坐标可能来自巨大的坐标 CSV。如果一次性加载 `molecule_id -> coords`，内存会非常高。

优化方式：

- 按坐标文件顺序流式读取。
- 使用 `_iter_grouped_coords` 按 molecule_id 聚合坐标。
- 扫描 `molecule.csv` 时与坐标流匹配。
- 只将可用 3D 分子的 meta 写入 SQLite。
- USR 向量写入二进制文件。

生成的可复用文件：

```text
indexes/similarity_3d_meta.sqlite
indexes/similarity_3d_usr_vectors.bin
```

解决的问题：

- 不再一次性将全部 3D 坐标读入内存。
- 后续查询从 SQLite 和 memmap 读取必要 meta。

### 5.4 V3：prepared index 复用

原始问题：

如果每次重跑 3D similarity 都重新解析坐标文件，会重复消耗大量时间。对于上亿行坐标文件，这一步可能成为主要瓶颈。

优化方式：

- 增加 `reuse_prepared_index`。
- 如果存在：
  - `similarity_3d_meta.sqlite`
  - `similarity_3d_usr_vectors.bin`
- 则跳过坐标解析，直接加载 USR 向量到 FAISS。

解决的问题：

- 重跑 3D 边时不必重复解析坐标。
- 可以只调整阈值、topK、batch size 后重新生成边。

### 5.5 V4：GPU FAISS 和小批量查询

原始问题：

3D USR topK 查询在百万级分子上仍然有明显耗时。查询批次过大时，neighbor matrix 和 meta cache 会占用较多内存。

优化方式：

- 支持 GPU FAISS。
- 使用 `query_batch_size` 控制每批查询数量。
- 每批只加载该批 query 和候选需要的 meta。
- 每批结束后删除临时对象并 `gc.collect()`。

解决的问题：

- GPU 环境下提高 topK 召回速度。
- 降低单批查询时的峰值内存。

### 5.6 V5：topK 保留与 shape 精算策略

早期策略会在 FAISS topK 后继续使用 shape 阈值过滤，只有 `shape_similarity >= threshold` 才写边。

问题：

- topK 候选已经经过 USR 召回，如果 shape 阈值过高，会丢掉很多已经计算过的候选。
- 在某些应用中，候选排序本身比硬阈值过滤更重要。

优化方向：

- 支持将 threshold 设置为较低值，例如 `0.0`。
- 保留 topK 内候选，并写出：
  - `shape_similarity`
  - `usr_similarity`
  - `method`
- 由后续查询或业务层决定如何过滤。

解决的问题：

- 避免“召回并精算后又大量丢弃”的浪费。
- 保留更多候选证据，适合前端排序和多证据融合。

### 5.7 当前仍需注意的问题

3D similarity 的主要内存来源包括：

- FAISS 索引。
- USR memmap 查询批次。
- neighbor_scores / neighbors 矩阵。
- SQLite meta 批量读取结果。
- RDKit 3D molecule cache。
- 输出边缓冲和系统页缓存。

因此流式处理不等于零内存，只是把内存限制在可控批次内。大规模运行时应控制：

- `query_batch_size`
- `top_k`
- `max_shape_per_source`
- `use_gpu`
- `gpu_use_float16`

## 6. substructure 子结构关系算法优化

### 6.1 V0：全量子结构两两匹配

朴素方案：

```text
for query in molecules:
  for target in molecules:
    if target.HasSubstructMatch(query):
      write query -> target
```

复杂度：

```text
O(N^2 * S)
```

其中 `S` 是 RDKit 子结构匹配成本。

该方案不可行的原因：

- 两两分子对数量达到万亿级。
- `HasSubstructMatch` 是图匹配操作，比普通数值比较更重。
- 大量 query 与 target 的重原子数、指纹特征明显不可能匹配，直接精算会严重浪费。

### 6.2 V1：重原子数剪枝

早期可使用 query 重原子数限制，例如只让较小片段作为 query。

剪枝逻辑：

```text
target.heavy_atoms > query.heavy_atoms
```

如果 query 重原子数大于等于 target，则 query 不可能是 target 的真子结构。

优点：

- 大幅减少候选。
- 对片段检索场景有效。

问题：

- 如果只处理小 query，关系不完整。
- 大分子之间的子结构关系会被跳过。
- 不适合全量建图。

### 6.3 V2：PatternFingerprint 倒排索引

核心思想：

如果 query 是 target 的子结构，那么 query 的 PatternFingerprint bit 通常应被 target 覆盖。可以先用 fingerprint bit 做候选召回，再做 RDKit 精确匹配。

索引构建：

```text
for molecule idx:
  bits = PatternFingerprint(molecule)
  for bit in bits:
    pattern_postings[bit].append(idx)
```

查询流程：

```text
1. 计算 query 的 pattern bits。
2. 选择 posting 最短的若干 rare bits。
3. 对这些 rare bit 的 posting list 取交集。
4. 过滤 target.heavy_atoms > query.heavy_atoms。
5. 限制 max_candidates。
6. 对候选执行 bits.issubset 和 HasSubstructMatch。
7. 命中后写 substructure 边。
```

复杂度变化：

```text
V0: O(N^2 * S)
V2: O(N * B + Q * C * S)
```

其中：

- `B` 是构建 fingerprint bit 的成本。
- `Q` 是 query 数量。
- `C` 是平均候选数，通常远小于 N。
- `S` 是精确子结构匹配成本。

解决的问题：

- 大部分不可能匹配的分子对在 fingerprint 阶段被过滤。
- 精确子结构匹配只对候选执行。
- 子结构关系构建从不可执行变成可分批处理。

### 6.4 V3：取消 query 重原子上限

问题：

仅对小 query 建边会导致全量图中缺少大分子之间的子结构关系。

优化方式：

- `_resolve_query_indices` 改为所有 `heavy_atoms > 0` 的分子都作为 query。
- 不再使用 `substructure_query_heavy_max` 控制 query 范围。

结果：

- 子结构边覆盖更完整。
- 计算量和索引压力增加。

### 6.5 V4：候选规模控制

全量 query 后，部分 fingerprint bit 过于常见，其 posting list 非常长。如果直接取交集或遍历，会导致候选爆炸。

优化方式：

- `substructure_probe_bits`：只选择若干最稀有 bit。
- `max_substructure_posting`：跳过 posting list 过长的 bit。
- `max_substructure_candidates`：每个 query 最多保留一定数量候选。

解决的问题：

- 防止极常见 bit 造成候选集合过大。
- 控制单个 query 的最坏计算成本。

代价：

- 这是候选召回策略，候选上限过小可能降低召回。
- 如果追求更完整关系，需要提高候选上限，但耗时和内存会上升。

### 6.6 V5：chunk 级多进程

子结构 query 之间相互独立，适合并行。

优化方式：

- 将 query indices 切分为 chunk。
- 每个 worker 处理一个 chunk。
- worker 写临时 part 文件。
- 主进程最后合并 part 文件。

优势：

- 避免多个进程同时写同一个 CSV。
- 可以按 chunk 统计：
  - queries
  - candidates
  - exact_checks
  - edges
  - skipped_postings
  - no_candidates

### 6.7 V6：多进程 fork 内存保护

暴露的问题：

在 5 百万分子规模下，倒排索引构建完成后，主进程内存可能达到 250GB 以上。此时再启动多进程会触发：

```text
OSError: [Errno 12] Cannot allocate memory
```

原因：

- Linux `fork()` 会为子进程复制父进程地址空间。
- 即使采用 copy-on-write，操作系统也需要为父进程的大地址空间预留资源。
- 主进程已经持有巨大的 `records`、`pattern_bits_list`、`pattern_postings`，此时 fork 多个 worker 风险极高。

优化方式：

- 增加 `substructure_fork_memory_limit_mb`。
- 索引构建完成后检查当前内存。
- 如果超过阈值，自动将 worker 数降为 1。
- 如果仍尝试多进程且 fork 失败，捕获 `Errno 12`，自动回退串行继续执行。

解决的问题：

- 避免倒排索引建完后在启动 worker 阶段崩溃。
- 提高长任务稳定性。

代价：

- 高内存场景下会放弃多进程，执行速度下降。
- 但相比直接崩溃，串行继续更可控。

### 6.8 V7：无损 PatternFingerprint 候选筛选

V4 的 posting 和 candidate 上限虽然控制了运行时间，但会造成确定性漏召回：

- 若选中的 probe bits 均超过 posting 上限，候选集合不会建立；
- 候选在完整 fingerprint 子集检查之前被截断，真实匹配可能排在截断范围之外；
- 调大上限只能缓解问题，不能提供完整性保证。

当前版本改为：

```text
按 target 分片建立 PatternFingerprint 倒排索引
→ 按 posting 长度排序 query bits
→ 在 NumPy/C 中求交若干最稀有 postings
→ 对剩余候选执行打包位向量 query-bits ⊆ target-bits 检查
→ 应用重原子数必要条件
→ 对所有剩余候选执行 RDKit HasSubstructMatch
→ 分片写出并原子合并
```

该筛选只使用子结构匹配的必要条件，不再跳过 posting，也不再截断候选，因此候选阶段不会因为人为上限产生假阴性。NumPy posting 求交和打包位校验替代 Python 逐候选 `set.issubset`，只改变执行效率。非空分子若产生空 PatternFingerprint，则回退到当前 target 分片扫描并执行精确匹配。该版本分片目录带有 `complete_v3` 算法版本，旧版 `.done` 文件不会被误复用。

在正式 `molecule.csv` 的 200,000 分子 target 分片上进行了执行基准。单进程对 1,023 个查询的完整候选筛选吞吐为约 1,635 query/s，平均保留 47.6 个精确候选；48,718 次 RDKit 精确匹配耗时约 0.66 秒。16 worker 对连续 50,000 个真实查询的端到端处理耗时约 12.6 秒，完成 6,522,742 次精确检查并写出 656,333 条边，吞吐约 3,967 query/s。该基准用于估算构建时间，不代表所有分片具有相同候选或输出分布。

复杂度为：

```text
O(index_build + Σ posting_intersection + Σ packed_subset_check + Σ exact_candidate_match)
```

它通常远小于全量两两匹配，但最坏情况无法保证低于 `O(N²)`：高频小 query 的真实输出本身可能包含 `O(N)` 条边，全部 query 的总输出也可能达到 `O(N²)`。完整模式优先保证关系覆盖，不再提供固定的单-query 计算上限。

### 6.9 V8：元素计数必要条件、代价感知调度与微任务断点

V7 在普通分子上吞吐较高，但固定 1,000-query 任务会被少量长尾查询拖住。尤其是含重复离子或多个点分隔组分的结构，PatternFingerprint 只能表示模式是否出现，不能表示同一元素必须出现多少次；大量元素数量不足的 target 因而进入 RDKit 精确子图匹配。若其中一个查询具有较高匹配复杂度，一个 worker 会长时间占用 CPU，其余 worker 在当前 part 末尾等待。

V8 增加三项不改变真阳性集合的优化：

```text
PatternFingerprint posting 求交
→ query/target 显式原子元素计数签名过滤
→ target[element] >= query[element] 必要条件过滤
→ 完整 PatternFingerprint bit 子集过滤
→ 按最稀有 posting 长度估算 query 成本
→ 同时按最大 query 数和估算成本动态拆分微任务
→ RDKit HasSubstructMatch 精确确认
→ 每个微任务独立写出 CSV 和原子化 .done 标记
→ part 完成后原子合并
```

元素计数覆盖是注入式子图映射的严格必要条件：若 query 含有某元素 `k` 个原子，target 少于 `k` 个，则不可能存在合法映射。因此该过滤不会删除真阳性。正式数据中导致长尾的 `C.C.C.C.C.C.C.C.[K+]` 查询，在 199,977 个真实 target 记录上经 V7 筛选后有 493 个候选；增加元素计数后降为 65 个，65 次精确匹配耗时 0.013 秒并得到 64 个真阳性。

调度器不再固定每 1,000 个 query 为一个任务。`substructure_query_batch_size` 约束单任务 query 上限，`substructure_task_cost_limit` 约束按最稀有 posting 估算的累计候选工作量。高代价 query 自动形成独立微任务，避免长尾查询与大量普通查询绑定。两个参数均不截断 posting 或候选，只改变调度粒度。

每个微任务完成后立即写入结果文件和 JSON `.done` 标记。中断后重新执行时，程序验证结果文件和标记并跳过已完成微任务，因此不再以 50,000-query part 作为最小重算单位。V8 使用 `complete_v4` 独立分片目录，防止复用 V7 的不完整中间状态。

### 6.10 V9：面向百万级数据的候选有界关系图

即使 V8 消除了已知长尾，完整 containment 图仍没有可接受的全局运行上界。简单 query 可能匹配大量 target，真实边集合本身也可能接近二次规模。对于 500 万级数据，继续要求所有合法边既会产生不可预测的计算时间，也可能生成难以存储和使用的关系文件。

当前正式模式改为候选有界关系图：

```text
完整必要条件筛选得到候选
→ 按 target-query 重原子增量升序
→ 按额外 PatternFingerprint bit 数升序
→ 按稳定 target 顺序消除并列
→ 每个 query、每个 200,000-target 分片保留前 64 个候选
→ RDKit HasSubstructMatch 精确确认
```

该模式明确区分 precision 与 recall：所有写出的边仍经过 RDKit 精确子结构匹配，因此不会因近似召回引入假阳性；候选上限之外的真实关系可能不被发布，因此不保证穷举召回。候选上限使每个 query 在每个 target 分片的精确匹配次数具有硬上界，避免单个常见小结构触发近乎全库的精确检查。

默认 `substructure_candidate_cap_per_shard=64`。降低为 32 可优先保证执行时间，增大为 128 可提高覆盖。正式分片目录使用 `bounded_v5`，并编码 fingerprint、target/query shard size 和 candidate cap，不会复用 `complete_v3`、`complete_v4` 或参数不同的中间结果。

### 6.11 V10：复用全局2D候选图的线性有界尝试（已淘汰）

V9虽然限制了每个target分片的候选数，但每个query仍需遍历全部target分片。分片数量随数据规模增长，精确匹配上限和候选筛选成本仍具有二次趋势。一次500万级运行的前100万次query-shard评估产生约9250万候选，其中约8729万随后被截断，说明主要开销已经转移到“生成不会使用的候选”。

V10不再重新构造全库两两候选，而是复用已经生成的全局2D有界候选图：

```text
similarity.csv 全局候选对
→ 按重原子数确定 query/target 方向
→ 完整 PatternFingerprint bit 子集必要条件
→ 选定元素计数覆盖必要条件
→ RDKit HasSubstructMatch 精确确认
→ 原子化分片结果与断点恢复
```

`similarity.csv`来自全库ANN召回和精确Morgan--Tanimoto重排，因此总候选规模由2D邻域参数约束。子结构构建复杂度由query-target分片笛卡尔积改为与已发布候选边数线性相关：

```text
O(N * fingerprint_generation + E_similarity * fingerprint_screen + C_exact * subgraph_match)
```

其中 `E_similarity` 约为 `O(N*K_similarity)`，`C_exact <= E_similarity`。该模式不会把相似边直接认定为子结构边；所有写出的边仍经过RDKit精确确认。代价是只覆盖2D候选图中的containment关系，不保证任意远距离子结构对的召回。

该尝试虽然运行开销较低，但子结构召回被2D近邻图的覆盖范围直接限制，导致 `substructure` 与另一种关系的生成参数和完成状态耦合。它不再作为当前实现，相关运行入口已经删除。

### 6.12 V11：独立重原子分桶 CSR 倒排索引

当前版本重新把子结构候选召回建立在其自身的必要条件上，同时通过全局有界预算避免退回分片笛卡尔扫描：

```text
molecule.csv
→ 逐分子计算 2048-bit RDKit PatternFingerprint
→ 按重原子数分桶并建立 fingerprint-bit CSR 倒排表
→ query 在更大重原子桶中选择最稀有 active-bit posting
→ 对超长 posting 做覆盖全区间的确定性均匀抽样
→ 元素计数覆盖过滤
→ 完整 PatternFingerprint bit 子集过滤
→ 按重原子增量、元素盈余、环数差和额外 bit 数排序
→ 每个 query 保留 256 个候选
→ RDKit GetSubstructMatch 精确确认
→ 每个 query 最多发布 64 条边
```

分子属性、字符串和倒排表均保存为磁盘 memmap/CSR 文件。worker 共享只读索引并按需从紧凑 SMILES 存储重建 RDKit 分子，因此不会把数百万个 Python 集合或 RDKit Mol 对象复制到每个进程。每个 query part 原子化写盘并带独立统计文件，支持断点续跑。

该算法只读取 `molecule.csv`，与 `similarity`、`similarity_3d`、`replacement` 等关系完全独立。全量模式对所有有效分子发起 query；bulk-incremental 模式在同一索引中标记来源组，只发布 old-new 候选。

在 posting 扫描上限 `P`、候选上限 `K`、发布边上限 `L` 和重原子桶数 `B` 固定时，查询阶段的有界复杂度可写为：

```text
O(N * (B * A + P * W + K * S))
```

其中 `A` 是 query 的活跃 PatternFingerprint bit 数，`W` 是 packed fingerprint 字长，`S` 是一次精确子图匹配成本。索引阶段与分子数和总 posting 数线性相关。算法不枚举 `N^2` 分子对，但由于 `P`、`K` 和 `L` 是有界参数，它构建的是高精度代表性子结构邻域，而不是完整 containment 闭包。

为防止单个病理分子对长期占用 worker，每次精确匹配有独立超时，并在日志与 `last_run_audit.json` 中报告。超时、posting 抽样和候选截断都可能产生假阴性，但不会产生假阳性，因为每条发布边仍必须通过 RDKit 精确验证。

20万真实分子压力测试中，候选上限从128提高到256仅使复用索引后的查询时间由63.85秒增加到72.80秒。500个按重原子数分层的严格审计查询中，109个存在真阳性；相对于按正式排序规则定义的精确Top-64，宏平均召回率为0.9427，微平均召回率为0.8397。该审计用于选择默认工作点，不构成全库穷举召回保证。

### 6.13 substructure 当前方案总结

当前默认子结构算法本质是：

```text
独立 PatternFingerprint CSR 倒排索引
+ 重原子分桶与最稀有bit posting召回
+ 元素计数覆盖必要条件
+ 完整 PatternFingerprint bit 子集过滤
+ 全局候选排序和有界截断
+ RDKit HasSubstructMatch 精确确认
+ 微任务级断点续跑和日志
+ memmap紧凑索引和按需分子重建
+ 多进程精确匹配
```

该方案将不可控的完整 containment 构建转换为可执行的高精度候选关系构建。主要边界包括：

- 子结构候选完全独立于其他关系。
- PatternFingerprint和元素计数只负责必要条件筛选，最终精度由RDKit确认。
- 缺少子结构边不能作为不存在containment关系的负证据。
- 增大posting扫描、候选或边上限会提高潜在覆盖，同时增加子结构阶段的时间和输出规模。

当前默认工作点优先保证百万级可执行性和已发布边的精确性。召回率应通过 `scripts/benchmark_substructure_recall.py` 在可管理语料和分层query上持续审计。

## 7. formula / isomer 关系优化

### V0：同分异构两两比较

朴素方案：

```text
for A in molecules:
  for B in molecules:
    if formula(A) == formula(B) and canonical(A) != canonical(B):
      write isomer edge
```

复杂度：

```text
O(N^2)
```

问题：

- 同分异构判断本质上不需要两两扫描。
- 分子式可以作为天然分组 key。

### V1：按 formula 分组

优化方式：

- 为每个分子计算 formula。
- 按 formula 聚合分子。
- 每个 formula 组内生成同分异构边。
- 同时生成 formula 节点和 molecule -> formula 边。

复杂度变化：

```text
V0: O(N^2)
V1: O(N + sum(group_size^2))
```

由于绝大多数 formula 分组远小于全库规模，计算量显著降低。

解决的问题：

- 避免跨不同分子式的无意义比较。
- formula 节点也为图查询提供了中间节点，可直接支持“同分子式分子”查询。

## 8. scaffold 与 functional group 关系优化

### 8.1 scaffold

朴素方案：

对分子两两比较骨架是否相同或是否泛化相同。

问题：

- 相同骨架关系不需要两两比较。
- scaffold 可以从单个分子独立提取。

当前优化：

```text
1. 对每个分子独立计算 Murcko scaffold。
2. 生成 scaffold 节点。
3. 写 molecule -> scaffold 边。
4. 对 scaffold 生成 generic scaffold。
5. 写 scaffold -> generic scaffold 边。
```

优点：

- 从两两比较变成单分子提取。
- 同骨架、scaffold hopping 查询交给图遍历完成。

### 8.2 functional group

朴素方案：

对每个分子与所有可能官能团做匹配，并在查询时实时计算。

问题：

- 前端查询时实时 RDKit 匹配会慢。
- 官能团组成是可预计算特征。

当前优化：

```text
1. 预定义常见官能团 SMARTS/SMILES。
2. 对每个分子离线匹配。
3. 写 functional_group 节点。
4. 写 molecule -> functional_group 边，保存 count 和 positions。
```

优点：

- 查询官能团组成时只需要图遍历。
- 可支持按官能团反查分子。

## 9. reaction_template 模拟反应优化

### V0：全库反应物组合枚举

朴素方案：

对每个模板，将全库所有分子按反应物槽位做笛卡尔积组合，再尝试反应。

复杂度：

```text
O(T * N^R)
```

其中：

- `T` 是模板数。
- `N` 是分子数。
- `R` 是模板反应物槽位数。

如果一个模板有两个反应物槽位，5 百万分子会产生 25 万亿组合，完全不可行。

### V1：候选槽位限制

优化方式：

- 每个模板槽位先筛选候选反应物。
- 使用 `max_reactant_candidates_per_slot` 限制每个槽位候选数。
- 使用 `max_reactant_combinations_per_template` 限制每个模板组合数。
- 使用 `max_products_per_template` 限制产物写出数量。

解决的问题：

- 防止模板反应组合爆炸。
- 让 reaction_template 可以作为候选生成工具，而不是全组合穷举。

### V2：模板文件外置

优化方式：

- 将常见反应模板放在 CSV 文件中。
- 配置项 `reaction_template_file` 指向模板文件。
- 可独立维护模板集合，不需要改代码。

解决的问题：

- 提高模板扩展性。
- 支持根据业务场景调整模板范围。

## 10. bulk incremental 增量维护优化

### 10.1 V0：新增数据后全量重跑

朴素方案：

新增一批分子后，将旧库和新数据合并，然后重新生成所有关系。

问题：

- 旧库内部关系已经存在，重复计算浪费巨大。
- 新增 500 万数据时，全量重跑可能持续数天甚至更久。
- 已导入图数据库的旧边也会重复生成。

### 10.2 V1：新批次内部关系 + old-new 跨批次关系

优化方式：

将增量维护拆成两部分：

```text
1. 新批次内部关系：
   new -> new

2. 旧库与新批次跨批次关系：
   old -> new
   new -> old
```

旧库内部关系：

```text
old -> old
```

不再重复生成。

解决的问题：

- 避免重复计算旧库内部边。
- 新增数据可以独立输出增量 CSV。
- 后续导入图数据库时只导入新增点和新增边。

### 10.3 各关系的增量策略

replacement：

- 构建旧库和新批次的 canonical SMILES 索引。
- 对新分子生成可能产物，查旧库和新库是否存在。
- 对旧分子生成可能产物，只保留目标为新分子的边。

formula_isomer：

- 按 formula 分组旧库。
- 扫描新批次并按 formula 分组。
- 只生成 old-new 跨批次同分异构边。

similarity：

- 为旧库构建或加载 2D FAISS 索引。
- 对新分子查询旧库 topK。
- 再对新批次内部执行相似度生成。

similarity_3d：

- 复用旧库和新批次 prepared 3D index。
- 对新批次查询旧库 3D topK。
- 执行必要的 shape 精算。

substructure：

- 分别构建 query 和 target 的 PatternFingerprint 索引。
- 生成 old -> new 与 new -> old 的子结构跨批次边。

complete_similarity / complete_similarity_3d：

- 属于全量两两精算关系。
- 默认不在 bulk incremental 中自动生成全部 old-new 组合。
- 需要时应单独评估成本后执行。

## 11. 日志、进度与可观测性优化

### V0：只输出阶段名称

问题：

- 长时间运行时无法判断是否卡住。
- 不知道当前处理了多少分子。
- 不知道边数量增长速度。
- 不知道内存是否接近上限。

### V1：阶段级日志

新增日志内容：

- 当前执行关系。
- 输入分子数量。
- 有效分子数量。
- 当前批次号。
- 输出文件路径。

### V2：关系内部进度日志

针对不同关系增加专用日志：

replacement：

- 当前内存。
- 峰值内存。
- replacement 边数。
- 平均处理时间。
- 已扫描输入行数。
- 已处理候选数。
- checkpoint 更新数量。

similarity：

- 已索引分子数。
- 已查询分子数。
- 当前边数。
- FAISS 类型 CPU/GPU。

similarity_3d：

- 坐标命中数量。
- 可用 3D 分子数量。
- FAISS 查询批次。
- shape 精算次数。
- 当前边数。
- 是否复用 prepared index。

substructure：

- 倒排索引进度。
- posting bit 数。
- 当前内存。
- chunk 数。
- query 数。
- candidate 总数。
- exact checks。
- skipped postings。
- no candidates。
- ETA。

### V3：内存监控

增加 `monitor_memory_usage` 和峰值内存统计。

作用：

- 发现 similarity、similarity_3d、substructure 中的内存增长点。
- 为 batch size、worker 数、fork 保护阈值提供依据。

## 12. 文件路径与跨环境运行优化

### 原始问题

如果代码中出现固定绝对路径，例如：

```text
/home/d1/...
```

则程序在其他目录或其他机器上会出现权限错误或路径不存在。

### 优化方式

- 输出文件全部基于 `output_dir`。
- checkpoint 文件基于配置或 output 目录。
- reaction template、3D index、临时 part 文件尽量使用相对路径或 output 下路径。

解决的问题：

- 同一套代码可以在不同机器、不同工作目录下运行。
- 避免写入无权限路径。

## 13. 当前算法复杂度对比

| 关系 | 朴素方案复杂度 | 当前主要策略 | 当前近似复杂度 |
|---|---:|---|---:|
| replacement | `O(N^2)` | 生成式替换 + canonical SMILES 哈希查找 | `O(N * H * G)` |
| similarity 2D | `O(N^2)` | FAISS topK + Tanimoto 精算 | `O(N * topK)` |
| similarity 3D | `O(N^2 * shape)` | USR FAISS topK + shape 精算 | `O(N * topK * shape_limit)` |
| substructure | `O(N^2 * subgraph_match)` | 全局2D候选图 + PatternFingerprint筛选 + 精确匹配 | `O(N * bits + E_similarity * screen + C_exact * match)` |
| isomer | `O(N^2)` | formula 分组 | `O(N + sum(group^2))` |
| scaffold | `O(N^2)` | 单分子 scaffold 提取 + 图边 | `O(N)` |
| functional_group | 查询时实时匹配 | 离线预计算官能团边 | `O(N * G)` |
| reaction_template | `O(T * N^R)` | 槽位候选限制 + 组合上限 | `O(T * capped_combinations)` |

## 14. 当前方案的工程取舍

### 14.1 召回完整性与计算成本

2D、3D、substructure 都使用候选召回机制：

- topK 越大，召回越高，但计算和内存增加。
- threshold 越低，边越多，输出文件越大。
- max_candidates 越大，子结构召回越高，但 RDKit 精确匹配次数增加。

因此当前算法不是简单追求“无限完整”，而是在可运行成本内尽量提高覆盖。

### 14.2 多进程与内存

多进程不是总是更优。

对于 replacement：

- 主索引相对较轻。
- 多进程收益明显。

对于 substructure：

- 倒排索引极大。
- 高内存下 fork worker 可能直接失败。
- 当前加入内存保护，必要时回退串行。

### 14.3 流式处理与内存

流式处理可以降低峰值内存，但不代表内存为零。以下对象仍可能较大：

- FAISS 索引。
- RDKit Mol 对象。
- fingerprint postings。
- SQLite meta cache。
- neighbor matrix。
- 输出文件系统缓存。

因此仍需要合理设置：

- `csv_batch_size`
- `stream_batch_size`
- `query_batch_size`
- `top_k`
- `max_candidates`
- `workers`

## 15. 建议运行策略

### 15.1 全量构建

建议将关系拆开执行，而不是一次性全部运行：

```text
1. molecule / replacement
2. scaffold / functional_group / formula_isomer
3. similarity
4. similarity_3d
5. substructure
6. reaction_template
```

原因：

- 每类关系资源特征不同。
- 分开执行便于观察日志和失败重跑。
- similarity_3d 和 substructure 对资源要求最高，应单独监控。

### 15.2 大规模 substructure

建议：

- 预留足够内存。
- 如果内存接近上限，将 `substructure_workers` 设置为 1。
- 保持 `substructure_fork_memory_limit_mb` 启用。
- 关注 `exact_checks` 和 `avg_candidates`。

### 15.3 大规模 3D similarity

建议：

- 首次运行生成 prepared index。
- 后续重跑开启 `reuse_prepared_index=true`。
- GPU FAISS 可用时开启 `use_gpu=true`。
- 如果内存升高，降低 `query_batch_size`。

### 15.4 增量维护

新增大批量分子时，不建议全库重跑。推荐流程：

```text
1. 对新批次生成 molecule.csv。
2. 生成新批次内部关系。
3. 生成 old-new 跨批次关系。
4. 将新增点和新增边导入图数据库。
5. 更新索引或 prepared index。
```

## 16. 总结

本系统的核心优化路径可以概括为：

```text
朴素两两比较
-> 单分子特征预计算
-> 哈希索引 / 倒排索引 / FAISS 向量索引
-> topK 或候选召回
-> RDKit 精确确认
-> 流式写出
-> checkpoint 与日志
-> 增量维护
-> 高内存保护和失败回退
```

这些优化将多个原本不可执行的 `O(N^2)` 或组合爆炸任务，转化为可分批、可监控、可重跑、可增量维护的工程流程。当前仍然最重的部分是 `substructure` 和 `similarity_3d`，它们分别受限于子结构精确匹配成本和 3D shape 精算成本，需要在完整性、速度、内存之间继续做参数化平衡。
