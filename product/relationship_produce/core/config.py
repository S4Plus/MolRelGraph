from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Optional, Sequence

from ..constants import ADDITIONAL_RELATION_NAMES

try:
    import tomllib  # type: ignore[attr-defined]
except Exception:
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except Exception:
        tomllib = None


@dataclass(frozen=True)
class Similarity2DConfig:
    threshold: float = 0.8
    top_k: int = 64
    candidate_pool_size: int = 256
    fingerprint_bits: int = 2048
    mode: str = "faiss"
    ann_vector_mode: str = "morgan"
    ann_dim: int = 128
    simhash_seed: int = 13
    reuse_prepared_index: bool = False
    reuse_faiss_index: bool = True
    faiss_index_type: str = "flat"
    ivf_nlist: int = 4096
    ivf_nprobe: int = 32
    ivf_train_size: int = 200000
    ivf_train_seed: int = 20260711
    probe_bits: int = 8
    max_posting: int = 3000
    use_gpu: bool = False
    gpu_device: int = 0
    gpu_use_float16: bool = False
    stream_batch_size: int = 20000
    query_batch_size: int = 5000
    tanimoto_workers: int = 1
    tanimoto_task_batch_size: int = 1000
    pair_partition_count: int = 2048
    pair_max_open_files: int = 64
    persist_index: bool = False


@dataclass(frozen=True)
class Similarity3DConfig:
    coords_file: Optional[str] = None
    reuse_prepared_index: bool = False
    threshold: float = 0.75
    top_k: int = 48
    candidate_pool_size: int = 96
    usr_prefilter: float = 0.88
    max_shape_per_source: int = 8
    faiss_index_type: str = "flat"
    ivf_nlist: int = 8192
    ivf_nprobe: int = 16
    ivf_train_size: int = 400000
    ivf_train_seed: int = 20260711
    shape_workers: int = 1
    shape_task_batch_size: int = 1000
    pair_partition_count: int = 2048
    pair_max_open_files: int = 64
    use_gpu: bool = False
    gpu_device: int = 0
    gpu_use_float16: bool = False
    stream_batch_size: int = 20000
    query_batch_size: int = 2000


@dataclass(frozen=True)
class CompleteSimilarity2DConfig:
    threshold: float = 0.8
    fingerprint_bits: int = 2048


@dataclass(frozen=True)
class CompleteSimilarity3DConfig:
    coords_file: Optional[str] = None
    threshold: float = 0.75


@dataclass(frozen=True)
class AdditionalRelationshipsConfig:
    similarity_2d: Similarity2DConfig = field(default_factory=Similarity2DConfig)
    similarity_3d: Similarity3DConfig = field(default_factory=Similarity3DConfig)
    complete_similarity_2d: CompleteSimilarity2DConfig = field(default_factory=CompleteSimilarity2DConfig)
    complete_similarity_3d: CompleteSimilarity3DConfig = field(default_factory=CompleteSimilarity3DConfig)
    substructure_index_mode: str = "indexed"
    substructure_target_shard_size: int = 200000
    substructure_query_shard_size: int = 50000
    substructure_workers: int = 1
    substructure_query_batch_size: int = 512
    substructure_task_cost_limit: int = 32768
    substructure_candidate_cap_per_shard: int = 64
    substructure_intersection_bits: int = 8
    substructure_vector_threshold: int = 4096
    substructure_log_interval_chunks: int = 10
    substructure_fork_memory_limit_mb: int = 120000
    substructure_mol_cache_size: int = 50000
    substructure_index_batch_size: int = 5000
    substructure_heavy_bucket_max: int = 128
    substructure_candidate_cap: int = 256
    substructure_edge_cap: int = 64
    substructure_posting_scan_limit: int = 20000
    substructure_pair_timeout_seconds: float = 1.0
    fingerprint_bits: int = 2048
    reaction_template_file: Optional[str] = None
    reaction_score_threshold: float = 0.6
    max_products_per_template: int = 20
    max_reactant_candidates_per_slot: int = 300
    max_reactant_combinations_per_template: int = 200
    reaction_workers: int = 1
    reaction_source_batch_size: int = 64


@dataclass(frozen=True)
class ReplacementConfig:
    limit_heavy_atom_num: Optional[int] = 10


@dataclass(frozen=True)
class ProcessingConfig:
    cpu_percent: float = 0.9
    csv_batch_size: int = 10000
    monitor_interval: float = 1.0
    checkpoint_file: Optional[str] = None


@dataclass(frozen=True)
class RuntimeConfig:
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    replacement: ReplacementConfig = field(default_factory=ReplacementConfig)
    additional_relationships: AdditionalRelationshipsConfig = field(default_factory=AdditionalRelationshipsConfig)
    selected_additional_relations: Optional[tuple[str, ...]] = None


def normalize_selected_relations(selected_relations: Optional[Sequence[str] | str]) -> Optional[tuple[str, ...]]:
    if selected_relations is None:
        return None

    if isinstance(selected_relations, str):
        raw_items = selected_relations.split(",")
    else:
        raw_items = selected_relations

    normalized = []
    seen = set()
    for item in raw_items:
        name = str(item).strip()
        if not name:
            continue
        if name == "all":
            return None
        if name not in ADDITIONAL_RELATION_NAMES:
            supported = ", ".join(ADDITIONAL_RELATION_NAMES)
            raise ValueError(f"不支持的关系类型: {name}，可选值: {supported} 或 all")
        if name not in seen:
            seen.add(name)
            normalized.append(name)

    return tuple(normalized) if normalized else None


def load_runtime_config(config_file: Optional[str] = None) -> RuntimeConfig:
    if not config_file:
        return RuntimeConfig()
    payload = _load_config_payload(config_file)
    return runtime_config_from_mapping(payload)


def runtime_config_from_mapping(data: Optional[Mapping[str, Any]]) -> RuntimeConfig:
    payload = dict(data or {})

    processing_data = _mapping(payload.get("processing"))
    replacement_data = _mapping(payload.get("replacement"))
    additional_data = _mapping(payload.get("additional_relationships"))
    similarity_2d_data = _mapping(additional_data.get("similarity_2d"))
    similarity_3d_data = _mapping(additional_data.get("similarity_3d"))
    complete_similarity_2d_data = _mapping(additional_data.get("complete_similarity_2d"))
    complete_similarity_3d_data = _mapping(additional_data.get("complete_similarity_3d"))

    config = RuntimeConfig(
        processing=ProcessingConfig(
            cpu_percent=float(processing_data.get("cpu_percent", 0.9)),
            csv_batch_size=int(processing_data.get("csv_batch_size", 10000)),
            monitor_interval=float(processing_data.get("monitor_interval", 1.0)),
            checkpoint_file=_optional_str(processing_data.get("checkpoint_file")),
        ),
        replacement=ReplacementConfig(
            limit_heavy_atom_num=_optional_int(replacement_data.get("limit_heavy_atom_num", 10)),
        ),
        additional_relationships=AdditionalRelationshipsConfig(
            similarity_2d=Similarity2DConfig(
                threshold=float(similarity_2d_data.get("threshold", 0.8)),
                top_k=int(similarity_2d_data.get("top_k", 64)),
                candidate_pool_size=int(similarity_2d_data.get("candidate_pool_size", 256)),
                fingerprint_bits=int(similarity_2d_data.get("fingerprint_bits", 2048)),
                mode=str(similarity_2d_data.get("mode", "faiss")),
                ann_vector_mode=str(similarity_2d_data.get("ann_vector_mode", "morgan")),
                ann_dim=int(similarity_2d_data.get("ann_dim", 128)),
                simhash_seed=int(similarity_2d_data.get("simhash_seed", 13)),
                reuse_prepared_index=bool(similarity_2d_data.get("reuse_prepared_index", False)),
                reuse_faiss_index=bool(similarity_2d_data.get("reuse_faiss_index", True)),
                faiss_index_type=str(similarity_2d_data.get("faiss_index_type", "flat")),
                ivf_nlist=int(similarity_2d_data.get("ivf_nlist", 4096)),
                ivf_nprobe=int(similarity_2d_data.get("ivf_nprobe", 32)),
                ivf_train_size=int(similarity_2d_data.get("ivf_train_size", 200000)),
                ivf_train_seed=int(similarity_2d_data.get("ivf_train_seed", 20260711)),
                probe_bits=int(similarity_2d_data.get("probe_bits", 8)),
                max_posting=int(similarity_2d_data.get("max_posting", 3000)),
                use_gpu=bool(similarity_2d_data.get("use_gpu", False)),
                gpu_device=int(similarity_2d_data.get("gpu_device", 0)),
                gpu_use_float16=bool(similarity_2d_data.get("gpu_use_float16", False)),
                stream_batch_size=int(similarity_2d_data.get("stream_batch_size", 20000)),
                query_batch_size=int(similarity_2d_data.get("query_batch_size", 5000)),
                tanimoto_workers=int(similarity_2d_data.get("tanimoto_workers", 1)),
                tanimoto_task_batch_size=int(similarity_2d_data.get("tanimoto_task_batch_size", 1000)),
                pair_partition_count=int(similarity_2d_data.get("pair_partition_count", 2048)),
                pair_max_open_files=int(similarity_2d_data.get("pair_max_open_files", 64)),
                persist_index=bool(similarity_2d_data.get("persist_index", False)),
            ),
            similarity_3d=Similarity3DConfig(
                coords_file=_optional_str(similarity_3d_data.get("coords_file")),
                reuse_prepared_index=bool(similarity_3d_data.get("reuse_prepared_index", False)),
                threshold=float(similarity_3d_data.get("threshold", 0.75)),
                top_k=int(similarity_3d_data.get("top_k", 48)),
                candidate_pool_size=int(similarity_3d_data.get("candidate_pool_size", 96)),
                usr_prefilter=float(similarity_3d_data.get("usr_prefilter", 0.88)),
                max_shape_per_source=int(similarity_3d_data.get("max_shape_per_source", 8)),
                faiss_index_type=str(similarity_3d_data.get("faiss_index_type", "flat")),
                ivf_nlist=int(similarity_3d_data.get("ivf_nlist", 8192)),
                ivf_nprobe=int(similarity_3d_data.get("ivf_nprobe", 16)),
                ivf_train_size=int(similarity_3d_data.get("ivf_train_size", 400000)),
                ivf_train_seed=int(similarity_3d_data.get("ivf_train_seed", 20260711)),
                shape_workers=int(similarity_3d_data.get("shape_workers", 1)),
                shape_task_batch_size=int(similarity_3d_data.get("shape_task_batch_size", 1000)),
                pair_partition_count=int(similarity_3d_data.get("pair_partition_count", 2048)),
                pair_max_open_files=int(similarity_3d_data.get("pair_max_open_files", 64)),
                use_gpu=bool(similarity_3d_data.get("use_gpu", False)),
                gpu_device=int(similarity_3d_data.get("gpu_device", 0)),
                gpu_use_float16=bool(similarity_3d_data.get("gpu_use_float16", False)),
                stream_batch_size=int(similarity_3d_data.get("stream_batch_size", 20000)),
                query_batch_size=int(similarity_3d_data.get("query_batch_size", 2000)),
            ),
            complete_similarity_2d=CompleteSimilarity2DConfig(
                threshold=float(complete_similarity_2d_data.get("threshold", 0.8)),
                fingerprint_bits=int(complete_similarity_2d_data.get("fingerprint_bits", 2048)),
            ),
            complete_similarity_3d=CompleteSimilarity3DConfig(
                coords_file=_optional_str(complete_similarity_3d_data.get("coords_file")),
                threshold=float(complete_similarity_3d_data.get("threshold", 0.75)),
            ),
            substructure_index_mode=str(additional_data.get("substructure_index_mode", "indexed")),
            substructure_target_shard_size=int(additional_data.get("substructure_target_shard_size", 200000)),
            substructure_query_shard_size=int(additional_data.get("substructure_query_shard_size", 50000)),
            substructure_workers=int(additional_data.get("substructure_workers", 1)),
            substructure_query_batch_size=int(additional_data.get("substructure_query_batch_size", 512)),
            substructure_task_cost_limit=int(additional_data.get("substructure_task_cost_limit", 32768)),
            substructure_candidate_cap_per_shard=int(additional_data.get("substructure_candidate_cap_per_shard", 64)),
            substructure_intersection_bits=int(additional_data.get("substructure_intersection_bits", 8)),
            substructure_vector_threshold=int(additional_data.get("substructure_vector_threshold", 4096)),
            substructure_log_interval_chunks=int(additional_data.get("substructure_log_interval_chunks", 10)),
            substructure_fork_memory_limit_mb=int(additional_data.get("substructure_fork_memory_limit_mb", 120000)),
            substructure_mol_cache_size=int(additional_data.get("substructure_mol_cache_size", 50000)),
            substructure_index_batch_size=int(additional_data.get("substructure_index_batch_size", 5000)),
            substructure_heavy_bucket_max=int(additional_data.get("substructure_heavy_bucket_max", 128)),
            substructure_candidate_cap=int(additional_data.get("substructure_candidate_cap", 256)),
            substructure_edge_cap=int(additional_data.get("substructure_edge_cap", 64)),
            substructure_posting_scan_limit=int(additional_data.get("substructure_posting_scan_limit", 20000)),
            substructure_pair_timeout_seconds=float(additional_data.get("substructure_pair_timeout_seconds", 1.0)),
            fingerprint_bits=int(additional_data.get("fingerprint_bits", 2048)),
            reaction_template_file=_optional_str(additional_data.get("reaction_template_file")),
            reaction_score_threshold=float(additional_data.get("reaction_score_threshold", 0.6)),
            max_products_per_template=int(additional_data.get("max_products_per_template", 20)),
            max_reactant_candidates_per_slot=int(additional_data.get("max_reactant_candidates_per_slot", 300)),
            max_reactant_combinations_per_template=int(additional_data.get("max_reactant_combinations_per_template", 200)),
            reaction_workers=int(additional_data.get("reaction_workers", 1)),
            reaction_source_batch_size=int(additional_data.get("reaction_source_batch_size", 64)),
        ),
        selected_additional_relations=normalize_selected_relations(payload.get("selected_additional_relations")),
    )
    return validate_runtime_config(config)


def override_selected_relations(config: RuntimeConfig, selected_relations: Optional[Sequence[str] | str]) -> RuntimeConfig:
    normalized = normalize_selected_relations(selected_relations)
    return replace(config, selected_additional_relations=normalized)


def with_runtime_overrides(
    config: RuntimeConfig,
    *,
    reaction_template_file: Optional[str] = None,
    similarity_3d_coords_file: Optional[str] = None,
    complete_similarity_3d_coords_file: Optional[str] = None,
    selected_relations: Optional[Sequence[str] | str] = None,
) -> RuntimeConfig:
    additional = config.additional_relationships
    similarity_3d = additional.similarity_3d
    complete_similarity_3d = additional.complete_similarity_3d

    if reaction_template_file is not None:
        additional = replace(additional, reaction_template_file=reaction_template_file)
    if similarity_3d_coords_file is not None:
        additional = replace(additional, similarity_3d=replace(similarity_3d, coords_file=similarity_3d_coords_file))
    if complete_similarity_3d_coords_file is not None:
        additional = replace(
            additional,
            complete_similarity_3d=replace(complete_similarity_3d, coords_file=complete_similarity_3d_coords_file),
        )

    updated = replace(config, additional_relationships=additional)
    if selected_relations is not None:
        updated = override_selected_relations(updated, selected_relations)
    return validate_runtime_config(updated)


def validate_runtime_config(config: RuntimeConfig) -> RuntimeConfig:
    if config.processing.cpu_percent <= 0:
        raise ValueError("processing.cpu_percent 必须大于 0")
    if config.processing.csv_batch_size <= 0:
        raise ValueError("processing.csv_batch_size 必须大于 0")
    if config.additional_relationships.similarity_2d.mode != "faiss":
        raise ValueError("additional_relationships.similarity_2d.mode 仅支持 faiss")
    if config.additional_relationships.similarity_2d.ann_vector_mode not in {"morgan", "simhash"}:
        raise ValueError("additional_relationships.similarity_2d.ann_vector_mode 仅支持 morgan 或 simhash")
    if config.additional_relationships.similarity_2d.ann_dim <= 0:
        raise ValueError("additional_relationships.similarity_2d.ann_dim 必须大于 0")
    if config.additional_relationships.similarity_2d.faiss_index_type not in {"flat", "ivf"}:
        raise ValueError("additional_relationships.similarity_2d.faiss_index_type 仅支持 flat 或 ivf")
    if config.additional_relationships.similarity_2d.top_k <= 0:
        raise ValueError("additional_relationships.similarity_2d.top_k 必须大于 0")
    if config.additional_relationships.similarity_2d.candidate_pool_size < config.additional_relationships.similarity_2d.top_k:
        raise ValueError("additional_relationships.similarity_2d.candidate_pool_size 不能小于 top_k")
    if config.additional_relationships.similarity_2d.ivf_nlist <= 0:
        raise ValueError("additional_relationships.similarity_2d.ivf_nlist 必须大于 0")
    if config.additional_relationships.similarity_2d.ivf_nprobe <= 0:
        raise ValueError("additional_relationships.similarity_2d.ivf_nprobe 必须大于 0")
    if config.additional_relationships.similarity_2d.ivf_train_size <= 0:
        raise ValueError("additional_relationships.similarity_2d.ivf_train_size 必须大于 0")
    if config.additional_relationships.similarity_2d.ivf_train_seed < 0:
        raise ValueError("additional_relationships.similarity_2d.ivf_train_seed 不能小于 0")
    if config.additional_relationships.similarity_2d.stream_batch_size <= 0:
        raise ValueError("additional_relationships.similarity_2d.stream_batch_size 必须大于 0")
    if config.additional_relationships.similarity_2d.query_batch_size <= 0:
        raise ValueError("additional_relationships.similarity_2d.query_batch_size 必须大于 0")
    if config.additional_relationships.similarity_2d.tanimoto_workers <= 0:
        raise ValueError("additional_relationships.similarity_2d.tanimoto_workers 必须大于 0")
    if config.additional_relationships.similarity_2d.tanimoto_task_batch_size <= 0:
        raise ValueError("additional_relationships.similarity_2d.tanimoto_task_batch_size 必须大于 0")
    if config.additional_relationships.similarity_2d.pair_partition_count <= 0:
        raise ValueError("additional_relationships.similarity_2d.pair_partition_count 必须大于 0")
    if config.additional_relationships.similarity_2d.pair_max_open_files <= 0:
        raise ValueError("additional_relationships.similarity_2d.pair_max_open_files 必须大于 0")
    if config.additional_relationships.similarity_3d.top_k <= 0:
        raise ValueError("additional_relationships.similarity_3d.top_k 必须大于 0")
    if config.additional_relationships.similarity_3d.candidate_pool_size < config.additional_relationships.similarity_3d.top_k:
        raise ValueError("additional_relationships.similarity_3d.candidate_pool_size 不能小于 top_k")
    if config.additional_relationships.similarity_3d.faiss_index_type not in {"flat", "ivf"}:
        raise ValueError("additional_relationships.similarity_3d.faiss_index_type 仅支持 flat 或 ivf")
    if config.additional_relationships.similarity_3d.ivf_nlist <= 0:
        raise ValueError("additional_relationships.similarity_3d.ivf_nlist 必须大于 0")
    if config.additional_relationships.similarity_3d.ivf_nprobe <= 0:
        raise ValueError("additional_relationships.similarity_3d.ivf_nprobe 必须大于 0")
    if config.additional_relationships.similarity_3d.ivf_train_size <= 0:
        raise ValueError("additional_relationships.similarity_3d.ivf_train_size 必须大于 0")
    if config.additional_relationships.similarity_3d.ivf_train_seed < 0:
        raise ValueError("additional_relationships.similarity_3d.ivf_train_seed 不能小于 0")
    if config.additional_relationships.similarity_3d.shape_workers <= 0:
        raise ValueError("additional_relationships.similarity_3d.shape_workers 必须大于 0")
    if config.additional_relationships.similarity_3d.shape_task_batch_size <= 0:
        raise ValueError("additional_relationships.similarity_3d.shape_task_batch_size 必须大于 0")
    if config.additional_relationships.similarity_3d.pair_partition_count <= 0:
        raise ValueError("additional_relationships.similarity_3d.pair_partition_count 必须大于 0")
    if config.additional_relationships.similarity_3d.pair_max_open_files <= 0:
        raise ValueError("additional_relationships.similarity_3d.pair_max_open_files 必须大于 0")
    if config.additional_relationships.similarity_3d.stream_batch_size <= 0:
        raise ValueError("additional_relationships.similarity_3d.stream_batch_size 必须大于 0")
    if config.additional_relationships.similarity_3d.query_batch_size <= 0:
        raise ValueError("additional_relationships.similarity_3d.query_batch_size 必须大于 0")
    if config.additional_relationships.substructure_workers == 0:
        raise ValueError("additional_relationships.substructure_workers 不能为 0；使用 -1 表示自动")
    if config.additional_relationships.substructure_index_mode not in {"memory", "sharded", "indexed"}:
        raise ValueError("additional_relationships.substructure_index_mode 仅支持 memory、sharded 或 indexed")
    if config.additional_relationships.substructure_target_shard_size <= 0:
        raise ValueError("additional_relationships.substructure_target_shard_size 必须大于 0")
    if config.additional_relationships.substructure_query_shard_size <= 0:
        raise ValueError("additional_relationships.substructure_query_shard_size 必须大于 0")
    if config.additional_relationships.substructure_query_batch_size <= 0:
        raise ValueError("additional_relationships.substructure_query_batch_size 必须大于 0")
    if config.additional_relationships.substructure_task_cost_limit <= 0:
        raise ValueError("additional_relationships.substructure_task_cost_limit 必须大于 0")
    if config.additional_relationships.substructure_candidate_cap_per_shard <= 0:
        raise ValueError("additional_relationships.substructure_candidate_cap_per_shard 必须大于 0")
    if config.additional_relationships.substructure_intersection_bits <= 0:
        raise ValueError("additional_relationships.substructure_intersection_bits 必须大于 0")
    if config.additional_relationships.substructure_vector_threshold <= 0:
        raise ValueError("additional_relationships.substructure_vector_threshold 必须大于 0")
    if config.additional_relationships.substructure_log_interval_chunks <= 0:
        raise ValueError("additional_relationships.substructure_log_interval_chunks 必须大于 0")
    if config.additional_relationships.substructure_fork_memory_limit_mb < 0:
        raise ValueError("additional_relationships.substructure_fork_memory_limit_mb 不能小于 0；使用 0 表示禁用该保护")
    if config.additional_relationships.substructure_mol_cache_size <= 0:
        raise ValueError("additional_relationships.substructure_mol_cache_size 必须大于 0")
    if config.additional_relationships.substructure_index_batch_size <= 0:
        raise ValueError("additional_relationships.substructure_index_batch_size 必须大于 0")
    if config.additional_relationships.substructure_heavy_bucket_max <= 0:
        raise ValueError("additional_relationships.substructure_heavy_bucket_max 必须大于 0")
    if config.additional_relationships.substructure_candidate_cap <= 0:
        raise ValueError("additional_relationships.substructure_candidate_cap 必须大于 0")
    if config.additional_relationships.substructure_edge_cap <= 0:
        raise ValueError("additional_relationships.substructure_edge_cap 必须大于 0")
    if config.additional_relationships.substructure_posting_scan_limit <= 0:
        raise ValueError("additional_relationships.substructure_posting_scan_limit 必须大于 0")
    if config.additional_relationships.substructure_pair_timeout_seconds < 0:
        raise ValueError("additional_relationships.substructure_pair_timeout_seconds 不能小于 0")
    if config.additional_relationships.complete_similarity_2d.fingerprint_bits <= 0:
        raise ValueError("additional_relationships.complete_similarity_2d.fingerprint_bits 必须大于 0")
    if config.replacement.limit_heavy_atom_num is not None and config.replacement.limit_heavy_atom_num < 0:
        raise ValueError("replacement.limit_heavy_atom_num 不能小于 0；使用 0 或 null 表示不限制")
    return config


def _load_config_payload(config_file: str) -> Mapping[str, Any]:
    path = os.path.abspath(os.path.expanduser(config_file))
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到配置文件: {path}")

    suffix = os.path.splitext(path)[1].lower()
    if suffix == ".json":
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    if suffix == ".toml":
        if tomllib is None:
            raise RuntimeError("读取 TOML 配置需要 Python 3.11+ 或安装 tomli")
        with open(path, "rb") as f:
            return tomllib.load(f)
    if suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except Exception as exc:
            raise RuntimeError("读取 YAML 配置需要安装 pyyaml") from exc
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    raise ValueError("配置文件仅支持 .toml / .json / .yaml / .yml")


def _optional_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    ivalue = int(value)
    if ivalue == 0:
        return None
    return ivalue


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _optional_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None
