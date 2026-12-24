from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import time
from collections import OrderedDict


class _PartitionWriters:
    def __init__(self, directory: str, partition_count: int, max_open_files: int):
        self.directory = directory
        self.partition_count = max(1, int(partition_count))
        self.max_open_files = max(1, int(max_open_files))
        self.handles: OrderedDict[int, object] = OrderedDict()

    def _path(self, partition: int) -> str:
        return os.path.join(self.directory, f"part_{partition:05d}.tsv")

    def write(self, partition: int, line: str) -> None:
        handle = self.handles.pop(partition, None)
        if handle is None:
            if len(self.handles) >= self.max_open_files:
                _, old_handle = self.handles.popitem(last=False)
                old_handle.close()
            handle = open(self._path(partition), "a", encoding="utf-8")
        self.handles[partition] = handle
        handle.write(line)

    def close(self) -> None:
        for handle in self.handles.values():
            handle.close()
        self.handles.clear()


def _pair_key(source_id: str, target_id: str) -> tuple[str, str, int]:
    if source_id <= target_id:
        return source_id, target_id, 0
    return target_id, source_id, 1


def _partition(left_id: str, right_id: str, partition_count: int) -> int:
    payload = f"{left_id}\0{right_id}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "little") % partition_count


def _reset_work_directory(path: str) -> None:
    if os.path.isdir(path):
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)


def _write_json(path: str, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


class _ScoreStats:
    def __init__(self, thresholds: tuple[float, ...]):
        self.thresholds = thresholds
        self.count = 0
        self.total = 0.0
        self.minimum: float | None = None
        self.maximum: float | None = None
        self.at_or_above = {threshold: 0 for threshold in thresholds}
        self.histogram = [0] * 10

    def observe(self, value: str | float) -> None:
        score = float(value)
        self.count += 1
        self.total += score
        self.minimum = score if self.minimum is None else min(self.minimum, score)
        self.maximum = score if self.maximum is None else max(self.maximum, score)
        for threshold in self.thresholds:
            if score >= threshold:
                self.at_or_above[threshold] += 1
        bin_index = min(9, max(0, int(score * 10)))
        self.histogram[bin_index] += 1

    def as_dict(self) -> dict:
        return {
            "count": self.count,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "mean": self.total / self.count if self.count else None,
            "counts_at_or_above": {
                f"{threshold:.1f}": count for threshold, count in self.at_or_above.items()
            },
            "histogram": {
                f"{index / 10:.1f}-{(index + 1) / 10:.1f}": count
                for index, count in enumerate(self.histogram)
            },
        }


def build_similarity_2d_pair_view(
    directed_file: str,
    pair_file: str,
    audit_file: str,
    work_dir: str,
    partition_count: int = 2048,
    max_open_files: int = 64,
    extra_audit: dict | None = None,
) -> dict:
    """Build the unordered union of all directed 2D source neighbourhoods."""
    partition_count = max(1, int(partition_count))
    _reset_work_directory(work_dir)
    writers = _PartitionWriters(work_dir, partition_count, max_open_files)
    directed_records = 0
    self_pairs = 0
    phase_start = time.time()
    try:
        with open(directed_file, "r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                source_id = row[":START_ID(molecule)"]
                target_id = row[":END_ID(molecule)"]
                if source_id == target_id:
                    self_pairs += 1
                    continue
                left_id, right_id, direction = _pair_key(source_id, target_id)
                partition = _partition(left_id, right_id, partition_count)
                writers.write(
                    partition,
                    "\t".join(
                        (
                            left_id,
                            right_id,
                            str(direction),
                            row["ann_rank:int"],
                            row["exact_rank:int"],
                            row["proxy_score:float"],
                            row["similarity:float"],
                            row["intersection_popcount:int"],
                            row["union_popcount:int"],
                        )
                    )
                    + "\n",
                )
                directed_records += 1
                if directed_records % 5_000_000 == 0:
                    elapsed = time.time() - phase_start
                    print(
                        f"[similarity_2d_pair] 已分区有向记录 {directed_records}, "
                        f"rate={directed_records / max(elapsed, 1e-9):.1f} rows/s, elapsed={elapsed:.1f}s",
                        flush=True,
                    )
    finally:
        writers.close()

    pair_count = 0
    reciprocal_pairs = 0
    nonreciprocal_pairs = 0
    duplicate_direction_records = 0
    score_conflicts = 0
    similarity_stats = _ScoreStats((0.5, 0.7, 0.8, 0.9))
    with open(pair_file, "w", encoding="utf-8", newline="") as pair_handle:
        pair_writer = csv.writer(pair_handle)
        pair_writer.writerow(
            [
                ":START_ID(molecule)",
                ":END_ID(molecule)",
                "similarity:float",
            ]
        )
        for partition in range(partition_count):
            path = os.path.join(work_dir, f"part_{partition:05d}.tsv")
            if not os.path.exists(path):
                continue
            pairs: dict[tuple[str, str], dict] = {}
            with open(path, "r", encoding="utf-8") as part_handle:
                for line in part_handle:
                    fields = line.rstrip("\n").split("\t")
                    if len(fields) != 9:
                        raise ValueError(f"损坏的2D pair临时记录: {path}")
                    left_id, right_id, direction_text = fields[:3]
                    direction = int(direction_text)
                    key = (left_id, right_id)
                    item = pairs.setdefault(
                        key,
                        {
                            "directions": [None, None],
                            "similarity": fields[6],
                            "intersection": fields[7],
                            "union": fields[8],
                        },
                    )
                    if (
                        item["similarity"] != fields[6]
                        or item["intersection"] != fields[7]
                        or item["union"] != fields[8]
                    ):
                        score_conflicts += 1
                    observation = {
                        "ann_rank": int(fields[3]),
                        "exact_rank": int(fields[4]),
                        "proxy": fields[5],
                    }
                    previous = item["directions"][direction]
                    if previous is not None:
                        duplicate_direction_records += 1
                        if observation["exact_rank"] >= previous["exact_rank"]:
                            continue
                    item["directions"][direction] = observation

            for (left_id, right_id), item in sorted(pairs.items()):
                from_left, from_right = item["directions"]
                reciprocal = from_left is not None and from_right is not None
                reciprocal_pairs += int(reciprocal)
                nonreciprocal_pairs += int(not reciprocal)
                pair_writer.writerow(
                    [
                        left_id,
                        right_id,
                        item["similarity"],
                    ]
                )
                pair_count += 1
                similarity_stats.observe(item["similarity"])
            if (partition + 1) % 100 == 0 or partition + 1 == partition_count:
                print(
                    f"[similarity_2d_pair] 已归并分区 {partition + 1}/{partition_count}, "
                    f"unique_pairs={pair_count}, reciprocal={reciprocal_pairs}, "
                    f"nonreciprocal={nonreciprocal_pairs}",
                    flush=True,
                )

    shutil.rmtree(work_dir)
    audit = {
        "relation": "similarity_2d",
        "directed_records": directed_records,
        "unique_unordered_pairs": pair_count,
        "reciprocal_pairs": reciprocal_pairs,
        "nonreciprocal_pairs": nonreciprocal_pairs,
        "duplicate_direction_records_removed": duplicate_direction_records,
        "self_pairs_removed": self_pairs,
        "score_conflicts": score_conflicts,
        "similarity_score_statistics": similarity_stats.as_dict(),
        "directed_identity_check": directed_records
        == reciprocal_pairs * 2 + nonreciprocal_pairs + duplicate_direction_records,
    }
    if extra_audit:
        audit.update(extra_audit)
    _write_json(audit_file, audit)
    return audit


def build_similarity_3d_pair_view(
    directed_file: str,
    pair_file: str,
    audit_file: str,
    work_dir: str,
    partition_count: int = 2048,
    max_open_files: int = 64,
    extra_audit: dict | None = None,
) -> dict:
    """Build the unordered union of successful directed 3D neighbourhoods."""
    partition_count = max(1, int(partition_count))
    _reset_work_directory(work_dir)
    writers = _PartitionWriters(work_dir, partition_count, max_open_files)
    directed_records = 0
    self_pairs = 0
    phase_start = time.time()
    try:
        with open(directed_file, "r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                source_id = row[":START_ID(molecule)"]
                target_id = row[":END_ID(molecule)"]
                if source_id == target_id:
                    self_pairs += 1
                    continue
                left_id, right_id, direction = _pair_key(source_id, target_id)
                partition = _partition(left_id, right_id, partition_count)
                writers.write(
                    partition,
                    "\t".join(
                        (
                            left_id,
                            right_id,
                            str(direction),
                            row["ann_rank:int"],
                            row["shape_rank:int"],
                            row["usr_similarity:float"],
                            row["shape_similarity:float"],
                            row["alignment_method"],
                        )
                    )
                    + "\n",
                )
                directed_records += 1
                if directed_records % 5_000_000 == 0:
                    elapsed = time.time() - phase_start
                    print(
                        f"[similarity_3d_pair] 已分区有向记录 {directed_records}, "
                        f"rate={directed_records / max(elapsed, 1e-9):.1f} rows/s, elapsed={elapsed:.1f}s",
                        flush=True,
                    )
    finally:
        writers.close()

    pair_count = reciprocal_pairs = nonreciprocal_pairs = 0
    duplicate_direction_records = score_conflicts = 0
    shape_stats = _ScoreStats((0.5, 0.7, 0.8, 0.9))
    usr_stats = _ScoreStats((0.5, 0.7, 0.8, 0.9))
    with open(pair_file, "w", encoding="utf-8", newline="") as pair_handle:
        pair_writer = csv.writer(pair_handle)
        pair_writer.writerow(
            [
                ":START_ID(molecule)",
                ":END_ID(molecule)",
                "shape_similarity:float",
                "usr_similarity:float",
                "method",
            ]
        )
        for partition in range(partition_count):
            path = os.path.join(work_dir, f"part_{partition:05d}.tsv")
            if not os.path.exists(path):
                continue
            pairs: dict[tuple[str, str], dict] = {}
            with open(path, "r", encoding="utf-8") as part_handle:
                for line in part_handle:
                    fields = line.rstrip("\n").split("\t")
                    if len(fields) != 8:
                        raise ValueError(f"损坏的3D pair临时记录: {path}")
                    left_id, right_id, direction_text = fields[:3]
                    direction = int(direction_text)
                    key = (left_id, right_id)
                    item = pairs.setdefault(
                        key,
                        {
                            "directions": [None, None],
                            "usr": fields[5],
                            "shape": fields[6],
                            "method": fields[7],
                        },
                    )
                    if item["usr"] != fields[5] or item["shape"] != fields[6]:
                        score_conflicts += 1
                    observation = {
                        "ann_rank": int(fields[3]),
                        "shape_rank": int(fields[4]),
                    }
                    previous = item["directions"][direction]
                    if previous is not None:
                        duplicate_direction_records += 1
                        if observation["shape_rank"] >= previous["shape_rank"]:
                            continue
                    item["directions"][direction] = observation

            for (left_id, right_id), item in sorted(pairs.items()):
                from_left, from_right = item["directions"]
                reciprocal = from_left is not None and from_right is not None
                reciprocal_pairs += int(reciprocal)
                nonreciprocal_pairs += int(not reciprocal)
                pair_writer.writerow(
                    [
                        left_id,
                        right_id,
                        item["shape"],
                        item["usr"],
                        item["method"],
                    ]
                )
                pair_count += 1
                shape_stats.observe(item["shape"])
                usr_stats.observe(item["usr"])
            if (partition + 1) % 100 == 0 or partition + 1 == partition_count:
                print(
                    f"[similarity_3d_pair] 已归并分区 {partition + 1}/{partition_count}, "
                    f"unique_pairs={pair_count}, reciprocal={reciprocal_pairs}, "
                    f"nonreciprocal={nonreciprocal_pairs}",
                    flush=True,
                )

    shutil.rmtree(work_dir)
    audit = {
        "relation": "similarity_3d",
        "directed_records": directed_records,
        "unique_unordered_pairs": pair_count,
        "reciprocal_pairs": reciprocal_pairs,
        "nonreciprocal_pairs": nonreciprocal_pairs,
        "duplicate_direction_records_removed": duplicate_direction_records,
        "self_pairs_removed": self_pairs,
        "score_conflicts": score_conflicts,
        "shape_score_statistics": shape_stats.as_dict(),
        "usr_score_statistics": usr_stats.as_dict(),
        "directed_identity_check": directed_records
        == reciprocal_pairs * 2 + nonreciprocal_pairs + duplicate_direction_records,
    }
    if extra_audit:
        audit.update(extra_audit)
    _write_json(audit_file, audit)
    return audit
