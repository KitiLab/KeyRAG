"""kr-result/1 结果构建、校验、文件哈希与原子写入模块。"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

REQUIRED_TOP_KEYS = (
    "schema",
    "run_id",
    "started_utc",
    "finished_utc",
    "status",
    "error",
    "harness",
    "system",
    "dataset",
    "protocol",
    "hardware",
    "build",
    "metrics",
    "files",
)

REQUIRED_QUALITY_KEYS = (
    "ndcg@10",
    "ndcg@100",
    "recall@10",
    "recall@100",
    "mrr@10",
    "precision@10",
    "queries_scored",
    "queries_without_relevant",
)

REQUIRED_LATENCY_KEYS = (
    "n",
    "min_ns",
    "mean_ns",
    "stdev_ns",
    "p50_ns",
    "p95_ns",
    "p99_ns",
    "max_ns",
)


def file_digest_entry(path: Path) -> dict[str, Any]:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return {"sha256": h.hexdigest(), "bytes": path.stat().st_size}


def collect_run_files(run_dir: Path) -> dict[str, dict[str, Any]]:
    files: dict[str, dict[str, Any]] = {}
    for name in ("run.trec", "latencies.u64le", "adapter.log", "hw-manifest.json"):
        p = run_dir / name
        if p.is_file():
            files[name] = file_digest_entry(p)
    return files


def validate_result(data: dict[str, Any]) -> None:
    """校验 kr-result/1 字典结构与字段类型，不合法时抛出 ValueError。"""
    if not isinstance(data, dict):
        raise ValueError("result must be a JSON object")
    for k in REQUIRED_TOP_KEYS:
        if k not in data:
            raise ValueError(f"missing required top-level key '{k}'")
    if data["schema"] != "kr-result/1":
        raise ValueError(f"invalid schema '{data['schema']}', expected 'kr-result/1'")
    if data["status"] not in ("ok", "error"):
        raise ValueError(f"invalid status '{data['status']}'")
    if data["status"] == "error" and not data.get("error"):
        raise ValueError("status='error' requires a non-empty 'error' message")

    for k in ("version", "git_commit", "command_line", "seed"):
        if k not in data["harness"]:
            raise ValueError(f"harness missing '{k}'")
    for k in ("name", "version", "mode", "test_only", "notes", "config"):
        if k not in data["system"]:
            raise ValueError(f"system missing '{k}'")
    if data["system"]["mode"] not in ("in_process", "service"):
        raise ValueError(f"invalid system.mode '{data['system']['mode']}'")
    for k in ("name", "version", "sha256"):
        if k not in data["dataset"]:
            raise ValueError(f"dataset missing '{k}'")
    for k in ("k", "warmup_passes", "timed_passes"):
        if k not in data["protocol"]:
            raise ValueError(f"protocol missing '{k}'")
    for k in ("profile", "bench_ready", "manifest_file", "turbo_enabled", "governor"):
        if k not in data["hardware"]:
            raise ValueError(f"hardware missing '{k}'")
    for k in ("seconds", "index_bytes", "peak_rss_kib"):
        if k not in data["build"]:
            raise ValueError(f"build missing '{k}'")

    metrics = data["metrics"]
    if not isinstance(metrics, dict):
        raise ValueError("metrics must be an object")
    for k in ("quality", "latency", "rank_stable"):
        if k not in metrics:
            raise ValueError(f"metrics missing '{k}'")
    for k in REQUIRED_QUALITY_KEYS:
        if k not in metrics["quality"]:
            raise ValueError(f"metrics.quality missing '{k}'")
    for k in REQUIRED_LATENCY_KEYS:
        if k not in metrics["latency"]:
            raise ValueError(f"metrics.latency missing '{k}'")


def write_result_atomic(run_dir: Path, data: dict[str, Any]) -> Path:
    """先校验再以临时文件 + os.replace 原子写入 result.json。"""
    validate_result(data)
    target = run_dir / "result.json"
    tmp = run_dir / ".result.json.tmp"
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    return target
