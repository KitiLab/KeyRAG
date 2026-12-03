"""kr-result/1 结果构建、严格类型/范围校验、文件哈希与原子写入模块。"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any

ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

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
    "queries_without_results",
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


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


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
    """严格校验 kr-result/1 字段存在性、类型、数值范围、ISO-8601 时间戳与 64-hex SHA-256。"""
    if not isinstance(data, dict):
        raise ValueError("result must be a JSON object")
    for k in REQUIRED_TOP_KEYS:
        if k not in data:
            raise ValueError(f"missing required top-level key '{k}'")
    if data["schema"] != "kr-result/1":
        raise ValueError(f"invalid schema '{data['schema']}'")
    if not isinstance(data["run_id"], str) or not data["run_id"]:
        raise ValueError("run_id must be a non-empty string")
    for ts_key in ("started_utc", "finished_utc"):
        if not isinstance(data[ts_key], str) or not ISO_UTC_RE.match(data[ts_key]):
            raise ValueError(f"{ts_key} must match ISO-8601 UTC YYYY-MM-DDTHH:MM:SSZ")
    if data["status"] not in ("ok", "error"):
        raise ValueError(f"invalid status '{data['status']}'")
    if data["status"] == "error" and (not isinstance(data["error"], str) or not data["error"]):
        raise ValueError("status='error' requires a non-empty 'error' string")
    if data["status"] == "ok" and data["error"] is not None:
        raise ValueError("status='ok' requires error=null")

    h = data["harness"]
    if not isinstance(h, dict) or not isinstance(h.get("version"), str) or not _is_int(h.get("seed")):
        raise ValueError("invalid harness object")
    if h.get("git_commit") is not None and not isinstance(h["git_commit"], str):
        raise ValueError("harness.git_commit must be str or null")
    if not isinstance(h.get("command_line"), list):
        raise ValueError("harness.command_line must be list")

    s = data["system"]
    if not isinstance(s, dict):
        raise ValueError("system must be object")
    for k in ("name", "version", "mode", "test_only", "ground_truth_exposed", "adapter_sha256", "notes", "config"):
        if k not in s:
            raise ValueError(f"system missing '{k}'")
    if s["mode"] not in ("in_process", "service"):
        raise ValueError(f"invalid system.mode '{s['mode']}'")
    if not isinstance(s["test_only"], bool) or not isinstance(s["ground_truth_exposed"], bool):
        raise ValueError("system.test_only and ground_truth_exposed must be bool")
    if not isinstance(s["adapter_sha256"], str) or not HEX64_RE.match(s["adapter_sha256"]):
        raise ValueError("system.adapter_sha256 must be 64-hex")

    d = data["dataset"]
    if not isinstance(d, dict) or not isinstance(d.get("name"), str) or not d["name"]:
        raise ValueError("dataset.name must be a non-empty string")
    if "verified_after_run" not in d or not isinstance(d["verified_after_run"], bool):
        raise ValueError("dataset missing bool verified_after_run")
    if not isinstance(d.get("sha256"), dict):
        raise ValueError("dataset.sha256 must be object")
    for fname, digest in d["sha256"].items():
        if not isinstance(digest, str) or not HEX64_RE.match(digest):
            raise ValueError(f"dataset.sha256[{fname!r}] must be 64-hex")

    p = data["protocol"]
    if not isinstance(p, dict) or not _is_int(p.get("k")) or p["k"] < 1:
        raise ValueError("protocol.k must be int >= 1")
    if not _is_int(p.get("warmup_passes")) or p["warmup_passes"] < 0:
        raise ValueError("protocol.warmup_passes must be int >= 0")
    if not _is_int(p.get("timed_passes")) or p["timed_passes"] < 1:
        raise ValueError("protocol.timed_passes must be int >= 1")

    hw = data["hardware"]
    if not isinstance(hw, dict) or not isinstance(hw.get("bench_ready"), bool):
        raise ValueError("hardware.bench_ready must be bool")
    if hw.get("source") not in ("measured", "fake"):
        raise ValueError("hardware.source must be 'measured' or 'fake'")

    b = data["build"]
    if not isinstance(b, dict):
        raise ValueError("build must be object")
    for k in ("seconds", "index_bytes", "adapter_vmhwm_kib", "peak_rss_kib", "sampler_interval_ms"):
        if k not in b:
            raise ValueError(f"build missing '{k}'")
    if b["seconds"] is not None and (not _is_num(b["seconds"]) or b["seconds"] < 0):
        raise ValueError("build.seconds must be non-negative number or null")
    for ik in ("index_bytes", "adapter_vmhwm_kib", "peak_rss_kib", "sampler_interval_ms"):
        if b[ik] is not None and (not _is_int(b[ik]) or b[ik] < 0):
            raise ValueError(f"build.{ik} must be non-negative int or null")

    m = data["metrics"]
    if data["status"] == "error":
        if m is not None:
            raise ValueError("metrics must be null when status == 'error'")
    else:
        if not isinstance(m, dict):
            raise ValueError("metrics must be object when status == 'ok'")
        for k in ("quality", "latency", "rank_stable"):
            if k not in m:
                raise ValueError(f"metrics missing '{k}'")
        if not isinstance(m["rank_stable"], bool):
            raise ValueError("metrics.rank_stable must be bool")
        for k in REQUIRED_QUALITY_KEYS:
            if k not in m["quality"]:
                raise ValueError(f"metrics.quality missing '{k}'")
            if k.startswith("queries_"):
                if not _is_int(m["quality"][k]) or m["quality"][k] < 0:
                    raise ValueError(f"metrics.quality.{k} must be int >= 0")
            elif not _is_num(m["quality"][k]) or m["quality"][k] < 0:
                raise ValueError(f"metrics.quality.{k} must be finite non-negative numeric")
        for k in REQUIRED_LATENCY_KEYS:
            if k not in m["latency"] or not _is_num(m["latency"][k]) or m["latency"][k] < 0:
                raise ValueError(f"metrics.latency.{k} must be finite non-negative numeric")

    files = data["files"]
    if not isinstance(files, dict):
        raise ValueError("files must be object")
    for fname, meta in files.items():
        if not isinstance(meta, dict) or not HEX64_RE.match(str(meta.get("sha256", ""))) or not _is_int(meta.get("bytes")):
            raise ValueError(f"files[{fname!r}] invalid digest entry")


def write_result_atomic(run_dir: Path, data: dict[str, Any]) -> Path:
    """先校验再以临时文件 + os.replace 原子写入 result.json。"""
    validate_result(data)
    target = run_dir / "result.json"
    tmp = run_dir / ".result.json.tmp"
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    return target
