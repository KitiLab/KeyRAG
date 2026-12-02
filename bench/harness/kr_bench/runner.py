"""基准运行编排器：子进程隔离、超时强杀、Peak RSS 读取、结果校验与错误兜底。"""

from __future__ import annotations

import datetime
import json
import os
import queue
import secrets
import signal
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from kr_bench import __version__
from kr_bench.dataset import load_and_verify_dataset, load_qrels
from kr_bench.hardware import capture_hardware_manifest, summarize_hardware
from kr_bench.metrics import (
    compute_latency_stats,
    compute_quality_metrics,
    parse_trec_run,
    read_latencies_u64le,
)
from kr_bench.registry import discover_datasets, discover_systems, find_repo_root
from kr_bench.result import collect_run_files, write_result_atomic
from kr_bench.toy_dataset import ensure_toy_dataset

DEFAULT_TIMEOUTS = {
    "hello": 10.0,
    "load_corpus": 600.0,
    "build": 3600.0,
    "query_batch": 3600.0,
    "shutdown": 10.0,
}


class AdapterProtocolError(RuntimeError):
    """适配器崩溃、超时或违反 kr-adapter/1 协议时抛出。"""


def _git_commit(repo_root: Path) -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        return res.stdout.strip() or None if res.returncode == 0 else None
    except Exception:
        return None


def _read_vmhwm_kib(pid: int) -> int | None:
    status_p = Path(f"/proc/{pid}/status")
    try:
        for line in status_p.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1])
    except Exception:
        return None
    return None


def _kill_process_group(proc: subprocess.Popen[str]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        proc.wait(timeout=3)
    except Exception:
        pass


class _SubprocessAdapterClient:
    """封装子进程适配器通信与单命令超时控制。"""

    def __init__(self, argv: list[str], cwd: Path, log_path: Path) -> None:
        self.log_file = log_path.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(
            argv,
            cwd=cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log_file,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        self._line_q: queue.Queue[str | None] = queue.Queue()
        self._reader = threading.Thread(target=self._read_stdout_loop, daemon=True)
        self._reader.start()

    def _read_stdout_loop(self) -> None:
        assert self.proc.stdout is not None
        try:
            for line in self.proc.stdout:
                self._line_q.put(line)
        finally:
            self._line_q.put(None)

    def call(self, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
        if self.proc.poll() is not None:
            raise AdapterProtocolError(
                f"adapter exited unexpectedly with code {self.proc.returncode} before '{payload.get('cmd')}'"
            )
        assert self.proc.stdin is not None
        try:
            self.proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
            self.proc.stdin.flush()
        except OSError as exc:
            raise AdapterProtocolError(f"failed writing '{payload.get('cmd')}' to adapter stdin: {exc}") from exc

        try:
            raw = self._line_q.get(timeout=timeout_s)
        except queue.Empty as exc:
            _kill_process_group(self.proc)
            raise AdapterProtocolError(
                f"adapter timed out after {timeout_s}s on command '{payload.get('cmd')}'"
            ) from exc

        if raw is None:
            rc = self.proc.wait(timeout=3)
            raise AdapterProtocolError(
                f"adapter closed stdout (exit code {rc}) during command '{payload.get('cmd')}'"
            )
        line = raw.strip()
        try:
            resp = json.loads(line)
        except json.JSONDecodeError as exc:
            _kill_process_group(self.proc)
            raise AdapterProtocolError(
                f"adapter emitted non-JSON on stdout during '{payload.get('cmd')}': {line!r}"
            ) from exc

        if not isinstance(resp, dict) or not resp.get("ok"):
            err = resp.get("error", "unknown adapter error") if isinstance(resp, dict) else repr(resp)
            raise AdapterProtocolError(f"adapter error on '{payload.get('cmd')}': {err}")
        return resp

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                _kill_process_group(self.proc)
        finally:
            for stream in (self.proc.stdin, self.proc.stdout, self.log_file):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass


def run_benchmark(
    system_name: str,
    dataset_name: str,
    *,
    config_override: dict[str, Any] | None = None,
    k: int = 100,
    warmup_passes: int = 1,
    timed_passes: int = 3,
    seed: int = 1234,
    cpus: str | None = None,
    allow_not_ready: bool = False,
    command_line: list[str] | None = None,
    timeouts: dict[str, float] | None = None,
    repo_root: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """执行一次完整评测，返回 (run_dir, result_dict)。出错时仍写入 status='error' 的 result.json。"""
    root = repo_root or find_repo_root()
    t_cfg = {**DEFAULT_TIMEOUTS, **(timeouts or {})}
    started_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    run_id = f"{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{secrets.token_hex(3)}"
    run_dir = root / "bench" / "results" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. 先采集硬件指纹，若未就绪且未传 --allow-not-ready 则拒绝启动（不产生有效跑分）
    hw_path = run_dir / "hw-manifest.json"
    hw_manifest = capture_hardware_manifest(root, hw_path, profile="KR-HW-1")
    hw_summary = summarize_hardware(hw_manifest, "hw-manifest.json")
    if not hw_summary["bench_ready"] and not allow_not_ready:
        raise RuntimeError(
            "Machine is not bench-ready (re-run with --allow-not-ready to override)."
        )

    systems = discover_systems(root)
    if system_name not in systems:
        raise KeyError(f"Unknown system '{system_name}'. Available: {sorted(systems.keys())}")
    sys_meta = systems[system_name]

    if dataset_name == "toy":
        ensure_toy_dataset(root / "bench" / "datasets" / "toy", seed=seed)
    datasets = discover_datasets(root)
    if dataset_name not in datasets:
        raise KeyError(f"Unknown dataset '{dataset_name}'. Available: {sorted(datasets.keys())}")
    ds_dir = Path(datasets[dataset_name]["_dir"])

    merged_config = dict(sys_meta.get("default_config") or {})
    if config_override:
        merged_config.update(config_override)

    # 构造基础 result 骨架，确保任意阶段异常都能落盘合法的 status="error" result.json
    result: dict[str, Any] = {
        "schema": "kr-result/1",
        "run_id": run_id,
        "started_utc": started_utc,
        "finished_utc": started_utc,
        "status": "error",
        "error": None,
        "harness": {
            "version": __version__,
            "git_commit": _git_commit(root),
            "command_line": command_line or sys.argv,
            "seed": seed,
        },
        "system": {
            "name": sys_meta["name"],
            "version": None,
            "mode": sys_meta["mode"],
            "test_only": bool(sys_meta["test_only"]),
            "notes": "",
            "config": merged_config,
        },
        "dataset": {
            "name": datasets[dataset_name]["name"],
            "version": str(datasets[dataset_name].get("version", "1")),
            "sha256": datasets[dataset_name].get("sha256", {}),
        },
        "protocol": {
            "k": k,
            "warmup_passes": warmup_passes,
            "timed_passes": timed_passes,
        },
        "hardware": hw_summary,
        "build": {
            "seconds": None,
            "index_bytes": None,
            "peak_rss_kib": None,
        },
        "metrics": {
            "quality": compute_quality_metrics({}, {}),
            "latency": compute_latency_stats([]),
            "rank_stable": False,
        },
        "files": {},
    }

    client: _SubprocessAdapterClient | None = None
    try:
        ds_manifest = load_and_verify_dataset(ds_dir)
        result["dataset"]["sha256"] = ds_manifest["sha256"]

        sys_dir = Path(sys_meta["_dir"])
        cmd_argv = list(sys_meta["command"])
        if cpus:
            cmd_argv = ["taskset", "-c", cpus, *cmd_argv]

        client = _SubprocessAdapterClient(cmd_argv, cwd=sys_dir, log_path=run_dir / "adapter.log")

        hello_resp = client.call({"cmd": "hello", "protocol": "kr-adapter/1"}, t_cfg["hello"])
        result["system"]["version"] = hello_resp.get("version")
        result["system"]["notes"] = str(hello_resp.get("notes", ""))

        corpus_path = ds_dir / "corpus.jsonl"
        queries_path = ds_dir / "queries.jsonl"
        qrels_path = ds_dir / "qrels.tsv"

        client.call({"cmd": "load_corpus", "path": str(corpus_path)}, t_cfg["load_corpus"])

        build_cfg = dict(merged_config)
        build_cfg.setdefault("seed", seed)
        build_cfg.setdefault("qrels_path", str(qrels_path))
        build_resp = client.call({"cmd": "build", "config": build_cfg}, t_cfg["build"])
        result["build"]["seconds"] = build_resp.get("seconds")
        result["build"]["index_bytes"] = build_resp.get("index_bytes")

        qb_resp = client.call(
            {
                "cmd": "query_batch",
                "queries_path": str(queries_path),
                "k": k,
                "warmup_passes": warmup_passes,
                "timed_passes": timed_passes,
                "out_dir": str(run_dir),
            },
            t_cfg["query_batch"],
        )

        # 在 shutdown 前读取适配器进程的峰值物理内存 VmHWM
        result["build"]["peak_rss_kib"] = _read_vmhwm_kib(client.proc.pid)
        client.call({"cmd": "shutdown"}, t_cfg["shutdown"])
        client.proc.wait(timeout=5)

        trec_path = run_dir / "run.trec"
        lat_path = run_dir / "latencies.u64le"
        if not trec_path.is_file():
            raise AdapterProtocolError("adapter did not write run.trec")
        if not lat_path.is_file():
            raise AdapterProtocolError("adapter did not write latencies.u64le")

        latencies = read_latencies_u64le(lat_path)
        expected_lat_count = int(ds_manifest["queries"]) * timed_passes
        if len(latencies) != expected_lat_count:
            raise AdapterProtocolError(
                f"latencies.u64le count mismatch: expected {expected_lat_count}, got {len(latencies)}"
            )

        qrels = load_qrels(qrels_path)
        query_ids = [
            str(json.loads(line)["_id"])
            for line in queries_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        rankings = parse_trec_run(trec_path)

        result["metrics"]["quality"] = compute_quality_metrics(qrels, rankings, query_ids=query_ids)
        result["metrics"]["latency"] = compute_latency_stats(latencies)
        result["metrics"]["rank_stable"] = bool(qb_resp.get("rank_stable", False))
        result["status"] = "ok"
        result["error"] = None
    except Exception as exc:
        result["status"] = "error"
        result["error"] = str(exc)
    finally:
        if client is not None:
            client.close()
        result["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        result["files"] = collect_run_files(run_dir)
        write_result_atomic(run_dir, result)

    return run_dir, result
