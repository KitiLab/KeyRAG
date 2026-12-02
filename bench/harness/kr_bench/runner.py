"""基准运行编排器：严格预检、只读数据集暂存、关联 ID 协议、20ms 进程树 RSS 采样与进程组清理。"""

from __future__ import annotations

import datetime
import json
import os
import queue
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from kr_bench import __version__
from kr_bench.dataset import DatasetError, load_and_verify_dataset, sha256_file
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


class PreflightError(RuntimeError):
    """预检失败（未创建运行目录，CLI 应退出 2）。"""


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
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1])
    except Exception:
        return None
    return None


def _pids_in_pgrp(pgid: int) -> list[int]:
    """扫描 /proc，返回属于指定进程组且非僵尸状态的 PID 列表。"""
    pids: list[int] = []
    proc_root = Path("/proc")
    try:
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                stat_txt = (entry / "stat").read_text(encoding="utf-8", errors="replace")
                rparen = stat_txt.rfind(")")
                if rparen == -1:
                    continue
                after = stat_txt[rparen + 2 :].split()
                if len(after) < 3:
                    continue
                state = after[0]
                pgrp = int(after[2])
                if pgrp == pgid and state != "Z":
                    pids.append(int(entry.name))
            except Exception:
                continue
    except Exception:
        pass
    return pids


def _sum_pgrp_rss_kib(pgid: int) -> int | None:
    pids = _pids_in_pgrp(pgid)
    if not pids:
        return None
    total = 0
    for pid in pids:
        try:
            for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        total += int(parts[1])
                    break
        except Exception:
            continue
    return total


class _ProcessTreeRssSampler:
    """在 build 与 query_batch 阶段每 20ms 采样一次进程树 RSS 总和。"""

    def __init__(self, pgid: int, interval_s: float = 0.02) -> None:
        self.pgid = pgid
        self.interval_s = interval_s
        self.peak_kib: int | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            rss = _sum_pgrp_rss_kib(self.pgid)
            if rss is not None and (self.peak_kib is None or rss > self.peak_kib):
                self.peak_kib = rss
            self._stop.wait(self.interval_s)

    def stop(self) -> int | None:
        self._stop.set()
        self._thread.join(timeout=2)
        rss = _sum_pgrp_rss_kib(self.pgid)
        if rss is not None and (self.peak_kib is None or rss > self.peak_kib):
            self.peak_kib = rss
        return self.peak_kib


def _terminate_process_group(proc: subprocess.Popen[str]) -> bool:
    """向进程组发送 SIGTERM，最多等待 5 秒后发送 SIGKILL；返回是否确认无存活进程。"""
    pgid = proc.pid
    if _pids_in_pgrp(pgid):
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if proc.poll() is not None and not _pids_in_pgrp(pgid):
                return True
            time.sleep(0.05)
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        time.sleep(0.1)
    try:
        proc.wait(timeout=3)
    except Exception:
        pass
    return len(_pids_in_pgrp(pgid)) == 0


class _SubprocessAdapterClient:
    """封装子进程适配器通信、请求 ID 关联校验与单命令超时控制。"""

    def __init__(self, argv: list[str], cwd: Path, log_path: Path, env: dict[str, str] | None = None) -> None:
        self.log_file = log_path.open("w", encoding="utf-8")
        proc_env = os.environ.copy()
        if env:
            proc_env.update(env)
        self.proc = subprocess.Popen(
            argv,
            cwd=cwd,
            env=proc_env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log_file,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        self.next_id = 1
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

    def _check_no_extra_stdout(self, prev_cmd: str) -> None:
        time.sleep(0.005)
        if not self._line_q.empty():
            extra = self._line_q.get_nowait()
            if extra is not None:
                raise AdapterProtocolError(
                    f"unexpected extra stdout line after '{prev_cmd}': {extra.strip()!r}"
                )

    def call(self, cmd_name: str, body: dict[str, Any], timeout_s: float) -> dict[str, Any]:
        if not self._line_q.empty():
            extra = self._line_q.get_nowait()
            if extra is not None:
                raise AdapterProtocolError(
                    f"unexpected extra stdout line before '{cmd_name}': {extra.strip()!r}"
                )
        if self.proc.poll() is not None:
            raise AdapterProtocolError(
                f"adapter exited unexpectedly with code {self.proc.returncode} before '{cmd_name}'"
            )

        req_id = self.next_id
        self.next_id += 1
        payload = {"id": req_id, "cmd": cmd_name, **body}

        assert self.proc.stdin is not None
        try:
            self.proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
            self.proc.stdin.flush()
        except OSError as exc:
            raise AdapterProtocolError(f"failed writing '{cmd_name}' to adapter stdin: {exc}") from exc

        try:
            raw = self._line_q.get(timeout=timeout_s)
        except queue.Empty as exc:
            _terminate_process_group(self.proc)
            raise AdapterProtocolError(
                f"timeout after {timeout_s}s during '{cmd_name}'"
            ) from exc

        if raw is None:
            rc = self.proc.wait(timeout=3)
            raise AdapterProtocolError(
                f"adapter closed stdout (exit code {rc}) during '{cmd_name}'"
            )

        line = raw.strip()
        try:
            resp = json.loads(line)
        except json.JSONDecodeError as exc:
            _terminate_process_group(self.proc)
            raise AdapterProtocolError(
                f"non-JSON stdout during '{cmd_name}': {line!r}"
            ) from exc

        if not isinstance(resp, dict):
            raise AdapterProtocolError(f"non-object response during '{cmd_name}': {line!r}")
        if "id" not in resp or resp["id"] != req_id or isinstance(resp["id"], bool):
            raise AdapterProtocolError(
                f"response id mismatch during '{cmd_name}': expected {req_id}, got {resp.get('id')!r} in {line!r}"
            )
        if not resp.get("ok"):
            err = resp.get("error", "unknown adapter error")
            raise AdapterProtocolError(f"adapter error during '{cmd_name}': {err} (line: {line!r})")

        self._check_no_extra_stdout(cmd_name)
        return resp

    def close(self) -> bool:
        clean = True
        try:
            clean = _terminate_process_group(self.proc)
        finally:
            for stream in (self.proc.stdin, self.proc.stdout, self.log_file):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
        return clean


def _stage_readonly_file(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
    os.chmod(dst, 0o444)


def _validate_hello_resp(resp: dict[str, Any], sys_meta: dict[str, Any]) -> None:
    if resp.get("protocol") != "kr-adapter/1":
        raise AdapterProtocolError(f"hello protocol mismatch: {resp.get('protocol')!r}")
    for req_str in ("name", "version", "language"):
        val = resp.get(req_str)
        if not isinstance(val, str) or (req_str != "version" and not val):
            raise AdapterProtocolError(f"hello invalid/missing '{req_str}': {val!r}")
    if resp["name"] != sys_meta["name"]:
        raise AdapterProtocolError(f"hello name {resp['name']!r} != adapter.json {sys_meta['name']!r}")
    if resp.get("mode") != sys_meta["mode"]:
        raise AdapterProtocolError(f"hello mode {resp.get('mode')!r} != adapter.json {sys_meta['mode']!r}")
    if not isinstance(resp.get("test_only"), bool):
        raise AdapterProtocolError("hello missing bool 'test_only'")
    if not isinstance(resp.get("notes"), str):
        raise AdapterProtocolError("hello missing string 'notes'")
    if sys_meta["mode"] == "service":
        ep = resp.get("endpoint")
        if not isinstance(ep, str) or not ep:
            raise AdapterProtocolError("service mode hello missing non-empty 'endpoint'")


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
    """执行预检、数据暂存与完整评测，预检失败抛出 PreflightError 且不创建运行目录。"""
    root = repo_root or find_repo_root()
    t_cfg = {**DEFAULT_TIMEOUTS, **(timeouts or {})}

    # --- 严格预检（不创建运行目录） ---
    if k < 1:
        raise PreflightError(f"precondition failed: k must be >= 1, got {k}")
    if timed_passes < 1:
        raise PreflightError(f"precondition failed: timed_passes must be >= 1, got {timed_passes}")
    if warmup_passes < 0:
        raise PreflightError(f"precondition failed: warmup_passes must be >= 0, got {warmup_passes}")

    try:
        systems = discover_systems(root)
    except ValueError as exc:
        raise PreflightError(f"registry error: {exc}") from exc
    if system_name not in systems:
        raise PreflightError(f"Unknown system '{system_name}'. Available: {sorted(systems.keys())}")
    sys_meta = systems[system_name]

    if dataset_name == "toy":
        ensure_toy_dataset(root / "bench" / "datasets" / "toy", seed=seed)
    datasets = discover_datasets(root)
    if dataset_name not in datasets:
        raise PreflightError(f"Unknown dataset '{dataset_name}'. Available: {sorted(datasets.keys())}")
    ds_dir = Path(datasets[dataset_name]["_dir"]).resolve()

    try:
        loaded_ds = load_and_verify_dataset(ds_dir)
    except DatasetError as exc:
        raise PreflightError(f"dataset error: {exc}") from exc

    with tempfile.NamedTemporaryFile(prefix="kr-hw-preflight-", suffix=".json", delete=False) as tf:
        tmp_hw_path = Path(tf.name)
    try:
        hw_manifest, hw_source = capture_hardware_manifest(root, tmp_hw_path, profile="KR-HW-1")
        hw_summary = summarize_hardware(hw_manifest, source=hw_source, manifest_filename="hw-manifest.json")
        if not hw_summary["bench_ready"] and not allow_not_ready:
            raise PreflightError("Machine is not bench-ready (re-run with --allow-not-ready to override).")
        tmp_hw_bytes = tmp_hw_path.read_bytes()
    finally:
        tmp_hw_path.unlink(missing_ok=True)

    # --- 预检全部通过，创建运行目录与只读暂存区 ---
    started_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    run_id = f"{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{secrets.token_hex(3)}"
    run_dir = (root / "bench" / "results" / run_id).resolve()
    data_dir = run_dir / "data"
    scratch_dir = run_dir / "scratch"
    data_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "hw-manifest.json").write_bytes(tmp_hw_bytes)

    staged_corpus = data_dir / "corpus.jsonl"
    staged_queries = data_dir / "queries.jsonl"
    _stage_readonly_file(ds_dir / "corpus.jsonl", staged_corpus)
    _stage_readonly_file(ds_dir / "queries.jsonl", staged_queries)

    merged_config = dict(sys_meta.get("default_config") or {})
    if config_override:
        merged_config.update(config_override)

    gt_exposed = bool(sys_meta.get("needs_ground_truth") and sys_meta.get("test_only"))
    private_gt_path: Path | None = None
    if gt_exposed:
        gt_dir = run_dir / ".ground_truth"
        gt_dir.mkdir(parents=True, exist_ok=True)
        private_gt_path = gt_dir / "qrels.tsv"
        _stage_readonly_file(ds_dir / "qrels.tsv", private_gt_path)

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
            "ground_truth_exposed": gt_exposed,
            "adapter_sha256": sys_meta["_adapter_sha256"],
            "notes": "",
            "config": merged_config,
        },
        "dataset": {
            "name": loaded_ds.manifest["name"],
            "version": str(loaded_ds.manifest.get("version", "1")),
            "sha256": loaded_ds.sha256,
            "verified_after_run": False,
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
            "adapter_vmhwm_kib": None,
            "peak_rss_kib": None,
        },
        "metrics": None,
        "files": {},
    }

    client: _SubprocessAdapterClient | None = None
    sampler: _ProcessTreeRssSampler | None = None
    try:
        sys_dir = Path(sys_meta["_dir"])
        cmd_argv = list(sys_meta["command"])
        if cpus:
            cmd_argv = ["taskset", "-c", cpus, *cmd_argv]

        client = _SubprocessAdapterClient(
            cmd_argv,
            cwd=sys_dir,
            log_path=run_dir / "adapter.log",
            env=sys_meta.get("env"),
        )

        hello_resp = client.call("hello", {"protocol": "kr-adapter/1"}, t_cfg["hello"])
        _validate_hello_resp(hello_resp, sys_meta)
        result["system"]["version"] = hello_resp["version"]
        result["system"]["notes"] = hello_resp["notes"]

        load_resp = client.call("load_corpus", {"path": str(staged_corpus.resolve())}, t_cfg["load_corpus"])
        if load_resp.get("docs") != len(loaded_ds.corpus_ids) or isinstance(load_resp.get("docs"), bool):
            raise AdapterProtocolError(
                f"load_corpus docs mismatch: expected {len(loaded_ds.corpus_ids)}, got {load_resp.get('docs')!r}"
            )

        sampler = _ProcessTreeRssSampler(client.proc.pid, interval_s=0.02)
        sampler.start()

        build_cfg = dict(merged_config)
        if gt_exposed and private_gt_path is not None:
            build_cfg["ground_truth_path"] = str(private_gt_path.resolve())
        build_resp = client.call(
            "build",
            {"seed": seed, "scratch_dir": str(scratch_dir.resolve()), "config": build_cfg},
            t_cfg["build"],
        )
        result["build"]["seconds"] = build_resp.get("seconds")
        result["build"]["index_bytes"] = build_resp.get("index_bytes")

        qb_resp = client.call(
            "query_batch",
            {
                "queries_path": str(staged_queries.resolve()),
                "k": k,
                "warmup_passes": warmup_passes,
                "timed_passes": timed_passes,
                "out_dir": str(run_dir.resolve()),
            },
            t_cfg["query_batch"],
        )
        if qb_resp.get("queries") != len(loaded_ds.query_ids) or isinstance(qb_resp.get("queries"), bool):
            raise AdapterProtocolError(
                f"query_batch queries mismatch: expected {len(loaded_ds.query_ids)}, got {qb_resp.get('queries')!r}"
            )
        if qb_resp.get("passes") != timed_passes or isinstance(qb_resp.get("passes"), bool):
            raise AdapterProtocolError(
                f"query_batch passes mismatch: expected {timed_passes}, got {qb_resp.get('passes')!r}"
            )
        if not isinstance(qb_resp.get("rank_stable"), bool):
            raise AdapterProtocolError(f"query_batch rank_stable must be bool, got {qb_resp.get('rank_stable')!r}")

        result["build"]["peak_rss_kib"] = sampler.stop()
        sampler = None
        result["build"]["adapter_vmhwm_kib"] = _read_vmhwm_kib(client.proc.pid)

        client.call("shutdown", {}, t_cfg["shutdown"])
        try:
            rc = client.proc.wait(timeout=10)
        except subprocess.TimeoutExpired as exc:
            raise AdapterProtocolError("adapter did not exit within 10s of shutdown response") from exc
        if rc != 0:
            raise AdapterProtocolError(f"adapter exited with non-zero code {rc} after shutdown")

        if not client.close():
            raise AdapterProtocolError("adapter left surviving process in process group")
        client = None

        # 运行后重验暂存文件与原始数据集文件的 SHA-256
        post_ok = (
            sha256_file(staged_corpus) == loaded_ds.sha256["corpus.jsonl"]
            and sha256_file(staged_queries) == loaded_ds.sha256["queries.jsonl"]
            and sha256_file(ds_dir / "corpus.jsonl") == loaded_ds.sha256["corpus.jsonl"]
            and sha256_file(ds_dir / "queries.jsonl") == loaded_ds.sha256["queries.jsonl"]
            and sha256_file(ds_dir / "qrels.tsv") == loaded_ds.sha256["qrels.tsv"]
        )
        result["dataset"]["verified_after_run"] = post_ok
        if not post_ok:
            raise AdapterProtocolError("dataset modified during run")

        trec_path = run_dir / "run.trec"
        lat_path = run_dir / "latencies.u64le"
        if not trec_path.is_file():
            raise AdapterProtocolError("adapter did not write run.trec")
        if not lat_path.is_file():
            raise AdapterProtocolError("adapter did not write latencies.u64le")

        latencies = read_latencies_u64le(lat_path)
        expected_lat_count = len(loaded_ds.query_ids) * timed_passes
        if len(latencies) != expected_lat_count:
            raise AdapterProtocolError(
                f"latencies.u64le count mismatch: expected {expected_lat_count}, got {len(latencies)}"
            )

        rankings = parse_trec_run(
            trec_path,
            valid_qids=loaded_ds.query_id_set,
            valid_docids=loaded_ds.corpus_ids,
            k=k,
        )

        result["metrics"] = {
            "quality": compute_quality_metrics(loaded_ds.qrels, rankings, query_ids=loaded_ds.query_ids),
            "latency": compute_latency_stats(latencies),
            "rank_stable": qb_resp["rank_stable"],
        }
        result["status"] = "ok"
        result["error"] = None
    except Exception as exc:
        result["status"] = "error"
        result["error"] = str(exc)
        result["metrics"] = None
    finally:
        if sampler is not None:
            peak = sampler.stop()
            if result["build"]["peak_rss_kib"] is None:
                result["build"]["peak_rss_kib"] = peak
        if client is not None:
            survived_clean = client.close()
            if not survived_clean and result["status"] == "ok":
                result["status"] = "error"
                result["error"] = "adapter left surviving process in process group"
                result["metrics"] = None
        result["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        result["files"] = collect_run_files(run_dir)
        write_result_atomic(run_dir, result)

    return run_dir, result
