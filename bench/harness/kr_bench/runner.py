"""基准运行编排器：严格预检、只读拷贝暂存、selector 超时读取、后代树清理与 100ms RSS 采样。"""

from __future__ import annotations

import datetime
import json
import math
import os
import selectors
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

SAMPLER_INTERVAL_MS = 100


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


def _scan_proc_table() -> dict[int, tuple[int, int, str]]:
    """读取 /proc 进程表，返回 {pid: (ppid, pgrp, state)}。"""
    table: dict[int, tuple[int, int, str]] = {}
    try:
        for entry in Path("/proc").iterdir():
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
                ppid = int(after[1])
                pgrp = int(after[2])
                table[int(entry.name)] = (ppid, pgrp, state)
            except Exception:
                continue
    except Exception:
        pass
    return table


def _collect_tree_pids(root_pid: int, pgid: int, known_pids: set[int] | None = None) -> set[int]:
    """收集 root_pid、其全部 ppid 后代以及同进程组内的活跃 PID（排除僵尸 Z）。"""
    table = _scan_proc_table()
    children_map: dict[int, list[int]] = {}
    for pid, (ppid, _pgrp, _state) in table.items():
        children_map.setdefault(ppid, []).append(pid)

    result: set[int] = set()
    queue = [root_pid]
    for pid, (_ppid, pgrp, state) in table.items():
        if pgrp == pgid and state != "Z":
            queue.append(pid)
    if known_pids:
        for pid in known_pids:
            if pid in table and table[pid][2] != "Z":
                queue.append(pid)

    while queue:
        cur = queue.pop()
        if cur in result:
            continue
        info = table.get(cur)
        if info is not None and info[2] != "Z":
            result.add(cur)
            for ch in children_map.get(cur, ()):
                if ch not in result:
                    queue.append(ch)
    return result


def _sum_pids_rss_kib(pids: set[int]) -> int | None:
    if not pids:
        return None
    total = 0
    found = False
    for pid in pids:
        try:
            for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        total += int(parts[1])
                        found = True
                    break
        except Exception:
            continue
    return total if found else None


class _DescendantRssSampler:
    """在 build 与 query_batch 阶段每 100ms 采样一次适配器及其全部后代进程的 RSS 总和。"""

    def __init__(self, root_pid: int, interval_s: float = SAMPLER_INTERVAL_MS / 1000.0) -> None:
        self.root_pid = root_pid
        self.interval_s = interval_s
        self.peak_kib: int | None = None
        self.seen_pids: set[int] = {root_pid}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _sample_once(self) -> None:
        pids = _collect_tree_pids(self.root_pid, self.root_pid, self.seen_pids)
        self.seen_pids.update(pids)
        rss = _sum_pids_rss_kib(pids)
        if rss is not None and (self.peak_kib is None or rss > self.peak_kib):
            self.peak_kib = rss

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.interval_s)

    def stop(self) -> int | None:
        self._stop.set()
        self._thread.join(timeout=2)
        self._sample_once()
        return self.peak_kib


def _terminate_tree(root_pid: int, proc: subprocess.Popen[bytes], extra_pids: set[int] | None = None) -> tuple[bool, bool]:
    """终止适配器进程组及全部后代（SIGTERM -> 5s -> SIGKILL），返回 (clean, had_survivors_before_kill)。"""
    pids = _collect_tree_pids(root_pid, root_pid, extra_pids)
    had_other_alive = any(p != root_pid for p in pids)

    if pids:
        try:
            os.killpg(root_pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        for pid in pids:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            alive = _collect_tree_pids(root_pid, root_pid, pids)
            if proc.poll() is not None and not alive:
                return True, had_other_alive
            time.sleep(0.05)

        alive = _collect_tree_pids(root_pid, root_pid, pids)
        try:
            os.killpg(root_pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        for pid in alive:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(0.1)

    try:
        proc.wait(timeout=2)
    except Exception:
        pass
    remaining = _collect_tree_pids(root_pid, root_pid, (extra_pids or set()) | pids)
    return len(remaining) == 0, had_other_alive


class _SubprocessAdapterClient:
    """使用 selectors 非阻塞读取子进程 stdout，避免 setsid 子进程继承管道导致 EOF 阻塞。"""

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
            bufsize=0,
            start_new_session=True,
        )
        assert self.proc.stdout is not None
        self._fd = self.proc.stdout.fileno()
        os.set_blocking(self._fd, False)
        self._sel = selectors.DefaultSelector()
        self._sel.register(self._fd, selectors.EVENT_READ)
        self._buf = bytearray()
        self.next_id = 1
        self.tracked_pids: set[int] = {self.proc.pid}

    def _read_line_with_deadline(self, timeout_s: float) -> bytes | None:
        deadline = time.monotonic() + timeout_s
        while True:
            nl_idx = self._buf.find(b"\n")
            if nl_idx != -1:
                line = bytes(self._buf[: nl_idx + 1])
                del self._buf[: nl_idx + 1]
                return line
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError()
            events = self._sel.select(timeout=rem)
            if not events:
                raise TimeoutError()
            chunk = os.read(self._fd, 65536)
            if not chunk:
                if self._buf:
                    rem_line = bytes(self._buf)
                    self._buf.clear()
                    return rem_line
                return None
            self._buf.extend(chunk)

    def _check_no_extra_stdout(self, prev_cmd: str) -> None:
        if self._buf.strip():
            extra = bytes(self._buf).decode("utf-8", errors="replace").strip()
            raise AdapterProtocolError(f"unexpected extra stdout line after '{prev_cmd}': {extra!r}")
        events = self._sel.select(timeout=0.005)
        if events:
            chunk = os.read(self._fd, 65536)
            if chunk:
                extra = chunk.decode("utf-8", errors="replace").strip()
                if extra:
                    raise AdapterProtocolError(f"unexpected extra stdout line after '{prev_cmd}': {extra!r}")

    def call(self, cmd_name: str, body: dict[str, Any], timeout_s: float) -> dict[str, Any]:
        self._check_no_extra_stdout(f"before {cmd_name}")
        if self.proc.poll() is not None:
            raise AdapterProtocolError(
                f"adapter exited unexpectedly with code {self.proc.returncode} before '{cmd_name}'"
            )

        req_id = self.next_id
        self.next_id += 1
        payload = (json.dumps({"id": req_id, "cmd": cmd_name, **body}, separators=(",", ":")) + "\n").encode("utf-8")

        assert self.proc.stdin is not None
        try:
            self.proc.stdin.write(payload)
            self.proc.stdin.flush()
        except OSError as exc:
            raise AdapterProtocolError(f"failed writing '{cmd_name}' to adapter stdin: {exc}") from exc

        try:
            raw_bytes = self._read_line_with_deadline(timeout_s)
        except TimeoutError as exc:
            self.close()
            raise AdapterProtocolError(f"timeout after {timeout_s}s during '{cmd_name}'") from exc

        if raw_bytes is None:
            rc = self.proc.wait(timeout=3)
            raise AdapterProtocolError(f"adapter closed stdout (exit code {rc}) during '{cmd_name}'")

        line = raw_bytes.decode("utf-8", errors="strict").strip()
        try:
            def _reject_non_finite(val: str) -> None:
                raise ValueError(f"non-finite JSON constant {val!r}")

            resp = json.loads(line, parse_constant=_reject_non_finite)
        except (json.JSONDecodeError, ValueError) as exc:
            self.close()
            raise AdapterProtocolError(f"non-JSON or non-finite stdout during '{cmd_name}': {line!r}") from exc

        if not isinstance(resp, dict):
            raise AdapterProtocolError(f"non-object response during '{cmd_name}': {line!r}")
        if "id" not in resp or resp["id"] != req_id or isinstance(resp["id"], bool):
            raise AdapterProtocolError(
                f"response id mismatch during '{cmd_name}': expected {req_id}, got {resp.get('id')!r} in {line!r}"
            )
        if not resp.get("ok"):
            err = resp.get("error", "unknown adapter error")
            raise AdapterProtocolError(f"adapter error during '{cmd_name}': {err} (line: {line!r})")

        self.tracked_pids.update(_collect_tree_pids(self.proc.pid, self.proc.pid, self.tracked_pids))
        self._check_no_extra_stdout(cmd_name)
        return resp

    def close(self) -> tuple[bool, bool]:
        try:
            self._sel.close()
        except Exception:
            pass
        for stream in (self.proc.stdin, self.proc.stdout, self.log_file):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
        return _terminate_tree(self.proc.pid, self.proc, self.tracked_pids)


def _stage_readonly_copy(src: Path, dst: Path) -> None:
    """使用独立文件拷贝暂存（绝不硬链接），并仅对副本设置 0444 只读权限。"""
    shutil.copyfile(src, dst)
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


def _validate_cmd_fields(resp: dict[str, Any], cmd: str) -> None:
    if cmd == "load_corpus":
        sec = resp.get("seconds")
        if not isinstance(sec, (int, float)) or isinstance(sec, bool) or not math.isfinite(sec) or sec < 0:
            raise AdapterProtocolError(f"load_corpus invalid 'seconds': {sec!r}")
    elif cmd == "build":
        sec = resp.get("seconds")
        if not isinstance(sec, (int, float)) or isinstance(sec, bool) or not math.isfinite(sec) or sec < 0:
            raise AdapterProtocolError(f"build invalid 'seconds': {sec!r}")
        ib = resp.get("index_bytes")
        if ib is not None and (not isinstance(ib, int) or isinstance(ib, bool) or ib < 0):
            raise AdapterProtocolError(f"build invalid 'index_bytes': {ib!r}")


def _pin_harness_outside_cpus(cpus_str: str) -> None:
    try:
        allowed = set(os.sched_getaffinity(0))
        adapter_cpus: set[int] = set()
        for part in cpus_str.split(","):
            part = part.strip()
            if "-" in part:
                a, _, b = part.partition("-")
                adapter_cpus.update(range(int(a), int(b) + 1))
            elif part:
                adapter_cpus.add(int(part))
        other = sorted(allowed - adapter_cpus)
        if other:
            os.sched_setaffinity(0, {other[0]})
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
    """执行预检、只读拷贝暂存与完整评测，预检失败抛出 PreflightError 且不创建运行目录。"""
    root = repo_root or find_repo_root()
    t_cfg = {**DEFAULT_TIMEOUTS, **(timeouts or {})}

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

    # F5: 拒绝来自 default_config 或 --config 的 ground_truth* 键
    for cfg_src, cfg_dict in (("default_config", sys_meta.get("default_config") or {}), ("--config", config_override or {})):
        for key in cfg_dict:
            if key == "ground_truth_path" or str(key).startswith("ground_truth"):
                raise PreflightError(f"forbidden config key '{key}' in {cfg_src}; only the harness may inject ground_truth_path")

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

    if cpus:
        _pin_harness_outside_cpus(cpus)

    started_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    run_id = f"{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{secrets.token_hex(3)}"
    run_dir = (root / "bench" / "results" / run_id).resolve()
    data_dir = run_dir / "data"
    scratch_dir = run_dir / "scratch"
    out_dir = run_dir / "out"
    data_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "hw-manifest.json").write_bytes(tmp_hw_bytes)

    staged_corpus = data_dir / "corpus.jsonl"
    staged_queries = data_dir / "queries.jsonl"
    _stage_readonly_copy(ds_dir / "corpus.jsonl", staged_corpus)
    _stage_readonly_copy(ds_dir / "queries.jsonl", staged_queries)

    merged_config = dict(sys_meta.get("default_config") or {})
    if config_override:
        merged_config.update(config_override)

    gt_exposed = bool(sys_meta.get("needs_ground_truth") and sys_meta.get("test_only"))
    private_gt_path: Path | None = None
    if gt_exposed:
        gt_dir = run_dir / ".ground_truth"
        gt_dir.mkdir(parents=True, exist_ok=True)
        private_gt_path = gt_dir / "qrels.tsv"
        _stage_readonly_copy(ds_dir / "qrels.tsv", private_gt_path)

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
            "sampler_interval_ms": SAMPLER_INTERVAL_MS,
        },
        "metrics": None,
        "files": {},
    }

    client: _SubprocessAdapterClient | None = None
    sampler: _DescendantRssSampler | None = None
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
        _validate_cmd_fields(load_resp, "load_corpus")
        if load_resp.get("docs") != len(loaded_ds.corpus_ids) or isinstance(load_resp.get("docs"), bool):
            raise AdapterProtocolError(
                f"load_corpus docs mismatch: expected {len(loaded_ds.corpus_ids)}, got {load_resp.get('docs')!r}"
            )

        sampler = _DescendantRssSampler(client.proc.pid)
        sampler.start()

        build_cfg = dict(merged_config)
        if gt_exposed and private_gt_path is not None:
            build_cfg["ground_truth_path"] = str(private_gt_path.resolve())
        build_resp = client.call(
            "build",
            {
                "seed": seed,
                "scratch_dir": str(scratch_dir.resolve()),
                "dataset": loaded_ds.manifest["name"],
                "config": build_cfg,
            },
            t_cfg["build"],
        )
        _validate_cmd_fields(build_resp, "build")
        result["build"]["seconds"] = build_resp.get("seconds")
        result["build"]["index_bytes"] = build_resp.get("index_bytes")
        if isinstance(build_resp.get("notes"), str) and build_resp["notes"]:
            result["system"]["notes"] = build_resp["notes"]

        qb_resp = client.call(
            "query_batch",
            {
                "queries_path": str(staged_queries.resolve()),
                "k": k,
                "warmup_passes": warmup_passes,
                "timed_passes": timed_passes,
                "out_dir": str(out_dir.resolve()),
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
        client.tracked_pids.update(sampler.seen_pids)
        sampler = None
        result["build"]["adapter_vmhwm_kib"] = _read_vmhwm_kib(client.proc.pid)

        client.call("shutdown", {}, t_cfg["shutdown"])
        # 关闭 stdin 后使用带 10s 超时的 wait，不阻塞等待被 setsid 子进程继承的 stdout
        try:
            if client.proc.stdin is not None:
                client.proc.stdin.close()
        except Exception:
            pass
        try:
            rc = client.proc.wait(timeout=10)
        except subprocess.TimeoutExpired as exc:
            raise AdapterProtocolError("adapter did not exit within 10s of shutdown response") from exc
        if rc != 0:
            raise AdapterProtocolError(f"adapter exited with non-zero code {rc} after shutdown")

        clean, had_escaped = client.close()
        client = None
        if not clean or had_escaped:
            raise AdapterProtocolError("adapter left processes running")

        out_trec = out_dir / "run.trec"
        out_lat = out_dir / "latencies.u64le"
        if not out_trec.is_file():
            raise AdapterProtocolError("adapter did not write run.trec")
        if not out_lat.is_file():
            raise AdapterProtocolError("adapter did not write latencies.u64le")

        trec_path = run_dir / "run.trec"
        lat_path = run_dir / "latencies.u64le"
        os.replace(out_trec, trec_path)
        os.replace(out_lat, lat_path)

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
        # 失败时清理部分输出文件
        for p in (out_dir / "run.trec", out_dir / "latencies.u64le", run_dir / "run.trec", run_dir / "latencies.u64le"):
            p.unlink(missing_ok=True)
    finally:
        if sampler is not None:
            peak = sampler.stop()
            if client is not None:
                client.tracked_pids.update(sampler.seen_pids)
            if result["build"]["peak_rss_kib"] is None:
                result["build"]["peak_rss_kib"] = peak
        if client is not None:
            clean, had_escaped = client.close()
            if (not clean or had_escaped) and result["status"] == "ok":
                result["status"] = "error"
                result["error"] = "adapter left processes running"
                result["metrics"] = None

        # F7: 无论成功或失败路径，均重验数据集 SHA-256
        try:
            post_ok = (
                sha256_file(staged_corpus) == loaded_ds.sha256["corpus.jsonl"]
                and sha256_file(staged_queries) == loaded_ds.sha256["queries.jsonl"]
                and sha256_file(ds_dir / "corpus.jsonl") == loaded_ds.sha256["corpus.jsonl"]
                and sha256_file(ds_dir / "queries.jsonl") == loaded_ds.sha256["queries.jsonl"]
                and sha256_file(ds_dir / "qrels.tsv") == loaded_ds.sha256["qrels.tsv"]
            )
        except OSError:
            post_ok = False
        result["dataset"]["verified_after_run"] = post_ok
        if not post_ok and result["status"] == "ok":
            result["status"] = "error"
            result["error"] = "dataset modified during run"
            result["metrics"] = None

        result["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        result["files"] = collect_run_files(run_dir)
        write_result_atomic(run_dir, result)

    return run_dir, result
