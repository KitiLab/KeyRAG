#!/usr/bin/env python3
"""可配置故障注入适配器：用于端到端复现与回归测试所有协议/数据/内存边界条件。"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def _resp(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def main() -> int:
    mode = os.environ.get("FAKE_ADAPTER_MODE", "ok")
    cfg: dict[str, Any] = {}
    corpus_ids: list[str] = []
    corpus_path: Path | None = None
    queries_path: Path | None = None
    child_procs: list[subprocess.Popen[bytes]] = []
    mem_hog: bytearray | None = None

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        req = json.loads(line)
        cmd = req.get("cmd")
        req_id = req.get("id")

        if cmd == "hello":
            if mode == "wrong_protocol":
                _resp({"ok": True, "id": req_id, "protocol": "kr-adapter/999", "name": "fake", "version": "0.1", "mode": "in_process", "test_only": True, "language": "Python", "notes": ""})
                continue
            if mode == "missing_hello_fields":
                _resp({"ok": True, "id": req_id, "name": "fake"})
                continue
            if mode == "hello_name_mismatch":
                _resp({"ok": True, "id": req_id, "protocol": "kr-adapter/1", "name": "wrong-name", "version": "0.1", "mode": "in_process", "test_only": True, "language": "Python", "notes": ""})
                continue
            if mode == "id_mismatch":
                _resp({"ok": True, "id": 9999, "protocol": "kr-adapter/1", "name": "fake", "version": "0.1", "mode": "in_process", "test_only": True, "language": "Python", "notes": ""})
                continue
            if mode == "missing_id":
                _resp({"ok": True, "protocol": "kr-adapter/1", "name": "fake", "version": "0.1", "mode": "in_process", "test_only": True, "language": "Python", "notes": ""})
                continue

            _resp({
                "ok": True,
                "id": req_id,
                "protocol": "kr-adapter/1",
                "name": os.environ.get("FAKE_ADAPTER_NAME", "fake"),
                "version": "0.1.0",
                "mode": os.environ.get("FAKE_ADAPTER_REG_MODE", "in_process"),
                "test_only": True,
                "language": "Python 3 stdlib",
                "notes": "fake_adapter",
                **({"endpoint": "http://127.0.0.1:1"} if os.environ.get("FAKE_ADAPTER_REG_MODE") == "service" else {}),
            })
            if mode == "extra_json_after_hello":
                _resp({"ok": True, "log": "extra line after hello"})

        elif cmd == "load_corpus":
            corpus_path = Path(req["path"])
            corpus_ids = [str(json.loads(l)["_id"]) for l in corpus_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            docs_n = len(corpus_ids) + (5 if mode == "docs_mismatch" else 0)
            _resp({"ok": True, "id": req_id, "docs": docs_n, "seconds": 0.001})

        elif cmd == "build":
            cfg = req.get("config") or {}
            # 记录可见文件与 build config 供测试断言（不打印到 stdout）
            record_file = os.environ.get("FAKE_RECORD_FILE")
            if record_file and corpus_path is not None:
                data_files = sorted(p.name for p in corpus_path.parent.iterdir())
                Path(record_file).write_text(json.dumps({"data_files": data_files, "config": cfg}), encoding="utf-8")

            if mode == "mutate_staged_corpus" and corpus_path is not None:
                try:
                    corpus_path.write_text('{"_id":"mutated","title":"","text":""}\n', encoding="utf-8")
                except OSError:
                    # 若只读则尝试改权限再写（模拟意外破坏），或记录失败
                    os.chmod(corpus_path, 0o644)
                    corpus_path.write_text('{"_id":"mutated","title":"","text":""}\n', encoding="utf-8")
            if mode == "spawn_child_timeout":
                p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
                child_pid_file = os.environ.get("FAKE_CHILD_PID_FILE")
                if child_pid_file:
                    Path(child_pid_file).write_text(str(p.pid), encoding="utf-8")
                child_procs.append(p)
                time.sleep(30)
            if mode == "alloc_50mb":
                p = subprocess.Popen([sys.executable, "-c", "import time; b=bytearray(55*1024*1024); b[::4096]=b'x'*((len(b)+4095)//4096); time.sleep(2)"])
                child_procs.append(p)
                mem_hog = bytearray(55 * 1024 * 1024)
                for idx in range(0, len(mem_hog), 4096):
                    mem_hog[idx] = 1
                time.sleep(0.25)
            if mode == "setsid_inherit_stdout":
                p = subprocess.Popen(
                    [sys.executable, "-c", "import time; time.sleep(60)"],
                    start_new_session=True,
                )
                pid_f = os.environ.get("FAKE_CHILD_PID_FILE")
                if pid_f:
                    Path(pid_f).write_text(str(p.pid), encoding="utf-8")
            if mode == "setsid_no_stdout":
                p = subprocess.Popen(
                    [sys.executable, "-c", "import time; time.sleep(60)"],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                pid_f = os.environ.get("FAKE_CHILD_PID_FILE")
                if pid_f:
                    Path(pid_f).write_text(str(p.pid), encoding="utf-8")

            _resp({"ok": True, "id": req_id, "seconds": 0.001, "index_bytes": 1})

        elif cmd == "query_batch":
            queries_path = Path(req["queries_path"])
            qids = [str(json.loads(l)["_id"]) for l in queries_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            k = int(req["k"])
            passes = int(req["timed_passes"])
            out_dir = Path(req["out_dir"])
            out_dir.mkdir(parents=True, exist_ok=True)

            trec_lines: list[str] = []
            if mode == "k_plus_10":
                for qid in qids:
                    for r in range(1, k + 11):
                        did = corpus_ids[(r - 1) % len(corpus_ids)]
                        trec_lines.append(f"{qid} Q0 {did} {r} {100.0 - r:.3f} fake")
            elif mode == "dup_docid":
                for qid in qids:
                    trec_lines.append(f"{qid} Q0 {corpus_ids[0]} 1 10.0 fake")
                    trec_lines.append(f"{qid} Q0 {corpus_ids[0]} 2 9.0 fake")
            elif mode == "rank_start_2":
                for qid in qids:
                    trec_lines.append(f"{qid} Q0 {corpus_ids[0]} 2 10.0 fake")
            elif mode == "rank_gap":
                for qid in qids:
                    trec_lines.append(f"{qid} Q0 {corpus_ids[0]} 1 10.0 fake")
                    trec_lines.append(f"{qid} Q0 {corpus_ids[1]} 3 9.0 fake")
            elif mode == "unknown_qid":
                trec_lines.append(f"q_unknown Q0 {corpus_ids[0]} 1 10.0 fake")
            elif mode == "unknown_docid":
                trec_lines.append(f"{qids[0]} Q0 doc_unknown 1 10.0 fake")
            elif mode == "malformed_trec":
                trec_lines.append(f"{qids[0]} Q0 {corpus_ids[0]} 1")
            elif mode == "non_finite_score":
                trec_lines.append(f"{qids[0]} Q0 {corpus_ids[0]} 1 nan fake")
            elif mode == "scores_increasing":
                trec_lines.append(f"{qids[0]} Q0 {corpus_ids[0]} 1 1.0 fake")
                trec_lines.append(f"{qids[0]} Q0 {corpus_ids[1]} 2 2.0 fake")
            elif mode == "non_contiguous_qblocks" and len(qids) >= 2:
                trec_lines.append(f"{qids[0]} Q0 {corpus_ids[0]} 1 10.0 fake")
                trec_lines.append(f"{qids[1]} Q0 {corpus_ids[0]} 1 10.0 fake")
                trec_lines.append(f"{qids[0]} Q0 {corpus_ids[1]} 2 9.0 fake")
            elif mode == "zero_results_first_q" and len(qids) >= 2:
                trec_lines.append(f"{qids[1]} Q0 {corpus_ids[0]} 1 10.0 fake")
            elif mode == "trailing_same_qblock":
                trec_lines.append(f"{qids[0]} Q0 {corpus_ids[0]} 1 10.0 fake")
                trec_lines.append(f"{qids[0]} Q0 {corpus_ids[1]} 2 9.0 fake")
            else:
                for qid in qids:
                    trec_lines.append(f"{qid} Q0 {corpus_ids[0]} 1 10.0 fake")

            (out_dir / "run.trec").write_text("\n".join(trec_lines) + ("\n" if trec_lines else ""), encoding="utf-8")

            n_lats = passes * len(qids)
            if mode == "wrong_lat_len":
                lats = [100] * max(0, n_lats - 1)
            elif mode == "zero_latency":
                lats = [0] * n_lats
            else:
                lats = [1234] * n_lats
            (out_dir / "latencies.u64le").write_bytes(struct.pack(f"<{len(lats)}Q", *lats) if lats else b"")

            _resp({"ok": True, "id": req_id, "queries": len(qids), "passes": passes, "rank_stable": True})

        elif cmd == "shutdown":
            _resp({"ok": True, "id": req_id})
            for p in child_procs:
                if p.poll() is None:
                    p.wait(timeout=5)
            return 3 if mode == "nonzero_exit_after_shutdown" else 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
