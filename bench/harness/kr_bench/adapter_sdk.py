"""Python 适配器标准 SDK：封装 kr-adapter/1 关联 ID 控制循环、预热与单次查询纳秒计时。"""

from __future__ import annotations

import json
import struct
import sys
import time
from pathlib import Path
from typing import Any


class BaseAdapter:
    """适配器基类，子类实现元信息、语料加载、索引构建与单条检索。"""

    name: str = "unnamed"
    version: str = "0.1.0"
    mode: str = "in_process"
    test_only: bool = True
    language: str = "Python 3 stdlib"
    notes: str = ""
    build_notes: str | None = None
    endpoint: str | None = None

    def load_corpus(self, path: Path) -> int:
        raise NotImplementedError

    def build(self, config: dict[str, Any]) -> int | None:
        raise NotImplementedError

    def search(self, query_id: str, text: str, k: int) -> list[tuple[str, float]]:
        raise NotImplementedError


def _load_queries(queries_path: Path) -> list[tuple[str, str]]:
    queries: list[tuple[str, str]] = []
    with queries_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            queries.append((str(obj["_id"]), str(obj["text"])))
    return queries


def run_adapter_loop(adapter: BaseAdapter) -> int:
    """运行 kr-adapter/1 行协议主循环，回显请求 id 且仅向 stdout 输出单行 JSON 响应。"""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req_id: Any = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            cmd = req.get("cmd")
        except Exception as exc:
            _write_resp({"ok": False, "id": req_id, "error": f"invalid request json: {exc}"})
            continue

        try:
            if cmd == "hello":
                resp: dict[str, Any] = {
                    "ok": True,
                    "id": req_id,
                    "protocol": "kr-adapter/1",
                    "name": adapter.name,
                    "version": adapter.version,
                    "mode": adapter.mode,
                    "test_only": bool(adapter.test_only),
                    "language": adapter.language,
                    "notes": adapter.notes,
                }
                if adapter.mode == "service" and adapter.endpoint:
                    resp["endpoint"] = adapter.endpoint
                _write_resp(resp)
            elif cmd == "load_corpus":
                t0 = time.perf_counter()
                docs = adapter.load_corpus(Path(req["path"]))
                _write_resp({"ok": True, "id": req_id, "docs": int(docs), "seconds": round(time.perf_counter() - t0, 6)})
            elif cmd == "build":
                t0 = time.perf_counter()
                cfg = dict(req.get("config") or {})
                if "seed" in req:
                    cfg.setdefault("seed", req["seed"])
                if "scratch_dir" in req:
                    cfg.setdefault("scratch_dir", req["scratch_dir"])
                if "dataset" in req:
                    cfg.setdefault("_dataset", req["dataset"])
                idx_bytes = adapter.build(cfg)
                build_resp: dict[str, Any] = {
                    "ok": True,
                    "id": req_id,
                    "seconds": round(time.perf_counter() - t0, 6),
                    "index_bytes": idx_bytes,
                }
                if adapter.build_notes:
                    build_resp["notes"] = adapter.build_notes
                _write_resp(build_resp)
            elif cmd == "query_batch":
                resp = _handle_query_batch(
                    adapter,
                    req_id,
                    Path(req["queries_path"]),
                    int(req["k"]),
                    int(req["warmup_passes"]),
                    int(req["timed_passes"]),
                    Path(req["out_dir"]),
                )
                _write_resp(resp)
            elif cmd == "shutdown":
                _write_resp({"ok": True, "id": req_id})
                return 0
            else:
                _write_resp({"ok": False, "id": req_id, "error": f"unknown command: {cmd}"})
        except Exception as exc:
            _write_resp({"ok": False, "id": req_id, "error": str(exc)})
    return 0


def _handle_query_batch(
    adapter: BaseAdapter,
    req_id: Any,
    queries_path: Path,
    k: int,
    warmup_passes: int,
    timed_passes: int,
    out_dir: Path,
) -> dict[str, Any]:
    queries = _load_queries(queries_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    for _ in range(warmup_passes):
        for qid, qtext in queries:
            _ = adapter.search(qid, qtext, k)

    latencies: list[int] = []
    first_rankings: list[tuple[str, tuple[str, ...]]] | None = None
    final_rankings: list[tuple[str, list[tuple[str, float]]]] = []
    rank_stable = True

    for p_idx in range(timed_passes):
        pass_docids: list[tuple[str, tuple[str, ...]]] = []
        pass_full: list[tuple[str, list[tuple[str, float]]]] = []
        for qid, qtext in queries:
            t0 = time.perf_counter_ns()
            hits = adapter.search(qid, qtext, k)[:k]
            dt = time.perf_counter_ns() - t0
            latencies.append(max(1, int(dt)))
            pass_docids.append((qid, tuple(doc_id for doc_id, _ in hits)))
            if p_idx == timed_passes - 1:
                pass_full.append((qid, hits))
        if first_rankings is None:
            first_rankings = pass_docids
        elif pass_docids != first_rankings:
            rank_stable = False
        if p_idx == timed_passes - 1:
            final_rankings = pass_full

    trec_path = out_dir / "run.trec"
    with trec_path.open("w", encoding="utf-8") as f:
        for qid, hits in final_rankings:
            for rank, (doc_id, score) in enumerate(hits, start=1):
                f.write(f"{qid} Q0 {doc_id} {rank} {score:.6f} {adapter.name}\n")
        f.flush()

    lat_path = out_dir / "latencies.u64le"
    with lat_path.open("wb") as f:
        if latencies:
            f.write(struct.pack(f"<{len(latencies)}Q", *latencies))
        f.flush()

    return {
        "ok": True,
        "id": req_id,
        "queries": len(queries),
        "passes": timed_passes,
        "rank_stable": rank_stable,
    }


def _write_resp(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")
    sys.stdout.flush()
