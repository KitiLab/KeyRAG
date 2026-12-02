#!/usr/bin/env python3
"""Oracle 测试适配器：通过配置读取 qrels.tsv 并返回理想排序（nDCG@10 = 1.0）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "harness"))
from kr_bench.adapter_sdk import BaseAdapter, run_adapter_loop  # noqa: E402


class OracleAdapter(BaseAdapter):
    name = "dummy-oracle"
    version = "0.1.0"
    mode = "in_process"
    test_only = True
    notes = "Python 3 stdlib; oracle test_only adapter"

    def __init__(self) -> None:
        self.doc_ids: list[str] = []
        self.qrels: dict[str, list[tuple[str, int]]] = {}

    def load_corpus(self, path: Path) -> int:
        self.doc_ids.clear()
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.doc_ids.append(str(json.loads(line)["_id"]))
        return len(self.doc_ids)

    def build(self, config: dict[str, Any]) -> int | None:
        self.qrels.clear()
        qrels_path = config.get("qrels_path")
        if qrels_path:
            with Path(qrels_path).open("r", encoding="utf-8") as f:
                _ = f.readline()
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) >= 3:
                        qid, did, sc = parts[0], parts[1], int(parts[2])
                        if sc > 0:
                            self.qrels.setdefault(qid, []).append((did, sc))
            for qid in self.qrels:
                self.qrels[qid].sort(key=lambda x: (-x[1], x[0]))
        return 0

    def search(self, query_id: str, text: str, k: int) -> list[tuple[str, float]]:
        _ = text
        items = self.qrels.get(query_id, [])
        return [(did, float(sc)) for did, sc in items[:k]]


if __name__ == "__main__":
    sys.exit(run_adapter_loop(OracleAdapter()))
