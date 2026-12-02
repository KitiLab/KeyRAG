#!/usr/bin/env python3
"""确定性随机排序测试适配器。"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "harness"))
from kr_bench.adapter_sdk import BaseAdapter, run_adapter_loop  # noqa: E402


class RandomAdapter(BaseAdapter):
    name = "dummy-random"
    version = "0.1.0"
    mode = "in_process"
    test_only = True
    notes = "Python 3 stdlib; deterministic seeded random baseline"

    def __init__(self) -> None:
        self.doc_ids: list[str] = []
        self.seed: int = 1234

    def load_corpus(self, path: Path) -> int:
        self.doc_ids.clear()
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.doc_ids.append(str(json.loads(line)["_id"]))
        return len(self.doc_ids)

    def build(self, config: dict[str, Any]) -> int | None:
        self.seed = int(config.get("seed", 1234))
        return 0

    def search(self, query_id: str, text: str, k: int) -> list[tuple[str, float]]:
        _ = text
        q_hash = int(hashlib.sha256(f"{self.seed}:{query_id}".encode("utf-8")).hexdigest()[:16], 16)
        rng = random.Random(q_hash)
        chosen = rng.sample(self.doc_ids, min(k, len(self.doc_ids)))
        return [(did, float(len(chosen) - idx)) for idx, did in enumerate(chosen)]


if __name__ == "__main__":
    sys.exit(run_adapter_loop(RandomAdapter()))
