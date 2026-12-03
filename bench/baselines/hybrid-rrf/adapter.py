#!/usr/bin/env python3
"""混合检索基线适配器：Tantivy BM25 + FAISS IndexHNSWFlat，使用倒数排名融合 (RRF, k=60)。"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hybrid_rrf_base import HybridRrfCore  # noqa: E402
from kr_bench.adapter_sdk import BaseAdapter, run_adapter_loop  # noqa: E402


class HybridRrfAdapter(BaseAdapter):
    name = "hybrid-rrf"
    version = "0.1.0"
    mode = "in_process"
    test_only = False
    language = "Python 3 + tantivy 0.27.0 + faiss-cpu 1.16.0 + fastembed 0.9.1"
    notes = "Tantivy BM25 + FAISS HNSW fused via RRF(k=60); index_bytes is Tantivy disk dir + FAISS HNSW estimate."

    def __init__(self) -> None:
        self.core = HybridRrfCore()

    def load_corpus(self, path: Path) -> int:
        return self.core.load_corpus(path)

    def build(self, config: dict[str, Any]) -> int | None:
        idx_bytes = self.core.build(config, base_notes=self.notes)
        self.build_notes = self.core.build_notes
        return idx_bytes

    def search(self, query_id: str, text: str, k: int) -> list[tuple[str, float]]:
        if not self.core.doc_ids or k <= 0:
            return []
        cand_k = max(self.core.candidate_k, k)
        return self.core.rrf_candidates(text, cand_k, query_id=query_id)[:k]


if __name__ == "__main__":
    sys.exit(run_adapter_loop(HybridRrfAdapter()))
