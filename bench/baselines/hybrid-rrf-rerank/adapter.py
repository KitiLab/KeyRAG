#!/usr/bin/env python3
"""两阶段混合重排基线适配器：Tantivy BM25 + FAISS HNSW RRF 召回，fastembed ONNX 交叉编码器精排。"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from fastembed.rerank.cross_encoder import TextCrossEncoder

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _shared import CACHE_DIR, RERANK_MODEL  # noqa: E402
from hybrid_rrf_base import HybridRrfCore  # noqa: E402
from kr_bench.adapter_sdk import BaseAdapter, run_adapter_loop  # noqa: E402


class HybridRrfRerankAdapter(BaseAdapter):
    name = "hybrid-rrf-rerank"
    version = "0.1.0"
    mode = "in_process"
    test_only = False
    language = "Python 3 + tantivy 0.27.0 + faiss-cpu 1.16.0 + fastembed 0.9.1"
    notes = "Two-stage RRF + ONNX TextCrossEncoder(Xenova/ms-marco-MiniLM-L-6-v2); index_bytes matches hybrid-rrf."

    def __init__(self) -> None:
        self.core = HybridRrfCore()
        self.doc_map: dict[str, str] = {}
        self.reranker: TextCrossEncoder | None = None
        self.rerank_k: int = 50

    def load_corpus(self, path: Path) -> int:
        n = self.core.load_corpus(path)
        self.doc_map = dict(zip(self.core.doc_ids, self.core.doc_texts))
        return n

    def build(self, config: dict[str, Any]) -> int | None:
        self.rerank_k = int(config.get("rerank_k", 50))
        reranker_name = str(config.get("reranker", RERANK_MODEL))
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.reranker = TextCrossEncoder(
            model_name=reranker_name,
            cache_dir=str(CACHE_DIR),
            threads=1,
        )
        return self.core.build(config)

    def search(self, query_id: str, text: str, k: int) -> list[tuple[str, float]]:
        _ = query_id
        assert self.reranker is not None
        if not self.core.doc_ids or k <= 0:
            return []
        cand_k = max(self.core.candidate_k, self.rerank_k, k)
        rrf_hits = self.core.rrf_candidates(text, cand_k)
        top_n = max(k, min(self.rerank_k, len(rrf_hits)))
        head = rrf_hits[:top_n]
        tail = rrf_hits[top_n:]
        if not head:
            return []

        docs_text = [self.doc_map[doc_id] for doc_id, _ in head]
        scores = list(self.reranker.rerank(text, docs_text))
        reranked = [(doc_id, float(sc)) for (doc_id, _), sc in zip(head, scores)]
        reranked.sort(key=lambda item: (-item[1], item[0]))
        if len(reranked) >= k:
            return reranked[:k]
        # 若精排候选不足 k，用 RRF 尾部补足（得分置于精排最小分之下）
        min_score = reranked[-1][1] if reranked else 0.0
        for idx, (doc_id, rrf_sc) in enumerate(tail):
            if len(reranked) >= k:
                break
            reranked.append((doc_id, min_score - 1.0 - idx + rrf_sc * 1e-6))
        return reranked[:k]


if __name__ == "__main__":
    sys.exit(run_adapter_loop(HybridRrfRerankAdapter()))
