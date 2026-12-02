#!/usr/bin/env python3
"""近似稠密向量基线适配器：FAISS IndexHNSWFlat (M=32, efConstruction=200, efSearch=64)。"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import faiss

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _shared import BGE_MODEL, TextEmbedder, load_corpus_records  # noqa: E402
from kr_bench.adapter_sdk import BaseAdapter, run_adapter_loop  # noqa: E402


class DenseHnswFaissAdapter(BaseAdapter):
    name = "dense-hnsw-faiss"
    version = "0.1.0"
    mode = "in_process"
    test_only = False
    language = "Python 3 + faiss-cpu 1.16.0 + fastembed 0.9.1"
    notes = "FAISS IndexHNSWFlat(IP); index_bytes is n_docs * (dim * 4 + M * 2 * 4) estimated in-memory bytes."

    def __init__(self) -> None:
        self.doc_ids: list[str] = []
        self.doc_texts: list[str] = []
        self.embedder: TextEmbedder | None = None
        self.index: faiss.IndexHNSWFlat | None = None

    def load_corpus(self, path: Path) -> int:
        records = load_corpus_records(path)
        self.doc_ids = [r[0] for r in records]
        self.doc_texts = [r[1] for r in records]
        return len(self.doc_ids)

    def build(self, config: dict[str, Any]) -> int | None:
        faiss.omp_set_num_threads(1)
        emb_cfg = str(config.get("embedder", BGE_MODEL))
        emb_name = BGE_MODEL if emb_cfg == "bge-small-en-v1.5" else emb_cfg
        batch_size = int(config.get("batch_size", 64))
        m_links = int(config.get("M", 32))
        ef_construction = int(config.get("ef_construction", 200))
        ef_search = int(config.get("ef_search", 64))

        self.embedder = TextEmbedder(embedder_name=emb_name, batch_size=batch_size)
        vecs = self.embedder.embed_documents(self.doc_texts)
        self.index = faiss.IndexHNSWFlat(self.embedder.dim, m_links, faiss.METRIC_INNER_PRODUCT)
        self.index.hnsw.efConstruction = ef_construction
        self.index.hnsw.efSearch = ef_search
        if len(vecs) > 0:
            self.index.add(vecs)
        return len(self.doc_ids) * (self.embedder.dim * 4 + m_links * 2 * 4)

    def search(self, query_id: str, text: str, k: int) -> list[tuple[str, float]]:
        _ = query_id
        assert self.embedder is not None and self.index is not None
        if not self.doc_ids or k <= 0:
            return []
        eff_k = min(k, len(self.doc_ids))
        qvec = self.embedder.embed_query(text)
        scores, indices = self.index.search(qvec, eff_k)
        out: list[tuple[str, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0:
                continue
            out.append((self.doc_ids[int(idx)], float(score)))
        out.sort(key=lambda item: (-item[1], item[0]))
        return out[:eff_k]


if __name__ == "__main__":
    sys.exit(run_adapter_loop(DenseHnswFaissAdapter()))
