#!/usr/bin/env python3
"""Exact dense vector baseline adapter: FAISS IndexFlatIP + bge-small-en-v1.5 (or hash384)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import faiss
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _shared import TextEmbedder, load_corpus_records, prepare_embeddings  # noqa: E402
from kr_bench.adapter_sdk import BaseAdapter, run_adapter_loop  # noqa: E402


class DenseFlatFaissAdapter(BaseAdapter):
    name = "dense-flat-faiss"
    version = "0.1.0"
    mode = "in_process"
    test_only = False
    language = "Python 3 + faiss-cpu 1.16.0 + fastembed 0.9.1"
    notes = "Exact L2-normalized IndexFlatIP; index_bytes is n_docs * dim * 4 in-memory float32 bytes."

    def __init__(self) -> None:
        self.corpus_path: Path | None = None
        self.doc_ids: list[str] = []
        self.doc_texts: list[str] = []
        self.embed_in_timer: bool = False
        self.query_embedder: TextEmbedder | None = None
        self.query_vecs_map: dict[str, np.ndarray] = {}
        self.index: faiss.IndexFlatIP | None = None

    def load_corpus(self, path: Path) -> int:
        self.corpus_path = path
        records = load_corpus_records(path)
        self.doc_ids = [r[0] for r in records]
        self.doc_texts = [r[1] for r in records]
        return len(self.doc_ids)

    def build(self, config: dict[str, Any]) -> int | None:
        faiss.omp_set_num_threads(1)
        self.embed_in_timer = bool(config.get("embed_in_timer", False))
        vecs, self.query_vecs_map, self.query_embedder, dim, notes = prepare_embeddings(
            doc_ids=self.doc_ids,
            doc_texts=self.doc_texts,
            corpus_path=self.corpus_path,
            config=config,
            base_notes=self.notes,
        )
        self.build_notes = notes
        self.index = faiss.IndexFlatIP(dim)
        if len(vecs) > 0:
            self.index.add(vecs)
        return len(self.doc_ids) * dim * 4

    def search(self, query_id: str, text: str, k: int) -> list[tuple[str, float]]:
        assert self.index is not None
        if not self.doc_ids or k <= 0:
            return []
        eff_k = min(k, len(self.doc_ids))
        if not self.embed_in_timer and query_id in self.query_vecs_map:
            qvec = self.query_vecs_map[query_id]
        else:
            assert self.query_embedder is not None
            qvec = self.query_embedder.embed_query(text)
        scores, indices = self.index.search(qvec, eff_k)
        out: list[tuple[str, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0:
                continue
            out.append((self.doc_ids[int(idx)], float(score)))
        out.sort(key=lambda item: (-item[1], item[0]))
        return out[:eff_k]


if __name__ == "__main__":
    sys.exit(run_adapter_loop(DenseFlatFaissAdapter()))
