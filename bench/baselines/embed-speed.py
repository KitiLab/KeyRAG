#!/usr/bin/env python3
"""Measure bge-small-en-v1.5 corpus embedding throughput (4 threads) and single-thread query latency on scifact."""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import BGE_MODEL, TextEmbedder, load_corpus_records, load_queries_records  # noqa: E402


def main() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    ds_dir = repo_root / "bench" / "datasets" / "scifact"
    corpus_path = ds_dir / "corpus.jsonl"
    queries_path = ds_dir / "queries.jsonl"
    if not corpus_path.is_file() or not queries_path.is_file():
        raise SystemExit(f"scifact dataset not found under {ds_dir}")

    corpus = load_corpus_records(corpus_path)
    queries = load_queries_records(queries_path)[:200]
    doc_texts = [t for _, t in corpus]
    q_texts = [t for _, t in queries]

    # Corpus embedding: 4 threads
    c_emb = TextEmbedder(embedder_name=BGE_MODEL, batch_size=64, threads=4)
    _ = c_emb.embed_documents(doc_texts[:8])  # warmup
    t0 = time.perf_counter()
    _ = c_emb.embed_documents(doc_texts)
    corpus_sec = time.perf_counter() - t0
    corpus_docs_per_s = len(doc_texts) / corpus_sec if corpus_sec > 0 else 0.0

    # Query embedding: 1 thread, one query at a time, median of 200 queries
    q_emb = TextEmbedder(embedder_name=BGE_MODEL, batch_size=1, threads=1)
    _ = q_emb.embed_query(q_texts[0])  # warmup
    lat_ms: list[float] = []
    for qt in q_texts:
        tq0 = time.perf_counter_ns()
        _ = q_emb.embed_query(qt)
        lat_ms.append((time.perf_counter_ns() - tq0) / 1e6)

    lat_sorted = sorted(lat_ms)
    out = {
        "dataset": "scifact",
        "model": BGE_MODEL,
        "corpus_docs": len(doc_texts),
        "corpus_threads": 4,
        "corpus_seconds": round(corpus_sec, 3),
        "corpus_docs_per_s": round(corpus_docs_per_s, 2),
        "queries_measured": len(lat_ms),
        "query_threads": 1,
        "query_median_ms": round(statistics.median(lat_sorted), 3),
        "query_p95_ms": round(lat_sorted[max(0, int(0.95 * len(lat_sorted)) - 1)], 3),
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
