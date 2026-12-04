#!/usr/bin/env python3
"""Write hash384 vectors of a synth dataset in the KeyRAG-Bench embedding cache format."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "bench" / "baselines"))
sys.path.insert(0, str(REPO_ROOT / "bench" / "harness"))

from _shared import (  # noqa: E402
    _sha256_file,
    hash384_embed,
    load_corpus_records,
    load_queries_records,
)
from kr_bench.embedding_cache import write_ids  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Build hash384 embedding cache for a synth dataset.")
    parser.add_argument("dataset", help="Dataset directory name under bench/datasets (e.g. synth-100000)")
    parser.add_argument("--dim", type=int, default=384)
    parser.add_argument("--out", default=None, help="Override output cache directory")
    args = parser.parse_args()

    ds_dir = REPO_ROOT / "bench" / "datasets" / args.dataset
    corpus_path = ds_dir / "corpus.jsonl"
    queries_path = ds_dir / "queries.jsonl"
    if not corpus_path.is_file() or not queries_path.is_file():
        print(f"ERROR: missing corpus.jsonl or queries.jsonl under {ds_dir}", file=sys.stderr)
        return 1

    out_dir = Path(args.out) if args.out else (REPO_ROOT / "bench" / "baselines" / ".cache" / "embeddings" / f"{args.dataset}-hash384")
    out_dir.mkdir(parents=True, exist_ok=True)

    docs = load_corpus_records(corpus_path)
    queries = load_queries_records(queries_path)
    doc_ids = [r[0] for r in docs]
    doc_texts = [r[1] for r in docs]
    q_ids = [r[0] for r in queries]
    q_texts = [r[1] for r in queries]

    t0 = time.perf_counter()
    doc_vecs = hash384_embed(doc_texts, args.dim)
    corpus_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    q_vecs = hash384_embed(q_texts, args.dim)
    query_sec = time.perf_counter() - t1

    tmp_vec = out_dir / ".vectors.f32le.tmp"
    np.asarray(doc_vecs, dtype="<f4").tofile(tmp_vec)
    os.replace(tmp_vec, out_dir / "vectors.f32le")
    write_ids(out_dir / "ids.txt", doc_ids)

    tmp_qvec = out_dir / ".query_vectors.f32le.tmp"
    np.asarray(q_vecs, dtype="<f4").tofile(tmp_qvec)
    os.replace(tmp_qvec, out_dir / "query_vectors.f32le")
    write_ids(out_dir / "query_ids.txt", q_ids)

    meta = {
        "model": "hash384",
        "revision": "hash384",
        "dimension": args.dim,
        "prefix": "",
        "threads": {"corpus": 1, "query": 1},
        "embedding_seconds": {"corpus": round(corpus_sec, 6), "query": round(query_sec, 6)},
        "dataset_sha256": {
            "corpus.jsonl": _sha256_file(corpus_path),
            "queries.jsonl": _sha256_file(queries_path),
        },
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"ok: wrote {len(doc_ids)} doc vectors and {len(q_ids)} query vectors to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
