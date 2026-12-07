#!/usr/bin/env python3
"""Check dense embedding cache quality (nDCG@10, recall@100) via exact cosine search with numpy."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
HARNESS_DIR = REPO_ROOT / "bench" / "harness"
if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))

from kr_bench.dataset import load_qrels  # noqa: E402
from kr_bench.embedding_cache import read_ids  # noqa: E402
from kr_bench.metrics import compute_quality_metrics  # noqa: E402


def find_cache_dir(dataset: str) -> Path:
    base = REPO_ROOT / "bench" / "baselines" / ".cache" / "embeddings"
    matches = sorted(p for p in base.glob(f"{dataset}-*") if p.is_dir() and (p / "meta.json").is_file())
    if not matches:
        raise FileNotFoundError(f"No embedding cache found for {dataset} under {base}")
    return matches[0]


def l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return mat / norms


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check exact cosine retrieval quality of a cached embedding set.")
    parser.add_argument("dataset", help="Dataset name (e.g. scifact, nfcorpus)")
    parser.add_argument("--cache-dir", type=Path, help="Explicit cache directory (optional)")
    parser.add_argument("--k", type=int, default=100, help="Top-k cutoff (default: 100)")
    args = parser.parse_args(argv)

    cache_dir = args.cache_dir if args.cache_dir else find_cache_dir(args.dataset)
    meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    dim = int(meta["dimension"])

    doc_ids = read_ids(cache_dir / "ids.txt")
    q_ids = read_ids(cache_dir / "query_ids.txt")
    d_vecs = l2_normalize(np.fromfile(cache_dir / "vectors.f32le", dtype="<f4").reshape(len(doc_ids), dim))
    q_vecs = l2_normalize(np.fromfile(cache_dir / "query_vectors.f32le", dtype="<f4").reshape(len(q_ids), dim))

    qrels = load_qrels(REPO_ROOT / "bench" / "datasets" / args.dataset / "qrels.tsv")
    eff_k = min(args.k, len(doc_ids))
    scores_mat = q_vecs @ d_vecs.T

    rankings: dict[str, list[str]] = {}
    for qi, qid in enumerate(q_ids):
        row = scores_mat[qi]
        top_idx = np.argpartition(-row, eff_k - 1)[:eff_k] if eff_k < len(doc_ids) else np.arange(len(doc_ids))
        pairs = sorted(((float(row[idx]), doc_ids[int(idx)]) for idx in top_idx), key=lambda x: (-x[0], x[1]))
        rankings[qid] = [did for _, did in pairs]

    metrics = compute_quality_metrics(qrels, rankings, query_ids=q_ids)
    print(
        f"dataset={args.dataset} cache={cache_dir.name} ort={meta.get('onnxruntime_version')} "
        f"ndcg@10={metrics['ndcg@10']:.4f} recall@100={metrics['recall@100']:.4f} "
        f"queries_scored={metrics['queries_scored']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
