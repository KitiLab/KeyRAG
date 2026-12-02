"""检索质量指标与延迟分位数计算模块。"""

from __future__ import annotations

import math
import statistics
import struct
from pathlib import Path
from typing import Any


def parse_trec_run(trec_path: Path) -> dict[str, list[str]]:
    """解析 TREC run 文件，按 rank 升序返回每个 query_id 的去重 doc_id 列表。"""
    per_q: dict[str, list[tuple[int, str]]] = {}
    if not trec_path.is_file():
        return {}
    with trec_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 6:
                continue
            qid, _q0, doc_id, rank_s = parts[0], parts[1], parts[2], parts[3]
            per_q.setdefault(qid, []).append((int(rank_s), doc_id))

    out: dict[str, list[str]] = {}
    for qid, items in per_q.items():
        items.sort(key=lambda x: x[0])
        seen: set[str] = set()
        dedup: list[str] = []
        for _rank, doc_id in items:
            if doc_id not in seen:
                seen.add(doc_id)
                dedup.append(doc_id)
        out[qid] = dedup
    return out


def compute_quality_metrics(
    qrels: dict[str, dict[str, int]],
    rankings: dict[str, list[str]],
    query_ids: list[str] | None = None,
) -> dict[str, Any]:
    """按 specs/bench-result-format.md 公式计算质量指标均值。"""
    all_qids = query_ids if query_ids is not None else sorted(qrels.keys())

    ndcg10_vals: list[float] = []
    ndcg100_vals: list[float] = []
    rec10_vals: list[float] = []
    rec100_vals: list[float] = []
    mrr10_vals: list[float] = []
    prec10_vals: list[float] = []
    without_rel = 0

    for qid in all_qids:
        q_rel = qrels.get(qid, {})
        pos_rels = sorted((s for s in q_rel.values() if s > 0), reverse=True)
        if not pos_rels:
            without_rel += 1
            continue

        total_rel = len(pos_rels)
        ranked = rankings.get(qid, [])

        ndcg10_vals.append(_ndcg_at_k(ranked, q_rel, pos_rels, 10))
        ndcg100_vals.append(_ndcg_at_k(ranked, q_rel, pos_rels, 100))

        top10 = ranked[:10]
        top100 = ranked[:100]
        hits10 = sum(1 for d in top10 if q_rel.get(d, 0) > 0)
        hits100 = sum(1 for d in top100 if q_rel.get(d, 0) > 0)

        rec10_vals.append(hits10 / total_rel)
        rec100_vals.append(hits100 / total_rel)
        prec10_vals.append(hits10 / 10.0)

        rr = 0.0
        for rank, d in enumerate(top10, start=1):
            if q_rel.get(d, 0) > 0:
                rr = 1.0 / rank
                break
        mrr10_vals.append(rr)

    scored = len(ndcg10_vals)
    if scored == 0:
        return {
            "ndcg@10": 0.0,
            "ndcg@100": 0.0,
            "recall@10": 0.0,
            "recall@100": 0.0,
            "mrr@10": 0.0,
            "precision@10": 0.0,
            "queries_scored": 0,
            "queries_without_relevant": without_rel,
        }

    return {
        "ndcg@10": sum(ndcg10_vals) / scored,
        "ndcg@100": sum(ndcg100_vals) / scored,
        "recall@10": sum(rec10_vals) / scored,
        "recall@100": sum(rec100_vals) / scored,
        "mrr@10": sum(mrr10_vals) / scored,
        "precision@10": sum(prec10_vals) / scored,
        "queries_scored": scored,
        "queries_without_relevant": without_rel,
    }


def _ndcg_at_k(
    ranked: list[str],
    q_rel: dict[str, int],
    pos_rels_desc: list[int],
    k: int,
) -> float:
    idcg = sum(rel / math.log2(i + 1) for i, rel in enumerate(pos_rels_desc[:k], start=1))
    if idcg <= 0.0:
        return 0.0
    dcg = sum(
        max(0, q_rel.get(doc_id, 0)) / math.log2(i + 1)
        for i, doc_id in enumerate(ranked[:k], start=1)
    )
    return dcg / idcg


def nearest_rank_percentile(sorted_vals: list[int], pct: float) -> int:
    """最近秩分位数（rank = ceil(p/100 * n)）。"""
    n = len(sorted_vals)
    if n == 0:
        return 0
    idx = max(0, min(n - 1, math.ceil((pct / 100.0) * n) - 1))
    return sorted_vals[idx]


def compute_latency_stats(samples_ns: list[int]) -> dict[str, Any]:
    """根据纳秒延迟样本列表计算统计量。"""
    n = len(samples_ns)
    if n == 0:
        return {
            "n": 0,
            "min_ns": 0,
            "mean_ns": 0.0,
            "stdev_ns": 0.0,
            "p50_ns": 0,
            "p95_ns": 0,
            "p99_ns": 0,
            "max_ns": 0,
        }
    s = sorted(samples_ns)
    return {
        "n": n,
        "min_ns": s[0],
        "mean_ns": float(statistics.mean(s)),
        "stdev_ns": float(statistics.stdev(s)) if n > 1 else 0.0,
        "p50_ns": nearest_rank_percentile(s, 50.0),
        "p95_ns": nearest_rank_percentile(s, 95.0),
        "p99_ns": nearest_rank_percentile(s, 99.0),
        "max_ns": s[-1],
    }


def read_latencies_u64le(path: Path) -> list[int]:
    """读取小端 uint64 纳秒延迟二进制文件。"""
    raw = path.read_bytes()
    if len(raw) % 8 != 0:
        raise ValueError(f"latencies.u64le byte length {len(raw)} is not a multiple of 8")
    count = len(raw) // 8
    return list(struct.unpack(f"<{count}Q", raw)) if count else []
