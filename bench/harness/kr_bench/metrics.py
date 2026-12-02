"""检索质量指标、严格 run.trec 解析与延迟分位数计算模块。"""

from __future__ import annotations

import math
import re
import statistics
import struct
from pathlib import Path
from typing import Any


class TrecValidationError(ValueError):
    """run.trec 违反协议格式规则时抛出。"""


def parse_trec_run(
    trec_path: Path,
    *,
    valid_qids: set[str] | None = None,
    valid_docids: set[str] | None = None,
    k: int | None = None,
) -> dict[str, list[str]]:
    """严格解析并校验 TREC run 文件，绝不静默跳过或去重；最多报告 5 条违规。"""
    if not trec_path.is_file():
        raise TrecValidationError(f"missing {trec_path}")

    raw_text = trec_path.read_bytes().decode("utf-8", errors="strict")
    violations: list[str] = []
    rankings: dict[str, list[str]] = {}

    seen_qids: set[str] = set()
    current_qid: str | None = None
    expected_rank = 1
    prev_score = float("inf")
    seen_docs: set[str] = set()

    def add_violation(lineno: int, msg: str) -> None:
        if len(violations) < 5:
            violations.append(f"line {lineno}: {msg}")

    for lineno, line in enumerate(raw_text.splitlines(), 1):
        if not line:
            continue
        parts = re.split(r"[ \t]", line)
        if len(parts) != 6 or any(p == "" for p in parts):
            add_violation(lineno, f"expected 6 single-space/tab separated fields, got {line!r}")
            continue
        qid, q0, docid, rank_s, score_s, _runname = parts
        if q0 != "Q0":
            add_violation(lineno, f"field 2 must be 'Q0', got {q0!r}")
        if valid_qids is not None and qid not in valid_qids:
            add_violation(lineno, f"unknown query id {qid!r}")
        if valid_docids is not None and docid not in valid_docids:
            add_violation(lineno, f"unknown document id {docid!r}")

        try:
            rank = int(rank_s)
        except ValueError:
            add_violation(lineno, f"non-integer rank {rank_s!r}")
            continue

        try:
            score = float(score_s)
        except ValueError:
            add_violation(lineno, f"non-numeric score {score_s!r}")
            continue
        if not math.isfinite(score):
            add_violation(lineno, f"non-finite score {score_s!r}")
            continue

        if qid != current_qid:
            if qid in seen_qids:
                add_violation(lineno, f"non-contiguous query block for {qid!r}")
                continue
            seen_qids.add(qid)
            current_qid = qid
            expected_rank = 1
            prev_score = float("inf")
            seen_docs = set()
            rankings[qid] = []

        if rank != expected_rank:
            add_violation(lineno, f"expected rank {expected_rank} for {qid!r}, got {rank}")
        if k is not None and rank > k:
            add_violation(lineno, f"rank {rank} exceeds k={k} for {qid!r}")
        if docid in seen_docs:
            add_violation(lineno, f"duplicate document id {docid!r} in query {qid!r}")
        if score > prev_score:
            add_violation(lineno, f"score {score} increased with rank (prev {prev_score}) in {qid!r}")

        seen_docs.add(docid)
        rankings[qid].append(docid)
        expected_rank += 1
        prev_score = score

    if violations:
        raise TrecValidationError("run.trec validation failed: " + "; ".join(violations))
    return rankings


def compute_quality_metrics(
    qrels: dict[str, dict[str, int]],
    rankings: dict[str, list[str]],
    query_ids: list[str] | None = None,
) -> dict[str, Any]:
    """按 specs/bench-result-format.md 计算质量指标宏均值与 queries_without_results。"""
    all_qids = query_ids if query_ids is not None else sorted(qrels.keys())

    ndcg10_vals: list[float] = []
    ndcg100_vals: list[float] = []
    rec10_vals: list[float] = []
    rec100_vals: list[float] = []
    mrr10_vals: list[float] = []
    prec10_vals: list[float] = []
    without_rel = 0
    without_res = 0

    for qid in all_qids:
        q_rel = qrels.get(qid, {})
        pos_rels = sorted((s for s in q_rel.values() if s > 0), reverse=True)
        if not pos_rels:
            without_rel += 1
            continue

        total_rel = len(pos_rels)
        ranked = rankings.get(qid, [])
        if not ranked:
            without_res += 1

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
            "queries_without_results": without_res,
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
        "queries_without_results": without_res,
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
    """读取小端 uint64 纳秒延迟二进制文件，拒绝 0 ns 非法值。"""
    raw = path.read_bytes()
    if len(raw) % 8 != 0:
        raise ValueError(f"latencies.u64le byte length {len(raw)} is not a multiple of 8")
    count = len(raw) // 8
    vals = list(struct.unpack(f"<{count}Q", raw)) if count else []
    if any(v == 0 for v in vals):
        raise ValueError("latencies.u64le contains invalid 0 ns latency")
    return vals
