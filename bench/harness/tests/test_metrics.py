"""metrics.py 单元测试（手算指标与最近秩分位数）。"""

from __future__ import annotations

import math
import unittest

from kr_bench.metrics import compute_latency_stats, compute_quality_metrics


class TestMetrics(unittest.TestCase):
    def test_perfect_ranking_ndcg10_is_one(self) -> None:
        qrels = {"q1": {"d1": 2, "d2": 1}}
        rankings = {"q1": ["d1", "d2", "d3"]}
        m = compute_quality_metrics(qrels, rankings, query_ids=["q1"])
        self.assertAlmostEqual(m["ndcg@10"], 1.0, places=9)
        self.assertAlmostEqual(m["mrr@10"], 1.0, places=9)
        self.assertAlmostEqual(m["recall@10"], 1.0, places=9)
        self.assertAlmostEqual(m["precision@10"], 0.2, places=9)

    def test_only_relevant_at_rank_3(self) -> None:
        qrels = {"q1": {"d_rel": 1}}
        rankings = {"q1": ["x1", "x2", "d_rel", "x4"]}
        m = compute_quality_metrics(qrels, rankings, query_ids=["q1"])
        # IDCG@10 = 1 / log2(2) = 1.0; DCG@10 = 1 / log2(4) = 0.5
        self.assertAlmostEqual(m["ndcg@10"], 0.5, places=9)
        self.assertAlmostEqual(m["mrr@10"], 1.0 / 3.0, places=9)
        self.assertAlmostEqual(m["recall@10"], 1.0, places=9)

    def test_graded_relevance_hand_computed(self) -> None:
        qrels = {"q1": {"d1": 1, "d2": 2}}
        rankings = {"q1": ["d1", "d2"]}  # 顺序颠倒
        # DCG = 1/log2(2) + 2/log2(3), IDCG = 2/log2(2) + 1/log2(3)
        dcg = 1.0 / math.log2(2) + 2.0 / math.log2(3)
        idcg = 2.0 / math.log2(2) + 1.0 / math.log2(3)
        m = compute_quality_metrics(qrels, rankings, query_ids=["q1"])
        self.assertAlmostEqual(m["ndcg@10"], dcg / idcg, places=9)

    def test_query_without_relevant_excluded_and_missing_query_zero(self) -> None:
        qrels = {"q_ok": {"d1": 1}, "q_none": {"d2": 0}, "q_missing": {"d3": 1}}
        rankings = {"q_ok": ["d1"], "q_none": ["d2"]}
        m = compute_quality_metrics(qrels, rankings, query_ids=["q_ok", "q_none", "q_missing"])
        self.assertEqual(m["queries_scored"], 2)
        self.assertEqual(m["queries_without_relevant"], 1)
        self.assertAlmostEqual(m["ndcg@10"], 0.5, places=9)
        self.assertAlmostEqual(m["recall@100"], 0.5, places=9)

    def test_percentiles_nearest_rank(self) -> None:
        samples = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
        stats = compute_latency_stats(samples)
        self.assertEqual(stats["n"], 10)
        self.assertEqual(stats["min_ns"], 10)
        self.assertEqual(stats["max_ns"], 100)
        self.assertEqual(stats["p50_ns"], 50)
        self.assertEqual(stats["p95_ns"], 100)
        self.assertEqual(stats["p99_ns"], 100)
        self.assertAlmostEqual(stats["mean_ns"], 55.0, places=9)


if __name__ == "__main__":
    unittest.main()
