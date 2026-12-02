"""result.py 单元测试（schema 校验）。"""

from __future__ import annotations

import copy
import unittest

from kr_bench.result import REQUIRED_TOP_KEYS, validate_result


def _valid_result() -> dict:
    return {
        "schema": "kr-result/1",
        "run_id": "20261202T000000Z-abc123",
        "started_utc": "2026-12-02T00:00:00Z",
        "finished_utc": "2026-12-02T00:00:01Z",
        "status": "ok",
        "error": None,
        "harness": {"version": "0.1.0", "git_commit": "abc1234", "command_line": ["kr_bench"], "seed": 1234},
        "system": {"name": "dummy-bm25", "version": "0.1.0", "mode": "in_process", "test_only": True, "notes": "", "config": {}},
        "dataset": {"name": "toy", "version": "1", "sha256": {"corpus.jsonl": "a", "queries.jsonl": "b", "qrels.tsv": "c"}},
        "protocol": {"k": 100, "warmup_passes": 1, "timed_passes": 3},
        "hardware": {"profile": "KR-HW-1", "bench_ready": True, "manifest_file": "hw-manifest.json", "turbo_enabled": False, "governor": "performance"},
        "build": {"seconds": 0.01, "index_bytes": 100, "peak_rss_kib": 1024},
        "metrics": {
            "quality": {
                "ndcg@10": 0.9,
                "ndcg@100": 0.9,
                "recall@10": 0.8,
                "recall@100": 1.0,
                "mrr@10": 0.9,
                "precision@10": 0.5,
                "queries_scored": 20,
                "queries_without_relevant": 0,
            },
            "latency": {
                "n": 60,
                "min_ns": 100,
                "mean_ns": 200.0,
                "stdev_ns": 10.0,
                "p50_ns": 200,
                "p95_ns": 220,
                "p99_ns": 230,
                "max_ns": 250,
            },
            "rank_stable": True,
        },
        "files": {},
    }


class TestResultValidation(unittest.TestCase):
    def test_valid_result_passes(self) -> None:
        validate_result(_valid_result())

    def test_missing_each_required_top_key_fails(self) -> None:
        base = _valid_result()
        for key in REQUIRED_TOP_KEYS:
            with self.subTest(missing=key):
                broken = copy.deepcopy(base)
                del broken[key]
                with self.assertRaises(ValueError):
                    validate_result(broken)


if __name__ == "__main__":
    unittest.main()
