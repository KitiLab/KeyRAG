"""result.py 单元测试（严格 schema 类型、范围与时间戳/哈希校验）。"""

from __future__ import annotations

import copy
import unittest

from kr_bench.result import REQUIRED_TOP_KEYS, validate_result


def _valid_result() -> dict:
    hex64 = "a" * 64
    return {
        "schema": "kr-result/1",
        "run_id": "20261202T000000Z-abc123",
        "started_utc": "2026-12-02T00:00:00Z",
        "finished_utc": "2026-12-02T00:00:01Z",
        "status": "ok",
        "error": None,
        "harness": {"version": "0.1.0", "git_commit": "abc1234", "command_line": ["kr_bench"], "seed": 1234},
        "system": {
            "name": "dummy-bm25",
            "version": "0.1.0",
            "mode": "in_process",
            "test_only": True,
            "ground_truth_exposed": False,
            "adapter_sha256": hex64,
            "notes": "",
            "config": {},
        },
        "dataset": {
            "name": "toy",
            "version": "1",
            "sha256": {"corpus.jsonl": hex64, "queries.jsonl": hex64, "qrels.tsv": hex64},
            "verified_after_run": True,
        },
        "protocol": {"k": 100, "warmup_passes": 1, "timed_passes": 3},
        "hardware": {
            "profile": "KR-HW-1",
            "bench_ready": True,
            "source": "measured",
            "manifest_file": "hw-manifest.json",
            "turbo_enabled": False,
            "governor": "performance",
        },
        "build": {"seconds": 0.01, "index_bytes": 100, "adapter_vmhwm_kib": 1024, "peak_rss_kib": 2048, "sampler_interval_ms": 100},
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
                "queries_without_results": 0,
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

    def test_wrong_types_and_formats_rejected(self) -> None:
        cases = [
            lambda d: d.__setitem__("started_utc", "not-a-timestamp"),
            lambda d: d["system"].__setitem__("adapter_sha256", "short"),
            lambda d: d["protocol"].__setitem__("k", 0),
            lambda d: d["hardware"].__setitem__("source", "bogus"),
            lambda d: d.__setitem__("metrics", None),  # ok status requires non-null metrics
        ]
        for mutator in cases:
            broken = _valid_result()
            mutator(broken)
            with self.assertRaises(ValueError):
                validate_result(broken)

    def test_nonfinite_and_negative_values_rejected(self) -> None:
        cases = [
            lambda d: d["build"].__setitem__("seconds", float("nan")),
            lambda d: d["build"].__setitem__("seconds", float("inf")),
            lambda d: d["build"].__setitem__("seconds", float("-inf")),
            lambda d: d["build"].__setitem__("seconds", -0.1),
            lambda d: d["build"].__setitem__("index_bytes", -1),
            lambda d: d["metrics"]["quality"].__setitem__("ndcg@10", float("nan")),
            lambda d: d["metrics"]["latency"].__setitem__("mean_ns", float("nan")),
            lambda d: d["metrics"]["latency"].__setitem__("stdev_ns", float("inf")),
            lambda d: d["metrics"]["latency"].__setitem__("min_ns", -1),
        ]
        for idx, mutator in enumerate(cases):
            with self.subTest(case=idx):
                broken = _valid_result()
                mutator(broken)
                with self.assertRaises(ValueError):
                    validate_result(broken)


if __name__ == "__main__":
    unittest.main()
