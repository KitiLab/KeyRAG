"""Unit tests for scripts/gate-summary.py on synthetic kr-result/1 fixtures."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "gate-summary.py"
SPEC = importlib.util.spec_from_file_location("gate_summary", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
gate_summary = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate_summary)


def make_result(
    *,
    run_id: str,
    dataset: str,
    system: str,
    ndcg: float,
    recall: float,
    p50_ns: int,
    p99_ns: int,
    index_bytes: int,
    mode: str | None = None,
    vectors: str | None = None,
    ready: bool = False,
) -> dict:
    config: dict[str, object] = {}
    if mode is not None:
        config["mode"] = mode
    if vectors is not None:
        config["vectors"] = vectors
    return {
        "schema": "kr-result/1",
        "run_id": run_id,
        "dataset": {"name": dataset},
        "system": {"name": system, "config": config},
        "metrics": {
            "quality": {"ndcg@10": ndcg, "recall@100": recall},
            "latency": {"p50_ns": p50_ns, "p99_ns": p99_ns},
        },
        "build": {"index_bytes": index_bytes},
        "hardware": {"bench_ready": ready, "governor": "powersave"},
    }


class TestGateSummary(unittest.TestCase):
    def test_ratios_and_thresholds(self) -> None:
        results = [
            make_result(
                run_id="r1",
                dataset="scifact",
                system="hybrid-rrf",
                ndcg=0.7167,
                recall=0.9633,
                p50_ns=1_000_000,
                p99_ns=1_300_000,
                index_bytes=12_066_251,
            ),
            make_result(
                run_id="r2",
                dataset="scifact",
                system="keyrag",
                ndcg=0.7300,
                recall=0.9683,
                p50_ns=500_000,
                p99_ns=1_200_000,
                index_bytes=6_231_870,
                mode="hybrid",
                vectors="bge-cache",
            ),
            make_result(
                run_id="r3",
                dataset="synth-100000",
                system="hybrid-rrf",
                ndcg=0.2019,
                recall=0.7468,
                p50_ns=1_000_000,
                p99_ns=3_000_000,
                index_bytes=206_401_427,
            ),
            make_result(
                run_id="r4",
                dataset="synth-100000",
                system="keyrag",
                ndcg=0.1797,
                recall=0.6947,
                p50_ns=300_000,
                p99_ns=2_000_000,
                index_bytes=89_042_936,
                mode="hybrid",
                vectors="bge-cache",
            ),
        ]
        report = gate_summary.render_report(results, date="2026-12-04")

        self.assertIn("`2026-12-04`", report)
        self.assertIn("NOT READY", report)
        self.assertIn("`0.7300`", report)
        self.assertIn("`0.9683`", report)
        self.assertIn("`0.5000`", report)
        self.assertIn("12,066,251 (11.51 MiB)", report)
        # scifact ratio 0.5 fails the 25% T1 bar.
        self.assertIn("| `scifact` | `0.5000` | `1.0000` | `0.5000` | `<= 25%` | **FAIL** | **FAIL** |", report)
        # synth uses the 50% T1 bar and its 30% ratio passes T1 but not T2.
        self.assertIn(
            "| `synth-100000` | `0.3000` | `1.0000` | `0.3000` | `<= 50%` | **PASS** | **FAIL** |",
            report,
        )

    def test_static_hybrid_is_not_the_g2_keyrag_row(self) -> None:
        results = [
            make_result(
                run_id="base",
                dataset="scifact",
                system="hybrid-rrf",
                ndcg=0.7,
                recall=0.9,
                p50_ns=1_000_000,
                p99_ns=1_100_000,
                index_bytes=100,
            ),
            make_result(
                run_id="static",
                dataset="scifact",
                system="keyrag",
                ndcg=0.68,
                recall=0.8,
                p50_ns=100_000,
                p99_ns=120_000,
                index_bytes=90,
                mode="hybrid",
                vectors="static",
            ),
            make_result(
                run_id="hybrid",
                dataset="scifact",
                system="keyrag",
                ndcg=0.73,
                recall=0.96,
                p50_ns=250_000,
                p99_ns=300_000,
                index_bytes=80,
                mode="hybrid",
                vectors="bge-cache",
            ),
        ]
        report = gate_summary.render_report(results, date="2026-12-04")
        self.assertIn("`0.2500`", report)
        self.assertIn("**PASS** | **FAIL**", report)

    def test_missing_baseline_marks_missing(self) -> None:
        results = [
            make_result(
                run_id="only",
                dataset="fiqa",
                system="keyrag",
                ndcg=0.36,
                recall=0.69,
                p50_ns=3_000_000,
                p99_ns=4_000_000,
                index_bytes=1,
                mode="hybrid",
                vectors="bge-cache",
            )
        ]
        report = gate_summary.render_report(results, date="2026-12-04")
        self.assertIn("| `fiqa` | - | - | - | - | MISSING | MISSING |", report)

    def test_ready_header(self) -> None:
        result = make_result(
            run_id="r",
            dataset="scifact",
            system="hybrid-rrf",
            ndcg=0.7,
            recall=0.9,
            p50_ns=1,
            p99_ns=2,
            index_bytes=3,
            ready=True,
        )
        report = gate_summary.render_report([result], date="2026-12-04")
        self.assertIn("**Readiness:** READY", report)

    def test_header_reports_wait_and_temperature(self) -> None:
        result = make_result(
            run_id="r",
            dataset="scifact",
            system="hybrid-rrf",
            ndcg=0.7,
            recall=0.9,
            p50_ns=1,
            p99_ns=2,
            index_bytes=3,
        )
        state = {
            "schema": "kr-gate-state/1",
            "completed": [
                {"readiness": {"waited_seconds": 12.5, "pkg_temp_c": 57.5}},
                {"readiness": {"waited_seconds": 2.5, "pkg_temp_c": 59.0}},
            ],
        }
        total, hottest = gate_summary.state_readiness(state)
        self.assertEqual(total, 15.0)
        self.assertEqual(hottest, 59.0)
        report = gate_summary.render_report(
            [result],
            date="2026-12-04",
            waited_seconds=total,
            max_temp_c=hottest,
        )
        self.assertIn("**Readiness wait:** `15.0 s` total", report)
        self.assertIn("**Highest package temperature:** `59.00 C`", report)

    def test_main_writes_the_document(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kr-gate-summary-") as tmp:
            run_dir = Path(tmp) / "run"
            run_dir.mkdir()
            result = make_result(
                run_id="r",
                dataset="scifact",
                system="hybrid-rrf",
                ndcg=0.7,
                recall=0.9,
                p50_ns=1,
                p99_ns=2,
                index_bytes=3,
            )
            (run_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
            out = Path(tmp) / "out.md"
            code = gate_summary.main([str(run_dir), "--out", str(out), "--date", "2026-12-04"])
            self.assertEqual(code, 0)
            self.assertIn("# Phase 1 Gate Run", out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
