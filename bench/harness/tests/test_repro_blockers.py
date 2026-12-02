"""B1-B4 与 M1 阻塞项复现测试（先在旧代码上运行以确认失败，修复后全部通过）。"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from kr_bench.dataset import sha256_file
from kr_bench.registry import find_repo_root
from kr_bench.runner import PreflightError, run_benchmark

FAKE_ADAPTER = Path(__file__).resolve().parent / "fake_adapter.py"


class TestReproBlockers(unittest.TestCase):
    def _setup_repo(self, *, docs: list[str], queries: list[str], qrels: list[tuple[str, str, int]], mode: str) -> tuple[Path, dict]:
        root = find_repo_root()
        tmp = Path(tempfile.mkdtemp(prefix="kr-repro-"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))

        (tmp / "SPEC.md").write_text("# spec\n", encoding="utf-8")
        (tmp / "scripts").mkdir()
        shutil.copy2(root / "scripts" / "hwcapture.py", tmp / "scripts" / "hwcapture.py")

        sys_dir = tmp / "bench" / "baselines" / "fake"
        sys_dir.mkdir(parents=True)
        shutil.copy2(FAKE_ADAPTER, sys_dir / "fake_adapter.py")
        (sys_dir / "adapter.json").write_text(
            json.dumps({
                "name": "fake",
                "command": ["python3", "fake_adapter.py"],
                "mode": "in_process",
                "test_only": True,
                "description": "fake",
                "default_config": {},
            }),
            encoding="utf-8",
        )

        ds_dir = tmp / "bench" / "datasets" / "ds"
        ds_dir.mkdir(parents=True)
        (ds_dir / "corpus.jsonl").write_text(
            "\n".join(json.dumps({"_id": d, "title": d, "text": d}) for d in docs) + "\n", encoding="utf-8"
        )
        (ds_dir / "queries.jsonl").write_text(
            "\n".join(json.dumps({"_id": q, "text": q}) for q in queries) + "\n", encoding="utf-8"
        )
        (ds_dir / "qrels.tsv").write_text(
            "query-id\tcorpus-id\tscore\n" + "\n".join(f"{q}\t{d}\t{s}" for q, d, s in qrels) + "\n",
            encoding="utf-8",
        )
        (ds_dir / "dataset.json").write_text(
            json.dumps({
                "name": "ds",
                "version": "1",
                "docs": len(docs),
                "queries": len(queries),
                "sha256": {
                    "corpus.jsonl": sha256_file(ds_dir / "corpus.jsonl"),
                    "queries.jsonl": sha256_file(ds_dir / "queries.jsonl"),
                    "qrels.tsv": sha256_file(ds_dir / "qrels.tsv"),
                },
            }),
            encoding="utf-8",
        )
        (tmp / "bench" / "results").mkdir(parents=True)

        fake_hw = tmp / "hw.json"
        fake_hw.write_text(json.dumps({
            "schema": "kr-hw-manifest/1",
            "profile": "KR-HW-1",
            "frequency": {"turbo_enabled": False, "governor_by_cpu": {"cpu0": "performance"}},
            "bench_ready": {"ready": True, "checks": []},
        }), encoding="utf-8")

        self._old_env = os.environ.copy()
        self.addCleanup(lambda: (os.environ.clear(), os.environ.update(self._old_env)))
        os.environ["KR_BENCH_TESTING"] = "1"
        os.environ["KR_BENCH_FAKE_MANIFEST"] = str(fake_hw)
        os.environ["FAKE_ADAPTER_MODE"] = mode
        return tmp, {}

    def test_b1_extra_json_after_hello_must_error(self) -> None:
        tmp, _ = self._setup_repo(docs=["d1"], queries=["q1"], qrels=[("q1", "d1", 1)], mode="extra_json_after_hello")
        _dir, res = run_benchmark("fake", "ds", k=3, allow_not_ready=True, repo_root=tmp)
        self.assertEqual(res["status"], "error")

    def test_b2_qrels_unknown_query_rejected_before_adapter(self) -> None:
        tmp, _ = self._setup_repo(docs=["d1", "d2"], queries=["q1"], qrels=[("q1", "d1", 1), ("q_ghost", "d2", 1)], mode="ok")
        with self.assertRaises(PreflightError):
            run_benchmark("fake", "ds", k=3, allow_not_ready=True, repo_root=tmp)

    def test_b3_k_plus_10_and_dup_docid_must_error(self) -> None:
        tmp1, _ = self._setup_repo(docs=["d1", "d2", "d3"], queries=["q1"], qrels=[("q1", "d1", 1)], mode="k_plus_10")
        _d1, res1 = run_benchmark("fake", "ds", k=3, allow_not_ready=True, repo_root=tmp1)
        self.assertEqual(res1["status"], "error")

        tmp2, _ = self._setup_repo(docs=["d1", "d2"], queries=["q1"], qrels=[("q1", "d1", 1)], mode="dup_docid")
        _d2, res2 = run_benchmark("fake", "ds", k=3, allow_not_ready=True, repo_root=tmp2)
        self.assertEqual(res2["status"], "error")

    def test_b4_staged_corpus_mutation_detected(self) -> None:
        tmp, _ = self._setup_repo(docs=["d1", "d2"], queries=["q1"], qrels=[("q1", "d1", 1)], mode="mutate_staged_corpus")
        _dir, res = run_benchmark("fake", "ds", k=3, allow_not_ready=True, repo_root=tmp)
        self.assertEqual(res["status"], "error")

    def test_m1_qrels_hidden_from_normal_adapter(self) -> None:
        tmp, _ = self._setup_repo(docs=["d1"], queries=["q1"], qrels=[("q1", "d1", 1)], mode="ok")
        rec = tmp / "rec.json"
        os.environ["FAKE_RECORD_FILE"] = str(rec)
        _dir, res = run_benchmark("fake", "ds", k=3, allow_not_ready=True, repo_root=tmp)
        self.assertEqual(res["status"], "ok")
        recorded = json.loads(rec.read_text(encoding="utf-8"))
        self.assertNotIn("qrels.tsv", recorded["data_files"])
        self.assertNotIn("qrels_path", recorded["config"])
        self.assertNotIn("ground_truth_path", recorded["config"])


if __name__ == "__main__":
    unittest.main()
