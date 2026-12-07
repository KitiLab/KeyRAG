"""F1, F2, F3 阻塞/重大项复现测试（先在旧代码上运行以确认失败，修复后全部通过）。"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from kr_bench.dataset import sha256_file
from kr_bench.runner import PreflightError, run_benchmark

FAKE_ADAPTER = Path(__file__).resolve().parent / "fake_adapter.py"


class TestReproM1(unittest.TestCase):
    def _setup(self, mode: str, *, qrels_text: str | None = None) -> tuple[Path, Path]:
        root = Path(__file__).resolve().parents[3]
        tmp = Path(tempfile.mkdtemp(prefix="kr-repro-m1-"))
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
        (ds_dir / "corpus.jsonl").write_text('{"_id":"d1","title":"","text":"a"}\n{"_id":"d2","title":"","text":"b"}\n', encoding="utf-8")
        (ds_dir / "queries.jsonl").write_text('{"_id":"q1","text":"a"}\n{"_id":"q2","text":"b"}\n', encoding="utf-8")
        (ds_dir / "qrels.tsv").write_text(
            qrels_text if qrels_text is not None else "query-id\tcorpus-id\tscore\nq1\td1\t2\nq2\td2\t1\n",
            encoding="utf-8",
        )
        (ds_dir / "dataset.json").write_text(
            json.dumps({
                "name": "ds",
                "version": "1",
                "docs": 2,
                "queries": 2,
                "sha256": {
                    "corpus.jsonl": sha256_file(ds_dir / "corpus.jsonl"),
                    "queries.jsonl": sha256_file(ds_dir / "queries.jsonl"),
                    "qrels.tsv": sha256_file(ds_dir / "qrels.tsv"),
                },
            }),
            encoding="utf-8",
        )
        (tmp / "bench" / "results").mkdir(parents=True)
        hw = tmp / "hw.json"
        hw.write_text(json.dumps({
            "schema": "kr-hw-manifest/1",
            "profile": "KR-HW-1",
            "frequency": {"turbo_enabled": False, "governor_by_cpu": {"cpu0": "performance"}},
            "bench_ready": {"ready": True, "checks": []},
        }), encoding="utf-8")
        self._old_env = os.environ.copy()
        self.addCleanup(lambda: (os.environ.clear(), os.environ.update(self._old_env)))
        os.environ["KR_BENCH_TESTING"] = "1"
        os.environ["KR_BENCH_FAKE_MANIFEST"] = str(hw)
        os.environ["FAKE_ADAPTER_MODE"] = mode
        return tmp, ds_dir

    def test_f1_missing_qrels_header_must_exit_2_without_starting_adapter(self) -> None:
        tmp, _ = self._setup("ok", qrels_text="q1\td1\t2\nq2\td2\t1\n")
        with self.assertRaises(PreflightError):
            run_benchmark("fake", "ds", k=2, allow_not_ready=True, repo_root=tmp)

    @unittest.skipIf(sys.platform != "linux", "requires Linux /proc process tree")
    def test_f2_setsid_child_without_stdout_is_detected_and_killed(self) -> None:
        tmp, _ = self._setup("setsid_no_stdout")
        pid_f = tmp / "child.pid"
        os.environ["FAKE_CHILD_PID_FILE"] = str(pid_f)
        _dir, res = run_benchmark("fake", "ds", k=2, allow_not_ready=True, repo_root=tmp)
        cpid = int(pid_f.read_text(encoding="utf-8").strip())
        try:
            self.assertEqual(res["status"], "error")
            self.assertFalse(Path(f"/proc/{cpid}").exists())
        finally:
            try:
                os.kill(cpid, signal.SIGKILL)
            except OSError:
                pass

    def test_f3_staging_copy_preserves_master_corpus_on_mutation(self) -> None:
        tmp, ds_dir = self._setup("mutate_staged_corpus")
        master_before = sha256_file(ds_dir / "corpus.jsonl")
        _dir, res = run_benchmark("fake", "ds", k=2, allow_not_ready=True, repo_root=tmp)
        self.assertEqual(res["status"], "error")
        self.assertEqual(sha256_file(ds_dir / "corpus.jsonl"), master_before)

    @unittest.skipIf(sys.platform != "linux", "requires Linux /proc process tree")
    def test_f2_setsid_inherit_stdout_does_not_hang(self) -> None:
        tmp, _ = self._setup("setsid_inherit_stdout")
        pid_f = tmp / "child.pid"
        os.environ["FAKE_CHILD_PID_FILE"] = str(pid_f)
        _dir, res = run_benchmark("fake", "ds", k=2, allow_not_ready=True, repo_root=tmp)
        cpid = int(pid_f.read_text(encoding="utf-8").strip())
        try:
            self.assertEqual(res["status"], "error")
            self.assertFalse(Path(f"/proc/{cpid}").exists())
        finally:
            try:
                os.kill(cpid, signal.SIGKILL)
            except OSError:
                pass

    def test_f4_report_handles_invalid_result_without_crashing(self) -> None:
        from kr_bench.report import format_markdown_report
        tmp, _ = self._setup("ok")
        bad_dir = tmp / "bench" / "results" / "bad-run"
        bad_dir.mkdir(parents=True)
        (bad_dir / "result.json").write_text('{"schema":"kr-result/1","status":"ok"}\n', encoding="utf-8")
        md = format_markdown_report([bad_dir])
        self.assertIn("INVALID", md)

    def test_f5_config_ground_truth_rejected(self) -> None:
        tmp, _ = self._setup("ok")
        with self.assertRaises(PreflightError):
            run_benchmark("fake", "ds", config_override={"ground_truth_path": "/tmp/x"}, k=2, allow_not_ready=True, repo_root=tmp)

    def test_f7_post_run_verification_runs_on_error_path(self) -> None:
        tmp, _ = self._setup("k_plus_10")
        _dir, res = run_benchmark("fake", "ds", k=1, allow_not_ready=True, repo_root=tmp)
        self.assertEqual(res["status"], "error")
        self.assertTrue(res["dataset"]["verified_after_run"])


if __name__ == "__main__":
    unittest.main()
