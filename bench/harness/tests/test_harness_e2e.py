"""基于 fake_adapter.py 的完整端到端协议、数据集、资源与报告单元测试。"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from kr_bench.dataset import sha256_file
from kr_bench.registry import discover_systems, find_repo_root
from kr_bench.report import format_markdown_report

FAKE_ADAPTER = Path(__file__).resolve().parent / "fake_adapter.py"
HARNESS_DIR = str(Path(__file__).resolve().parents[1])


class TestHarnessE2E(unittest.TestCase):
    def _setup_repo(
        self,
        *,
        docs: list[str] | None = None,
        queries: list[str] | None = None,
        qrels: list[tuple[str, str, int]] | None = None,
        sys_name: str = "fake",
        reg_mode: str = "in_process",
        test_only: bool = True,
        needs_ground_truth: bool = False,
        fake_mode: str = "ok",
    ) -> tuple[Path, dict[str, str]]:
        root = find_repo_root()
        tmp = Path(tempfile.mkdtemp(prefix="kr-e2e-"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))

        (tmp / "SPEC.md").write_text("# spec\n", encoding="utf-8")
        (tmp / "scripts").mkdir()
        shutil.copy2(root / "scripts" / "hwcapture.py", tmp / "scripts" / "hwcapture.py")

        sys_dir = tmp / "bench" / "baselines" / sys_name
        sys_dir.mkdir(parents=True)
        shutil.copy2(FAKE_ADAPTER, sys_dir / "fake_adapter.py")
        (sys_dir / "adapter.json").write_text(
            json.dumps({
                "name": sys_name,
                "command": ["python3", "fake_adapter.py"],
                "mode": reg_mode,
                "test_only": test_only,
                "needs_ground_truth": needs_ground_truth,
                "description": "e2e fake",
                "default_config": {},
            }),
            encoding="utf-8",
        )

        docs = docs if docs is not None else ["d1", "d2", "d3"]
        queries = queries if queries is not None else ["q1", "q2"]
        qrels = qrels if qrels is not None else [("q1", "d1", 2), ("q2", "d2", 1)]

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
        self._refresh_ds_manifest(ds_dir, len(docs), len(queries))
        (tmp / "bench" / "results").mkdir(parents=True)

        fake_hw = tmp / "hw.json"
        fake_hw.write_text(json.dumps({
            "schema": "kr-hw-manifest/1",
            "profile": "KR-HW-1",
            "frequency": {"turbo_enabled": False, "governor_by_cpu": {"cpu0": "performance"}},
            "bench_ready": {"ready": True, "checks": []},
        }), encoding="utf-8")

        env = os.environ.copy()
        env["PYTHONPATH"] = HARNESS_DIR
        env["KR_BENCH_TESTING"] = "1"
        env["KR_BENCH_FAKE_MANIFEST"] = str(fake_hw)
        env["FAKE_ADAPTER_MODE"] = fake_mode
        env["FAKE_ADAPTER_NAME"] = sys_name
        env["FAKE_ADAPTER_REG_MODE"] = reg_mode
        return tmp, env

    def _refresh_ds_manifest(self, ds_dir: Path, n_docs: int, n_queries: int) -> None:
        (ds_dir / "dataset.json").write_text(
            json.dumps({
                "name": "ds",
                "version": "1",
                "docs": n_docs,
                "queries": n_queries,
                "sha256": {
                    "corpus.jsonl": sha256_file(ds_dir / "corpus.jsonl"),
                    "queries.jsonl": sha256_file(ds_dir / "queries.jsonl"),
                    "qrels.tsv": sha256_file(ds_dir / "qrels.tsv"),
                },
            }),
            encoding="utf-8",
        )

    def _run_cli(self, repo: Path, env: dict[str, str], *extra_args: str) -> tuple[subprocess.CompletedProcess[str], dict | None]:
        proc = subprocess.run(
            [sys.executable, "-m", "kr_bench", "run", "--system", "fake", "--dataset", "ds", "--k", "3", *extra_args],
            cwd=repo,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        res_dirs = [p for p in (repo / "bench" / "results").iterdir() if p.is_dir()]
        res_json = json.loads((res_dirs[0] / "result.json").read_text(encoding="utf-8")) if res_dirs else None
        return proc, res_json

    def test_protocol_and_trec_error_modes(self) -> None:
        cases = [
            ("extra_json_after_hello", "unexpected extra stdout"),
            ("id_mismatch", "id mismatch"),
            ("missing_id", "id mismatch"),
            ("k_plus_10", "exceeds k=3"),
            ("dup_docid", "duplicate document id"),
            ("rank_start_2", "expected rank 1"),
            ("rank_gap", "expected rank 2"),
            ("unknown_qid", "unknown query id"),
            ("unknown_docid", "unknown document id"),
            ("malformed_trec", "6 single-space/tab"),
            ("non_finite_score", "non-finite score"),
            ("scores_increasing", "increased with rank"),
            ("non_contiguous_qblocks", "non-contiguous query block"),
            ("mutate_staged_corpus", "dataset modified during run"),
            ("nonzero_exit_after_shutdown", "non-zero code 3"),
            ("zero_latency", "0 ns latency"),
            ("wrong_lat_len", "count mismatch"),
            ("wrong_protocol", "protocol mismatch"),
            ("missing_hello_fields", "hello"),
            ("hello_name_mismatch", "hello name"),
            ("docs_mismatch", "docs mismatch"),
        ]
        for mode, expected in cases:
            with self.subTest(mode=mode):
                repo, env = self._setup_repo(fake_mode=mode)
                proc, res = self._run_cli(repo, env)
                self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
                self.assertIsNotNone(res)
                assert res is not None
                self.assertEqual(res["status"], "error")
                self.assertIsNone(res["metrics"])
                self.assertIn(expected, res["error"])

    def test_dataset_errors_exit_2_without_starting_adapter(self) -> None:
        def make_bad(mutator):
            repo, env = self._setup_repo()
            rec = repo / "adapter_started.json"
            env["FAKE_RECORD_FILE"] = str(rec)
            mutator(repo / "bench" / "datasets" / "ds")
            proc, res = self._run_cli(repo, env)
            self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
            self.assertIsNone(res)
            self.assertFalse(rec.exists())

        # qrels 未知 query
        make_bad(lambda d: ((d / "qrels.tsv").write_text("query-id\tcorpus-id\tscore\nq_ghost\td1\t1\n", encoding="utf-8"), self._refresh_ds_manifest(d, 3, 2)))
        # qrels 未知 doc
        make_bad(lambda d: ((d / "qrels.tsv").write_text("query-id\tcorpus-id\tscore\nq1\td_ghost\t1\n", encoding="utf-8"), self._refresh_ds_manifest(d, 3, 2)))
        # 重复 corpus id
        make_bad(lambda d: ((d / "corpus.jsonl").write_text('{"_id":"d1","title":"","text":""}\n{"_id":"d1","title":"","text":""}\n{"_id":"d2","title":"","text":""}\n', encoding="utf-8"), self._refresh_ds_manifest(d, 3, 2)))
        # 含空白字符的 id
        make_bad(lambda d: ((d / "corpus.jsonl").write_text('{"_id":"d 1","title":"","text":""}\n{"_id":"d2","title":"","text":""}\n{"_id":"d3","title":"","text":""}\n', encoding="utf-8"), self._refresh_ds_manifest(d, 3, 2)))
        # 非法 UTF-8
        make_bad(lambda d: ((d / "corpus.jsonl").write_bytes(b'\xff\xfe\xfd\n'), self._refresh_ds_manifest(d, 1, 2)))

    def test_staging_hides_qrels_and_ground_truth_requires_both_flags(self) -> None:
        # 普通适配器看不到 qrels.tsv 与 qrels_path
        repo, env = self._setup_repo(needs_ground_truth=False)
        rec = repo / "rec.json"
        env["FAKE_RECORD_FILE"] = str(rec)
        proc, res = self._run_cli(repo, env)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        assert res is not None
        self.assertFalse(res["system"]["ground_truth_exposed"])
        self.assertTrue(res["dataset"]["verified_after_run"])
        info = json.loads(rec.read_text(encoding="utf-8"))
        self.assertEqual(info["data_files"], ["corpus.jsonl", "queries.jsonl"])
        self.assertNotIn("qrels_path", info["config"])
        self.assertNotIn("ground_truth_path", info["config"])

        # needs_ground_truth + test_only -> 仅传入 ground_truth_path 且记录 ground_truth_exposed=true
        repo2, env2 = self._setup_repo(needs_ground_truth=True, test_only=True)
        rec2 = repo2 / "rec2.json"
        env2["FAKE_RECORD_FILE"] = str(rec2)
        proc2, res2 = self._run_cli(repo2, env2)
        self.assertEqual(proc2.returncode, 0, proc2.stderr)
        assert res2 is not None
        self.assertTrue(res2["system"]["ground_truth_exposed"])
        info2 = json.loads(rec2.read_text(encoding="utf-8"))
        self.assertIn("ground_truth_path", info2["config"])

        # needs_ground_truth=true 且 test_only=false 被注册表拒绝
        repo3, _ = self._setup_repo(needs_ground_truth=True, test_only=False)
        with self.assertRaises(ValueError):
            discover_systems(repo3)

    @unittest.skipIf(sys.platform != "linux", "requires Linux /proc process tree and VmHWM")
    def test_timeout_kills_process_group_and_child_and_rss_sampling(self) -> None:
        # 超时强杀子进程组且无残留进程
        repo, env = self._setup_repo(fake_mode="spawn_child_timeout")
        pid_file = repo / "child.pid"
        env["FAKE_CHILD_PID_FILE"] = str(pid_file)
        proc, res = self._run_cli(repo, env, "--timeout", "build=0.4")
        self.assertEqual(proc.returncode, 1)
        assert res is not None
        self.assertEqual(res["status"], "error")
        self.assertIn("timeout", res["error"])
        child_pid = int(pid_file.read_text(encoding="utf-8").strip())
        self.assertFalse(Path(f"/proc/{child_pid}").exists(), f"surviving child pid {child_pid}")

        # 50 MB 进程树内存分配被 20ms 采样器捕获
        repo2, env2 = self._setup_repo(fake_mode="alloc_50mb")
        proc2, res2 = self._run_cli(repo2, env2)
        self.assertEqual(proc2.returncode, 0, proc2.stderr)
        assert res2 is not None
        self.assertGreaterEqual(res2["build"]["peak_rss_kib"], 40000)

    def test_preflight_unknown_system_exits_2_no_dir_and_fake_manifest_guard(self) -> None:
        repo, env = self._setup_repo()
        proc = subprocess.run(
            [sys.executable, "-m", "kr_bench", "run", "--system", "no-such-sys", "--dataset", "ds"],
            cwd=repo,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertEqual([p for p in (repo / "bench" / "results").iterdir() if p.is_dir()], [])

        # 未设置 KR_BENCH_TESTING=1 时忽略 KR_BENCH_FAKE_MANIFEST
        env_no_test = env.copy()
        env_no_test.pop("KR_BENCH_TESTING", None)
        env_no_test["KR_BENCH_FAKE_MANIFEST"] = "/nonexistent/fake.json"
        # 会尝试调用真实 hwcapture.py 而非读取 /nonexistent/fake.json
        proc2, res2 = self._run_cli(repo, env_no_test, "--allow-not-ready")
        self.assertEqual(proc2.returncode, 0, proc2.stderr)
        assert res2 is not None
        self.assertEqual(res2["hardware"]["source"], "measured")

    def test_trailing_same_qblock_and_zero_results_and_report_separation(self) -> None:
        repo1, env1 = self._setup_repo(queries=["q1"], qrels=[("q1", "d1", 1)], fake_mode="trailing_same_qblock")
        proc1, res1 = self._run_cli(repo1, env1)
        self.assertEqual(proc1.returncode, 0, proc1.stderr)
        assert res1 is not None
        self.assertEqual(res1["metrics"]["quality"]["queries_without_results"], 0)

        repo2, env2 = self._setup_repo(queries=["q1", "q2"], qrels=[("q1", "d1", 1), ("q2", "d1", 1)], fake_mode="zero_results_first_q")
        proc2, res2 = self._run_cli(repo2, env2)
        self.assertEqual(proc2.returncode, 0, proc2.stderr)
        assert res2 is not None
        self.assertEqual(res2["metrics"]["quality"]["queries_without_results"], 1)

        # report 分离 in_process / service 与 test_only
        repo_s, env_s = self._setup_repo(reg_mode="service", test_only=False)
        proc_s, _ = self._run_cli(repo_s, env_s)
        self.assertEqual(proc_s.returncode, 0, proc_s.stderr)

        rdir1 = next(p for p in (repo1 / "bench" / "results").iterdir() if p.is_dir())
        rdir_s = next(p for p in (repo_s / "bench" / "results").iterdir() if p.is_dir())
        md = format_markdown_report([rdir1, rdir_s])
        self.assertIn("### in_process (test_only)", md)
        self.assertIn("### service\n", md)
        self.assertIn("FAKE HW", md)


if __name__ == "__main__":
    unittest.main()
