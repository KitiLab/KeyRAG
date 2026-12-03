"""协议故障隔离、注册表发现与数据集校验和单元测试。"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from kr_bench.dataset import load_and_verify_dataset
from kr_bench.registry import discover_systems, find_repo_root
from kr_bench.runner import run_benchmark
from kr_bench.toy_dataset import ensure_toy_dataset

FAULTY_DIR = Path(__file__).resolve().parent / "faulty_adapters"


class TestProtocolAndRegistry(unittest.TestCase):
    def _make_temp_repo_with_faulty_adapter(self, adapter_name: str, script_name: str) -> Path:
        root = find_repo_root()
        tmp = Path(tempfile.mkdtemp(prefix="kr-harness-test-"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))

        # 构造最小隔离工作区，避免污染真实仓库 bench/results/
        (tmp / "SPEC.md").write_text("# spec\n", encoding="utf-8")
        (tmp / "scripts").mkdir()
        shutil.copy2(root / "scripts" / "hwcapture.py", tmp / "scripts" / "hwcapture.py")
        (tmp / "bench" / "baselines" / adapter_name).mkdir(parents=True)
        shutil.copy2(FAULTY_DIR / script_name, tmp / "bench" / "baselines" / adapter_name / script_name)
        (tmp / "bench" / "baselines" / adapter_name / "adapter.json").write_text(
            json.dumps(
                {
                    "name": adapter_name,
                    "command": ["python3", script_name],
                    "mode": "in_process",
                    "test_only": True,
                    "description": "faulty test adapter",
                    "default_config": {},
                }
            ),
            encoding="utf-8",
        )
        (tmp / "bench" / "datasets" / "toy").mkdir(parents=True)
        ensure_toy_dataset(tmp / "bench" / "datasets" / "toy", seed=42)
        (tmp / "bench" / "results").mkdir(parents=True)

        fake_manifest = tmp / "fake_hw.json"
        fake_manifest.write_text(
            json.dumps(
                {
                    "schema": "kr-hw-manifest/1",
                    "profile": "KR-HW-1",
                    "frequency": {"turbo_enabled": False, "governor_by_cpu": {"cpu0": "performance"}},
                    "bench_ready": {"ready": True, "checks": []},
                }
            ),
            encoding="utf-8",
        )
        self._fake_manifest = fake_manifest
        return tmp

    def test_discover_systems_finds_three_dummies(self) -> None:
        systems = discover_systems(find_repo_root())
        for name in ("dummy-oracle", "dummy-random", "dummy-bm25"):
            self.assertIn(name, systems)

    def test_dataset_checksum_mismatch_fails(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="kr-ds-test-"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        ensure_toy_dataset(tmp, seed=99)
        (tmp / "corpus.jsonl").write_text('{"_id":"tampered","title":"","text":""}\n', encoding="utf-8")
        with self.assertRaises(ValueError):
            load_and_verify_dataset(tmp)

    def test_faulty_adapters_return_error_result_and_exit_1(self) -> None:
        cases = [
            ("faulty-crash", "crash_build.py", "exit code 42"),
            ("faulty-hang", "hang_build.py", "timeout"),
            ("faulty-garbage", "garbage_stdout.py", "non-JSON"),
        ]
        harness_dir = str(Path(__file__).resolve().parents[1])
        for name, script, expected_substr in cases:
            with self.subTest(adapter=name):
                tmp_repo = self._make_temp_repo_with_faulty_adapter(name, script)
                env = os.environ.copy()
                env["KR_BENCH_TESTING"] = "1"
                env["KR_BENCH_FAKE_MANIFEST"] = str(self._fake_manifest)
                env["PYTHONPATH"] = harness_dir

                if name == "faulty-hang":
                    run_dir, res = run_benchmark(
                        name,
                        "toy",
                        timeouts={"build": 0.4},
                        allow_not_ready=True,
                        repo_root=tmp_repo,
                    )
                    self.assertEqual(res["status"], "error")
                    self.assertIn(expected_substr, res["error"])
                    self.assertTrue((run_dir / "result.json").is_file())
                else:
                    proc = subprocess.run(
                        [sys.executable, "-m", "kr_bench", "run", "--system", name, "--dataset", "toy"],
                        cwd=tmp_repo,
                        env=env,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
                    self.assertIn(expected_substr, proc.stderr)

    def test_nonfinite_adapter_response_returns_error(self) -> None:
        tmp_repo = self._make_temp_repo_with_faulty_adapter("faulty-nan", "nonfinite_response.py")
        os.environ["KR_BENCH_TESTING"] = "1"
        os.environ["KR_BENCH_FAKE_MANIFEST"] = str(self._fake_manifest)
        try:
            run_dir, res = run_benchmark(
                "faulty-nan",
                "toy",
                allow_not_ready=True,
                repo_root=tmp_repo,
            )
            self.assertEqual(res["status"], "error")
            self.assertIn("non-finite", res["error"])
            self.assertTrue((run_dir / "result.json").is_file())
        finally:
            os.environ.pop("KR_BENCH_TESTING", None)
            os.environ.pop("KR_BENCH_FAKE_MANIFEST", None)


if __name__ == "__main__":
    unittest.main()
