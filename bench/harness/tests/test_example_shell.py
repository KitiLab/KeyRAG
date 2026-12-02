"""example-shell 纯 bash 一致性适配器端到端测试。"""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path

from kr_bench.registry import find_repo_root
from kr_bench.runner import run_benchmark


class TestExampleShell(unittest.TestCase):
    def test_example_shell_end_to_end(self) -> None:
        root = find_repo_root()
        old_env = os.environ.copy()
        self.addCleanup(lambda: (os.environ.clear(), os.environ.update(old_env)))
        os.environ["KR_BENCH_TESTING"] = "1"
        os.environ["KR_BENCH_FAKE_NOT_READY"] = "1"

        run_dir, res = run_benchmark(
            "example-shell",
            "toy",
            k=10,
            warmup_passes=1,
            timed_passes=2,
            allow_not_ready=True,
            repo_root=root,
        )
        self.assertEqual(res["status"], "ok", res.get("error"))
        self.assertTrue((run_dir / "result.json").is_file())
        self.assertEqual(res["system"]["name"], "example-shell")
        self.assertEqual(res["build"]["sampler_interval_ms"], 100)


if __name__ == "__main__":
    unittest.main()
