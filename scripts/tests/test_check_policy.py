"""scripts/ci/check-policy.sh 单元测试（覆盖 R1-R7 全部规则与 M1/m2/m3/m4 边界条件）。"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

POLICY_SCRIPT = Path(__file__).resolve().parents[1] / "ci" / "check-policy.sh"
DUMMY_SHA = "a" * 40


class TestCheckPolicy(unittest.TestCase):
    def _make_clean_repo(self) -> Path:
        tmp = Path(tempfile.mkdtemp(prefix="kr-policy-test-"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))

        subprocess.run(["git", "init", "-b", "main"], cwd=tmp, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp, check=True, capture_output=True)

        (tmp / "scripts" / "ci").mkdir(parents=True)
        shutil.copy2(POLICY_SCRIPT, tmp / "scripts" / "ci" / "check-policy.sh")

        (tmp / "docs" / "decisions").mkdir(parents=True)
        for rel in (
            "LICENSE",
            "NOTICE",
            "README.md",
            "AGENTS.md",
            "PLAN.md",
            "SPEC.md",
            "docs/decisions/0001-dependency-policy.md",
        ):
            (tmp / rel).write_text("ok\n", encoding="utf-8")

        (tmp / "Cargo.toml").write_text('[workspace]\nmembers = ["crates/kr-engine"]\n', encoding="utf-8")
        (tmp / "Cargo.lock").write_text(
            'version = 3\n[[package]]\nname = "kr-engine"\nversion = "0.0.0"\n', encoding="utf-8"
        )

        (tmp / "crates" / "kr-engine" / "src").mkdir(parents=True)
        (tmp / "crates" / "kr-engine" / "Cargo.toml").write_text(
            '[package]\nname = "kr-engine"\nversion = "0.0.0"\nedition = "2021"\n', encoding="utf-8"
        )
        (tmp / "crates" / "kr-engine" / "src" / "lib.rs").write_text(
            "#![forbid(unsafe_code)]\npub fn ok() {}\n", encoding="utf-8"
        )

        (tmp / ".github" / "workflows").mkdir(parents=True)
        (tmp / ".github" / "workflows" / "ci.yml").write_text(
            "name: CI\npermissions:\n  contents: read\njobs:\n  test:\n    runs-on: ubuntu-latest\n    steps:\n"
            f"      - uses: actions/checkout@{DUMMY_SHA} # v7.0.1\n",
            encoding="utf-8",
        )

        subprocess.run(["git", "add", "-A"], cwd=tmp, check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=tmp, check=True, capture_output=True)
        return tmp

    def _run_policy(self, repo: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", "scripts/ci/check-policy.sh"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_clean_repo_passes(self) -> None:
        repo = self._make_clean_repo()
        res = self._run_policy(repo)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

    def test_r1_registry_dependency_fails(self) -> None:
        repo = self._make_clean_repo()
        (repo / "crates" / "kr-engine" / "Cargo.toml").write_text(
            '[package]\nname = "kr-engine"\nversion = "0.0.0"\n[dependencies]\nserde = "1"\n',
            encoding="utf-8",
        )
        res = self._run_policy(repo)
        self.assertEqual(res.returncode, 1)
        self.assertIn("FAIL  R1", res.stdout)

    def test_r1_bench_harness_dep_fails(self) -> None:
        repo = self._make_clean_repo()
        (repo / "bench" / "harness").mkdir(parents=True)
        (repo / "bench" / "harness" / "Cargo.toml").write_text(
            '[package]\nname = "harness"\nversion = "0.0.0"\n[dependencies]\nserde = "1"\n',
            encoding="utf-8",
        )
        subprocess.run(["git", "add", "bench/harness/Cargo.toml"], cwd=repo, check=True, capture_output=True)
        res = self._run_policy(repo)
        self.assertEqual(res.returncode, 1)
        self.assertIn("FAIL  R1", res.stdout)

    def test_r2_cargo_lock_source_fails(self) -> None:
        repo = self._make_clean_repo()
        (repo / "Cargo.lock").write_text(
            'version = 3\n[[package]]\nname = "serde"\nsource = "registry+https://github.com/rust-lang/crates.io-index"\n',
            encoding="utf-8",
        )
        res = self._run_policy(repo)
        self.assertEqual(res.returncode, 1)
        self.assertIn("FAIL  R2", res.stdout)

    def test_r3_unsafe_in_forbidden_crate_fails(self) -> None:
        repo = self._make_clean_repo()
        (repo / "crates" / "kr-engine" / "src" / "lib.rs").write_text(
            "pub fn bad() { unsafe {} }\n", encoding="utf-8"
        )
        res = self._run_policy(repo)
        self.assertEqual(res.returncode, 1)
        self.assertIn("FAIL  R3", res.stdout)

    def test_r3_bench_harness_unsafe_fails(self) -> None:
        repo = self._make_clean_repo()
        (repo / "bench" / "harness" / "src").mkdir(parents=True)
        (repo / "bench" / "harness" / "src" / "lib.rs").write_text(
            "pub fn bad() { unsafe {} }\n", encoding="utf-8"
        )
        subprocess.run(["git", "add", "bench/harness/src/lib.rs"], cwd=repo, check=True, capture_output=True)
        res = self._run_policy(repo)
        self.assertEqual(res.returncode, 1)
        self.assertIn("FAIL  R3", res.stdout)

    def test_r3_prose_in_doc_comment_passes(self) -> None:
        repo = self._make_clean_repo()
        (repo / "crates" / "kr-engine" / "src" / "lib.rs").write_text(
            '#![forbid(unsafe_code)]\n/// no unsafe code here\n/* also no unsafe here */\npub fn ok() { let _ = "unsafe"; }\n',
            encoding="utf-8",
        )
        res = self._run_policy(repo)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

    def test_r3_allowed_crate_with_safety_comment_passes(self) -> None:
        repo = self._make_clean_repo()
        (repo / "crates" / "kr-kernels" / "src").mkdir(parents=True)
        (repo / "crates" / "kr-kernels" / "src" / "lib.rs").write_text(
            "pub fn ok() {\n    // SAFETY: trivial empty block\n    unsafe {}\n}\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "add", "crates/kr-kernels/src/lib.rs"], cwd=repo, check=True, capture_output=True)
        res = self._run_policy(repo)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

    def test_r3_allowed_crate_without_safety_comment_fails(self) -> None:
        repo = self._make_clean_repo()
        (repo / "crates" / "kr-kernels" / "src").mkdir(parents=True)
        (repo / "crates" / "kr-kernels" / "src" / "lib.rs").write_text(
            "pub fn bad() {\n    unsafe {}\n}\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "add", "crates/kr-kernels/src/lib.rs"], cwd=repo, check=True, capture_output=True)
        res = self._run_policy(repo)
        self.assertEqual(res.returncode, 1)
        self.assertIn("FAIL  R3", res.stdout)

    def test_r4_binary_extension_fails(self) -> None:
        repo = self._make_clean_repo()
        (repo / "artifact.krseg").write_bytes(b"KRSEG")
        subprocess.run(["git", "add", "artifact.krseg"], cwd=repo, check=True, capture_output=True)
        res = self._run_policy(repo)
        self.assertEqual(res.returncode, 1)
        self.assertIn("FAIL  R4", res.stdout)

    def test_r4_over_1mib_file_fails(self) -> None:
        repo = self._make_clean_repo()
        (repo / "big.dat").write_bytes(b"x" * (1536 * 1024))
        subprocess.run(["git", "add", "big.dat"], cwd=repo, check=True, capture_output=True)
        res = self._run_policy(repo)
        self.assertEqual(res.returncode, 1)
        self.assertIn("FAIL  R4", res.stdout)

    def test_r5_secret_pattern_fails(self) -> None:
        repo = self._make_clean_repo()
        token = "ghp" + "_" + "A1b2C3d4E5f6G7h8I9j0K1l2"
        (repo / "leak.txt").write_text(f"token={token}\n", encoding="utf-8")
        subprocess.run(["git", "add", "leak.txt"], cwd=repo, check=True, capture_output=True)
        res = self._run_policy(repo)
        self.assertEqual(res.returncode, 1)
        self.assertIn("FAIL  R5", res.stdout)

    def test_r6_missing_required_file_fails(self) -> None:
        repo = self._make_clean_repo()
        (repo / "NOTICE").unlink()
        res = self._run_policy(repo)
        self.assertEqual(res.returncode, 1)
        self.assertIn("FAIL  R6", res.stdout)

    def test_r7_unpinned_action_fails(self) -> None:
        repo = self._make_clean_repo()
        (repo / ".github" / "workflows" / "ci.yml").write_text(
            "name: CI\npermissions:\n  contents: read\njobs:\n  test:\n    runs-on: ubuntu-latest\n    steps:\n"
            "      - uses: actions/checkout@v4\n",
            encoding="utf-8",
        )
        res = self._run_policy(repo)
        self.assertEqual(res.returncode, 1)
        self.assertIn("FAIL  R7", res.stdout)

    def test_r7_job_level_write_all_fails(self) -> None:
        repo = self._make_clean_repo()
        (repo / ".github" / "workflows" / "ci.yml").write_text(
            "name: CI\npermissions:\n  contents: read\njobs:\n  test:\n    permissions: write-all\n    runs-on: ubuntu-latest\n    steps:\n"
            f"      - uses: actions/checkout@{DUMMY_SHA} # v7.0.1\n",
            encoding="utf-8",
        )
        res = self._run_policy(repo)
        self.assertEqual(res.returncode, 1)
        self.assertIn("FAIL  R7", res.stdout)

    def test_r7_job_level_contents_write_fails(self) -> None:
        repo = self._make_clean_repo()
        (repo / ".github" / "workflows" / "ci.yml").write_text(
            "name: CI\npermissions:\n  contents: read\njobs:\n  test:\n    permissions:\n      contents: write\n    runs-on: ubuntu-latest\n    steps:\n"
            f"      - uses: actions/checkout@{DUMMY_SHA} # v7.0.1\n",
            encoding="utf-8",
        )
        res = self._run_policy(repo)
        self.assertEqual(res.returncode, 1)
        self.assertIn("FAIL  R7", res.stdout)

    def test_r7_job_level_read_only_passes(self) -> None:
        repo = self._make_clean_repo()
        (repo / ".github" / "workflows" / "ci.yml").write_text(
            "name: CI\npermissions:\n  contents: read\njobs:\n  test:\n    permissions:\n      contents: read\n      issues: none\n    runs-on: ubuntu-latest\n    steps:\n"
            f"      - uses: actions/checkout@{DUMMY_SHA} # v7.0.1\n",
            encoding="utf-8",
        )
        res = self._run_policy(repo)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

    def test_r7_job_level_empty_permissions_passes(self) -> None:
        repo = self._make_clean_repo()
        (repo / ".github" / "workflows" / "ci.yml").write_text(
            "name: CI\npermissions:\n  contents: read\njobs:\n  test:\n    permissions: {}\n    runs-on: ubuntu-latest\n    steps:\n"
            f"      - uses: actions/checkout@{DUMMY_SHA} # v7.0.1\n",
            encoding="utf-8",
        )
        res = self._run_policy(repo)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

    def test_r7_top_level_empty_permissions_fails(self) -> None:
        repo = self._make_clean_repo()
        (repo / ".github" / "workflows" / "ci.yml").write_text(
            "name: CI\npermissions: {}\njobs:\n  test:\n    runs-on: ubuntu-latest\n    steps:\n"
            f"      - uses: actions/checkout@{DUMMY_SHA} # v7.0.1\n",
            encoding="utf-8",
        )
        res = self._run_policy(repo)
        self.assertEqual(res.returncode, 1)
        self.assertIn("FAIL  R7", res.stdout)

    def test_r7_banned_patterns_fail(self) -> None:
        for pat in ("pull_request_target:", "workflow_run:", "runs-on: self-hosted", "token: ${{ secrets.MY_KEY }}"):
            with self.subTest(pat=pat):
                repo = self._make_clean_repo()
                (repo / ".github" / "workflows" / "ci.yml").write_text(
                    f"name: CI\n# test\non:\n  {pat}\npermissions:\n  contents: read\njobs:\n  test:\n    runs-on: ubuntu-latest\n    steps:\n"
                    f"      - uses: actions/checkout@{DUMMY_SHA} # v7.0.1\n",
                    encoding="utf-8",
                )
                res = self._run_policy(repo)
                self.assertEqual(res.returncode, 1)
                self.assertIn("FAIL  R7", res.stdout)

    def test_r8_third_party_import_fails(self) -> None:
        repo = self._make_clean_repo()
        (repo / "bench" / "harness" / "kr_bench").mkdir(parents=True)
        (repo / "bench" / "harness" / "kr_bench" / "bad.py").write_text(
            "import numpy as np\n", encoding="utf-8"
        )
        subprocess.run(
            ["git", "add", "bench/harness/kr_bench/bad.py"],
            cwd=repo,
            check=True,
            capture_output=True,
        )
        res = self._run_policy(repo)
        self.assertEqual(res.returncode, 1)
        self.assertIn("FAIL  R8", res.stdout)

    def test_r8_dynamic_imports_and_eval_fail(self) -> None:
        cases = [
            "x = __import__('numpy')\n",
            "x = __import__\nx('numpy')\n",
            "import importlib\nx = importlib.import_module('numpy')\n",
            "from importlib import import_module\nx = import_module('numpy')\n",
            "import builtins\n",
            "exec('import numpy')\n",
            "eval('1+1')\n",
            "compile('1+1', '<x>', 'eval')\n",
            "getattr(object(), '__import__')\n",
            'x = __builtins__["__import__"]\n',
            "x = __builtins__.__import__\n",
            'b = __builtins__; b["__import__"]("os")\n',
            "import builtins as bi\n",
            "from builtins import __import__ as imp\n",
            "builtins.__import__('os')\n",
            "b = builtins\n",
        ]
        for snippet in cases:
            with self.subTest(snippet=snippet.strip()):
                repo = self._make_clean_repo()
                (repo / "bench" / "harness" / "kr_bench").mkdir(parents=True)
                (repo / "bench" / "harness" / "kr_bench" / "dyn.py").write_text(snippet, encoding="utf-8")
                subprocess.run(
                    ["git", "add", "bench/harness/kr_bench/dyn.py"],
                    cwd=repo,
                    check=True,
                    capture_output=True,
                )
                res = self._run_policy(repo)
                self.assertEqual(res.returncode, 1)
                self.assertIn("FAIL  R8", res.stdout)

    def test_r9_hashed_lockfile_passes(self) -> None:
        repo = self._make_clean_repo()
        (repo / "bench" / "baselines").mkdir(parents=True)
        h = "a" * 64
        (repo / "bench" / "baselines" / "requirements.lock").write_text(
            f"# comment\nnumpy==2.5.5 \\\n    --hash=sha256:{h}\n",
            encoding="utf-8",
        )
        subprocess.run(
            ["git", "add", "bench/baselines/requirements.lock"],
            cwd=repo,
            check=True,
            capture_output=True,
        )
        res = self._run_policy(repo)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("PASS  R9", res.stdout)

    def test_r9_unhashed_lockfile_fails(self) -> None:
        repo = self._make_clean_repo()
        (repo / "bench" / "baselines").mkdir(parents=True)
        (repo / "bench" / "baselines" / "requirements.lock").write_text(
            "numpy==2.5.5\n",
            encoding="utf-8",
        )
        subprocess.run(
            ["git", "add", "bench/baselines/requirements.lock"],
            cwd=repo,
            check=True,
            capture_output=True,
        )
        res = self._run_policy(repo)
        self.assertEqual(res.returncode, 1)
        self.assertIn("FAIL  R9", res.stdout)


if __name__ == "__main__":
    unittest.main()
