"""scripts/ci/check-abi.sh 单元测试。"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ABI_SCRIPT = Path(__file__).resolve().parents[1] / "ci" / "check-abi.sh"


class TestCheckAbi(unittest.TestCase):
    def _make_repo(self) -> Path:
        tmp = Path(tempfile.mkdtemp(prefix="kr-abi-test-"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        subprocess.run(["git", "init", "-b", "main"], cwd=tmp, check=True, capture_output=True)
        (tmp / "scripts" / "ci").mkdir(parents=True)
        shutil.copy2(ABI_SCRIPT, tmp / "scripts" / "ci" / "check-abi.sh")
        (tmp / "crates" / "kr-capi" / "src").mkdir(parents=True)
        return tmp

    def _run_abi(self, repo: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", "scripts/ci/check-abi.sh"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_abi_no_header_skips(self) -> None:
        repo = self._make_repo()
        res = self._run_abi(repo)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("SKIP (dormant until Brief 110)", res.stdout)

    def test_abi_valid_header_and_matching_rust_passes(self) -> None:
        repo = self._make_repo()
        (repo / "crates" / "kr-capi" / "include").mkdir(parents=True)
        (repo / "crates" / "kr-capi" / "include" / "keyrag.h").write_text(
            "#ifndef KEYRAG_H\n#define KEYRAG_H\n"
            "#define KR_ABI_VERSION_MAJOR 0\n"
            "#define KR_ABI_VERSION_MINOR 1\n"
            "#define KR_ABI_VERSION_PATCH 0\n"
            "int kr_version(void);\n"
            "#endif\n",
            encoding="utf-8",
        )
        (repo / "crates" / "kr-capi" / "src" / "lib.rs").write_text(
            "pub const KR_ABI_VERSION_MAJOR: u32 = 0;\n"
            "pub const KR_ABI_VERSION_MINOR: u32 = 1;\n"
            "pub const KR_ABI_VERSION_PATCH: u32 = 0;\n"
            'pub extern "C" fn kr_version() -> i32 { 0 }\n',
            encoding="utf-8",
        )
        res = self._run_abi(repo)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("PASS", res.stdout)

    def test_abi_missing_function_fails(self) -> None:
        repo = self._make_repo()
        (repo / "crates" / "kr-capi" / "include").mkdir(parents=True)
        (repo / "crates" / "kr-capi" / "include" / "keyrag.h").write_text(
            "#define KR_ABI_VERSION_MAJOR 0\n"
            "#define KR_ABI_VERSION_MINOR 1\n"
            "#define KR_ABI_VERSION_PATCH 0\n"
            "int kr_version(void);\n"
            "int kr_open(void);\n",
            encoding="utf-8",
        )
        (repo / "crates" / "kr-capi" / "src" / "lib.rs").write_text(
            "pub const KR_ABI_VERSION_MAJOR: u32 = 0;\n"
            "pub const KR_ABI_VERSION_MINOR: u32 = 1;\n"
            "pub const KR_ABI_VERSION_PATCH: u32 = 0;\n"
            'pub extern "C" fn kr_version() -> i32 { 0 }\n',
            encoding="utf-8",
        )
        res = self._run_abi(repo)
        self.assertEqual(res.returncode, 1)

    def test_abi_c_syntax_error_fails(self) -> None:
        repo = self._make_repo()
        (repo / "crates" / "kr-capi" / "include").mkdir(parents=True)
        (repo / "crates" / "kr-capi" / "include" / "keyrag.h").write_text(
            "#define KR_ABI_VERSION_MAJOR 0\n"
            "#define KR_ABI_VERSION_MINOR 1\n"
            "#define KR_ABI_VERSION_PATCH 0\n"
            "int kr_version(void)  /* missing semicolon */\n",
            encoding="utf-8",
        )
        (repo / "crates" / "kr-capi" / "src" / "lib.rs").write_text(
            "pub const KR_ABI_VERSION_MAJOR: u32 = 0;\n"
            "pub const KR_ABI_VERSION_MINOR: u32 = 1;\n"
            "pub const KR_ABI_VERSION_PATCH: u32 = 0;\n"
            'pub extern "C" fn kr_version() -> i32 { 0 }\n',
            encoding="utf-8",
        )
        res = self._run_abi(repo)
        self.assertNotEqual(res.returncode, 0)

    def test_abi_version_mismatch_fails(self) -> None:
        repo = self._make_repo()
        (repo / "crates" / "kr-capi" / "include").mkdir(parents=True)
        (repo / "crates" / "kr-capi" / "include" / "keyrag.h").write_text(
            "#define KR_ABI_VERSION_MAJOR 0\n"
            "#define KR_ABI_VERSION_MINOR 2\n"
            "#define KR_ABI_VERSION_PATCH 0\n"
            "int kr_version(void);\n",
            encoding="utf-8",
        )
        (repo / "crates" / "kr-capi" / "src" / "lib.rs").write_text(
            "pub const KR_ABI_VERSION_MAJOR: u32 = 0;\n"
            "pub const KR_ABI_VERSION_MINOR: u32 = 1;\n"
            "pub const KR_ABI_VERSION_PATCH: u32 = 0;\n"
            'pub extern "C" fn kr_version() -> i32 { 0 }\n',
            encoding="utf-8",
        )
        res = self._run_abi(repo)
        self.assertEqual(res.returncode, 1)


if __name__ == "__main__":
    unittest.main()
