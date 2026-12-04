"""scripts/ci/check-abi.sh 单元测试。"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ABI_SCRIPT = Path(__file__).resolve().parents[1] / "ci" / "check-abi.sh"
REPO_ROOT = Path(__file__).resolve().parents[2]

HEADER_STUB = (
    "#ifndef KEYRAG_H\n#define KEYRAG_H\n#include <stdint.h>\n"
    "#define KR_ABI_VERSION_MAJOR 0\n"
    "#define KR_ABI_VERSION_MINOR 1\n"
    "#define KR_ABI_VERSION_PATCH 0\n"
    "{decls}"
    "#endif\n"
)

RUST_STUB = (
    "pub const KR_ABI_VERSION_MAJOR: u32 = 0;\n"
    "pub const KR_ABI_VERSION_MINOR: u32 = 1;\n"
    "pub const KR_ABI_VERSION_PATCH: u32 = 0;\n"
    "{body}"
)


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

    def _write_header(self, repo: Path, decls: str) -> None:
        include = repo / "crates" / "kr-capi" / "include"
        include.mkdir(parents=True, exist_ok=True)
        (include / "keyrag.h").write_text(
            HEADER_STUB.format(decls=decls), encoding="utf-8"
        )

    def _write_rust(self, repo: Path, body: str) -> None:
        (repo / "crates" / "kr-capi" / "src" / "lib.rs").write_text(
            RUST_STUB.format(body=body), encoding="utf-8"
        )

    def test_abi_missing_header_fails(self) -> None:
        repo = self._make_repo()
        res = self._run_abi(repo)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("header is missing", res.stderr)

    def test_abi_valid_header_and_matching_rust_passes(self) -> None:
        repo = self._make_repo()
        self._write_header(repo, "int kr_version(void);\n")
        self._write_rust(repo, '#[no_mangle]\npub extern "C" fn kr_version() -> i32 { 0 }\n')
        res = self._run_abi(repo)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("PASS", res.stdout)

    def test_abi_missing_function_fails(self) -> None:
        repo = self._make_repo()
        self._write_header(repo, "int kr_version(void);\nint kr_open(void);\n")
        self._write_rust(repo, '#[no_mangle]\npub extern "C" fn kr_version() -> i32 { 0 }\n')
        res = self._run_abi(repo)
        self.assertEqual(res.returncode, 1)

    def test_abi_c_syntax_error_fails(self) -> None:
        repo = self._make_repo()
        include = repo / "crates" / "kr-capi" / "include"
        include.mkdir(parents=True, exist_ok=True)
        (include / "keyrag.h").write_text(
            "#define KR_ABI_VERSION_MAJOR 0\n"
            "#define KR_ABI_VERSION_MINOR 1\n"
            "#define KR_ABI_VERSION_PATCH 0\n"
            "int kr_version(void)  /* missing semicolon */\n",
            encoding="utf-8",
        )
        self._write_rust(repo, '#[no_mangle]\npub extern "C" fn kr_version() -> i32 { 0 }\n')
        res = self._run_abi(repo)
        self.assertNotEqual(res.returncode, 0)

    def test_abi_version_mismatch_fails(self) -> None:
        repo = self._make_repo()
        include = repo / "crates" / "kr-capi" / "include"
        include.mkdir(parents=True, exist_ok=True)
        (include / "keyrag.h").write_text(
            "#define KR_ABI_VERSION_MAJOR 0\n"
            "#define KR_ABI_VERSION_MINOR 2\n"
            "#define KR_ABI_VERSION_PATCH 0\n"
            "int kr_version(void);\n",
            encoding="utf-8",
        )
        self._write_rust(repo, '#[no_mangle]\npub extern "C" fn kr_version() -> i32 { 0 }\n')
        res = self._run_abi(repo)
        self.assertEqual(res.returncode, 1)

    def test_abi_missing_no_mangle_fails(self) -> None:
        repo = self._make_repo()
        self._write_header(repo, "int kr_version(void);\n")
        self._write_rust(repo, 'pub extern "C" fn kr_version() -> i32 { 0 }\n')
        res = self._run_abi(repo)
        self.assertEqual(res.returncode, 1)
        self.assertIn("no_mangle", res.stderr)

    def test_abi_argument_count_mismatch_fails(self) -> None:
        repo = self._make_repo()
        self._write_header(repo, "int kr_version(int a, int b);\n")
        self._write_rust(
            repo, '#[no_mangle]\npub extern "C" fn kr_version(a: i32) -> i32 { 0 }\n'
        )
        res = self._run_abi(repo)
        self.assertEqual(res.returncode, 1)
        self.assertIn("argument count mismatch", res.stderr)

    def test_abi_argument_pointer_mismatch_fails(self) -> None:
        repo = self._make_repo()
        self._write_header(repo, "int kr_version(void *p);\n")
        self._write_rust(
            repo, '#[no_mangle]\npub extern "C" fn kr_version(p: u32) -> i32 { 0 }\n'
        )
        res = self._run_abi(repo)
        self.assertEqual(res.returncode, 1)
        self.assertIn("pointer-ness mismatch", res.stderr)

    def test_abi_return_pointer_mismatch_fails(self) -> None:
        repo = self._make_repo()
        self._write_header(repo, "const char *kr_version(void);\n")
        self._write_rust(repo, '#[no_mangle]\npub extern "C" fn kr_version() -> i32 { 0 }\n')
        res = self._run_abi(repo)
        self.assertEqual(res.returncode, 1)
        self.assertIn("return pointer-ness mismatch", res.stderr)

    def test_abi_pointer_signature_matches(self) -> None:
        repo = self._make_repo()
        self._write_header(repo, "const char *kr_version(uint32_t *out);\n")
        self._write_rust(
            repo,
            '#[no_mangle]\npub extern "C" fn kr_version(out: *mut u32) -> *const u8 { out }\n',
        )
        res = self._run_abi(repo)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("PASS", res.stdout)

    def test_abi_real_repository_header_passes(self) -> None:
        res = subprocess.run(
            ["bash", "scripts/ci/check-abi.sh"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("PASS", res.stdout)


if __name__ == "__main__":
    unittest.main()
