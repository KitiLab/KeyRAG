"""Unit tests for scripts/regen-embeddings.sh."""

from __future__ import annotations

import platform
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "regen-embeddings.sh"


class TestRegenEmbeddings(unittest.TestCase):
    def test_no_args_exits_2(self) -> None:
        res = subprocess.run(["bash", str(SCRIPT)], capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 2)
        self.assertIn("at least one dataset", res.stderr)

    def test_unknown_flag_exits_2(self) -> None:
        res = subprocess.run(
            ["bash", str(SCRIPT), "--bogus", "scifact"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 2)
        self.assertIn("Unknown option", res.stderr)

    def test_dry_run_selects_platform_lockfile_and_datasets(self) -> None:
        res = subprocess.run(
            ["bash", str(SCRIPT), "--dry-run", "scifact", "nfcorpus"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        expected_lock = (
            "requirements-macos.lock" if platform.system() == "Darwin" else "requirements.lock"
        )
        self.assertIn(expected_lock, res.stdout)
        self.assertIn("pip install --require-hashes --no-deps", res.stdout)
        self.assertIn("dataset=scifact", res.stdout)
        self.assertIn("dataset=nfcorpus", res.stdout)


if __name__ == "__main__":
    unittest.main()
