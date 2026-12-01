"""scripts/ci/verify-action-pins.sh 单元测试（使用伪造 gh 脚本）。"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

VERIFY_SCRIPT = Path(__file__).resolve().parents[1] / "ci" / "verify-action-pins.sh"


class TestVerifyActionPins(unittest.TestCase):
    def _make_repo(self, pinned_sha: str, fake_gh_body: str) -> tuple[Path, dict[str, str]]:
        tmp = Path(tempfile.mkdtemp(prefix="kr-pin-test-"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))

        subprocess.run(["git", "init", "-b", "main"], cwd=tmp, check=True, capture_output=True)
        (tmp / "scripts" / "ci").mkdir(parents=True)
        shutil.copy2(VERIFY_SCRIPT, tmp / "scripts" / "ci" / "verify-action-pins.sh")

        (tmp / ".github" / "workflows").mkdir(parents=True)
        (tmp / ".github" / "workflows" / "ci.yml").write_text(
            f"jobs:\n  test:\n    steps:\n      - uses: actions/checkout@{pinned_sha} # v7.0.1\n",
            encoding="utf-8",
        )

        bin_dir = tmp / "fakebin"
        bin_dir.mkdir()
        gh_script = bin_dir / "gh"
        gh_script.write_text(fake_gh_body, encoding="utf-8")
        gh_script.chmod(0o755)

        env = os.environ.copy()
        env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
        return tmp, env

    def test_pin_lightweight_tag_passes(self) -> None:
        sha = "1" * 40
        fake_gh = f"""#!/usr/bin/env bash
echo '{{"object": {{"type": "commit", "sha": "{sha}"}}}}'
"""
        repo, env = self._make_repo(sha, fake_gh)
        res = subprocess.run(["bash", "scripts/ci/verify-action-pins.sh"], cwd=repo, env=env, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

    def test_pin_annotated_tag_passes(self) -> None:
        tag_sha = "2" * 40
        commit_sha = "3" * 40
        fake_gh = f"""#!/usr/bin/env bash
if [[ "$2" == *"/git/ref/tags/"* ]]; then
  echo '{{"object": {{"type": "tag", "sha": "{tag_sha}"}}}}'
else
  echo '{{"object": {{"type": "commit", "sha": "{commit_sha}"}}}}'
fi
"""
        repo, env = self._make_repo(commit_sha, fake_gh)
        res = subprocess.run(["bash", "scripts/ci/verify-action-pins.sh"], cwd=repo, env=env, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

    def test_pin_mismatch_fails(self) -> None:
        pinned = "4" * 40
        actual = "5" * 40
        fake_gh = f"""#!/usr/bin/env bash
echo '{{"object": {{"type": "commit", "sha": "{actual}"}}}}'
"""
        repo, env = self._make_repo(pinned, fake_gh)
        res = subprocess.run(["bash", "scripts/ci/verify-action-pins.sh"], cwd=repo, env=env, capture_output=True, text=True)
        self.assertEqual(res.returncode, 1)


if __name__ == "__main__":
    unittest.main()
