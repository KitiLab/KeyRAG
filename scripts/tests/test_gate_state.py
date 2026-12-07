"""Unit tests for scripts/gate_state.py (state, resume and the wait loop)."""

from __future__ import annotations

import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import gate_state  # noqa: E402

REPO = SCRIPTS.parent

FAKE_HWCAPTURE = """#!/usr/bin/env python3
import json
import os
import sys

counter = os.environ["FAKE_COUNTER"]
try:
    count = int(open(counter, encoding="utf-8").read())
except (OSError, ValueError):
    count = 0
count += 1
open(counter, "w", encoding="utf-8").write(str(count))

if count <= int(os.environ.get("FAKE_FAILS", "0")):
    print(json.dumps({"thermal": {"pkg_temp_c": 70.0}, "load": {"avg1": 2.5}}))
    print("not ready reason: load=2.5", file=sys.stderr)
    sys.exit(2)
print(json.dumps({"thermal": {"pkg_temp_c": 55.5}, "load": {"avg1": 0.4}}))
sys.exit(0)
"""


class TestGateState(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.mkdtemp(prefix="kr-gate-state-")
        self.tmp = Path(self._tmp)
        self.state = self.tmp / "gate-state.json"
        self.addCleanup(lambda: shutil.rmtree(self._tmp, ignore_errors=True))

    def test_matrix_hash_is_canonical(self) -> None:
        a = 'keyrag|scifact|{"mode":"hybrid","vectors":"bge-cache"}'
        b = 'keyrag|scifact|{"vectors":"bge-cache","mode":"hybrid"}'
        other = 'keyrag|scifact|{"mode":"lexical","vectors":"none"}'
        self.assertEqual(
            gate_state.matrix_hash([a, other]),
            gate_state.matrix_hash([b, other]),
        )
        self.assertNotEqual(
            gate_state.matrix_hash([a, other]),
            gate_state.matrix_hash([other, a]),
        )

    def test_prepare_resume_fresh_and_mismatch(self) -> None:
        entries = ["keyrag|scifact|{\"mode\":\"lexical\"}"]
        mhash = gate_state.matrix_hash(entries)
        mode, state = gate_state.prepare(self.state, "c1", mhash)
        self.assertEqual(mode, "new")
        self.assertTrue(self.state.exists())
        self.assertEqual(state["completed"], [])

        gate_state.record(self.state, "c1", mhash, entries[0], "/tmp/run-1", {})
        mode, state = gate_state.prepare(self.state, "c1", mhash)
        self.assertEqual(mode, "resume")
        self.assertEqual(len(state["completed"]), 1)

        mode, _ = gate_state.prepare(self.state, "c2", mhash)
        self.assertEqual(mode, "new")
        self.assertEqual(gate_state.run_dirs(self.state), [])

        gate_state.record(self.state, "c2", mhash, entries[0], "/tmp/run-2", {})
        mode, _ = gate_state.prepare(self.state, "c2", mhash, fresh=True)
        self.assertEqual(mode, "new")
        self.assertEqual(gate_state.run_dirs(self.state), [])

    def test_record_dedupes_and_tracks_readiness(self) -> None:
        entries = [
            "keyrag|scifact|{\"mode\":\"lexical\"}",
            "hybrid-rrf|scifact|{\"use_cache\":true}",
        ]
        mhash = gate_state.matrix_hash(entries)
        gate_state.record(
            self.state,
            "c1",
            mhash,
            entries[0],
            "/tmp/run-1",
            {"pkg_temp_c": 57.5, "load_avg1": 0.4, "waited_seconds": 12.5},
        )
        gate_state.record(
            self.state,
            "c1",
            mhash,
            entries[1],
            "/tmp/run-2",
            {"pkg_temp_c": 55.0, "load_avg1": 0.3, "waited_seconds": 0.0},
        )
        gate_state.record(
            self.state,
            "c1",
            mhash,
            entries[0],
            "/tmp/run-1b",
            {"pkg_temp_c": 58.0, "load_avg1": 0.5, "waited_seconds": 3.0},
        )
        self.assertTrue(gate_state.is_done(self.state, "c1", mhash, entries[0]))
        self.assertFalse(gate_state.is_done(self.state, "c2", mhash, entries[0]))
        self.assertEqual(
            gate_state.run_dirs(self.state), ["/tmp/run-2", "/tmp/run-1b"]
        )
        total, hottest = gate_state.readiness_summary(self.state)
        self.assertEqual(total, 3.0)
        self.assertEqual(hottest, 58.0)

    def test_wait_loop_polls_until_ready(self) -> None:
        hw = self.tmp / "fake_hwcapture.py"
        hw.write_text(FAKE_HWCAPTURE, encoding="utf-8")
        counter = self.tmp / "counter"
        err = io.StringIO()
        with mock.patch.dict(
            os.environ,
            {"FAKE_COUNTER": str(counter), "FAKE_FAILS": "2"},
        ), mock.patch("sys.stdout", new=io.StringIO()):
            code, values = gate_state.wait_for_ready(
                hwcapture=hw,
                max_wait_minutes=0.05,
                poll_seconds=0.01,
                status_seconds=0.01,
                stderr=err,
            )
        self.assertEqual(code, 0)
        self.assertIsNotNone(values)
        assert values is not None
        self.assertEqual(values["pkg_temp_c"], 55.5)
        self.assertEqual(values["load_avg1"], 0.4)
        self.assertEqual(counter.read_text(encoding="utf-8"), "3")
        self.assertIn("WAIT", err.getvalue())

    def test_wait_loop_times_out_with_reason_and_fixes(self) -> None:
        hw = self.tmp / "fake_hwcapture.py"
        hw.write_text(FAKE_HWCAPTURE, encoding="utf-8")
        counter = self.tmp / "counter"
        err = io.StringIO()
        with mock.patch.dict(
            os.environ,
            {"FAKE_COUNTER": str(counter), "FAKE_FAILS": "999"},
        ):
            code, values = gate_state.wait_for_ready(
                hwcapture=hw,
                max_wait_minutes=0.001,
                poll_seconds=0.002,
                status_seconds=0.002,
                stderr=err,
            )
        self.assertEqual(code, 2)
        self.assertIsNone(values)
        message = err.getvalue()
        self.assertIn("still not bench-ready", message)
        self.assertIn("not ready reason: load=2.5", message)
        self.assertIn("Suggested fixes", message)

    @unittest.skipIf(sys.platform != "linux", "gate-run.sh is Linux-only")
    @unittest.skipUnless(
        all(
            (REPO / "bench" / "datasets" / ds / "corpus.jsonl").is_file()
            for ds in ("scifact", "nfcorpus", "fiqa")
        ),
        "benchmark datasets are not fetched",
    )
    def test_dry_run_skips_completed_entries(self) -> None:
        script = REPO / "scripts" / "gate-run.sh"
        plan = json.loads(
            subprocess_output(["bash", str(script), "--print-plan-json"])
        )
        entries = ["|".join(item) for item in plan]
        commit = subprocess_output(["git", "-C", str(REPO), "rev-parse", "HEAD"]).strip()
        mhash = gate_state.matrix_hash(entries)
        gate_state.record(
            self.state,
            commit,
            mhash,
            entries[0],
            "/tmp/fake-run",
            {"pkg_temp_c": 50.0, "load_avg1": 0.2, "waited_seconds": 0.0},
        )
        env = dict(os.environ, KR_GATE_STATE=str(self.state))
        out = subprocess_output(["bash", str(script), "--dry-run"], env=env)
        self.assertIn("STATE: resume completed=1", out)
        self.assertIn("SKIP ", out)
        self.assertEqual(out.count("python3 -m kr_bench run"), len(entries) - 1)


def subprocess_output(args: list[str], env: dict[str, str] | None = None) -> str:
    import subprocess

    return subprocess.check_output(args, text=True, env=env, stderr=subprocess.STDOUT)


if __name__ == "__main__":
    unittest.main()
