"""Tests for embed_in_timer timing modes with a small fake embedder."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from kr_bench.registry import find_repo_root
from kr_bench.runner import run_benchmark
from kr_bench.toy_dataset import ensure_toy_dataset

FAKE_EMBED_ADAPTER = """#!/usr/bin/env python3
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str({harness_dir!r}))
from kr_bench.adapter_sdk import BaseAdapter, run_adapter_loop

class FakeEmbedAdapter(BaseAdapter):
    name = "fake-embed"
    version = "0.1.0"
    mode = "in_process"
    test_only = True
    language = "Python 3 stdlib"
    notes = "fake embedder for embed_in_timer test"

    def __init__(self):
        self.corpus_path = None
        self.doc_ids = []
        self.embed_in_timer = False
        self.qvecs = {{}}

    def _fake_embed(self, text: str) -> float:
        time.sleep(0.01)  # 10 ms simulated embedding work
        return float(len(text))

    def load_corpus(self, path: Path) -> int:
        self.corpus_path = path
        self.doc_ids = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.doc_ids.append(str(json.loads(line)["_id"]))
        return len(self.doc_ids)

    def build(self, config):
        self.embed_in_timer = bool(config.get("embed_in_timer", False))
        self.qvecs = {{}}
        if not self.embed_in_timer and self.corpus_path is not None:
            qpath = self.corpus_path.parent / "queries.jsonl"
            with qpath.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        obj = json.loads(line)
                        self.qvecs[str(obj["_id"])] = self._fake_embed(str(obj["text"]))
        return len(self.doc_ids) * 16

    def search(self, query_id: str, text: str, k: int):
        if not self.embed_in_timer and query_id in self.qvecs:
            _ = self.qvecs[query_id]
        else:
            _ = self._fake_embed(text)
        return [(d, 1.0 / (i + 1)) for i, d in enumerate(self.doc_ids[:k])]

if __name__ == "__main__":
    sys.exit(run_adapter_loop(FakeEmbedAdapter()))
"""


class TestEmbedInTimer(unittest.TestCase):
    def _make_temp_repo(self) -> tuple[Path, Path]:
        root = find_repo_root()
        tmp = Path(tempfile.mkdtemp(prefix="kr-embed-timer-"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        (tmp / "SPEC.md").write_text("# spec\n", encoding="utf-8")
        (tmp / "scripts").mkdir()
        shutil.copy2(root / "scripts" / "hwcapture.py", tmp / "scripts" / "hwcapture.py")
        ad_dir = tmp / "bench" / "baselines" / "fake-embed"
        ad_dir.mkdir(parents=True)
        harness_dir = str(Path(__file__).resolve().parents[1])
        (ad_dir / "adapter.py").write_text(FAKE_EMBED_ADAPTER.format(harness_dir=harness_dir), encoding="utf-8")
        (ad_dir / "adapter.json").write_text(
            json.dumps(
                {
                    "name": "fake-embed",
                    "command": ["python3", "adapter.py"],
                    "mode": "in_process",
                    "test_only": True,
                    "description": "fake embedder test",
                    "default_config": {"embed_in_timer": False},
                }
            ),
            encoding="utf-8",
        )
        (tmp / "bench" / "datasets" / "toy").mkdir(parents=True)
        ensure_toy_dataset(tmp / "bench" / "datasets" / "toy", seed=42)
        (tmp / "bench" / "results").mkdir(parents=True)
        fake_hw = tmp / "fake_hw.json"
        fake_hw.write_text(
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
        return tmp, fake_hw

    def test_embed_in_timer_changes_timed_work_and_is_recorded(self) -> None:
        tmp_repo, fake_hw = self._make_temp_repo()
        os.environ["KR_BENCH_TESTING"] = "1"
        os.environ["KR_BENCH_FAKE_MANIFEST"] = str(fake_hw)
        try:
            _, res_false = run_benchmark(
                "fake-embed",
                "toy",
                config_override={"embed_in_timer": False},
                k=5,
                warmup_passes=0,
                timed_passes=1,
                allow_not_ready=True,
                repo_root=tmp_repo,
            )
            _, res_true = run_benchmark(
                "fake-embed",
                "toy",
                config_override={"embed_in_timer": True},
                k=5,
                warmup_passes=0,
                timed_passes=1,
                allow_not_ready=True,
                repo_root=tmp_repo,
            )
        finally:
            os.environ.pop("KR_BENCH_TESTING", None)
            os.environ.pop("KR_BENCH_FAKE_MANIFEST", None)

        self.assertEqual(res_false["status"], "ok")
        self.assertEqual(res_true["status"], "ok")
        self.assertIs(res_false["system"]["config"]["embed_in_timer"], False)
        self.assertIs(res_true["system"]["config"]["embed_in_timer"], True)

        p50_false_ms = res_false["metrics"]["latency"]["p50_ns"] / 1e6
        p50_true_ms = res_true["metrics"]["latency"]["p50_ns"] / 1e6
        self.assertLess(p50_false_ms, 2.0)
        self.assertGreater(p50_true_ms, 8.0)
        self.assertGreater(p50_true_ms, p50_false_ms * 5.0)


if __name__ == "__main__":
    unittest.main()
