"""M2 数据集工具单元测试（fake BEIR zip、zip-slip、校验和、test-split 过滤、计数、gen-synth 确定性）。"""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path

from kr_bench.dataset import DatasetError, load_and_verify_dataset, sha256_file
from kr_bench.dataset_tools import fetch_dataset, generate_synth_dataset


class TestDatasetsM2(unittest.TestCase):
    def _make_fake_repo(self, expected_docs: int = 2, expected_queries: int = 1, archive_sha: str | None = None) -> tuple[Path, Path]:
        tmp = Path(tempfile.mkdtemp(prefix="kr-m2-test-"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        (tmp / "bench" / "datasets").mkdir(parents=True)
        reg_p = tmp / "registry.json"
        reg_p.write_text(
            json.dumps({
                "tiny": {
                    "name": "tiny",
                    "source_url": "file:///unused",
                    "archive_sha256": archive_sha,
                    "license": "CC0-1.0",
                    "expected_docs": expected_docs,
                    "expected_queries": expected_queries,
                }
            }),
            encoding="utf-8",
        )
        return tmp, reg_p

    def _build_beir_zip(self, zip_path: Path, *, zip_slip: bool = False) -> None:
        with zipfile.ZipFile(zip_path, "w") as zf:
            if zip_slip:
                zf.writestr("../evil.txt", "pwned")
            zf.writestr("tiny/corpus.jsonl", '{"_id":"d1","title":"T1","text":"hello"}\n{"_id":"d2","title":"","text":"world"}\n')
            zf.writestr("tiny/queries.jsonl", '{"_id":"q_test","text":"hello"}\n{"_id":"q_train_only","text":"skip"}\n')
            zf.writestr("tiny/qrels/test.tsv", "query-id\tcorpus-id\tscore\nq_test\td1\t1\n")

    def test_fetch_beir_zip_via_file_url_and_test_split_filter(self) -> None:
        tmp, reg_p = self._make_fake_repo()
        zip_p = tmp / "tiny.zip"
        self._build_beir_zip(zip_p)
        out = fetch_dataset("tiny", tmp, source_url=zip_p.as_uri(), registry_path=reg_p)
        manifest = json.loads((out / "dataset.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["docs"], 2)
        self.assertEqual(manifest["queries"], 1)
        # 仅保留 q_test，过滤掉 q_train_only
        q_lines = [json.loads(l)["_id"] for l in (out / "queries.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertEqual(q_lines, ["q_test"])
        # TOFU 已写入 archive_sha256
        reg = json.loads(reg_p.read_text(encoding="utf-8"))
        self.assertEqual(reg["tiny"]["archive_sha256"], sha256_file(zip_p))
        load_and_verify_dataset(out)

    def test_zip_slip_rejected(self) -> None:
        tmp, reg_p = self._make_fake_repo()
        zip_p = tmp / "evil.zip"
        self._build_beir_zip(zip_p, zip_slip=True)
        with self.assertRaises(DatasetError):
            fetch_dataset("tiny", tmp, source_url=zip_p.as_uri(), registry_path=reg_p)

    def test_archive_checksum_mismatch_rejected(self) -> None:
        tmp, reg_p = self._make_fake_repo(archive_sha="0" * 64)
        zip_p = tmp / "tiny.zip"
        self._build_beir_zip(zip_p)
        with self.assertRaises(DatasetError):
            fetch_dataset("tiny", tmp, source_url=zip_p.as_uri(), registry_path=reg_p)

    def test_counts_mismatch_rejected(self) -> None:
        tmp, reg_p = self._make_fake_repo(expected_docs=999)
        zip_p = tmp / "tiny.zip"
        self._build_beir_zip(zip_p)
        with self.assertRaises(DatasetError):
            fetch_dataset("tiny", tmp, source_url=zip_p.as_uri(), registry_path=reg_p)

    def test_gen_synth_determinism_and_seed_variation(self) -> None:
        tmp1 = Path(tempfile.mkdtemp(prefix="kr-synth1-"))
        tmp2 = Path(tempfile.mkdtemp(prefix="kr-synth2-"))
        tmp3 = Path(tempfile.mkdtemp(prefix="kr-synth3-"))
        self.addCleanup(lambda: (shutil.rmtree(tmp1, ignore_errors=True), shutil.rmtree(tmp2, ignore_errors=True), shutil.rmtree(tmp3, ignore_errors=True)))

        d1 = generate_synth_dataset(tmp1, docs=100, queries=20, seed=42, topics=5)
        d2 = generate_synth_dataset(tmp2, docs=100, queries=20, seed=42, topics=5)
        d3 = generate_synth_dataset(tmp3, docs=100, queries=20, seed=99, topics=5)

        for fname in ("corpus.jsonl", "queries.jsonl", "qrels.tsv", "dataset.json"):
            self.assertEqual(sha256_file(d1 / fname), sha256_file(d2 / fname))
        self.assertNotEqual(sha256_file(d1 / "corpus.jsonl"), sha256_file(d3 / "corpus.jsonl"))


if __name__ == "__main__":
    unittest.main()
