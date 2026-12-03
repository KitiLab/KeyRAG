"""Round-trip unit tests for kr_bench.embedding_cache."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from kr_bench.embedding_cache import load_embedding_cache, save_embedding_cache


class TestEmbeddingCache(unittest.TestCase):
    def test_round_trip(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="kr-emb-cache-"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))

        doc_ids = ["d1", "d2"]
        doc_vecs = [[0.6, 0.8, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
        q_ids = ["q1"]
        q_vecs = [[1.0, 0.0, 0.0, 0.0]]
        meta = {
            "model": "fake/bge-small",
            "revision": "rev1",
            "dimension": 4,
            "prefix": "Represent this sentence: ",
            "onnxruntime_version": "0.0",
            "fastembed_version": "0.0",
            "threads": {"corpus": 4, "query": 1},
            "embedding_seconds": {"corpus": 0.1, "query": 0.01},
            "dataset_sha256": {"corpus.jsonl": "a" * 64, "queries.jsonl": "b" * 64},
        }
        save_embedding_cache(
            tmp,
            doc_ids=doc_ids,
            doc_vectors=doc_vecs,
            query_ids=q_ids,
            query_vectors=q_vecs,
            meta=meta,
        )
        loaded = load_embedding_cache(tmp)
        self.assertEqual(loaded.doc_ids, doc_ids)
        self.assertEqual(loaded.query_ids, q_ids)
        self.assertEqual(loaded.meta, meta)
        for got_row, exp_row in zip(loaded.doc_vectors, doc_vecs):
            for a, b in zip(got_row, exp_row):
                self.assertAlmostEqual(a, b, places=6)
        for got_row, exp_row in zip(loaded.query_vectors, q_vecs):
            for a, b in zip(got_row, exp_row):
                self.assertAlmostEqual(a, b, places=6)


if __name__ == "__main__":
    unittest.main()
