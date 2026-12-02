#!/usr/bin/env python3
"""Tantivy BM25 基线适配器：在 scratch_dir 构建持久化倒排索引并执行单线程检索。"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any

import tantivy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _shared import dir_size_bytes, load_corpus_records  # noqa: E402
from kr_bench.adapter_sdk import BaseAdapter, run_adapter_loop  # noqa: E402


class TantivyBm25Adapter(BaseAdapter):
    name = "bm25-tantivy"
    version = "0.1.0"
    mode = "in_process"
    test_only = False
    language = "Python 3 + tantivy 0.27.0"
    notes = "Persistent Tantivy index under scratch_dir; index_bytes is disk directory size."

    def __init__(self) -> None:
        self.docs: list[tuple[str, str]] = []
        self.index: tantivy.Index | None = None
        self.searcher: tantivy.Searcher | None = None

    def load_corpus(self, path: Path) -> int:
        self.docs = load_corpus_records(path)
        return len(self.docs)

    def build(self, config: dict[str, Any]) -> int | None:
        tokenizer = str(config.get("tokenizer", "en_stem"))
        scratch = Path(str(config["scratch_dir"]))
        idx_dir = scratch / "tantivy_index"
        if idx_dir.exists():
            shutil.rmtree(idx_dir)
        idx_dir.mkdir(parents=True, exist_ok=True)

        sb = tantivy.SchemaBuilder()
        sb.add_text_field("doc_id", stored=True, tokenizer_name="raw")
        sb.add_text_field("body", stored=False, tokenizer_name=tokenizer)
        schema = sb.build()

        self.index = tantivy.Index(schema, path=str(idx_dir))
        writer = self.index.writer(num_threads=1)
        for doc_id, text in self.docs:
            writer.add_document(tantivy.Document(doc_id=[doc_id], body=[text]))
        writer.commit()
        self.index.reload()
        self.searcher = self.index.searcher()
        return dir_size_bytes(idx_dir)

    def search(self, query_id: str, text: str, k: int) -> list[tuple[str, float]]:
        _ = query_id
        assert self.index is not None and self.searcher is not None
        if not text.strip() or k <= 0:
            return []
        query, _errs = self.index.parse_query_lenient(text, ["body"])
        hits = self.searcher.search(query, k).hits
        out: list[tuple[str, float]] = []
        for score, addr in hits:
            doc = self.searcher.doc(addr)
            doc_id = str(doc["doc_id"][0])
            out.append((doc_id, float(score)))
        # 同分按 doc_id 升序打破平局以保证确定性
        out.sort(key=lambda item: (-item[1], item[0]))
        return out[:k]


if __name__ == "__main__":
    sys.exit(run_adapter_loop(TantivyBm25Adapter()))
