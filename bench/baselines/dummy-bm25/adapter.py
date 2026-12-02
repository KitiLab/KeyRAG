#!/usr/bin/env python3
"""纯 Python 标准库 BM25 测试适配器（k1=1.2, b=0.75，简单小写词元切分）。"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "harness"))
from kr_bench.adapter_sdk import BaseAdapter, run_adapter_loop  # noqa: E402

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class Bm25Adapter(BaseAdapter):
    name = "dummy-bm25"
    version = "0.1.0"
    mode = "in_process"
    test_only = True
    notes = "Python 3 stdlib; pure-Python BM25 (k1=1.2, b=0.75)"

    def __init__(self) -> None:
        self.raw_docs: list[tuple[str, str]] = []
        self.postings: dict[str, list[tuple[str, int]]] = {}
        self.doc_len: dict[str, int] = {}
        self.idf: dict[str, float] = {}
        self.avgdl: float = 1.0
        self.k1: float = 1.2
        self.b: float = 0.75

    def load_corpus(self, path: Path) -> int:
        self.raw_docs.clear()
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                doc_id = str(obj["_id"])
                combined = f"{obj.get('title', '')} {obj.get('text', '')}"
                self.raw_docs.append((doc_id, combined))
        return len(self.raw_docs)

    def build(self, config: dict[str, Any]) -> int | None:
        self.k1 = float(config.get("k1", 1.2))
        self.b = float(config.get("b", 0.75))
        self.postings.clear()
        self.doc_len.clear()
        self.idf.clear()

        total_len = 0
        total_bytes = 0
        for doc_id, text in self.raw_docs:
            toks = tokenize(text)
            self.doc_len[doc_id] = len(toks)
            total_len += len(toks)
            tf = Counter(toks)
            for term, cnt in tf.items():
                self.postings.setdefault(term, []).append((doc_id, cnt))
                total_bytes += len(term) + 16

        n_docs = len(self.raw_docs)
        self.avgdl = (total_len / n_docs) if n_docs > 0 else 1.0
        for term, plist in self.postings.items():
            df = len(plist)
            self.idf[term] = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
        return total_bytes

    def search(self, query_id: str, text: str, k: int) -> list[tuple[str, float]]:
        _ = query_id
        q_terms = tokenize(text)
        scores: dict[str, float] = {}
        for term in q_terms:
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf[term]
            for doc_id, tf in plist:
                dl = self.doc_len[doc_id]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                scores[doc_id] = scores.get(doc_id, 0.0) + idf * ((tf * (self.k1 + 1.0)) / denom)

        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        return ranked[:k]


if __name__ == "__main__":
    sys.exit(run_adapter_loop(Bm25Adapter()))
