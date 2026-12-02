"""数据集加载与完整性（行数、SHA-256）校验模块。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_and_verify_dataset(dataset_dir: Path) -> dict[str, Any]:
    """加载 dataset.json 并校验 corpus.jsonl、queries.jsonl 与 qrels.tsv 的计数与 SHA-256。"""
    manifest_p = dataset_dir / "dataset.json"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"missing dataset.json in {dataset_dir}")

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    for key in ("name", "version", "docs", "queries", "sha256"):
        if key not in manifest:
            raise ValueError(f"dataset.json missing required field '{key}'")

    expected_hashes = manifest["sha256"]
    for fname in ("corpus.jsonl", "queries.jsonl", "qrels.tsv"):
        fpath = dataset_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"missing {fname} in {dataset_dir}")
        actual_hash = sha256_file(fpath)
        if actual_hash != expected_hashes.get(fname):
            raise ValueError(
                f"checksum mismatch for {fpath}: expected {expected_hashes.get(fname)}, got {actual_hash}"
            )

    with (dataset_dir / "corpus.jsonl").open("r", encoding="utf-8") as f:
        doc_count = sum(1 for line in f if line.strip())
    with (dataset_dir / "queries.jsonl").open("r", encoding="utf-8") as f:
        query_count = sum(1 for line in f if line.strip())
    if doc_count != manifest["docs"]:
        raise ValueError(f"docs count mismatch: expected {manifest['docs']}, got {doc_count}")
    if query_count != manifest["queries"]:
        raise ValueError(f"queries count mismatch: expected {manifest['queries']}, got {query_count}")

    return manifest


def load_qrels(qrels_path: Path) -> dict[str, dict[str, int]]:
    """读取 BEIR 格式 qrels.tsv，返回 {query_id: {doc_id: int_score}}。"""
    qrels: dict[str, dict[str, int]] = {}
    with qrels_path.open("r", encoding="utf-8") as f:
        header = f.readline()
        if not header:
            return qrels
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            qid, doc_id, score_s = parts[0], parts[1], parts[2]
            qrels.setdefault(qid, {})[doc_id] = int(score_s)
    return qrels
