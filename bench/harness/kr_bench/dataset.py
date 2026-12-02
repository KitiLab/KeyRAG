"""数据集加载与严格完整性校验模块（UTF-8、ID 唯一无空白、qrels 引用完整性、SHA-256）。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class DatasetError(ValueError):
    """数据集格式、引用或校验和错误（应在启动任何适配器前中止）。"""


@dataclass(frozen=True)
class LoadedDataset:
    manifest: dict[str, Any]
    corpus_ids: set[str]
    query_ids: list[str]
    query_id_set: set[str]
    qrels: dict[str, dict[str, int]]
    sha256: dict[str, str]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_utf8_strict(path: Path) -> str:
    try:
        return path.read_bytes().decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise DatasetError(f"invalid UTF-8 in {path}: {exc}") from exc
    except OSError as exc:
        raise DatasetError(f"cannot read {path}: {exc}") from exc


def load_and_verify_dataset(dataset_dir: Path) -> LoadedDataset:
    """加载并严格校验数据集，所有内容均在启动适配器前读入内存。"""
    manifest_p = dataset_dir / "dataset.json"
    if not manifest_p.is_file():
        raise DatasetError(f"missing dataset.json in {dataset_dir}")

    try:
        manifest = json.loads(_read_utf8_strict(manifest_p))
    except json.JSONDecodeError as exc:
        raise DatasetError(f"invalid JSON in {manifest_p}: {exc}") from exc

    for key in ("name", "version", "docs", "queries", "sha256"):
        if key not in manifest:
            raise DatasetError(f"dataset.json missing required field '{key}'")

    expected_hashes = manifest["sha256"]
    actual_hashes: dict[str, str] = {}
    for fname in ("corpus.jsonl", "queries.jsonl", "qrels.tsv"):
        fpath = dataset_dir / fname
        if not fpath.is_file():
            raise DatasetError(f"missing {fname} in {dataset_dir}")
        actual = sha256_file(fpath)
        if actual != expected_hashes.get(fname):
            raise DatasetError(
                f"checksum mismatch for {fpath}: expected {expected_hashes.get(fname)}, got {actual}"
            )
        actual_hashes[fname] = actual

    corpus_ids: set[str] = set()
    corpus_text = _read_utf8_strict(dataset_dir / "corpus.jsonl")
    doc_count = 0
    for lineno, line in enumerate(corpus_text.splitlines(), 1):
        if not line.strip():
            continue
        doc_count += 1
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"corpus.jsonl:{lineno}: invalid JSON: {exc}") from exc
        if not isinstance(obj, dict) or "_id" not in obj:
            raise DatasetError(f"corpus.jsonl:{lineno}: missing '_id'")
        did = obj["_id"]
        if not isinstance(did, str) or not did or any(c.isspace() for c in did):
            raise DatasetError(f"corpus.jsonl:{lineno}: invalid doc id {did!r}")
        if did in corpus_ids:
            raise DatasetError(f"corpus.jsonl:{lineno}: duplicate doc id {did!r}")
        corpus_ids.add(did)

    if doc_count != manifest["docs"]:
        raise DatasetError(f"docs count mismatch: expected {manifest['docs']}, got {doc_count}")

    query_ids: list[str] = []
    query_id_set: set[str] = set()
    queries_text = _read_utf8_strict(dataset_dir / "queries.jsonl")
    for lineno, line in enumerate(queries_text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"queries.jsonl:{lineno}: invalid JSON: {exc}") from exc
        if not isinstance(obj, dict) or "_id" not in obj:
            raise DatasetError(f"queries.jsonl:{lineno}: missing '_id'")
        qid = obj["_id"]
        if not isinstance(qid, str) or not qid or any(c.isspace() for c in qid):
            raise DatasetError(f"queries.jsonl:{lineno}: invalid query id {qid!r}")
        if qid in query_id_set:
            raise DatasetError(f"queries.jsonl:{lineno}: duplicate query id {qid!r}")
        query_id_set.add(qid)
        query_ids.append(qid)

    if len(query_ids) != manifest["queries"]:
        raise DatasetError(f"queries count mismatch: expected {manifest['queries']}, got {len(query_ids)}")

    qrels_text = _read_utf8_strict(dataset_dir / "qrels.tsv")
    qrels_lines = qrels_text.splitlines()
    if not qrels_lines or qrels_lines[0] != "query-id\tcorpus-id\tscore":
        raise DatasetError("qrels.tsv: first line must be 'query-id\\tcorpus-id\\tscore'")
    qrels: dict[str, dict[str, int]] = {}
    for lineno, line in enumerate(qrels_lines[1:], 2):
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) != 3:
            raise DatasetError(f"qrels.tsv:{lineno}: expected 3 tab-separated columns, got {len(parts)}")
        qid, did, score_s = parts
        if qid not in query_id_set:
            raise DatasetError(f"qrels.tsv:{lineno}: query id {qid!r} not in queries.jsonl")
        if did not in corpus_ids:
            raise DatasetError(f"qrels.tsv:{lineno}: doc id {did!r} not in corpus.jsonl")
        try:
            score = int(score_s)
        except ValueError as exc:
            raise DatasetError(f"qrels.tsv:{lineno}: non-integer score {score_s!r}") from exc
        if score < 0:
            raise DatasetError(f"qrels.tsv:{lineno}: negative score {score}")
        if did in qrels.get(qid, {}):
            raise DatasetError(f"qrels.tsv:{lineno}: duplicate (query, doc) pair ({qid!r}, {did!r})")
        qrels.setdefault(qid, {})[did] = score

    return LoadedDataset(
        manifest=manifest,
        corpus_ids=corpus_ids,
        query_ids=query_ids,
        query_id_set=query_id_set,
        qrels=qrels,
        sha256=actual_hashes,
    )


def load_qrels(qrels_path: Path) -> dict[str, dict[str, int]]:
    """读取 BEIR 格式 qrels.tsv（保留供外部工具调用）。"""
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
            qrels.setdefault(parts[0], {})[parts[1]] = int(parts[2])
    return qrels
