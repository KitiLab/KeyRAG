"""Stdlib-only reader/writer for precomputed embedding caches (vectors.f32le + ids.txt + meta.json)."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EmbeddingCache:
    doc_ids: list[str]
    doc_vectors: list[list[float]]
    query_ids: list[str]
    query_vectors: list[list[float]]
    meta: dict[str, Any]


def read_ids(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    if not text:
        return []
    return [line for line in text.splitlines() if line]


def write_ids(path: Path, ids: list[str]) -> None:
    content = "\n".join(ids) + ("\n" if ids else "")
    path.write_text(content, encoding="utf-8")


def read_f32le(path: Path, dim: int, expected_rows: int | None = None) -> list[list[float]]:
    if dim <= 0:
        raise ValueError(f"dim must be > 0, got {dim}")
    raw = path.read_bytes()
    row_bytes = dim * 4
    if len(raw) % row_bytes != 0:
        raise ValueError(f"{path} byte size {len(raw)} is not a multiple of {row_bytes}")
    n_rows = len(raw) // row_bytes
    if expected_rows is not None and n_rows != expected_rows:
        raise ValueError(f"{path} row count {n_rows} != expected {expected_rows}")
    fmt = f"<{dim}f"
    return [list(row) for row in struct.iter_unpack(fmt, raw)]


def write_f32le(path: Path, rows: list[list[float]], dim: int) -> None:
    if dim <= 0:
        raise ValueError(f"dim must be > 0, got {dim}")
    fmt = f"<{dim}f"
    buf = bytearray(len(rows) * dim * 4)
    offset = 0
    for row in rows:
        if len(row) != dim:
            raise ValueError(f"row length {len(row)} != dim {dim}")
        struct.pack_into(fmt, buf, offset, *row)
        offset += dim * 4
    path.write_bytes(bytes(buf))


def save_embedding_cache(
    cache_dir: Path,
    *,
    doc_ids: list[str],
    doc_vectors: list[list[float]],
    query_ids: list[str],
    query_vectors: list[list[float]],
    meta: dict[str, Any],
) -> None:
    dim = int(meta["dimension"])
    if len(doc_ids) != len(doc_vectors):
        raise ValueError("doc_ids and doc_vectors length mismatch")
    if len(query_ids) != len(query_vectors):
        raise ValueError("query_ids and query_vectors length mismatch")
    cache_dir.mkdir(parents=True, exist_ok=True)
    write_ids(cache_dir / "ids.txt", doc_ids)
    write_f32le(cache_dir / "vectors.f32le", doc_vectors, dim)
    write_ids(cache_dir / "query_ids.txt", query_ids)
    write_f32le(cache_dir / "query_vectors.f32le", query_vectors, dim)
    (cache_dir / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_embedding_cache(cache_dir: Path) -> EmbeddingCache:
    meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    dim = int(meta["dimension"])
    doc_ids = read_ids(cache_dir / "ids.txt")
    doc_vectors = read_f32le(cache_dir / "vectors.f32le", dim, expected_rows=len(doc_ids))
    query_ids = read_ids(cache_dir / "query_ids.txt")
    query_vectors = read_f32le(cache_dir / "query_vectors.f32le", dim, expected_rows=len(query_ids))
    return EmbeddingCache(
        doc_ids=doc_ids,
        doc_vectors=doc_vectors,
        query_ids=query_ids,
        query_vectors=query_vectors,
        meta=meta,
    )
