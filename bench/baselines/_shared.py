"""Shared baseline adapter utilities: corpus/query loading, normalization, bge-small/hash384, and embedding cache."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# Ensure bench/harness/kr_bench is importable
HARNESS_DIR = Path(__file__).resolve().parents[1] / "harness"
if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))

from kr_bench.embedding_cache import read_ids, write_ids  # noqa: E402

CACHE_DIR = Path(__file__).resolve().parent / ".cache"
BGE_MODEL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


def load_corpus_records(path: Path) -> list[tuple[str, str]]:
    """Read corpus.jsonl and return [(doc_id, 'title text'), ...]."""
    records: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            doc_id = str(obj["_id"])
            title = str(obj.get("title", ""))
            text = str(obj.get("text", ""))
            combined = f"{title} {text}".strip() if title else text
            records.append((doc_id, combined))
    return records


def load_queries_records(path: Path) -> list[tuple[str, str]]:
    """Read queries.jsonl and return [(query_id, text), ...]."""
    records: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            records.append((str(obj["_id"]), str(obj["text"])))
    return records


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_size_bytes(path: Path) -> int:
    """Recursively sum regular file sizes under path."""
    total = 0
    if not path.exists():
        return 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def l2_normalize(mat: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization on float32 2D array; zero vectors stay zero."""
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (mat / norms).astype(np.float32, copy=False)


def hash384_embed(texts: list[str], dim: int = 384) -> np.ndarray:
    """Deterministic 384-d random projection for synthetic scaling tests."""
    out = np.empty((len(texts), dim), dtype=np.float32)
    for i, text in enumerate(texts):
        digest = hashlib.sha256(text.encode("utf-8", errors="replace")).digest()
        seed = int.from_bytes(digest[:8], "little")
        rng = np.random.default_rng(seed)
        out[i] = rng.standard_normal(dim, dtype=np.float32)
    return l2_normalize(out)


def get_model_revision(model_name: str, cache_dir: Path = CACHE_DIR) -> str:
    """Resolve HF/fastembed model revision hash from local cache if available."""
    if model_name == "hash384":
        return "hash384"
    slug = model_name.split("/")[-1].lower()
    if cache_dir.is_dir():
        for entry in sorted(cache_dir.iterdir()):
            if not entry.is_dir():
                continue
            if slug in entry.name.lower():
                ref_main = entry / "refs" / "main"
                if ref_main.is_file():
                    rev = ref_main.read_text(encoding="utf-8").strip()
                    if rev:
                        return rev[:12]
                snaps = entry / "snapshots"
                if snaps.is_dir():
                    for snap in sorted(snaps.iterdir()):
                        if snap.is_dir():
                            return snap.name[:12]
    return "local"


class TextEmbedder:
    """Unified wrapper for fastembed (bge-small-en-v1.5) and hash384."""

    def __init__(self, embedder_name: str = BGE_MODEL, batch_size: int = 64, threads: int = 1) -> None:
        self.embedder_name = embedder_name
        self.batch_size = max(1, int(batch_size))
        self.threads = max(1, int(threads))
        self.dim = 384
        self._model: Any = None
        if embedder_name != "hash384":
            from fastembed import TextEmbedding

            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            self._model = TextEmbedding(
                model_name=embedder_name,
                cache_dir=str(CACHE_DIR),
                threads=self.threads,
            )

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Batch-embed documents and return L2-normalized float32 matrix."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if self.embedder_name == "hash384":
            return hash384_embed(texts, self.dim)
        vecs = np.asarray(
            list(self._model.embed(texts, batch_size=self.batch_size)),
            dtype=np.float32,
        )
        return l2_normalize(vecs)

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a single query (with official BGE retrieval prefix when applicable)."""
        if self.embedder_name == "hash384":
            return hash384_embed([text], self.dim)
        prefixed = f"{BGE_QUERY_PREFIX}{text}" if "bge-" in self.embedder_name else text
        vecs = np.asarray(list(self._model.embed([prefixed], batch_size=1)), dtype=np.float32)
        return l2_normalize(vecs)


def _package_version(pkg: str) -> str:
    try:
        from importlib.metadata import version

        return version(pkg)
    except Exception:
        return "unknown"


def prepare_embeddings(
    *,
    doc_ids: list[str],
    doc_texts: list[str],
    corpus_path: Path | None,
    config: dict[str, Any],
    base_notes: str,
) -> tuple[np.ndarray, dict[str, np.ndarray], TextEmbedder | None, int, str]:
    """Prepare corpus/query embeddings honoring embed_in_timer and use_cache.

    Returns (doc_vecs, query_vecs_map, query_embedder, dim, build_notes).
    """
    emb_cfg = str(config.get("embedder", BGE_MODEL))
    emb_name = BGE_MODEL if emb_cfg == "bge-small-en-v1.5" else emb_cfg
    batch_size = int(config.get("batch_size", 64))
    embed_in_timer = bool(config.get("embed_in_timer", False))
    use_cache = bool(config.get("use_cache", True)) and emb_name != "hash384"
    corpus_threads = int(config.get("corpus_threads", 4)) if emb_name != "hash384" else 1
    query_threads = 1

    dataset_name = str(config.get("_dataset") or (corpus_path.parent.parent.name if corpus_path else "unknown"))
    queries_path = (corpus_path.parent / "queries.jsonl") if corpus_path is not None else None
    queries_records = load_queries_records(queries_path) if (queries_path is not None and queries_path.is_file()) else []
    q_ids = [r[0] for r in queries_records]
    q_texts = [r[1] for r in queries_records]

    corpus_sha = _sha256_file(corpus_path) if (corpus_path is not None and corpus_path.is_file()) else ""
    queries_sha = _sha256_file(queries_path) if (queries_path is not None and queries_path.is_file()) else ""

    dim = 384
    doc_vecs: np.ndarray | None = None
    query_vecs_map: dict[str, np.ndarray] = {}
    cache_status = "disabled"

    # Check cache first if enabled
    rev = get_model_revision(emb_name)
    cache_dir = CACHE_DIR / "embeddings" / f"{dataset_name}-{rev}"
    if use_cache:
        meta_path = cache_dir / "meta.json"
        vec_path = cache_dir / "vectors.f32le"
        ids_path = cache_dir / "ids.txt"
        qvec_path = cache_dir / "query_vectors.f32le"
        qids_path = cache_dir / "query_ids.txt"
        if meta_path.is_file() and vec_path.is_file() and ids_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                ds_sha = meta.get("dataset_sha256", {})
                if (
                    meta.get("model") == emb_name
                    and int(meta.get("dimension", 0)) == dim
                    and ds_sha.get("corpus.jsonl") == corpus_sha
                    and (not queries_sha or ds_sha.get("queries.jsonl") == queries_sha)
                ):
                    cached_doc_ids = read_ids(ids_path)
                    if cached_doc_ids == doc_ids:
                        doc_vecs = np.fromfile(vec_path, dtype="<f4").reshape(len(doc_ids), dim)
                        if not embed_in_timer and qvec_path.is_file() and qids_path.is_file():
                            cached_q_ids = read_ids(qids_path)
                            if cached_q_ids == q_ids:
                                q_mat = np.fromfile(qvec_path, dtype="<f4").reshape(len(q_ids), dim)
                                query_vecs_map = {qid: q_mat[i : i + 1] for i, qid in enumerate(q_ids)}
                        cache_status = f"hit ({cache_dir.name})"
            except Exception:
                doc_vecs = None
                query_vecs_map = {}

    if doc_vecs is None:
        t_c0 = time.perf_counter()
        corpus_embedder = TextEmbedder(embedder_name=emb_name, batch_size=batch_size, threads=corpus_threads)
        doc_vecs = corpus_embedder.embed_documents(doc_texts)
        corpus_sec = time.perf_counter() - t_c0

        # Refresh revision after model download
        rev = get_model_revision(emb_name)
        cache_dir = CACHE_DIR / "embeddings" / f"{dataset_name}-{rev}"

        t_q0 = time.perf_counter()
        q_mat = np.zeros((0, dim), dtype=np.float32)
        if q_texts and (not embed_in_timer or use_cache):
            q_emb = TextEmbedder(embedder_name=emb_name, batch_size=1, threads=query_threads)
            q_rows = [q_emb.embed_query(qt)[0] for qt in q_texts]
            q_mat = np.vstack(q_rows).astype("<f4", copy=False) if q_rows else np.zeros((0, dim), dtype=np.float32)
            if not embed_in_timer:
                query_vecs_map = {qid: q_mat[i : i + 1] for i, qid in enumerate(q_ids)}
        query_sec = time.perf_counter() - t_q0

        if use_cache:
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp_vec = cache_dir / ".vectors.f32le.tmp"
            np.asarray(doc_vecs, dtype="<f4").tofile(tmp_vec)
            os.replace(tmp_vec, cache_dir / "vectors.f32le")
            write_ids(cache_dir / "ids.txt", doc_ids)

            tmp_qvec = cache_dir / ".query_vectors.f32le.tmp"
            np.asarray(q_mat, dtype="<f4").tofile(tmp_qvec)
            os.replace(tmp_qvec, cache_dir / "query_vectors.f32le")
            write_ids(cache_dir / "query_ids.txt", q_ids)

            meta = {
                "model": emb_name,
                "revision": rev,
                "dimension": dim,
                "prefix": BGE_QUERY_PREFIX if "bge-" in emb_name else "",
                "onnxruntime_version": _package_version("onnxruntime"),
                "fastembed_version": _package_version("fastembed"),
                "threads": {"corpus": corpus_threads, "query": query_threads},
                "embedding_seconds": {"corpus": round(corpus_sec, 6), "query": round(query_sec, 6)},
                "dataset_sha256": {"corpus.jsonl": corpus_sha, "queries.jsonl": queries_sha},
            }
            (cache_dir / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            cache_status = f"miss+saved ({cache_dir.name})"
        else:
            cache_status = "computed (cache disabled)"

    query_embedder: TextEmbedder | None = None
    if embed_in_timer or (q_texts and len(query_vecs_map) != len(q_texts)):
        query_embedder = TextEmbedder(embedder_name=emb_name, batch_size=1, threads=query_threads)

    notes = (
        f"{base_notes} embedder={emb_name}; embed_in_timer={str(embed_in_timer).lower()}; "
        f"corpus_threads={corpus_threads}; query_threads={query_threads}; cache={cache_status}."
    )
    return doc_vecs, query_vecs_map, query_embedder, dim, notes
