"""基线适配器共享工具：语料读取、向量归一化、bge-small-en-v1.5 与 hash384 嵌入、目录大小统计。"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

# 确保可直接导入 bench/harness/kr_bench
HARNESS_DIR = Path(__file__).resolve().parents[1] / "harness"
if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))

CACHE_DIR = Path(__file__).resolve().parent / ".cache"
BGE_MODEL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


def load_corpus_records(path: Path) -> list[tuple[str, str]]:
    """读取 corpus.jsonl，返回 (doc_id, 'title text') 列表。"""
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


def dir_size_bytes(path: Path) -> int:
    """递归统计目录下所有常规文件的总字节数。"""
    total = 0
    if not path.exists():
        return 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def l2_normalize(mat: np.ndarray) -> np.ndarray:
    """对二维 float32 矩阵执行按行 L2 归一化，零向量保持为零。"""
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (mat / norms).astype(np.float32, copy=False)


def hash384_embed(texts: list[str], dim: int = 384) -> np.ndarray:
    """确定性 384 维哈希投影嵌入（用于合成语料吞吐测试，无模型推理开销）。"""
    out = np.empty((len(texts), dim), dtype=np.float32)
    for i, text in enumerate(texts):
        digest = hashlib.sha256(text.encode("utf-8", errors="replace")).digest()
        seed = int.from_bytes(digest[:8], "little")
        rng = np.random.default_rng(seed)
        out[i] = rng.standard_normal(dim, dtype=np.float32)
    return l2_normalize(out)


class TextEmbedder:
    """统一封装 fastembed (bge-small-en-v1.5) 与 hash384 确定性嵌入。"""

    def __init__(self, embedder_name: str = BGE_MODEL, batch_size: int = 64) -> None:
        self.embedder_name = embedder_name
        self.batch_size = max(1, int(batch_size))
        self.dim = 384
        self._model: Any = None
        if embedder_name != "hash384":
            from fastembed import TextEmbedding

            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            self._model = TextEmbedding(
                model_name=embedder_name,
                cache_dir=str(CACHE_DIR),
                threads=1,
            )

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """批量编码文档文本并返回 L2 归一化 float32 矩阵。"""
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
        """编码单条查询（bge-small-en-v1.5 自动附加官方检索前缀）。"""
        if self.embedder_name == "hash384":
            return hash384_embed([text], self.dim)
        prefixed = f"{BGE_QUERY_PREFIX}{text}" if "bge-" in self.embedder_name else text
        vecs = np.asarray(list(self._model.embed([prefixed], batch_size=1)), dtype=np.float32)
        return l2_normalize(vecs)
