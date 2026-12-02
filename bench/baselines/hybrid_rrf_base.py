"""混合检索共享核心：Tantivy BM25 + FAISS IndexHNSWFlat 与 RRF 融合逻辑。"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import faiss
import tantivy

from _shared import BGE_MODEL, TextEmbedder, dir_size_bytes, load_corpus_records


class HybridRrfCore:
    """封装 Tantivy BM25 与 FAISS HNSW 索引及 RRF 候选融合。"""

    def __init__(self) -> None:
        self.doc_ids: list[str] = []
        self.doc_texts: list[str] = []
        self.t_index: tantivy.Index | None = None
        self.t_searcher: tantivy.Searcher | None = None
        self.embedder: TextEmbedder | None = None
        self.f_index: faiss.IndexHNSWFlat | None = None
        self.rrf_k: int = 60
        self.candidate_k: int = 100

    def load_corpus(self, path: Path) -> int:
        records = load_corpus_records(path)
        self.doc_ids = [r[0] for r in records]
        self.doc_texts = [r[1] for r in records]
        return len(self.doc_ids)

    def build(self, config: dict[str, Any]) -> int:
        faiss.omp_set_num_threads(1)
        self.rrf_k = int(config.get("rrf_k", 60))
        self.candidate_k = int(config.get("candidate_k", 100))
        tokenizer = str(config.get("tokenizer", "en_stem"))
        emb_cfg = str(config.get("embedder", BGE_MODEL))
        emb_name = BGE_MODEL if emb_cfg == "bge-small-en-v1.5" else emb_cfg
        batch_size = int(config.get("batch_size", 64))
        m_links = int(config.get("M", 32))
        ef_construction = int(config.get("ef_construction", 200))
        ef_search = int(config.get("ef_search", 64))

        scratch = Path(str(config["scratch_dir"]))
        idx_dir = scratch / "tantivy_index"
        if idx_dir.exists():
            shutil.rmtree(idx_dir)
        idx_dir.mkdir(parents=True, exist_ok=True)

        sb = tantivy.SchemaBuilder()
        sb.add_text_field("doc_id", stored=True, tokenizer_name="raw")
        sb.add_text_field("body", stored=False, tokenizer_name=tokenizer)
        schema = sb.build()

        self.t_index = tantivy.Index(schema, path=str(idx_dir))
        writer = self.t_index.writer(num_threads=1)
        for doc_id, text in zip(self.doc_ids, self.doc_texts):
            writer.add_document(tantivy.Document(doc_id=[doc_id], body=[text]))
        writer.commit()
        self.t_index.reload()
        self.t_searcher = self.t_index.searcher()

        self.embedder = TextEmbedder(embedder_name=emb_name, batch_size=batch_size)
        vecs = self.embedder.embed_documents(self.doc_texts)
        self.f_index = faiss.IndexHNSWFlat(self.embedder.dim, m_links, faiss.METRIC_INNER_PRODUCT)
        self.f_index.hnsw.efConstruction = ef_construction
        self.f_index.hnsw.efSearch = ef_search
        if len(vecs) > 0:
            self.f_index.add(vecs)

        return dir_size_bytes(idx_dir) + len(self.doc_ids) * (self.embedder.dim * 4 + m_links * 2 * 4)

    def rrf_candidates(self, text: str, cand_k: int) -> list[tuple[str, float]]:
        assert self.t_index is not None and self.t_searcher is not None
        assert self.embedder is not None and self.f_index is not None
        fused: dict[str, float] = {}

        if text.strip():
            query, _errs = self.t_index.parse_query_lenient(text, ["body"])
            bm25_hits = self.t_searcher.search(query, cand_k).hits
            bm25_list = [
                (str(self.t_searcher.doc(addr)["doc_id"][0]), float(score))
                for score, addr in bm25_hits
            ]
            bm25_list.sort(key=lambda item: (-item[1], item[0]))
            for rank, (doc_id, _sc) in enumerate(bm25_list, start=1):
                fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (self.rrf_k + rank)

        eff_k = min(cand_k, len(self.doc_ids))
        if eff_k > 0:
            qvec = self.embedder.embed_query(text)
            scores, indices = self.f_index.search(qvec, eff_k)
            dense_list = [
                (self.doc_ids[int(idx)], float(score))
                for idx, score in zip(indices[0], scores[0])
                if idx >= 0
            ]
            dense_list.sort(key=lambda item: (-item[1], item[0]))
            for rank, (doc_id, _sc) in enumerate(dense_list, start=1):
                fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (self.rrf_k + rank)

        ranked = list(fused.items())
        ranked.sort(key=lambda item: (-item[1], item[0]))
        return ranked
