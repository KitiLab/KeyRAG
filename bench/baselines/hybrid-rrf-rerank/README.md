# hybrid-rrf-rerank

Two-stage hybrid retrieval + ONNX cross-encoder reranking (`Xenova/ms-marco-MiniLM-L-6-v2` via `fastembed`, no PyTorch).

- **Setup**: `./scripts/setup-baselines.sh`
- **Config**: `{"embedder": "bge-small-en-v1.5", "reranker": "Xenova/ms-marco-MiniLM-L-6-v2", "rrf_k": 60, "candidate_k": 100, "rerank_k": 50}`
- **Memory**: `index_bytes` matches `hybrid-rrf` (Tantivy disk dir + FAISS HNSW estimate).
