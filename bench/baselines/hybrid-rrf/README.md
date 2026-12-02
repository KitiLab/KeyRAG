# hybrid-rrf

Hybrid retrieval baseline combining `bm25-tantivy` and `dense-hnsw-faiss` using Reciprocal Rank Fusion (`rrf_k=60`, `candidate_k=100`).

- **Setup**: `./scripts/setup-baselines.sh`
- **Config**: `{"embedder": "bge-small-en-v1.5", "rrf_k": 60, "candidate_k": 100, "M": 32, "ef_construction": 200, "ef_search": 64}`
- **Memory**: `index_bytes` sums Tantivy on-disk directory bytes + FAISS HNSW in-memory estimate.
