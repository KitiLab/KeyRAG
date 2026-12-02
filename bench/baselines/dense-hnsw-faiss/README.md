# dense-hnsw-faiss

Approximate dense retrieval baseline using `faiss.IndexHNSWFlat` (`M=32`, `efConstruction=200`, `efSearch=64`, inner product on L2-normalized 384-d embeddings).

- **Setup**: `./scripts/setup-baselines.sh`
- **Config**: `{"embedder": "bge-small-en-v1.5", "M": 32, "ef_construction": 200, "ef_search": 64, "batch_size": 64}` (`"hash384"` supported)
- **Memory**: `index_bytes` reports estimated in-memory `n_docs * (384 * 4 + M * 2 * 4)` bytes.
