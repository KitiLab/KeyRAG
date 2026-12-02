# dense-flat-faiss

Exact dense retrieval baseline using `faiss.IndexFlatIP` on L2-normalized 384-d embeddings (`BAAI/bge-small-en-v1.5` via `fastembed`, or `hash384` for synthetic throughput runs).

- **Setup**: `./scripts/setup-baselines.sh`
- **Config**: `{"embedder": "bge-small-en-v1.5", "batch_size": 64}` (`"hash384"` supported for fast deterministic synthetic runs)
- **Memory**: `index_bytes` reports `n_docs * 384 * 4` in-memory float32 bytes.
