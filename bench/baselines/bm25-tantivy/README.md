# bm25-tantivy

Tantivy (`0.27.0`) BM25 full-text baseline adapter (`en_stem` tokenizer).

- **Setup**: `./scripts/setup-baselines.sh`
- **Index**: Persisted to `<scratch_dir>/tantivy_index` (single-threaded writer for determinism); `index_bytes` reports total directory bytes.
- **Config**: `{"tokenizer": "en_stem"}`
