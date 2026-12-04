# KeyRAG Query Engine (`kr-engine`)

## Query Flow
1. **Validation**: Rejects `principal == None` when `open_mode == false` (`QueryError::MissingPrincipal`), and `k` outside `1..=100` (`QueryError::InvalidK`).
2. **Allowed Set**: Per live segment, builds a dense bitset (`QueryScratch::allowed_bitsets[seg]`) from the union of `principal` group bitmaps + `public` bitmap (or all 1s in open mode), clears `tombstones`, and intersects any `Filter` (`I64Eq`, `I64Range`, `CategoricalEq`) using `kr_kernels::bitmap_and`.
3. **Analyze**: Tokenizes and Porter2-stems `spec.text` into `AnalyzerScratch` without heap allocation (`analyze_into_scratch`).
4. **Lexical**: Computes index-wide `df` across all segments and runs DAAT MaxScore + block-max BM25 (`search_bm25_into`) using `IndexLexicalStats` (`N`, `df`, `avgdl` summed over all segments).
5. **Dense**: Quantizes `spec.query_vector` (`quantize_i8`) and runs `search_exact_into` (ADR-0006 `A-exact`: `kr_i8_score_topk`) per segment.
6. **RRF Fusion & Pack**: Ranks lexical and dense candidates globally (`1..=N`, ties broken by `(segment_idx, local_id)`), coalesces duplicates without `HashMap` allocation, sums `w_lexical / (60.0 + rank) + w_dense / (60.0 + rank)`, sorts by `(score desc, segment_idx asc, local_id asc)`, truncates to `k`, and packs the caller's `out: &mut [QueryHit]` buffer (returning `QueryError::BufferTooSmall { required }` if undersized).

## Per-Encoder Fusion Weight Defaults (`W3a`)
- **`bge-small-en-v1.5`:** `w_lexical = 1.0`, `w_dense = 1.0` (standard RRF; improves over both lexical-only and dense-only on `scifact` and `nfcorpus`).
- **`StaticEmbedder` (`.krm` v1):** `w_lexical = 1.0`, `w_dense = 0.0` (chosen by `scifact` hybrid `nDCG@10` sweep: `0.6849` at `0.0` vs `0.5930` at `1.0`; held-out `nfcorpus` `0.3228` vs `0.2966`, `fiqa` `0.2478` vs `0.1902`). Input to Phase 2 decision **D-001**.

## Scratch & Trace Ring
- `QueryScratch::for_engine(&engine)` preallocates all per-thread bitsets, analyzer buffers, lexical cursors, dense heaps, RRF arrays, and a `4,096`-entry `TraceRing` (`timestamp_ns: u64`, `stage: u16`, `a: u32`, `b: u32`).
- After warmup, `Engine::query` performs **zero heap allocations** (verified by the counting global allocator test `test_zero_heap_allocations_on_query_hot_path`).

## Running Parity & Speed Evaluation
```bash
cargo run --release -p kr-engine --example evaluate --locked -- /tmp/kr_eval models/static-bge-small-v1.krm
for ds in scifact nfcorpus; do
  for mode in bge_hybrid bge_dense bge_lexical static_hybrid; do
    PYTHONPATH=bench/harness python3 -m kr_bench score-run "$ds" "/tmp/kr_eval/${ds}_${mode}.trec"
  done
done
```
