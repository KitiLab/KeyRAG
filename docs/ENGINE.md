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

## Opt-in MaxSim Reranker (Experimental, Brief 205-B)

`kr_engine::maxsim` is a separate, opt-in rerank stage. `Engine::query` is unchanged: it never calls MaxSim, and default ranking, fusion weights, candidate depths and `threads=1` are not affected.

Flow:
1. Run the normal hybrid query and take its `QueryHit` slice.
2. `MaxSimContext::prepare(&engine, encoder_dim, allow_unprovenanced)` validates section-33 provenance, dimension and padded dimension once per snapshot.
3. `MaxSimReranker::encode_query(text, query_token_cap, &mut scratch)` encodes query token vectors (WordPiece, `max_seq_len = 128`, special/padding tokens excluded, deterministic first-`k`).
4. `MaxSimReranker::rerank(&ctx, &mut hits, n, &mut scratch)` scores only the bounded shortlist with the int8 MaxSim kernel and sorts it.

Contracts:
- Deterministic tie-break: MaxSim score desc, then `segment_idx` asc, then `local_id` asc.
- Candidates outside the shortlist keep their baseline order and score.
- Any error (missing section 33, unprovenanced v1 without opt-in, dimension mismatch, malformed section) leaves the hit buffer untouched, so the baseline ranking is the fallback.
- Section-33 `version = 1` is unprovenanced (ADR-0011, Proposed). Production use must pass `allow_unprovenanced = false`; only offline ablations may opt in.
- `MaxSimRerankScratch` is preallocated. After warm-up, `rerank` performs zero heap allocations (test: `warmed_rerank_is_allocation_free`).

Qualification command and result:
```bash
cargo run --release -p kr-engine --example maxsim_qualify --locked -- \
  --krm bench/baselines/.cache/minilm-l6-v2-i8.krm \
  --datasets scifact,nfcorpus --out /tmp/kr-205b-fixed2
```
All `144` configurations lost `nDCG@10` against the Phase 1 hybrid baseline (best `scifact -0.0998`, best `nfcorpus -0.0259`), with section-33 storage overhead of `+336%` to `+2679%` on actual documents. See [BRIEF-205B-QUALIFICATION.md](BRIEF-205B-QUALIFICATION.md) §5. The reranker is not enabled by default and is not recommended for use.

## Running Parity & Speed Evaluation
```bash
cargo run --release -p kr-engine --example evaluate --locked -- /tmp/kr_eval models/static-bge-small-v1.krm
for ds in scifact nfcorpus; do
  for mode in bge_hybrid bge_dense bge_lexical static_hybrid; do
    PYTHONPATH=bench/harness python3 -m kr_bench score-run "$ds" "/tmp/kr_eval/${ds}_${mode}.trec"
  done
done
```
