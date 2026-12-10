# Parallel Lexical + Dense Retrieval Design (WPB-02B / Brief 213)

## 1. Shared Read-Only Data Needed by Both Workers
Prepared sequentially on the caller thread before worker dispatch:
- Immutable index state (`Arc<EngineCore>`): `segments: Vec<Segment>`, `meta: Vec<CachedSegmentMeta>`, `lex_stats: IndexLexicalStats`, `padded_dim: usize`.
- Query parameters: `k`, `lexical_candidates`, `dense_candidates`, `hnsw_ef`.
- Per-segment permission/tombstone/filter masks: `allowed_bitsets: Vec<Vec<u64>>` (built once in stage 1).

## 2. State Exclusive to Lexical Retrieval (Caller Thread)
- Inputs: `analyzer.tokens[..n_terms]` and `term_dfs[..n_terms]` (prepared before dispatch).
- Mutable scratch: `lex_scratch: LexicalScratch`, `seg_lex_hits: Vec<Bm25Hit>`, `lex_global: Vec<GlobalCand>`.

## 3. State Exclusive to Dense Retrieval (Worker Thread)
- Inputs: `q_i8: Vec<i8>` and `qscale: f32` (quantized before dispatch).
- Mutable scratch: `dense_scratch: DenseScratch`, `seg_dense_hits: Vec<DenseHit>`, `dense_global: Vec<GlobalCand>`.

## 4. Safe Ownership and Borrowing Boundaries (Zero `unsafe` in `kr-engine`)
- `Engine` wraps `core: Arc<EngineCore>` (immutable after construction).
- `QueryScratch` owns an optional persistent `DenseWorker` (`Option<DenseWorker>`), lazily spawned on first `threads == 2` parallel query.
- `DenseWorker` communicates over `Arc<(Mutex<DenseJobState>, Condvar)>` (standard library only, zero crates.io deps, zero `unsafe`).
- Before waking the worker, the caller copies `allowed_bitsets` and `q_i8` into pre-allocated slices inside `DenseJobState`, passes `Arc::clone(&self.core)` (`O(1)`, zero heap alloc), and sets `ready = true`.
- Caller executes lexical search on `scratch.lex_*` while the worker executes dense search on `DenseJobState.dense_*`.
- On completion, the worker sets `done = true` and notifies the condvar; caller waits until `done`, swaps `dense_global` back into `scratch.dense_global` (preserving pre-allocated capacity), and propagates any `FormatError`.
- Merge, global truncation, RRF fusion, result packing, and `TraceRing` recording happen sequentially after the join.

## 5. Scoped Per-Query Workers vs Persistent Reusable Worker
| Dimension | `std::thread::scope` (per-query) | Persistent 1-Worker + Caller (`threads=2`) |
| :--- | :--- | :--- |
| Thread creation | Spawns & joins 1 OS thread every query (~15–50 us) | Spawned once on first `threads=2` query; reused across queries |
| Heap allocations | Allocates `ScopeData`/thread packet per query | Zero heap allocations after warm-up (`CountingAlloc == 0`) |
| Synchronization | OS thread spawn + join futex | 1 mutex+condvar wakeup + 1 completion wait (~2–10 us) |
| Safety | Safe | Safe (`Arc<EngineCore>` + `Mutex` + `Condvar`, zero `unsafe`) |

Choice: **Persistent 1-worker + caller thread** inside `QueryScratch` (joined cleanly in `Drop`).

## 6. Allocation Behavior
- `threads=1`: zero heap allocations after warm-up (existing invariant).
- `threads=2`: after the one-time lazy worker spawn (warm-up), `DenseJobState` reuses pre-allocated `allowed_bitsets`, `q_i8`, `dense_scratch`, `seg_dense_hits`, and `dense_global` buffers -> **zero heap allocations on the warmed query hot path**.

## 7. Sequential Fallback Conditions
Parallel execution (`threads == 2`) is only used when ALL hold:
1. `spec.threads == 2`
2. Both `want_lex && n_terms > 0 && self.core.lex_stats.avgdl > 0.0` AND `want_dense` (if only one path is active, spawning/waking a worker adds pure overhead with zero overlap).
3. Total indexed chunks across segments `>= DEFAULT_PARALLEL_MIN_CHUNKS` (`1024` chunks: tiny corpora fall back to sequential execution since condvar round-trip exceeds overlap; all real corpora >= 1,024 chunks — NFCorpus 3,633, SciFact 5,183, Synth-10k, Synth-100k — execute in parallel).
