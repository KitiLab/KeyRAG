# ADR-0006: Dense Index Structure (Phase 1)

- **Status:** Accepted
- **Date:** 2026-12-03
- **Deciders:** KeyRAG Phase 1 Builder (mechanical application of `specs/phase1-design.md` §7)

## Context

`specs/phase1-design.md` §7 defines four dense search candidates over `VEC_I8` (and `VEC_BIN`):
- **A (Exact):** `kr_i8_score_topk` flat int8 scan over all rows.
- **B (Prefilter):** `kr_hamming_scan_topk` over `VEC_BIN` keeping `oversample * k` candidates (`oversample` in `5, 10, 20, 50`), followed by `kr_i8_score_rows`.
- **C (IVF):** Seeded spherical k-means on dequantized vectors (`nlist` multiples of `2 * sqrt(n)`, `<= 15` iters); `C1` gather-rescore via `kr_i8_score_rows`, `C2` contiguous list-ordered vectors.
- **D (Graph):** Deterministic HNSW-style graph with flat per-level arrays, `kr_i8_score_rows` (with `_mm_prefetch`), `M` in `{16, 32}`, `efConstruction` in `{100, 200}`, `ef_search` in `{32, 64, 128, 256, 400}`.

### Dataset Note
`bench/baselines/.cache/embeddings/` contained cached `BAAI/bge-small-en-v1.5` (384-d) vectors for `scifact` (`5,183` docs, `300` test queries) and `nfcorpus` (`3,633` docs, `323` test queries). Because the `fiqa` embedding cache was not present, `scale-100k` (`100,000` vectors, `1,000` queries) and `scale-1M` (`1,000,000` vectors, `1,000` queries) were built from `scifact` + `nfcorpus` vectors with seeded Gaussian noise (`sigma = 0.0247`, cosine similarity `~ 0.90` to source) and renormalized. These scale-ups preserve real local geometry, not real large-scale cluster structure.

## Decision Rule (`specs/phase1-design.md` §7)

> Among candidates whose `recall@100` relative to exact (`A`) is at least `99.5%` on every dataset, pick the one with the lowest `p50` at `100k` (and report `1M`). If none qualifies at `100k`, pick the highest recall among those within `2x` of the best `p50` and record the gap.

## Measured Results (Single Thread, 5 Passes After Warmup, `k = 100`)

### Real Datasets (`scifact` & `nfcorpus`, plus Task `nDCG@10`)
- `scifact` `nDCG@10`: `A-exact` = **`0.7127`** (vs `dense-flat-faiss` `0.7127`), `B-prefilter(os=10)` = `0.7107`, `D-HNSW(M=16,ef=128)` = `0.7061`.
- `nfcorpus` `nDCG@10`: `A-exact` = **`0.3436`** (vs `dense-flat-faiss` `0.3437`), `B-prefilter(os=10)` = `0.3439`, `D-HNSW(M=16,ef=128)` = `0.3282`.

| Dataset | Candidate | Config | Recall@100 | p50 (ms) | p99 (ms) | Build (s) | Extra Bytes |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `scifact` | A-exact | - | 1.0000 | 0.1171 | 0.2381 | 0.00 | 0 |
| `scifact` | B-prefilter | os=10 | 0.9582 | 0.3743 | 0.6596 | 0.00 | 0 |
| `scifact` | B-prefilter | os=50 | 1.0000 | 0.8341 | 1.4990 | 0.00 | 0 |
| `scifact` | C1-IVF | nlist=144,nprobe=128 | 0.9999 | 0.1572 | 0.2625 | 0.47 | 242,496 |
| `scifact` | D-HNSW | M=32,efc=200,ef=256 | 0.9986 | 0.1723 | 0.3145 | 1.08 | 1,415,863 |
| `nfcorpus` | A-exact | - | 1.0000 | 0.0893 | 0.1015 | 0.00 | 0 |
| `nfcorpus` | B-prefilter | os=10 | 0.9385 | 0.3225 | 0.3514 | 0.00 | 0 |
| `nfcorpus` | B-prefilter | os=50 | 1.0000 | 0.5805 | 0.6145 | 0.00 | 0 |
| `nfcorpus` | C1-IVF | nlist=242,nprobe=128 | 0.9891 | 0.0954 | 0.1154 | 0.61 | 387,216 |
| `nfcorpus` | D-HNSW | M=32,efc=200,ef=400 | 0.9939 | 0.2065 | 0.2568 | 0.66 | 992,697 |
| `scale-100k` | A-exact | - | 1.0000 | 2.6659 | 4.1014 | 0.00 | 0 |
| `scale-100k` | B-prefilter | os=5 | 0.5834 | 2.0497 | 4.2630 | 0.00 | 0 |
| `scale-100k` | B-prefilter | os=10 | 0.6983 | 2.1818 | 2.6629 | 0.00 | 0 |
| `scale-100k` | B-prefilter | os=20 | 0.8062 | 2.7219 | 3.2025 | 0.00 | 0 |
| `scale-100k` | B-prefilter | os=50 | 0.9182 | 4.2059 | 4.6205 | 0.00 | 0 |
| `scale-100k` | C1-IVF | nlist=632,nprobe=64 | 0.9647 | 0.8842 | 1.1969 | 43.27 | 1,373,284 |
| `scale-100k` | C1-IVF | nlist=632,nprobe=128 | 0.9894 | 1.6568 | 1.9455 | 43.27 | 1,373,284 |
| `scale-100k` | C2-IVF-contig | nlist=632,nprobe=128 | 0.9894 | 1.9084 | 2.1266 | 44.95 | 40,173,284 |
| `scale-100k` | C1-IVF | nlist=1264,nprobe=128 | 0.9812 | 1.0449 | 1.2648 | 96.05 | 2,346,564 |
| `scale-100k` | D-HNSW | M=16,efc=100,ef=32 | 0.7539 | 0.1190 | 0.2407 | 15.38 | 15,328,996 |
| `scale-100k` | D-HNSW | M=16,efc=100,ef=400 | 0.9189 | 0.4104 | 0.6466 | 15.38 | 15,328,996 |
| `scale-100k` | D-HNSW | M=32,efc=200,ef=256 | 0.9737 | 0.4384 | 0.6754 | 46.74 | 27,712,296 |
| `scale-100k` | D-HNSW | M=32,efc=200,ef=400 | 0.9846 | 0.6614 | 1.0126 | 46.74 | 27,712,296 |
| `scale-1M` | A-exact | - | 1.0000 | 27.5643 | 30.0225 | 0.00 | 0 |
| `scale-1M` | B-prefilter | os=10 | 0.9806 | 18.0132 | 19.3994 | 0.00 | 0 |
| `scale-1M` | B-prefilter | os=50 | 0.9967 | 20.2971 | 21.9239 | 0.00 | 0 |
| `scale-1M` | D-HNSW | M=16,efc=100,ef=400 | 0.1537 | 0.0392 | 0.2264 | 90.95 | 153,290,324 |

## Decision

Select **Candidate A (`A-exact`: `kr_i8_score_topk` flat int8 scan)** for Phase 1.

- **Qualification:** `A-exact` is the only candidate achieving `recall@100 >= 99.5%` on every dataset (`1.0000` on `scifact`, `nfcorpus`, `scale-100k`, and `scale-1M`).
- **Format impact:** Zero new segment sections required; segment format remains v1.0.
- **G2 budget comparison (indicative thresholds: `scifact` `0.087 ms`, `nfcorpus` `0.058 ms` total hybrid search):**
  - `scifact` `A-exact` dense `p50` = `0.1171 ms` (1.35x indicative total hybrid threshold, measured in `NOT READY` thermal state).
  - `nfcorpus` `A-exact` dense `p50` = `0.0893 ms` (1.54x indicative total hybrid threshold, measured in `NOT READY` thermal state).
- **Consequence:** Zero extra index bytes beyond `VEC_I8` (keeping Gate G3 well under budget), zero build overhead, deterministic exact int8 ranking. HNSW with diversity heuristic (`select_neighbors_heuristic`) or IVF-PQ can be revisited in Phase 2 when segment sizes exceed ~50k–100k chunks.
