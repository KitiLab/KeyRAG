# Brief 205-B — MaxSim Reranker Qualification Protocol

## 1. Objective & Baseline

Evaluate whether late-interaction MaxSim reranking over `SEC_MULTI_VEC` (`33`) improves retrieval quality enough to justify its latency and storage cost, compared against the **unchanged Phase 1 hybrid baseline** (`BM25 + HNSW int8 + RRF`, `lexical_candidates=100`, `dense_candidates=100`, `threads=1`).

## 2. Provenance & Fixed Experiment Settings

- **Encoder:** `sentence-transformers/all-MiniLM-L6-v2` (immutable revision & SHA-256 pinned in `docs/models.md`; `dim = 384`, `padded_dim = 384`).
- **Caveat:** MiniLM is trained for mean-pooled sentence embeddings, not late interaction.
- **Tokenizer & Special-Token Policy:** WordPiece (`max_seq_length = 128`), `include_special_tokens = false` (`[CLS]`/`[SEP]` excluded), padding tokens (`attention_mask == 0`) excluded.
- **Token Selection Policy:** Deterministic `first_k` content tokens up to the configured cap.
- **Quantization:** Symmetric per-token `int8` in `[-127, 127]` (`-128` forbidden), finite positive `f32` scale per token, `KR_MAXSIM_MAX_DIM = 133120`.
- **Datasets:** Existing cached `SciFact` and `NFCorpus` first. **Do not** regenerate `FiQA` embeddings without explicit owner approval.

## 3. Qualification Matrix

Evaluate the full grid on `SciFact` and `NFCorpus` (`k = 10` and `k = 100`, fixed seed):

- **Candidate shortlist:** `top 50` (primary); optional `top 20` / `top 100` sensitivity.
- **Query token caps (`n_q`):** `8`, `16`, `32`.
- **Document token caps (`n_d`):** `4`, `8`, `16`, `32`.
- **Token normalization:** Distinct runs for `normalize_tokens = true` and `normalize_tokens = false`.

## 4. Required Measurements & Reporting Rules

For every matrix cell, record:

1. **Quality:** `nDCG@10`, `Recall@10`, `Recall@100`, and exact delta vs Phase 1 hybrid baseline.
2. **Latency (separated):**
   - Query token-embedding latency (`encode_token_vectors_f32`),
   - MaxSim reranker latency (`p50`, `p95`, `p99`),
   - Combined retrieval + reranker latency (`p50`, `p95`, `p99`).
3. **Storage (realistic distributions):**
   - Actual average and max stored token vectors per document on `SciFact` and `NFCorpus` (do **not** assume every document hits `max_tokens_per_doc` unless reporting a separate worst-case bound),
   - Actual multi-vector bytes/doc, total index bytes, and `%` overhead vs baseline segment without section `33`,
   - Distinguish **actual measured** segments from **arithmetic extrapolations** (e.g., 100k / 1M projections).
4. **Work & Allocations:** Shortlist size and scored document count. The warmed rerank path is covered by an allocation **test** (`CountingAlloc == 0`); per-query heap allocation counts in the qualification workload are **NOT MEASURED** and are not claimed.
5. **Environment policy:** Label all macOS timings `DEVELOPMENT REFERENCE ONLY`; official `KR-HW-1` Linux results remain `NOT MEASURED / BLOCKED` until run on a bench-ready Linux host.

## 5. Qualification Result (2026-12-11, run `1796973977`)

**Outcome: NOT WORTH THE STORAGE/PERFORMANCE COST under the tested encoder. `MiniLM-L6-v2` token-vector MaxSim is NOT QUALIFIED for opt-in use. Provenance remains blocked (ADR-0011 Proposed).**

Every one of the `144` measured configurations loses `nDCG@10` against the unchanged Phase 1 hybrid baseline. No configuration is positive on either dataset. The `MiniLM-L6-v2` token vectors are not late-interaction trained, and this experiment does not show otherwise.

### 5.1 Measured baseline (unchanged Phase 1 hybrid)

`BM25 + HNSW int8 + RRF`, `lexical_candidates=100`, `dense_candidates=100`, `threads=1`, `k=100`, `bge-small-en-v1.5` cached vectors.

| Dataset | nDCG@10 | Recall@10 | Recall@100 | Hybrid p50 (ms) |
| :--- | ---: | ---: | ---: | ---: |
| `scifact` | `0.7301` | `0.8546` | `0.9683` | `1.351` |
| `nfcorpus` | `0.3627` | `0.1731` | `0.3120` | `0.274` |

### 5.2 Quality matrix summary (all `144` runs)

| Dataset | Configs | Configs with `nDCG@10` gain | Best `nDCG@10` (delta) | Worst `nDCG@10` (delta) | Mean delta |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `scifact` | 72 | **0** | `0.6001` (`-0.1300`) | `0.2623` (`-0.4678`) | `-0.2749` |
| `nfcorpus` | 72 | **0** | `0.3243` (`-0.0384`) | `0.1836` (`-0.1791`) | `-0.0924` |

Best cells: `scifact` `normalize_tokens=true, shortlist=20, n_q=32, n_d=32`; `nfcorpus` `normalize_tokens=true, shortlist=20, n_q=16, n_d=16`. `normalize_tokens=false` is worse on both datasets (`scifact` best `0.5579`, `-0.1723`; `nfcorpus` best `0.3163`, `-0.0464`).

`Recall@10` was measured for all `144` cells and is also negative in every cell. It is not omitted or approximated:

| Dataset | Best `Recall@10` (delta) | Worst `Recall@10` (delta) | Mean delta | Configs with gain |
| :--- | ---: | ---: | ---: | ---: |
| `scifact` | `0.7718` (`-0.0828`) | `0.3929` (`-0.4617`) | `-0.2277` | **0** |
| `nfcorpus` | `0.1620` (`-0.0111`) | `0.0845` (`-0.0886`) | `-0.0400` | **0** |

The best `Recall@10` cells are the same configurations as the best `nDCG@10` cells (`scifact` `normalize=true, S=20, n_q=32, n_d=32`; `nfcorpus` `normalize=true, S=20, n_q=16, n_d=16`).

`Recall@100` is unchanged everywhere (`0.9683` / `0.3120`) because the shortlist is drawn from the frozen baseline top-100 and reordering inside it cannot add or remove a relevant document.

### 5.3 Primary shortlist `top 50`, `normalize_tokens = true`

`scifact`:

| `n_q` | `n_d` | nDCG@10 | delta | Recall@10 | Recall@100 | Rerank p50/p95/p99 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 4 | 0.3848 | -0.3453 | 0.5591 | 0.9683 | 0.088 / 0.163 / 3.130 |
| 8 | 8 | 0.4293 | -0.3009 | 0.5906 | 0.9683 | 0.109 / 0.198 / 0.273 |
| 8 | 16 | 0.4899 | -0.2402 | 0.6280 | 0.9683 | 0.191 / 0.307 / 0.363 |
| 8 | 32 | 0.4787 | -0.2515 | 0.6385 | 0.9683 | 0.311 / 0.463 / 0.573 |
| 16 | 4 | 0.4332 | -0.2969 | 0.6181 | 0.9683 | 0.108 / 0.166 / 0.243 |
| 16 | 8 | 0.4680 | -0.2622 | 0.6243 | 0.9683 | 0.183 / 0.285 / 0.395 |
| 16 | 16 | 0.5475 | -0.1826 | 0.7167 | 0.9683 | 0.299 / 0.460 / 0.564 |
| 16 | 32 | 0.5518 | -0.1784 | 0.7098 | 0.9683 | 0.508 / 0.719 / 0.856 |
| 32 | 4 | 0.4313 | -0.2989 | 0.6252 | 0.9683 | 0.138 / 0.208 / 0.285 |
| 32 | 8 | 0.4812 | -0.2489 | 0.6292 | 0.9683 | 0.226 / 0.390 / 0.553 |
| 32 | 16 | 0.5705 | -0.1597 | 0.7243 | 0.9683 | 0.381 / 0.581 / 0.785 |
| 32 | 32 | 0.5792 | -0.1510 | 0.7340 | 0.9683 | 0.681 / 1.001 / 1.248 |

`nfcorpus`:

| `n_q` | `n_d` | nDCG@10 | delta | Recall@10 | Recall@100 | Rerank p50/p95/p99 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 4 | 0.2398 | -0.1229 | 0.1164 | 0.3120 | 0.059 / 0.105 / 0.155 |
| 8 | 8 | 0.2677 | -0.0950 | 0.1331 | 0.3120 | 0.088 / 0.152 / 0.207 |
| 8 | 16 | 0.2894 | -0.0732 | 0.1373 | 0.3120 | 0.140 / 0.209 / 0.304 |
| 8 | 32 | 0.3012 | -0.0615 | 0.1439 | 0.3120 | 0.284 / 0.452 / 0.660 |
| 16 | 4 | 0.2389 | -0.1238 | 0.1194 | 0.3120 | 0.061 / 0.133 / 0.192 |
| 16 | 8 | 0.2662 | -0.0964 | 0.1305 | 0.3120 | 0.088 / 0.156 / 0.239 |
| 16 | 16 | 0.2942 | -0.0685 | 0.1419 | 0.3120 | 0.159 / 0.277 / 0.346 |
| 16 | 32 | 0.3081 | -0.0546 | 0.1476 | 0.3120 | 0.299 / 0.538 / 0.684 |
| 32 | 4 | 0.2383 | -0.1244 | 0.1175 | 0.3120 | 0.195 / 0.965 / 9.381 |
| 32 | 8 | 0.2659 | -0.0968 | 0.1305 | 0.3120 | 0.278 / 1.452 / 6.858 |
| 32 | 16 | 0.2939 | -0.0688 | 0.1419 | 0.3120 | 0.496 / 4.196 / 13.611 |
| 32 | 32 | 0.3080 | -0.0547 | 0.1470 | 0.3120 | 0.920 / 7.059 / 17.680 |

Shortlist sensitivity (`delta nDCG@10`, best cell per size): `scifact` `top20 -0.1300`, `top50 -0.1510`, `top100 -0.1439`; `nfcorpus` `top20 -0.0384`, `top50 -0.0546`, `top100 -0.0665`. Smaller shortlists lose less because they replace a smaller part of a good baseline.

The full `144`-row matrix is committed as [`docs/205b-maxsim-matrix.csv`](205b-maxsim-matrix.csv) (all runs, not only the best cells).

### 5.4 Latency (macOS — **DEVELOPMENT REFERENCE ONLY**)

| Measurement | `scifact` p50/p95/p99 (ms) | `nfcorpus` p50/p95/p99 (ms) |
| :--- | ---: | ---: |
| Query token embedding (`n_q=32`, `normalize=true`) | `17.290 / 33.643 / 40.984` | `41.004 / 98.511 / 154.124` |
| MaxSim rerank (`S=50, n_q=32, n_d=32`) | `0.681 / 1.001 / 1.248` | `0.920 / 7.059 / 17.680` |
| Retrieval + rerank (`S=50, n_q=32, n_d=32`) | `0.668 / 1.094 / 1.310` | `0.973 / 7.210 / 21.826` |
| Retrieval + rerank (`S=20`; `scifact n_q=32,n_d=32`; `nfcorpus n_q=16,n_d=16`) | `0.287 / 0.503 / 0.742` | `0.081 / 0.172 / 0.246` |

- Combined retrieval-plus-rerank `p50/p95/p99` are measured for **all `144` cells** and retained in [`docs/205b-maxsim-matrix.csv`](205b-maxsim-matrix.csv) as `combined_p50_ms`, `combined_p95_ms`, and `combined_p99_ms`. The table above shows selected cells only; no combined value is imputed.
- The `S=20` row uses each dataset's best-quality cell, which has a different token cap on `nfcorpus` (`n_q=16, n_d=16`). The exact configuration is stated in the row label.
- Query embedding is measured alone and is **not** folded into retrieval: it is roughly `17` to `41` ms p50 on this host.
- Retrieval + rerank excludes query embedding and is measured in paired runs after warm-up.
- The `nfcorpus` `p99` tail is noisy because the host was shared during the run (CPU use fell to ~60%). The numbers are development references, not gate results.
- **Allocation test (not a workload allocation measurement):** `crates/kr-engine/tests/maxsim_rerank_tests.rs::warmed_rerank_is_allocation_free` asserts `CountingAlloc == 0` across `50` rerank calls after warm-up on a synthetic segment. This is a unit-test contract result only. Per-query heap allocation counts during the `SciFact`/`NFCorpus` qualification workload were **NOT MEASURED**; no workload allocation figure is claimed.

### 5.5 Storage (actual measured segments, realistic `title + text`)

| Dataset | Docs | Actual min / avg / max stored tokens | Baseline without s33 (B) | s33 cap 4 (B) | cap 8 (B) | cap 16 (B) | cap 32 (B) | Overhead cap 16 |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `scifact` | 5,183 | 32 / 32.00 / 32 | 2,403,744 | 8,085,552 | 16,129,568 | 32,217,600 | 64,393,664 | `+1340.31%` |
| `nfcorpus` | 3,633 | 26 / 32.00 / 32 | 1,686,304 | 5,667,552 | 11,305,968 | 22,582,800 | 45,131,808 | `+1339.19%` |

- The `cap 4/8/16/32` columns are section-33 bytes, not total segment bytes. `Baseline without s33` is the no-section-33 segment used for the overhead ratio, so `overhead = (baseline + section - baseline) / baseline = section / baseline`. For example, `scifact` cap 16 is `32,217,600 / 2,403,744 = +1340.31%`.
- These are **actual** bytes emitted by the built segments in the qualification run, not extrapolations. The full evaluation segment (`scifact`, dense + lexical + section 33 + HNSW) is `70,659,360 B`, of which `64,393,664 B` is section 33.
- Realistic document distributions did **not** improve the picture: `SciFact` titles plus abstracts exceed `32` content tokens for every document, and `NFCorpus` uses `26`–`32`. Actual average equals the cap in both datasets.
- Bytes per document at cap `4/8/16/32`: `1,560 / 3,112 / 6,216 / 12,424` on `scifact` and `1,560 / 3,112 / 6,216 / 12,423` on `nfcorpus` (the stored token is `1` scale byte plus `384` int8 bytes plus amortised offsets).
- Arithmetic extrapolations are **not** reported as measurements. For reference only, the section size follows `72 + N * (8 + 388 * T)` bytes, which is the formula implemented by the writer; no 100k/1M segment was built for this brief.

### 5.6 Decision against the frozen criteria

- `specs/phase2-design.md` §11 reranker gate: "Adds at least `0.010` absolute `nDCG@10` on the multi-hop set or improves complete-evidence recall without violating the general retrieval regression bound; report quality, latency and memory together." Multi-hop was not measured in this brief, and the general retrieval regression bound (`0.005` absolute for a default configuration) is violated by every cell. This reranker therefore does not meet the gate even as an opt-in experiment, because it degrades the general sets it was tested on.
- No new numeric threshold is invented. The measured result supports the outcome **NOT WORTH THE STORAGE/PERFORMANCE COST** with `all-MiniLM-L6-v2` token vectors, and **BLOCKED BY MODEL QUALITY/PROVENANCE** for a production reranker.

### 5.7 Reproducibility record

- Command: `cargo run --release -p kr-engine --example maxsim_qualify --locked -- --krm bench/baselines/.cache/minilm-l6-v2-i8.krm --datasets scifact,nfcorpus --out /tmp/kr-205b`
- Git commit: `58da6a5e7b28c9dd17e2206b0df75226b8c7ff72` (`phase2/brief-205b-maxsim-qualification`) is the implementation and measurement commit. Later commits on the branch are documentation/evidence-record corrections only and do not rerun or change the matrix.
- Encoder: `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; `.krm` v2 int8 (`minilm-l6-v2-i8.krm`); `dim=384`; `padded_dim=384`.
- Model hashes: `config.json 953f9c0d…8b41`, `vocab.txt 07eced37…38a3`, `model.safetensors 53aa5117…d9db` (see [models.md](models.md)).
- Tokenizer: WordPiece, `max_seq_length=128`, `[CLS]`/`[SEP]` excluded, padding excluded, deterministic first-`k`.
- Datasets: cached `bench/datasets/scifact` (`corpus.jsonl` `7,979,375 B`) and `bench/datasets/nfcorpus` (`corpus.jsonl` `5,930,059 B`); `SciFact n=300` scored queries, `NFCorpus n=323`.
- Engine: `HNSW M=32, ef_construction=200, ef_search=64`, seed `1234`; lexical/dense candidates `100`; `threads=1`; `k=100`.
- Run ID: `1796973977` (Unix seconds at start).
- Host: Intel Core i5-10210U, macOS `26.7.3`, x86_64; `rustc 1.100.0`; release profile; SIMD path `Avx2`. **DEVELOPMENT REFERENCE ONLY** — `KR-HW-1` Linux remains **NOT MEASURED / BLOCKED**.

### 5.8 Retained provenance and explicit gaps

- **Canonical committed record:** [`docs/205b-maxsim-matrix.csv`](205b-maxsim-matrix.csv) contains all `144` matrix rows with quality, `Recall@10`, `Recall@100`, deltas, rerank latency, retrieval `p50`, combined latency, scored-document count, average token counts, and kernel ISA. This document records the run-level settings, storage rows, and decisions.
- **Transient run outputs:** the example writes `maxsim-matrix.jsonl` and `maxsim-storage.jsonl` under the `--out` directory. For run `1796973977` that was `/tmp/kr-205b`; those raw JSONL files and the run stdout were not committed and are no longer present. The CSV is the committed projection of `maxsim-matrix.jsonl` (it carries the `p50` retrieval column but not the emitted retrieval `p95`/`p99`). The storage table preserves the values emitted to `maxsim-storage.jsonl`; its arithmetic is checked in §5.5.
- **Recorded, not recomputed:** the query-token-embedding latencies in §5.4 are the values printed by run `1796973977`. They are preserved as recorded; no new run was made for this evidence-record pass.
- **NOT MEASURED:** per-query heap allocation counts in the qualification workload (only the synthetic allocation test exists), multi-hop quality, `FiQA` quality (embeddings intentionally not regenerated), any `100k`/`1M` projected segment, and official `KR-HW-1` Linux performance. No value in this document is filled in by estimation; unavailable metrics are marked **NOT MEASURED**.
- **Negative result preserved:** `0/144` configurations improve `nDCG@10`; `0/144` improve `Recall@10`. The outcome is **NOT QUALIFIED** for the tested `MiniLM-L6-v2` token-vector encoder.
