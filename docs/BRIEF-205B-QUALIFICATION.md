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
   - Query token encode + int8 quantization latency (`MaxSimReranker::encode_query`: WordPiece + transformer + per-token quantization),
   - MaxSim reranker latency (`p50`, `p95`, `p99`),
   - Combined retrieval + reranker latency (`p50`, `p95`, `p99`), measured from before `Engine::query` to after rerank.
3. **Storage (realistic distributions):**
   - Actual average and max stored token vectors per document on `SciFact` and `NFCorpus` (do **not** assume every document hits `max_tokens_per_doc` unless reporting a separate worst-case bound),
   - Actual multi-vector bytes/doc, total index bytes, and `%` overhead vs baseline segment without section `33`,
   - Distinguish **actual measured** segments from **arithmetic extrapolations** (e.g., 100k / 1M projections).
4. **Work & Allocations:** Shortlist size and scored document count. The warmed rerank path is covered by an allocation **test** (`CountingAlloc == 0`); per-query heap allocation counts in the qualification workload are **NOT MEASURED** and are not claimed.
5. **Environment policy:** Label all macOS timings `DEVELOPMENT REFERENCE ONLY`; official `KR-HW-1` Linux results remain `NOT MEASURED / BLOCKED` until run on a bench-ready Linux host.

## 5. Qualification Result (2026-12-12, corrected run `1797059200`)

**Outcome: NOT WORTH THE STORAGE/PERFORMANCE COST under the tested encoder. `MiniLM-L6-v2` token-vector MaxSim is NOT QUALIFIED for opt-in use. Provenance remains blocked (ADR-0011 Proposed).**

Every one of the `144` measured configurations loses `nDCG@10` against the unchanged Phase 1 hybrid baseline. No configuration is positive on either dataset. The `MiniLM-L6-v2` token vectors are not late-interaction trained, and this experiment does not show otherwise.

This is the **corrected** run. The first matrix (commits `58da6a5` / `558f850`) was invalidated by independent review because of three implementation defects; see §5.9. The values below replace it and must be the only numbers cited.

### 5.1 Measured baseline (unchanged Phase 1 hybrid)

`BM25 + HNSW int8 + RRF`, `lexical_candidates=100`, `dense_candidates=100`, `threads=1`, `k=100`, `bge-small-en-v1.5` cached vectors.

| Dataset | nDCG@10 | Recall@10 | Recall@100 | Hybrid p50 (ms) |
| :--- | ---: | ---: | ---: | ---: |
| `scifact` | `0.7301` | `0.8546` | `0.9683` | `1.107` |
| `nfcorpus` | `0.3627` | `0.1731` | `0.3120` | `0.449` |

Quality is identical to the first run (the baseline does not depend on the reranker fix). Baseline latency was re-measured on the corrected run and is used consistently in §5.4.

### 5.2 Quality matrix summary (all `144` runs)

| Dataset | Configs | Configs with `nDCG@10` gain | Best `nDCG@10` (delta) | Worst `nDCG@10` (delta) | Mean delta |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `scifact` | 72 | **0** | `0.6304` (`-0.0998`) | `0.2843` (`-0.4459`) | `-0.2371` |
| `nfcorpus` | 72 | **0** | `0.3368` (`-0.0259`) | `0.2059` (`-0.1568`) | `-0.0779` |

Best cells: `scifact` `normalize_tokens=true, shortlist=20, n_q=32, n_d=32`; `nfcorpus` `normalize_tokens=true, shortlist=20, n_q=16, n_d=32`. `normalize_tokens=false` is worse on both datasets (`scifact` best `0.5952`, `-0.1349`; `nfcorpus` best `0.3232`, `-0.0395`).

`Recall@10` was measured for all `144` cells. It is not omitted or approximated:

| Dataset | Best `Recall@10` (delta) | Worst `Recall@10` (delta) | Mean delta | Configs with gain |
| :--- | ---: | ---: | ---: | ---: |
| `scifact` | `0.7994` (`-0.0551`) | `0.4149` (`-0.4397`) | `-0.1814` | **0** |
| `nfcorpus` | `0.1660` (`-0.0072`) | `0.0869` (`-0.0862`) | `-0.0375` | **0** |

On `scifact`, the best `Recall@10` cell is `n_q=32, n_d=16` (`0.799444`), marginally above the best-`nDCG@10` cell's `Recall@10` at `n_q=32, n_d=32` (`0.799389`); both round to `0.7994`. On `nfcorpus`, best `Recall@10` is `n_q=8, n_d=32` (`0.165966`), while best `nDCG@10` is `n_q=16, n_d=32` (`0.336836`). Both datasets remain strongly negative.

`Recall@100` is unchanged everywhere (`0.9683` / `0.3120`) because the shortlist is drawn from the frozen baseline top-100 and reordering inside it cannot add or remove a relevant document.

### 5.3 Primary shortlist `top 50`, `normalize_tokens = true`

`scifact`:

| `n_q` | `n_d` | nDCG@10 | delta | Recall@10 | Recall@100 | Rerank p50/p95/p99 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 4 | 0.3865 | -0.3436 | 0.5790 | 0.9683 | 0.094 / 0.288 / 0.530 |
| 8 | 8 | 0.4569 | -0.2732 | 0.6422 | 0.9683 | 0.138 / 0.549 / 0.978 |
| 8 | 16 | 0.5305 | -0.1996 | 0.6613 | 0.9683 | 0.233 / 0.719 / 0.987 |
| 8 | 32 | 0.5347 | -0.1954 | 0.6848 | 0.9683 | 0.422 / 1.481 / 1.896 |
| 16 | 4 | 0.4430 | -0.2872 | 0.6329 | 0.9683 | 0.139 / 0.335 / 0.572 |
| 16 | 8 | 0.5094 | -0.2208 | 0.6918 | 0.9683 | 0.216 / 0.668 / 1.013 |
| 16 | 16 | 0.5849 | -0.1452 | 0.7304 | 0.9683 | 0.377 / 0.924 / 1.386 |
| 16 | 32 | 0.5925 | -0.1377 | 0.7440 | 0.9683 | 0.669 / 1.626 / 2.769 |
| 32 | 4 | 0.4560 | -0.2741 | 0.6266 | 0.9683 | 0.224 / 0.493 / 0.844 |
| 32 | 8 | 0.5315 | -0.1986 | 0.7081 | 0.9683 | 0.309 / 0.625 / 0.724 |
| 32 | 16 | 0.6028 | -0.1274 | 0.7517 | 0.9683 | 0.577 / 1.131 / 1.720 |
| 32 | 32 | 0.6224 | -0.1077 | 0.7851 | 0.9683 | 0.986 / 1.752 / 2.058 |

`nfcorpus`:

| `n_q` | `n_d` | nDCG@10 | delta | Recall@10 | Recall@100 | Rerank p50/p95/p99 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 4 | 0.2507 | -0.1120 | 0.1170 | 0.3120 | 0.082 / 0.218 / 0.372 |
| 8 | 8 | 0.2793 | -0.0834 | 0.1295 | 0.3120 | 0.117 / 0.353 / 0.445 |
| 8 | 16 | 0.3097 | -0.0529 | 0.1460 | 0.3120 | 0.210 / 0.621 / 0.951 |
| 8 | 32 | 0.3231 | -0.0396 | 0.1592 | 0.3120 | 0.366 / 1.069 / 1.462 |
| 16 | 4 | 0.2508 | -0.1119 | 0.1178 | 0.3120 | 0.084 / 0.271 / 0.494 |
| 16 | 8 | 0.2797 | -0.0830 | 0.1299 | 0.3120 | 0.129 / 0.412 / 0.521 |
| 16 | 16 | 0.3109 | -0.0518 | 0.1466 | 0.3120 | 0.242 / 0.626 / 0.909 |
| 16 | 32 | 0.3251 | -0.0376 | 0.1594 | 0.3120 | 0.428 / 1.103 / 1.450 |
| 32 | 4 | 0.2507 | -0.1120 | 0.1178 | 0.3120 | 0.083 / 0.273 / 0.371 |
| 32 | 8 | 0.2793 | -0.0834 | 0.1299 | 0.3120 | 0.130 / 0.406 / 0.626 |
| 32 | 16 | 0.3105 | -0.0522 | 0.1466 | 0.3120 | 0.229 / 0.651 / 0.791 |
| 32 | 32 | 0.3247 | -0.0380 | 0.1594 | 0.3120 | 0.407 / 1.048 / 1.298 |

Shortlist sensitivity (`delta nDCG@10`, best cell per size): `scifact` `top20 -0.0998`, `top50 -0.1077`, `top100 -0.1128`; `nfcorpus` `top20 -0.0259`, `top50 -0.0376`, `top100 -0.0429`. Smaller shortlists lose less because they replace a smaller part of a good baseline.

The full `144`-row matrix is committed as [`docs/205b-maxsim-matrix.csv`](205b-maxsim-matrix.csv) (all runs, not only the best cells).

### 5.4 Latency (macOS — **DEVELOPMENT REFERENCE ONLY**)

| Measurement | `scifact` p50/p95/p99 (ms) | `nfcorpus` p50/p95/p99 (ms) |
| :--- | ---: | ---: |
| Query token embedding (`n_q=32`, `normalize=true`) | `29.800 / 63.097 / 96.644` | `10.020 / 27.751 / 43.172` |
| MaxSim rerank (`S=50, n_q=32, n_d=32`) | `0.986 / 1.752 / 2.058` | `0.407 / 1.048 / 1.298` |
| Retrieval + rerank (`S=50, n_q=32, n_d=32`) | `2.139 / 3.752 / 5.033` | `0.933 / 2.127 / 2.676` |
| Retrieval + rerank (best-quality `S=20`; `scifact n_q=32,n_d=32`; `nfcorpus n_q=16,n_d=32`) | `1.550 / 2.949 / 4.140` | `0.680 / 1.610 / 2.207` |

- Combined retrieval-plus-rerank `p50/p95/p99` are measured for **all `144` cells** and retained in [`docs/205b-maxsim-matrix.csv`](205b-maxsim-matrix.csv) as `combined_p50_ms`, `combined_p95_ms`, and `combined_p99_ms`. The table above shows selected cells only; no combined value is imputed.
- Combined latency starts **before** `Engine::query` and ends after rerank, so it includes retrieval, the shortlist copy, query-token installation, and MaxSim rerank. In all `144` cells `combined_p50 >= retrieval_p50`; the earlier invalid matrix had `combined_p50 < retrieval_p50` in `120/144` cells because it timed rerank only.
- Query embedding is measured alone and is **not** folded into retrieval: it is roughly `10` to `30` ms p50 on this host.
- Retrieval + rerank excludes query embedding and is measured in paired runs after warm-up.
- The host is shared and not isolated, so `p95`/`p99` are noisy development references, not gate results.
- **Allocation test (not a workload allocation measurement):** `crates/kr-engine/tests/maxsim_rerank_tests.rs::warmed_rerank_is_allocation_free` asserts `CountingAlloc == 0` across `50` rerank calls after warm-up on a synthetic segment. This is a unit-test contract result only. Per-query heap allocation counts during the `SciFact`/`NFCorpus` qualification workload were **NOT MEASURED**; no workload allocation figure is claimed.

### 5.5 Storage (actual measured segments, realistic `title + text`)

| Dataset | Docs | Actual min / avg / max stored tokens | Baseline without s33 (B) | s33 cap 4 (B) | cap 8 (B) | cap 16 (B) | cap 32 (B) | Overhead cap 16 |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `scifact` | 5,183 | 32 / 32.00 / 32 | 2,403,744 | 8,085,552 | 16,129,568 | 32,217,600 | 64,393,664 | `+1340.31%` |
| `nfcorpus` | 3,633 | 24 / 32.00 / 32 | 1,686,304 | 5,667,552 | 11,305,968 | 22,582,800 | 45,131,808 | `+1339.20%` |

- The `cap 4/8/16/32` columns are section-33 bytes, not total segment bytes. `Baseline without s33` is the harness's **stripped chunk-only segment**, not the full dense + lexical + HNSW index. The reported overhead percentages are `(total segment bytes at that cap - baseline_no33_bytes) / baseline_no33_bytes`, because each cap total includes a small amount of non-section overhead in addition to section 33. For `scifact` cap 16, section/baseline alone is `32,217,600 / 2,403,744 = +1340.31%` to the shown precision; for `nfcorpus` cap 16 the harness reports `+1339.20%`, while section/baseline is `+1339.19%` (a `0.01` percentage-point difference).
- Against the **actual measured evaluation segment without section 33** (`70,659,360 - 64,393,664 = 6,265,696 B` for the cap-32 build), the `scifact` cap-32 section is `64,393,664 / 6,265,696 = +1027.7%`. The cap-4/8/16 full-index percentages would need those evaluation segments rebuilt; they are not reported as measured.
- These are **actual** bytes emitted by the built segments in the corrected qualification run, not extrapolations. The full evaluation segment (`scifact`, dense + lexical + section 33 + HNSW) is `70,659,360 B`, of which `64,393,664 B` is section 33. The section sizes are unchanged from the first run because they depend only on the token cap and dimension, not on the rerank bug.
- Realistic document distributions did **not** improve the picture: `SciFact` titles plus abstracts exceed `32` content tokens for every document, and `NFCorpus` stores `24`–`32` content tokens per document after special tokens are excluded (min/avg/max `24 / 31.995 / 32` in the raw storage JSONL). The average is the cap for `SciFact` and effectively the cap for `NFCorpus`.
- Bytes per document at cap `4/8/16/32`: `1,560 / 3,112 / 6,216 / 12,424` on `scifact` and `1,560 / 3,112 / 6,216 / 12,422` on `nfcorpus` (the stored token is a `4`-byte `f32` scale plus `384` int8 bytes plus amortised offsets).
- Arithmetic extrapolations are **not** reported as measurements. For reference only, the section size follows `72 + N * (8 + 388 * T)` bytes, which is the formula implemented by the writer; no 100k/1M segment was built for this brief.

### 5.6 Decision against the frozen criteria

- `specs/phase2-design.md` §11 reranker gate: "Adds at least `0.010` absolute `nDCG@10` on the multi-hop set or improves complete-evidence recall without violating the general retrieval regression bound; report quality, latency and memory together." Multi-hop was not measured in this brief, and the general retrieval regression bound (`0.005` absolute for a default configuration) is violated by every cell. This reranker therefore does not meet the gate even as an opt-in experiment, because it degrades the general sets it was tested on.
- No new numeric threshold is invented. The measured result supports the outcome **NOT WORTH THE STORAGE/PERFORMANCE COST** with `all-MiniLM-L6-v2` token vectors, and **BLOCKED BY MODEL QUALITY/PROVENANCE** for a production reranker.

### 5.7 Reproducibility record

- Command: `cargo run --release -p kr-engine --example maxsim_qualify --locked -- --krm bench/baselines/.cache/minilm-l6-v2-i8.krm --datasets scifact,nfcorpus --out /tmp/kr-205b-fixed2`
- Git commit: `686fd6534b005b6f395927778ef69bb9bdd33288` (`phase2/brief-205b-maxsim-qualification`) contains the implementation fixes and is the code used for this run. The evidence-document edits were made on the same working tree after the run; they do not affect the binary.
- Encoder: `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; `.krm` v2 int8 (`minilm-l6-v2-i8.krm`); `dim=384`; `padded_dim=384`.
- Model hashes: `config.json 953f9c0d…8b41`, `vocab.txt 07eced37…38a3`, `model.safetensors 53aa5117…d9db` (see [models.md](models.md)).
- Tokenizer: WordPiece, `max_seq_length=128`, `[CLS]`/`[SEP]` excluded (`include_special_tokens=false`), padding excluded, deterministic first-`k`.
- Datasets: cached `bench/datasets/scifact` (`corpus.jsonl` `7,979,375 B`) and `bench/datasets/nfcorpus` (`corpus.jsonl` `5,930,059 B`); `SciFact n=300` scored queries, `NFCorpus n=323`.
- Engine: `HNSW M=32, ef_construction=200, ef_search=64`, seed `1234`; lexical/dense candidates `100`; `threads=1`; `k=100`.
- Run ID: `1797059200` (Unix seconds at start, `2026-12-12T07:06:40Z`).
- Host: Intel Core i5-10210U, macOS `26.7.3`, x86_64; `rustc 1.100.0`; release profile; SIMD path `Avx2`. **DEVELOPMENT REFERENCE ONLY** — `KR-HW-1` Linux remains **NOT MEASURED / BLOCKED**.

### 5.8 Retained provenance and explicit gaps

- **Canonical committed record:** [`docs/205b-maxsim-matrix.csv`](205b-maxsim-matrix.csv) contains all `144` matrix rows with quality, `Recall@10`, `Recall@100`, deltas, rerank latency, retrieval `p50`, combined latency, scored-document count, average token counts, and kernel ISA. Raw provenance for the corrected run is committed alongside it: [`docs/205b-maxsim-matrix.jsonl`](205b-maxsim-matrix.jsonl) (all emitted fields, including retrieval `p95`/`p99` which the CSV projection omits), [`docs/205b-maxsim-storage.jsonl`](205b-maxsim-storage.jsonl), and [`docs/205b-maxsim-run.log`](205b-maxsim-run.log) (exact stdout).
- **Projection rule:** the CSV is generated from the raw JSONL by ordering rows as `scifact` before `nfcorpus`, `normalize_tokens=true` before `false`, then ascending `shortlist`, `query_token_cap`, and `doc_token_cap`, and dropping only `retrieval_p95_ms`/`retrieval_p99_ms`. No numeric value is changed, recomputed, or imputed.
- **NOT MEASURED:** per-query heap allocation counts in the qualification workload (only the synthetic allocation test exists), multi-hop quality, `FiQA` quality (embeddings intentionally not regenerated), any `100k`/`1M` projected segment, and official `KR-HW-1` Linux performance. No value in this document is filled in by estimation; unavailable metrics are marked **NOT MEASURED**.
- **Negative result preserved:** `0/144` configurations improve `nDCG@10`; `0/144` improve `Recall@10`. The outcome is **NOT QUALIFIED** for the tested `MiniLM-L6-v2` token-vector encoder.

### 5.9 Correction history (invalid first matrix)

The first matrix (implementation `58da6a5`, docs-only correction `558f850`) must **not** be cited. Independent review found three defects, all confirmed by code inspection and a standalone repro:

1. **Wrong rerank order and score attachment.** The in-place permutation applied the inverse of `order` for non-involutive permutations, and scores were assigned after reordering, so document ids and scores could be mismatched. A brute-force check failed `754` permutations for `n = 2..6`. Fixed in `686fd65`; regression test `rerank_applies_non_involutive_permutation_and_scores`.
2. **Wrong "combined" latency.** `comb_lat` started after `Engine::query`, so it measured rerank only. This is why the old matrix had `combined_p50 < retrieval_p50` in `120/144` cells. Fixed to start before retrieval; all `144` corrected cells now satisfy `combined_p50 >= retrieval_p50`.
3. **Special-token policy mismatch.** The protocol and this document require `include_special_tokens=false`, but the encoder entry point hardcoded `true`, so `[CLS]`/`[SEP]` consumed the token caps. Fixed with an explicit-policy entry point used by the reranker and harness; `NFCorpus` minimum stored content tokens changed from `26` to `24` as a result.

Additional review items fixed in `686fd65`: `set_query_tokens` returns an error instead of panicking on undersized buffers; harness output comments now say JSONL, not CSV; the unused-encoder comment was corrected. The old CSV values remain in git history only. They are superseded, not a second result.
