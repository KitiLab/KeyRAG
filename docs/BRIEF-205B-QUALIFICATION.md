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
4. **Work & Allocations:** Shortlist size, scored document count, and warmed query-path heap allocation count (`CountingAlloc == 0`).
5. **Environment policy:** Label all macOS timings `DEVELOPMENT REFERENCE ONLY`; official `KR-HW-1` Linux results remain `NOT MEASURED / BLOCKED` until run on a bench-ready Linux host.
