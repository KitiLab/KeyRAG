# Phase 1 Exit Gate Specification

Status: **approved by the owners' delegate (2026-12-03)**

> **Phase 1 closure note:** Phase 1 closed with **G1 PASS**, **G3 PASS**, **G4 PASS**, **G5 PASS**, and **G2 FAIL (0/4)**. Per [ADR-0009](../docs/decisions/0009-carry-lexical-speed-debt.md), the G2 thresholds below remain unchanged and the lexical speed debt is carried into Phase 2.

Phase 1 (Text Hybrid Core) is complete only when all five gates (**G1–G5**) pass on `main` and are recorded by the independent reviewer.

## G1: Engine Parity (Quality)

Fed the **same cached `BAAI/bge-small-en-v1.5` vectors** (`bench/baselines/.cache/embeddings/<dataset>-<revision>/`), the KeyRAG engine achieves hybrid `ndcg@10` within `0.01` below `hybrid-rrf` (`bge-small-en-v1.5`):

- Formula: `keyrag_ndcg@10 >= hybrid_rrf_ndcg@10 - 0.01`
- **`scifact`**: `0.7167 - 0.01 = 0.7067` (`keyrag_ndcg@10 >= 0.7067`)
- **`nfcorpus`**: `0.3607 - 0.01 = 0.3507` (`keyrag_ndcg@10 >= 0.3507`)
- **`fiqa`**: `hybrid_rrf_ndcg@10 - 0.01` (once overnight `scripts/baselines-fiqa-bge.sh` completes)

### G1b: Fast-Encoder Cost (Reported, Not Gated)

- KeyRAG with `StaticEmbedder` is measured on `scifact`, `nfcorpus`, and `fiqa`, with the `ndcg@10` delta relative to **G1** reported alongside it.

## G2: Speed

Status: **revised 2026-12-03 (approved by the owners' delegate)** — the original 10% bar was set before measuring memory bandwidth (exact int8 scanning alone costs ~`0.117 ms` at 5k vectors).

- **T1 (Phase 1 pass):** KeyRAG hot-path (`search` only, equivalent to `embed_in_timer=false`) `p50 <= 25%` of `hybrid-rrf` search-only `p50` on `scifact`, `nfcorpus`, and `fiqa`, and `p50 <= 50%` on `synth-100000`:
  - `scifact`: `<= 0.25 * 0.870 ms = 0.218 ms`
  - `nfcorpus`: `<= 0.25 * 0.581 ms = 0.145 ms`
  - `fiqa`: `<= 0.25 * 3.946 ms = 0.987 ms`
  - `synth-100000`: `<= 0.50 * 2.029 ms = 1.015 ms`
- **T2 (Stretch, carried into Phase 2):** the original `10%` bar (`<= 0.087 ms` `scifact`, `<= 0.058 ms` `nfcorpus`, `<= 0.395 ms` `fiqa`, `<= 0.203 ms` `synth-100000`).

<details>
<summary>Original G2 text (historical, superseded 2026-12-03 by T1/T2 above)</summary>

> KeyRAG hot-path (`search` only, equivalent to `embed_in_timer=false`) `p50 <= 10%` of `hybrid-rrf` search-only `p50` on `synth-100000` and on each real dataset. Baseline and KeyRAG are measured **back to back in paired runs** in the same bench-ready session; the absolute millisecond thresholds below are indicative only. End-to-end latency including query embedding is **reported** next to it, not gated until decision **D-001** is settled.
> - Formula: `keyrag_p50_ms <= 0.10 * hybrid_rrf_search_only_p50_ms`
> - `synth-100000`: `0.10 * 2.029 ms = 0.203 ms` (`<= 0.203 ms`)
> - `scifact`: `0.10 * 0.870 ms = 0.087 ms` (`<= 0.087 ms`)
> - `nfcorpus`: `0.10 * 0.581 ms = 0.058 ms` (`<= 0.058 ms`)
> - `fiqa`: `0.10 * hybrid_rrf_search_only_p50_ms`

</details>

## G3: Memory

KeyRAG `index_bytes <= 1.0 * (bm25_index_bytes + faiss_index_bytes)` on each dataset, compared **like for like**:
- **Baseline `index_bytes` coverage** (inspected from adapters):
  - `bm25-tantivy`: Tantivy on-disk index directory (`doc_id` stored, `body` not stored).
  - `dense-flat-faiss` / `dense-hnsw-faiss`: FAISS in-memory vector/graph estimate only (no `doc_id`, no text).
  - `hybrid-rrf`: Tantivy directory (`doc_id` stored, no `body`) + FAISS HNSW estimate.
- **KeyRAG comparable figure:** excludes `TEXTS` and `TITLES` (no baseline stores document content), and includes `DOC_IDS` only when comparing against baselines whose index stores `doc_id` (`bm25-tantivy`, `hybrid-rrf`).
- Note: `index_bytes` is deterministic, so the thermal state of the measuring run does not matter.

- Formula: `keyrag_index_mib <= 1.0 * (bm25_tantivy_mib + dense_hnsw_faiss_mib)`
- **`scifact`**: `2.65 + 8.86 = 11.51 MiB` (`<= 11.51 MiB`)
- **`nfcorpus`**: `1.97 + 6.21 = 8.18 MiB` (`<= 8.18 MiB`)
- **`synth-100000`**: `25.94 + 170.90 = 196.84 MiB` (`<= 196.84 MiB`)
- **`fiqa`**: `17.36 MiB + dense_hnsw_faiss_mib` (once overnight `scripts/baselines-fiqa-bge.sh` completes)

## G4: Correctness

- Differential tests (`kr-kernels`), fuzz tests (`kr-format`), crash/fault-injection tests (`kr-index`), and all CI gates (`rust`, `c` with ASan+UBSan, `miri`, `policy` `R1–R9`, `check-abi.sh`, `ci-ok`) pass green.

## G5: Reproducibility

- An independent re-run with identical `--seed` reproduces retrieval quality (`ndcg@10`, `recall@100`) **exact-match** and `p50` latency within **15%**.
