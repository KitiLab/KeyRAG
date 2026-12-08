# D-001 / ADR-0010: Query Encoder Strategy (WP-A Screening)

- **Status:** Open (no eligible candidate selected; FiQA not regenerated)
- **Date:** 2026-12-08
- **Scope:** Phase 2 WP-A (`Briefs 202–204`), `SPEC.md` §10 (`D-001`), `specs/phase2-design.md` §3

> **Measurement Boundary:** All latency measurements below were collected on Intel `x86_64` macOS Tahoe and are **DEVELOPMENT REFERENCE ONLY**. Official `KR-HW-1` Linux gate measurements remain **NOT MEASURED / BLOCKED** on this host.

## Context

Phase 1 showed that `StaticEmbedder` is fast (`0.548 ms` p50 on `scifact`) but does not improve hybrid retrieval (`nDCG@10`: `0.6849` `scifact`, `0.3229` `nfcorpus`, `0.2478` `fiqa` with `w_dense=0.0`) relative to the `BAAI/bge-small-en-v1.5` cached-vector reference (`0.7300`, `0.3635`, `0.3602`).

Per `specs/phase2-design.md` §3, we implemented the native C11/AVX2 tensor runtime (`KR-M01`), `.krm` v2 format, and `SmallTransformerEncoder` (`KR-M03`, `KR-M04`), and evaluated `sentence-transformers/all-MiniLM-L6-v2` (pinned revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, Apache-2.0) and its 4-layer and 2-layer ablations on the cached `scifact` and `nfcorpus` datasets (`--passes 3 --warmup 1 --seed 1234 --k 100 --allow-not-ready`, `HNSW M=32, efc=200, ef=64`, `w_lexical=1.0, w_dense=1.0`).

## Frozen Decision Rule (`specs/phase2-design.md` §3.5)

A candidate is eligible only if:
1. `nDCG@10` loss is `<= 0.020` absolute vs Phase 1 BGE-backed KeyRAG on **each** of `scifact` (`>= 0.7100`), `nfcorpus` (`>= 0.3435`), and `fiqa` (`>= 0.3402`).
2. `Recall@100` loss is `<= 0.020` absolute vs BGE-backed KeyRAG.
3. On `KR-HW-1` (4 physical cores), query-encoding `p50 <= 8 ms` and `p95 <= 15 ms`.

## Measured Results (`scifact` & `nfcorpus`)

### Retrieval Quality & End-to-End Latency (`kr_bench`, 1 thread, macOS dev ref)

| Dataset | Candidate | `nDCG@10` (delta vs P1 BGE) | `Recall@100` | `p50 (ms)` | `p95 (ms)` | `p99 (ms)` | `index_bytes` | Stable | Run ID |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `scifact` | `BGE-small` (`bge-cache`, search-only) | `0.7301` (`+0.0001`) | `0.9683` | `0.565` | `1.087` | `1.418` | `6,231,882` | `true` | `20261208T095549Z-5c3b94` |
| `scifact` | `StaticEmbedder` (`w_dense=1.0`) | `0.5707` (`-0.1593`) | `0.9280` | `0.605` | `1.207` | `1.527` | `6,231,882` | `true` | `20261208T095559Z-8279d0` |
| `scifact` | `MiniLM-L6-f32` (`cache`, search-only) | `0.7151` (`-0.0149`) | `0.9550` | `0.618` | `1.228` | `1.568` | `6,231,882` | `true` | `20261208T112603Z-1f3f11` |
| `scifact` | `MiniLM-L6-i8` (`embed_in_timer=true`) | **`0.7029` (`-0.0271`)** | `0.9550` | `12.948` | `24.781` | `30.737` | `6,231,882` | `true` | `20261208T095609Z-f785fa` |
| `scifact` | `MiniLM-L6-i8` (`embed_in_timer=false`) | `0.7029` (`-0.0271`) | `0.9550` | `1.754` | `3.449` | `4.380` | `6,231,882` | `true` | `20261208T101618Z-d57707` |
| `scifact` | `MiniLM-L4-i8` (`embed_in_timer=true`) | `0.3842` (`-0.3458`) | `0.9163` | `8.562` | `16.282` | `18.490` | `6,231,882` | `true` | `20261208T103651Z-1ede4a` |
| `scifact` | `MiniLM-L2-i8` (`embed_in_timer=true`) | `0.3595` (`-0.3705`) | `0.9097` | `8.082` | `18.315` | `24.072` | `6,231,882` | `true` | `20261208T104840Z-8d0b03` |
| `nfcorpus` | `BGE-small` (`bge-cache`, search-only) | `0.3627` (`-0.0008`) | `0.3121` | `0.170` | `0.409` | `0.516` | `4,512,114` | `true` | `20261208T112614Z-c7cee5` |
| `nfcorpus` | `StaticEmbedder` (`w_dense=1.0`) | `0.2921` (`-0.0714`) | `0.2643` | `0.178` | `0.427` | `0.548` | `4,512,114` | `true` | `20261208T112620Z-786281` |
| `nfcorpus` | `MiniLM-L6-f32` (`cache`, search-only) | `0.3521` (`-0.0114`) | `0.3213` | `0.187` | — | — | `4,512,114` | `true` | `20261208T114336Z-58340f` |
| `nfcorpus` | `MiniLM-L6-i8` (`embed_in_timer=true`) | `0.3524` (`-0.0111`) | `0.3206` | `3.864` | `8.110` | `10.482` | `4,512,114` | `true` | `20261208T112628Z-f680d5` |

### Query Encoding Latency (`encode_bench`, 300 SciFact queries x 2 iters, macOS dev ref)

| Variant | Model Size (bytes) | 1T `p50 / p95 / p99` (ms) | 2T `p50` (ms) / QPS | 4T `p50` (ms) / QPS |
| :--- | ---: | ---: | ---: | ---: |
| `MiniLM-L6-f32` | `90,593,664` | `28.564 / 52.305 / 63.860` | `36.992` / `48.7` | `82.520` / `43.0` |
| `MiniLM-L6-i8` | `58,828,992` | `11.061 / 21.448 / 25.094` | `13.264` / `136.1` | `19.502` / `175.3` |
| `MiniLM-L4-i8` | `55,218,944` | `9.377 / 18.566 / 23.139` | `10.743` / `162.1` | `16.833` / `186.0` |
| `MiniLM-L2-i8` | `51,608,896` | `4.064 / 8.070 / 9.479` | `4.701` / `374.7` | `6.941` / `496.1` |

### Quantization Drift (`MiniLM-L6-f32` vs `MiniLM-L6-i8`)

- **Vector cosine similarity (8-query parity suite):** `min_cos = 0.991813`, `mean_cos = 0.996570`, `max_abs = 2.676781e-2`.
- **`f32` vs ONNX reference:** `min_cos = 1.000000`, `mean_cos = 1.000000`, `max_abs = 2.048910e-7`.
- **Retrieval `nDCG@10` drift on `scifact`:** `0.7151 -> 0.7029` (`-0.0122`).

## Decision

1. **No candidate meets D-001.**
   - `MiniLM-L6-i8` fails the SciFact `nDCG@10` quality floor (`0.7029 < 0.7100`, `-0.0271` loss) and exceeds the `8 ms` p50 / `15 ms` p95 latency bounds on SciFact (`11.061 ms` / `21.448 ms` macOS dev ref).
   - `MiniLM-L6-f32` passes SciFact/NFCorpus quality (`0.7151`, `0.3521`), but its query encoding latency (`28.564 ms` p50 / `52.305 ms` p95 macOS dev ref) exceeds the `8 ms` / `15 ms` budget.
   - `MiniLM-L4-i8` and `MiniLM-L2-i8` ablations lose `>0.34` `nDCG@10` on SciFact because truncating layers without fine-tuning destroys the sentence-embedding space.
2. **Do not regenerate FiQA.** Per `specs/phase2-design.md` §3.3, because the primary candidate failed the `scifact` screen, FiQA (`~4.4 h`) is not regenerated.
3. **Retain current strategy:** Keep `BAAI/bge-small-en-v1.5` cached-vector path as the quality reference and `StaticEmbedder` as the fast control; do not ship `MiniLM` as the default encoder. Proceed to **WP-B** (lexical speed debt per `ADR-0009`).
4. **D-001 remains OPEN** until a candidate is evaluated across all three datasets (`scifact`, `nfcorpus`, `fiqa`) on bench-ready `KR-HW-1`.

## Revisit when

- A smaller distilled/QAT transformer or intra-query blocked GEMM kernel achieves `<= 8 ms` p50 / `<= 15 ms` p95 on `KR-HW-1` (4 physical cores) without exceeding `0.020` `nDCG@10` loss on `scifact`, `nfcorpus`, and `fiqa`.
