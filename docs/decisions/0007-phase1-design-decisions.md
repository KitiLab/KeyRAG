# D-0007: Phase 1 Design Decisions (D1–D13)

## Title
Phase 1 Design Decisions (D1–D13)

## Status
Accepted (2026-12-03)

## Context
Phase 1 builds the KeyRAG text hybrid core (`kr-kernels`, `kr-format`, `kr-index`, `kr-engine`, `kr-models`, `kr-capi`, `kr-cli`) under zero crates.io dependencies (`D-003`) and strict `unsafe` quarantine (`R3`), targeting the gates in [specs/phase1-gate.md](../../specs/phase1-gate.md).

## Options
Each architectural choice in [specs/phase1-design.md](../../specs/phase1-design.md) §2 (`D1`–`D13`) was evaluated against memory bandwidth, determinism, policy rules (`R1`–`R9`), and baseline parity.

## Decision
Accept `D1`–`D13` from [specs/phase1-design.md](../../specs/phase1-design.md) §2:
- **D1:** Segment-local `u32` document IDs; global address `(segment, local_id)`; external UTF-8 string IDs in `DOC_IDS`.
- **D2:** Open-addressing hash table (`DICT`) using `fmix64(fnv1a64)` with fixed seed, rather than an FST.
- **D3:** Postings in 128-doc bit-packed delta/tf blocks with skip entries carrying block-max bounds; BM25 `k1=1.2, b=0.75` baked into `SEG_META`.
- **D4:** Dense vectors stored as `int8` (`-127..=127`, `-128` forbidden) with per-vector `f32` scale plus 1-bit sign codes; `f32` copy optional.
- **D5:** Dense ANN structure (`D-006`, reserved `0006-dense-structure.md`) chosen in WP2 via measured recall@100 / p50 experiment.
- **D6:** Roaring-style compressed bitmaps (array + bitmap containers) for permissions and tombstones.
- **D7:** In-tree CRC32C (Castagnoli) checksums (table-driven scalar + SSE4.2).
- **D8:** Hybrid retrieval = BM25 top 100 + dense top 100 fused with RRF (`k = 60`).
- **D9:** Query vectors from caller (cached `bge-small` for G1) or `StaticEmbedder` (reported as G1b).
- **D10:** Lifecycle = manifest + WAL + in-memory buffer + tiered merging + snapshot `Arc` readers.
- **D11:** Text analysis matching `tantivy` `en_stem` (non-alnum split, lowercase, drop `>40` chars, English Porter2).
- **D12:** Native Rust `kr-adapter/1` benchmark adapter (`bench/baselines/keyrag/`).
- **D13:** `unsafe` quarantined to `kr-kernels`, `kr-capi`, and `mmap*.rs` inside `kr-format` (`R3`).

## Consequences
- `specs/segment-format.md` and `specs/kernels.md` lock byte layouts and C signatures before WP1b/WP1c code.
- `SPEC.md` and `specs/phase1-gate.md` are amended per design §14 (`KR-L04`, `KR-K02`, `KR-F02`, G2 paired runs, G3 like-for-like index bytes).

## Revisit when
- Phase 2 introduces transformer encoders (`D-001`), multimodal edges (`D-002`), or format major v2.
