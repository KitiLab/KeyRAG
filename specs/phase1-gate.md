# Phase 1 Exit Gate Specification

Phase 1 (Text Hybrid Core) is complete only when all five gates (**G1–G5**) pass on `main` and are recorded by the independent reviewer.

## G1: Correctness & Differential Tests

- Every optimized SIMD/AVX2 kernel in `kr-kernels` has a scalar reference implementation and a differential test verifying bit-exactness (integer kernels) or `<= 1e-5` tolerance (float kernels).
- `kr-engine` BM25, dense HNSW, and RRF hybrid retrieval match reference quality on `scifact`, `nfcorpus`, and `fiqa`:
  - BM25 nDCG@10 within `±0.02` of `bm25-tantivy` (`0.6859` / `0.3158` / `0.2383`).
  - Hybrid RRF nDCG@10 strictly exceeds standalone BM25 on `scifact`.

## G2: Memory Safety & Sanitizers

- `make sanitize-asan`, `make sanitize-ubsan`, and `cargo miri test` pass with zero errors on `kr-format`, `kr-kernels`, `kr-engine`, and `kr-capi`.
- Every `unsafe` block is quarantined to `kr-kernels`, `kr-capi`, or `crates/kr-format/src/mmap*` and preceded within 5 lines by a `// SAFETY:` comment (`R3`).

## G3: Performance vs Phase 0 Baselines (`KR-HW-1`)

Measured via `kr_bench` (`--passes 5 --warmup 1 --seed 1234`, single-threaded):
- **BM25 / Lexical hot-path p50**: `<= 0.05 ms` @ 10k chunks, `<= 0.20 ms` @ 100k chunks (beating `bm25-tantivy` at `0.108 ms` and `0.285 ms`).
- **Hybrid RRF p50** (excluding query embedding): `<= 0.50 ms` @ 10k chunks, `<= 1.00 ms` @ 100k chunks (beating `hybrid-rrf` at `1.205 ms` and `2.029 ms`).
- **Memory footprint**: `100k` hybrid segment index `< 200 MiB` on disk/memory, scaling `< 2.0 GiB` at `1M` chunks (well within the 15 GiB `KR-HW-1` budget).

## G4: Determinism & Crash Consistency

- Repeated `kr_bench` runs with identical `--seed` produce byte-identical `run.trec` rankings and `rank_stable=true`.
- Truncated or corrupted `.krseg` / `.krm` files return structured errors without panicking or crashing the host process.

## G5: Zero-Dependency & C-ABI Hygiene

- `scripts/ci/check-policy.sh` (`R1–R9`) passes with zero violations (`Cargo.lock` has zero external `crates.io` / git dependencies).
- C-ABI header check (`scripts/ci/check-abi.sh`) passes with zero signature or symbol mismatches.
