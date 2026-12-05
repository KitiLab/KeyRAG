# ADR-0009: Carry the Lexical Speed Debt into Phase 2

- **Status:** Accepted
- **Date:** 2026-12-04
- **Scope:** Phase 1 G2 (hybrid latency) result and Phase 2 lexical work
- **Does not change:** the G2 thresholds or the Phase 1 gate verdict

## Context

Phase 1 G2 asks hybrid `p50` to be at most `25%` of `hybrid-rrf` on the real
datasets (`50%` on `synth-100000`), with a `10%` stretch tier (T2). The paired
W3d runs fail all four T1 checks:

| Dataset | KeyRAG hybrid `p50` | `hybrid-rrf` `p50` | Ratio | Result |
| :--- | ---: | ---: | ---: | :--- |
| `scifact` | `0.4910 ms` | `0.8118 ms` | `60.5%` | FAIL |
| `nfcorpus` | `0.1459 ms` | `0.5188 ms` | `28.1%` | FAIL |
| `fiqa` | `3.4328 ms` | `2.2184 ms` | `154.7%` | FAIL |
| `synth-100000` | `1.0793 ms` | `1.5979 ms` | `67.5%` | FAIL |

The dense half is not the problem: KeyRAG HNSW (`M=32, ef=64`) is `3.1x` to
`23.8x` faster than `dense-flat-faiss`. Lexical search dominates: it is `85%`
of `scifact` hybrid time (`0.4195 ms` / `0.4910 ms`) and `90%` of `fiqa`
hybrid time (`3.0909 ms` / `3.4328 ms`). On `fiqa`, KeyRAG lexical is `1.75x`
slower than `bm25-tantivy` (`3.0909 ms` vs `1.7635 ms`) because common-term
posting lists still decode more blocks than Tantivy's block-max WAND/skipping,
and lexical and dense run sequentially on one thread.

## Decision

Accept the Phase 1 G2 failure, keep the thresholds unchanged, and carry the
lexical speed work into Phase 2. Phase 2 starts after decision D-001 (encoder
strategy) so the lexical work is not re-planned around an encoder that may
change the candidate mix.

Candidate improvements, in priority order:

1. **Block-max WAND:** keep per-block score maxima and skip blocks that cannot
   enter the top `k`, especially for high-document-frequency terms.
2. **Quantized impact scores:** store block maxima and impacts at lower
   precision so the working set fits in cache.
3. **Candidate depth:** revisit how many candidates lexical search must produce
   for `k = 100` before fusion, so less posting data is decoded.
4. **Parallel lexical + dense:** run the two retrievers concurrently on two
   threads when the corpus is large enough to amortize the join.

Each change needs a reproducible benchmark command and a scalar/differential
reference per `AGENTS.md`, and must not reduce `nDCG@10` below the Phase 1
values outside the existing tolerance.

## Consequences

- The Phase 1 report publishes G2 as **FAIL (0/4)** with the ratios above; it
  is not retroactively softened.
- G1 (quality), G3 (index size), G4 (correctness) and G5 (reproducibility) are
  unaffected.
- Phase 2 owns the speed work and the owner-run gate script
  (`scripts/gate-run.sh`) re-measures the same matrix when its hardware
  readiness checks pass.
