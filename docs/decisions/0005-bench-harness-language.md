# D-0005: KeyRAG-Bench Harness Language

## Title
Python 3 Standard-Library Harness Core with Subprocess Adapter Protocol (Closes D-007)

## Status
Accepted (2026-12-01)

## Context
SPEC Section 10 (`D-007`) left open the implementation language for KeyRAG-Bench's orchestration harness. The harness must be zero-dependency, easy to audit, able to run arbitrary third-party retrieval systems (FAISS, Tantivy, Qdrant, Vespa) in isolated subprocesses, and able to measure native Rust/C KeyRAG adapters without adding Python wrapper overhead to query latency.

## Options
1. **Rust harness:** Strong typing and single binary, but awkward for orchestrating Python-heavy ML/FAISS baselines and iterating on dataset/report tooling.
2. **Python harness with third-party packages** (`numpy`, `pytrec_eval`, `jsonschema`): Convenient, but violates the project's strict auditability and supply-chain minimization goals.
3. **Python 3 standard-library-only harness core** driving isolated system adapters over a line-delimited JSON protocol (`kr-adapter/1`), where each adapter measures its own per-query monotonic latency (`latencies.u64le`) and third-party baselines run in their own isolated environments with pinned versions; future KeyRAG adapters are written in Rust or C.

## Decision
Adopt **Option 3**:
- **Harness core (`bench/harness/kr_bench/`):** Python 3 standard library only (enforced in CI by rule R8).
- **Third-party baselines (`bench/baselines/`):** run as isolated subprocesses with pinned versions in their own environments, communicating via `kr-adapter/1`.
- **KeyRAG engine adapters (Phase 1+):** native Rust or C executables implementing `kr-adapter/1` directly, measuring per-query latency with `std::time::Instant` / `CLOCK_MONOTONIC` without Python overhead.

## Consequences
- Zero supply-chain dependencies in the benchmark core.
- Fair cross-language comparison: every system measures its own search call and reports `latencies.u64le` + `run.trec`.
- Language/runtime overhead (e.g., Python GC pauses) is honestly attributed to that system's adapter and recorded in `notes`.

## Revisit when
The harness core encounters a bottleneck in metric computation or large-scale TREC evaluation (>10M queries) that Python stdlib cannot handle within budget; at that point, a zero-dep Rust evaluator binary can be invoked under the same `kr-adapter/1` / `kr-result/1` contracts.
