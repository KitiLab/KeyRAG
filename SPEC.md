# KeyRAG Product Specification

Implements Master Plan v0.1. Version 0.1, 1 December 2026. Organization: KitiLab. Status: draft for approval by the two decision makers.

## 1. How to read this spec

- The Master Plan says why and how we work. This spec says exactly what is built, component by component and phase by phase.
- Requirements carry IDs (KR-K for kernels, KR-F format, KR-L lifecycle, KR-Q query, KR-M models, KR-R router and verifier, KR-G graph and aggregation, KR-P permissions and versioning, KR-I ingest, KR-O observability, KR-A API). MUST, SHOULD, and MAY are used in their usual sense.
- Every agent brief cites the requirement IDs it implements. A brief is accepted when those IDs are verified by tests or benchmarks.
- Numbers marked (P) are provisional until measured in Phase 0.
- Where this spec refines the Master Plan (repo layout, decision D-004), this spec wins and PLAN.md is updated in the same commit.

## 2. Reference platform (resolves D-004)

| Item | Value |
| --- | --- |
| Machine | Lenovo ThinkPad E14 (20RAS0T200), laptop |
| CPU | Intel Core i5-10210U (Comet Lake), 4 cores / 8 threads, 1.6 GHz base, 4.2 GHz max turbo |
| Cache | 32 KiB L1d and 256 KiB L2 per core, 6 MiB shared L3 |
| ISA | AVX2, FMA, BMI2. No AVX-512, no VNNI |
| Memory | 15 GiB RAM |
| Storage | 256 GB WD SN530 NVMe (DRAM-less), btrfs |
| GPU | Intel UHD Graphics only. No usable compute GPU |
| OS | Fedora Linux 45, kernel 7.3.4 |
| Profile name | KR-HW-1 (development reference profile) |

> **Environment note:** The table above records the historical Fedora Linux `KR-HW-1` reference environment used for Phase 0 and Phase 1 measurements. Current local development on Intel `x86_64` macOS Tahoe is documented in [docs/MACOS.md](docs/MACOS.md); macOS timings are development references only.

### 2.1 What this hardware means for the design

- **ISA baseline is x86-64-v3 (AVX2, FMA, BMI2).** Every kernel has a scalar fallback and an AVX2 path, selected at startup by CPU feature detection. AVX-512 and ARM NEON are later optional backends, never assumptions. Without VNNI, int8 dot products use the multiply-add instruction pairs (maddubs and madd), which the kernel spec must account for.
- **Memory bandwidth decides the architecture.** A flat int8 scan of one million 384-dimension vectors reads about 384 MB, which at a practical \~20 GB/s (to be measured in Brief 002) is on the order of 15 to 20 ms. Binary codes cut that by 8x and still cost around 2 ms. So sub-millisecond search at 1M chunks requires a pruned structure (IVF or graph) or a multi-stage scan, not brute force. At 100k chunks, a binary prefilter plus int8 rescoring is plausible inside the target. Decision D-006 is settled by measurement, not opinion.
- **Query embedding cost.** A small transformer encoder on 4 AVX2 cores is likely several milliseconds, so end-to-end sub-millisecond depends on D-001 (static or tiny encoder).
- **Laptop noise.** Turbo scaling (400 MHz to 4.2 GHz), thermal throttling, and battery behavior make timings noisy. The benchmark protocol below exists to control that.
- **Storage.** A DRAM-less NVMe on btrfs makes cold-cache mmap timings slow and variable. Cold-start and warm-cache are measured and reported separately.
- **No GPU.** Model training and distillation cannot happen on this machine at useful scale. See D-008.

### 2.2 Benchmark protocol on KR-HW-1

- AC power, performance governor, no other heavy processes, benchmark processes pinned to fixed cores with taskset.
- Warm-up runs discarded. At least 30 timed repetitions. Report median, p95, p99, and spread. Record CPU frequency and temperature before and after each run, and flag runs that throttled.
- The hardware capture tool (Brief 002) writes CPU, governor, kernel, compiler versions, filesystem, and RAM to a JSON manifest stored with every result.
- Compute-bound tests run from tmpfs. Cold-start tests run separately with caches dropped (documented as a manual step, never run by an agent automatically).
- KR-HW-1 is a development profile. The official leaderboard hardware is a separate decision (D-009).

## 3. Organization, repositories, and workflow

- GitHub organization: KitiLab. KeyRAG is one of its flagship projects. Account in use: tanhank, authenticated through gh with repo, workflow, and read:org scopes.
- Primary repository: KitiLab/KeyRAG (public per [ADR-0003](docs/decisions/0003-repo-visibility.md)). The benchmark lives in bench/ inside it, kept strictly separable, and is extracted to KitiLab/KeyRAG-Bench in Phase 4 (earlier if it simplifies third-party use).
- Local path: `/home/tan/Projects/KeyRAG` (Linux reference) / `~/Projects/KeyRAG` (macOS development, see [docs/MACOS.md](docs/MACOS.md)).
- Branches: main is the only long-lived branch. Work happens on branches named phaseN/brief-NNN-short-name. After the scaffold commit, nothing is pushed to main directly.
- Commits follow Conventional Commits. One milestone (brief) per pull request.
- CI is GitHub Actions. All pull requests into `main` must pass the `ci-ok` gate (see [docs/CI.md](docs/CI.md)).
- License: Apache-2.0 for code (`LICENSE`, `NOTICE`), CC BY 4.0 for documentation, specifications, and published benchmark results per [ADR-0002](docs/decisions/0002-license.md).

## 4. System overview

KeyRAG is a library plus a CLI. Data flows in two separate paths.

1. **Ingest path (offline, not latency-bound):** source files go through a modality adapter, which produces structured chunk records. These are encoded (vectors, token vectors, lexical terms, graph edges, columns) and written as immutable segments.
2. **Query path (hot, latency-bound):** a query spec enters the engine, which applies the permission and metadata filter, generates lexical and dense candidates in parallel over the live segments, fuses and reranks them, decides whether evidence is sufficient, and packs cited context into a caller-owned buffer. The router may repeat this path within a budget.

The core knows nothing about modalities. It stores vectors, pointers, and typed metadata.

## 5. Component specifications

### 5.1 Kernel library (C, KR-K)

| ID | Requirement |
| --- | --- |
| KR-K01 | C11, builds clean with gcc and clang under -Wall -Wextra -Werror. No heap allocation inside kernels. No mutable globals after init. |
| KR-K02 | Kernel set: f32 dot and L2; int8 dot with i32 accumulation (int8 vector components are within -127 to 127; -128 is forbidden); binary Hamming via popcount; int8 MaxSim (sum over query tokens of the max over document tokens); top-k selection; bitmap and, or, andnot, popcount, and set-bit iteration; posting-list block decode (bit-unpacked delta blocks of 128); BM25 score accumulation; quantization (f32 to int8, f32 to binary); prefix sum. |
| KR-K03 | Each kernel has a scalar reference (\_ref) and an AVX2 version (\_avx2). A dispatch table is chosen once at init from CPU feature detection. The environment variable KR\_FORCE\_ISA (scalar or avx2) forces a path for testing. |
| KR-K04 | Differential tests per kernel: at least one million random cases plus edge cases (length 0 and 1, odd lengths, unaligned pointers, extreme values). Integer kernels must match bit for bit. Float kernels must stay within a documented tolerance. |
| KR-K05 | Kernels tolerate unaligned input, never read past the buffer (verified under ASan), and handle tails without over-read. |
| KR-K06 | Each kernel has a microbenchmark reporting GB/s and cycles per element, tracked for regressions. |
| KR-K07 | Stable header kr\_kernels.h. Rust wrappers in kr-kernels are safe functions that check lengths. |

### 5.2 Segment format (KR-F)

| ID | Requirement |
| --- | --- |
| KR-F01 | One file per segment. Little-endian, 64-byte aligned sections, magic KRSEG, format version, header with section table, footer with whole-file checksum. |
| KR-F02 | Sections: doc table (internal id, external id, source pointer, modality, version, timestamps, flags); chunk store (offset table plus UTF-8 text); dense vectors (stored as int8 in -127..=127 with scales plus sign codes; -128 is forbidden; a f32 copy is optional); multi-vectors (int8 token vectors plus per-chunk offsets); inverted index (term dictionary, block-compressed postings, BM25 statistics, block-max scores, optional positions); metadata columns (i64, f64, categorical dictionary, timestamp, bool); graph in CSR form; tombstone bitmap; permission bitmaps; ANN structure per D-006. |
| KR-F03 | Every section is checksummed with CRC32C implemented in-tree. Header and section table are always verified on open. Section contents are verified on demand or by a verify command. |
| KR-F04 | Opened through mmap with zero copies for hot sections. Open time does not grow with segment size. |
| KR-F05 | Unknown sections are skipped. A reader rejects a newer major version. |
| KR-F06 | The writer is deterministic: the same input produces a byte-identical file. |
| KR-F07 | The exact byte layout is written as specs/segment-format.md in Brief 101, before any format code, and reviewed by the reviewer agent and by us. |
| KR-F08 | The reader never crashes, hangs, or reads out of bounds on arbitrary input bytes (fuzzed continuously). |

### 5.3 Index lifecycle (KR-L)

| ID | Requirement |
| --- | --- |
| KR-L01 | A manifest file lists live segments and a generation number. Updates use write to temp, fsync, rename, fsync of the directory. |
| KR-L02 | New data goes to an in-memory buffer with a write-ahead log, then flushes to a small segment. |
| KR-L03 | Background tiered merging combines segments and drops tombstoned documents. |
| KR-L04 | Readers pin a manifest generation (snapshot isolation). No lock is held during a query; a snapshot is acquired with a brief lock held only to clone a reference. |
| KR-L05 | Killing the process at any point leaves a consistent index. Verified by fault injection tests. |
| KR-L06 | Updates are a tombstone plus a new insert carrying a version. Phase 1 supports one writer and many readers. |

### 5.4 Query engine (KR-Q)

| ID | Requirement |
| --- | --- |
| KR-Q01 | A QuerySpec holds: text, optional precomputed vector, typed filter predicates, principal, k, modality filter, time and iteration budget, and mode flags. |
| KR-Q02 | Lexical candidates use BM25 with block-max WAND pruning. Dense candidates use the structure chosen in D-006. |
| KR-Q03 | Fusion is reciprocal rank fusion by default, with pluggable weights. |
| KR-Q04 | Output is a list of chunk id, document id, text span pointer, score, and citation info, written into a caller-owned buffer. If the buffer is too small, the call returns the required size. No allocation on the hot path. |
| KR-Q05 | Deterministic: the same snapshot and query always give the same order, with ties broken by document id. |
| KR-Q06 | Parallelism: a std-only thread pool, parallel across segments within a query and across queries. |
| KR-Q07 | Every stage records timing and candidate counts into the trace ring (KR-O). |

### 5.5 Models runtime (KR-M)

| ID | Requirement |
| --- | --- |
| KR-M01 | An in-tree native tensor runtime: int8 and f32 matmul, layer norm, softmax, GELU, attention, all with AVX2 paths and scalar references. No ML framework. |
| KR-M02 | In-tree WordPiece and BPE tokenizers, loaded from converter output. |
| KR-M03 | An own model file format (.krm, mmap'd) and an offline converter from open weights with per-channel int8 quantization. The converter is a dev tool and may use Python. |
| KR-M04 | An Encoder interface (text to vector). Implementations: StaticEmbedder (token table with pooling, Phase 1) and SmallTransformerEncoder (Phase 2, chosen by D-001). |
| KR-M05 | A Reranker interface using late-interaction token vectors, with an optional cross-encoder-lite later. |
| KR-M06 | Router and verifier models load through the same runtime. |
| KR-M07 | Only permissively licensed weights are used. Licenses are recorded in docs/models.md. |

### 5.6 Router, loop, and verifier (KR-R)

| ID | Requirement |
| --- | --- |
| KR-R01 | The router outputs: whether to retrieve, sub-queries, extracted filters (time, source, entity), and which index paths to use. |
| KR-R02 | The iterative loop runs at most N rounds within a time budget (default 5 ms, P), with explicit stop conditions: sufficient evidence, budget exhausted, or no new evidence found. |
| KR-R03 | A sufficiency signal reports whether retrieved evidence supports answering at all. Abstention is a first-class output. Calibration error is reported. |
| KR-R04 | KeyRAG does not run the generator. The API kr\_verify takes the caller's generated answer plus the evidence and returns per-sentence support, with the supporting span or none. |

### 5.7 Graph and aggregation (KR-G)

| ID | Requirement |
| --- | --- |
| KR-G01 | Entities and relations are extracted at ingest (model-based, offline) and stored as CSR graph sections. |
| KR-G02 | Traversal API: k-hop expansion from seed chunks or entities, with type and metadata filters. |
| KR-G03 | Aggregation API: filter, group by, and count, sum, min, max, avg over metadata columns. Results are computed, with row counts and provenance. |
| KR-G04 | Turning a natural-language question into a graph or aggregation plan is the router's job (Phase 3). The engine only executes structured plans. |

### 5.8 Permissions, versioning, conflicts (KR-P)

| ID | Requirement |
| --- | --- |
| KR-P01 | Principals and groups map to permission bitmaps. The filter is applied before candidate generation. |
| KR-P02 | A query without a principal is rejected unless the index is explicitly opened in open mode. |
| KR-P03 | The permission suite runs at least one million randomized queries with zero leaks. |
| KR-P04 | Conflicts between versions or sources are resolved by explicit rules (version, timestamp, source authority weight). Results expose superseded and conflict flags. |

### 5.9 Ingest and adapters (KR-I)

| ID | Requirement |
| --- | --- |
| KR-I01 | An Adapter turns a source into chunk records: id, text or media reference, modality, structure path (document, section, paragraph), neighbors, source pointer (page and bounding box, time range, frame span, or URL and snapshot), and metadata. |
| KR-I02 | Chunking is hierarchical. Every chunk carries a context header (document, section, version). |
| KR-I03 | Every document gets an extraction-quality score. Failures are flagged, never silently indexed. |
| KR-I04 | Phase 1 adapters: plain text and Markdown. Later: HTML, PDF, audio, image, video, local web slice. |
| KR-I05 | External decoders (PDF renderer, ffmpeg, speech recognition) are allowed only as separate ingest-time tools. They are never linked into the engine runtime. |

### 5.10 Observability (KR-O)

| ID | Requirement |
| --- | --- |
| KR-O01 | A fixed-size per-thread trace ring is always on, with under 100 ns per event (P). |
| KR-O02 | Records include stage timings, candidate counts, filter selectivity, abstention reasons, and the snapshot generation. |
| KR-O03 | The trace can be dumped through the API and the CLI. |

### 5.11 Public API (KR-A)

| ID | Requirement |
| --- | --- |
| KR-A01 | A stable C ABI with opaque handles and an error code enum. Functions: kr\_open, kr\_close, kr\_ingest, kr\_query, kr\_verify, kr\_aggregate, kr\_trace\_dump, kr\_stats, kr\_version. |
| KR-A02 | Caller-owned buffers for all outputs. Query calls are thread-safe. |
| KR-A03 | Semantic versioning of the ABI, with a header checked in CI. |
| KR-A04 | A thin safe Rust crate (keyrag) and a CLI (keyrag) for ingest, query, inspect, verify, and trace. |
| KR-A05 | No MCP, no network server, no wrapper layer inside this repository. |

## 6. Non-functional requirements

| Area | Requirement |
| --- | --- |
| Hot-path latency, p50 | 10k chunks: <= 0.05 ms (Phase 0 `bm25-tantivy` baseline: 0.108 ms). 100k chunks: <= 0.20 ms (Phase 0 `bm25-tantivy` baseline: 0.285 ms; `hybrid-rrf` `embed_in_timer=false`: 2.029 ms). `scifact` / `nfcorpus` `hybrid-rrf` search-only (`embed_in_timer=false`): 0.870 ms / 0.581 ms. **Phase 1 measured (`NOT READY`, `powersave`, `W3d`):** KeyRAG hybrid `p50` `0.491 ms` (`scifact`), `0.146 ms` (`nfcorpus`), `3.433 ms` (`fiqa`), `1.079 ms` (`synth-100000`); KeyRAG dense HNSW `p50` `0.098 ms` (`scifact`), `0.104 ms` (`nfcorpus`), `0.253 ms` (`fiqa`), `0.541 ms` (`synth-100000`). Measured from filter to pack (search-only, `embed_in_timer=false` equivalent) on KR-HW-1 |
| End to end | Under 1 ms lexical / <= 1.0 ms hybrid (100k) search-only (`embed_in_timer=false`); end-to-end with query embedding (`embed_in_timer=true`) reported separately until D-001 (Phase 0 `bge-small-en-v1.5` CPU ONNX single-thread measured 30.162 ms median on `scifact`; `hybrid-rrf` `embed_in_timer=true` p50: 28.149 ms on `scifact`, 15.259 ms on `nfcorpus`; **Phase 1 `StaticEmbedder` `embed_in_timer=true` (`W3d`):** `0.548 ms` `scifact`, `0.155 ms` `nfcorpus`, `3.346 ms` `fiqa`) |
| Memory | Reported per million chunks. Phase 0 @ 100k: `bm25-tantivy` 25.94 MiB index / 209.2 MiB RSS; `dense-hnsw-faiss` 170.90 MiB index / 471.5 MiB RSS. **Phase 1 measured (`W3d`, like-for-like `index_bytes`):** KeyRAG hybrid `5.94 MiB` (`scifact`), `4.30 MiB` (`nfcorpus`), `49.56 MiB` (`fiqa`), `84.92 MiB` (`synth-100000`). Budget for dev: a 1M-chunk hybrid index fits inside 2.0 GiB (well within 15 GiB RAM on KR-HW-1) |
| Correctness | Deterministic results. Zero out-of-bounds reads under ASan and UBSan |
| Robustness | Crash-consistent storage. No input file or query can crash the library |
| Security | Permission filtering inside the index. Retrieved text is treated as untrusted data and flagged for injection patterns (Phase 3) |
| Portability | x86-64-v3 first, scalar fallback for any CPU. Other ISAs via new kernel backends |
| Dependencies | Zero crates.io dependencies in the engine workspace, including build and dev dependencies, unless a decision record allows one |

## 7. KeyRAG-Bench specification

### 7.1 Structure

- bench/harness: the runner. bench/datasets: download and verification scripts only, never the data in git. bench/baselines: configs and adapters for other systems. bench/results: result files and manifests.
- Systems are plugged in through an adapter interface with two measurement modes. **In-process:** library call, which is the fair comparison for embedded engines. **Service:** over a local network, for systems that only exist as servers. The two are never mixed on one chart.
- Every result file includes the hardware manifest, software versions, commands, seeds, and dataset checksums.

### 7.2 Dimensions and proposed weights

| Dimension | Weight |
| --- | --- |
| Retrieval quality (nDCG@10, recall@k) | 20 |
| Latency (p50, p99) | 12 |
| Multi-hop | 10 |
| Abstention | 10 |
| Citation faithfulness | 10 |
| Multimodal | 10 |
| Aggregation | 8 |
| Freshness | 7 |
| Safety (permission leaks, injection) | 7 |
| Cost and throughput | 6 |

Weights are proposed, published before any system is scored, and changed only by decision record with a version bump. Each dimension is normalized to 0 to 100. Latency is scored on a log scale relative to a published reference. A system that does not support a dimension is excluded from it, the composite is renormalized, and the result is labeled partial. The headline score is always shown with its breakdown.

### 7.3 Datasets

- Phase 0 development sets that fit this laptop: SciFact, NFCorpus, FiQA from the BEIR family, plus a synthetic scaling corpus at 10k, 100k, and 1M chunks.
- Later: multi-hop and CRAG-style sets, ViDoRe-style visual document sets, and our own freshness, aggregation, abstention, permission, and injection suites.
- A held-out private portion of each custom suite, rotated between versions. Every dataset's license is recorded in bench/datasets/LICENSES.md before use.

### 7.4 Baselines

Phase 0: BM25 (Tantivy), dense flat search (FAISS) with a small open embedding model, hybrid with reciprocal rank fusion, and hybrid plus a cross-encoder reranker. Later, service-mode: Qdrant and Vespa. Every baseline gets equal tuning effort, with its config published.

## 8. Phases and milestones

Each row below is one agent brief. Before a phase starts, the owners and I write that phase's briefs in full detail from the brief template in the Master Plan. No phase starts before the previous gate is recorded.

### Phase 0: foundation

| Brief | Milestone | Done when |
| --- | --- | --- |
| 001 | Repository scaffold under KitiLab | Tree matches section 9, first commit pushed to private KitiLab/KeyRAG |
| 002 | Dev environment doctor and hardware capture | Script reports toolchains and CPU features, writes the hardware manifest, measures memory bandwidth, and lists (never runs) the sudo steps for benchmark mode |
| 003 | CI | fmt, clippy, tests, ASan and UBSan builds, Miri, a zero-dependency check, and the ABI header check all run on pull requests |
| 004 | Bench harness skeleton | Runner, adapter interface, result format, and manifest work end to end with a dummy system |
| 005 | Dataset tooling | The three BEIR sets and the synthetic corpus generator download, verify, and load reproducibly |
| 006 | Baselines | All Phase 0 baselines produce results on KR-HW-1 |
| 007 | Phase 0 gate | The bench auditor reproduces baseline numbers independently. Provisional targets in section 6 are replaced by measured ones |

### Phase 1: text hybrid core

| Brief | Milestone | Done when |
| --- | --- | --- |
| 101 | Segment format spec | specs/segment-format.md approved (no code) |
| 102 | Scalar reference kernels and test harness | All KR-K02 kernels have references and differential test scaffolding |
| 103 | AVX2 kernels | Bit-exact (integer) and tolerance (float) match, microbenchmarks recorded |
| 104 | Segment writer and mmap reader | Round-trip, determinism, checksum, and fuzz tests pass |
| 105 | Inverted index and BM25 | Block-max WAND matches reference BM25 results on the dev sets |
| 106 | Dense index and ANN experiment | Flat, binary prefilter, IVF, and graph options measured. D-006 recorded |
| 107 | Tokenizer, model format, StaticEmbedder | Converter produces a .krm file and the embedder reproduces reference vectors within tolerance |
| 108 | Query engine: fusion, permissions, pack | End-to-end query returns correct results with bitmaps applied |
| 109 | Index lifecycle | Manifest, flush, merge, snapshots, and crash fault injection pass |
| 110 | C ABI, Rust crate, CLI | The CLI ingests a folder and answers queries |
| 111 | Bench adapter and Phase 1 gate | First official KeyRAG score. Recall within 1 point of the best baseline hybrid, with hot-path latency a small fraction of the baseline's in-process latency |

### Phase 2: quality layer

| Brief | Milestone | Done when |
| --- | --- | --- |
| 201 | Token-vector storage and MaxSim path | Late-interaction retrieval works end to end |
| 202 | Tensor runtime | Int8 and f32 matmul, attention, layer norm pass differential tests |
| 203 | Small transformer encoder | Reference outputs match within tolerance, latency recorded |
| 204 | D-001 experiment report | Encoder options compared on quality and latency, decision recorded |
| 205 | Late-interaction reranker | Measured gain over Phase 1 on retrieval quality |
| 206 | Router and query decomposition | Measured gain on the multi-hop set |
| 207 | Iterative loop and budgets | Loop respects time and iteration limits, with traces |
| 208 | Sufficiency and abstention calibration | Calibration error and abstention accuracy reported |
| 209 | Verifier (citation support) | Citation faithfulness dimension scored |
| 210 | Phase 2 gate | Gains on multi-hop, abstention, and citation dimensions over Phase 1, thresholds set from Phase 0 measurements |

### Phase 3: structure and hardening

| Brief | Milestone | Done when |
| --- | --- | --- |
| 301 | Columnar store and aggregation | Aggregation suite passes with exact results |
| 302 | Entity and relation extraction at ingest | Graph sections built from the dev corpora |
| 303 | Graph traversal | Multi-hop retrieval via graph is measured |
| 304 | Router plans for graph and aggregation | Natural-language questions route correctly on the suites |
| 305 | Versioning and conflict rules | Freshness suite passes |
| 306 | Permission leak suite | Zero leaks across one million randomized queries |
| 307 | Injection suite and flagging | Injection dimension scored |
| 308 | Multi-threading and 1M scaling | Section 6 latency targets measured at 1M |
| 309 | Hardening | Long fuzz campaigns and crash fault injection clean |
| 310 | Phase 3 gate | Aggregation, freshness, permission suites pass with no known leaks |

### Phase 4: multimodal and release

| Brief | Milestone | Done when |
| --- | --- | --- |
| 401 | Adapter framework finalized | Adapter trait stable and documented |
| 402 | PDF with layout and tables | Extraction quality scored, bounding-box citations work |
| 403 | Audio | Timestamped transcript chunks retrieved by time range |
| 404 | Images | Image retrieval with region pointers |
| 405 | Video | Frame-span and audio-aligned chunks |
| 406 | Cross-modal retrieval | Per D-002, cross-modal queries measured |
| 407 | Local web slice | Crawler to ingest to cached fallback fetch |
| 408 | Multimodal benchmark dimension | Scored on published suites |
| 409 | Extract KeyRAG-Bench | Own repository, docs, public leaderboard |
| 410 | Independent reproduction and v1.0 | An outside party reproduces the headline results |

## 9. Repository structure and conventions

```
KeyRAG/
  AGENTS.md  README.md  PLAN.md  SPEC.md  LICENSE.md
  Cargo.toml                 workspace
  crates/
    kr-kernels/              Rust wrappers and build.rs for the C kernels
    kr-format/               segment reader and writer, mmap module
    kr-index/                inverted, dense, graph, columns
    kr-engine/               query plan, fusion, packer, lifecycle
    kr-models/               tokenizer, tensor runtime, encoders, router, verifier
    kr-ingest/               adapters and chunking
    kr-capi/                 C ABI (staticlib and cdylib)
    kr-cli/                  the keyrag command
  kernels/                   C sources: include, src, ref, tests, bench
  bench/                     harness, datasets, baselines, results
  specs/                     detailed specs, written before code
  docs/decisions/            decision records
  docs/ENV.md                toolchain and hardware notes
  scripts/                   doctor, hardware capture, helpers
  .github/workflows/         CI
```

This replaces the core/ and kernels/ layout in Master Plan section 10, and PLAN.md is updated to match.

Conventions:

- Rust: stable toolchain, edition 2021, nightly only for Miri. Library crates never panic on bad input, they return errors. unsafe is allowed only in kr-kernels, kr-capi, and the mmap module of kr-format, each block with a SAFETY comment. Fuzz targets live in a separate fuzz directory outside the workspace.
- C: C11, no external libraries beyond the standard headers, warnings as errors, built by build.rs invoking the compiler directly (no build crate).
- Everything an agent needs to know is in the repo. AGENTS.md carries the rules and is read first on every task.

## 10. Decision register (updated)

| ID | Decision | Status |
| --- | --- | --- |
| D-001 | Encoder strategy: tiny distilled encoder, static pooled embeddings, or learned sparse codes | Open, settled by Brief 204 |
| D-002 | One shared multimodal embedding space or per-modality indexes fused at rerank | Open, settled before Brief 406 |
| D-003 | Dependency policy | Accepted: zero crates.io dependencies in the engine workspace (see docs/decisions/0001-dependency-policy.md) |
| D-004 | Hardware target | Resolved: KR-HW-1, x86-64-v3 baseline with scalar fallback |
| D-005 | License and governance of engine and benchmark | Accepted: Apache-2.0 code, CC BY 4.0 docs/specs/results (see docs/decisions/0002-license.md) |
| D-006 | Dense search structure: flat with binary prefilter, IVF, or graph | Accepted: HNSW (`M=32`, `ef_construction=200`, `ef_search=64`) in `SEC_HNSW` (see `docs/decisions/0006-dense-structure.md` and `docs/decisions/0008-dense-structure-rule.md`) |
| D-007 | Benchmark harness language | Resolved: Python 3 stdlib core with subprocess adapter protocol (see docs/decisions/0005-bench-harness-language.md) |
| D-008 | Compute for model training and distillation (no GPU on KR-HW-1) | Open. Options: convert and quantize existing open small models, rent GPU time for fine-tuning |
| D-009 | Official leaderboard hardware profile | Open |
| D-010 | Repository visibility | Accepted: public repository (see docs/decisions/0003-repo-visibility.md) |

## 11. Risks specific to this spec

| Risk | Mitigation |
| --- | --- |
| Timing noise on a laptop undermines credibility | Benchmark protocol in 2.2, hardware manifests, spread reported, official hardware chosen separately (D-009) |
| AVX2-only baseline limits peak speed | Runtime dispatch from day one so AVX-512 and NEON backends slot in later |
| No GPU for training | D-008, and prefer converting existing open models over training from scratch |
| 1M-chunk sub-millisecond target is unreachable with brute force | D-006 experiment in Brief 106, with the arithmetic in 2.1 as the starting point |
| Cold-cache variance from DRAM-less NVMe and btrfs | Warm and cold results reported separately |
| Agents with access to the whole machine | Agents work inside the repo directory, no sudo, no secrets in commits. A dedicated VM or container is the recommended hardening |

## 12. Change log

| Version | Date | Change |
| --- | --- | --- |
| 0.1 | 1 December 2026 | First full spec: reference platform, requirements by component, benchmark spec, phased milestones with briefs, repo structure, updated decisions |
| 0.1.1 | 3 December 2026 | WP1a amendments per `specs/phase1-design.md` §14 (`KR-L04`, `KR-K02`, `KR-F02`) |
