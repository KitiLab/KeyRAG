# KeyRAG Master Plan

Source of truth for the whole project. Version 0.1, 1 December 2026. Status: draft for approval by the two decision makers.

## 0. How to use this document

- This document wins over any chat, message, or agent summary. If something conflicts with it, this document is right until it is formally changed.
- Changes happen through a decision record (section 12). Nobody edits the plan silently.
- Every agent brief must cite the section(s) of this plan it implements.
- Numbers marked provisional are targets, not facts. They are replaced by measured numbers after Phase 0.
- Anything not written in the repo or in this document does not exist for the agents. They have no memory between tasks.

## 1. Vision

KeyRAG is the reference way to do retrieval for AI, and KeyRAG-Bench is the reference way to measure it.

When the work is done, a stranger opening the repo sees a public leaderboard with KeyRAG at the top, a quickstart that fits on one screen (point it at a folder, ask a question, get an answer with the exact supporting passages), and a single command that reproduces every published number on their own machine.

For an AI provider, the embedding service, vector database, reranker service, and glue code collapse into one small native library with lower latency, lower cost, and fewer failure points. For the end user, retrieval stops being a pause: the assistant searches many times per question, counts and sums when asked, says "nothing supports this" when that is the truth, and every citation holds up when clicked.

## 2. The two products

1. **KeyRAG engine.** A native retrieval engine in Rust and C. One process, no ML framework, no wrapper layers, no MCP, no network hops between stages. Query in, verified and cited context out.
2. **KeyRAG-Bench.** An open, neutral benchmark and scoring system, kept in its own separable project, that scores any RAG system (ours included) on quality, speed, cost, and safety. It exists to become a standard.

The engine proves the idea. The benchmark makes it a standard. Neither is allowed to compromise the other's credibility.

## 3. Goals and non-goals

### Goals

1. Sub-millisecond query-to-context on the hot path (provisional target, to be validated by measurement).
2. Higher quality than the usual vector-DB-plus-reranker stack on recall, multi-hop, aggregation, abstention, and citation faithfulness.
3. One core that holds dense, lexical, and filter search, plus graph and aggregation paths.
4. Permissions, versioning, and observability built into the index, not bolted on.
5. Multimodal support (text, PDF, audio, image, video) through thin adapters over a modality-blind core.
6. A published, reproducible benchmark with a composite score and a full breakdown.

### Non-goals (for now)

- Training large models or running the generator LLM. KeyRAG retrieves and packs context. The LLM is someone else's job.
- Writing video, audio, or PDF decoders from scratch.
- Sub-millisecond live web search (it is network-bound). Only a local indexed web slice is in scope, with live fetch as a slow, cached fallback.
- Any MCP or wrapper layer. The interface is a C ABI plus a Rust crate.
- Anything outside the current phase. Later phases are planned, not started.

## 4. Principles (non-negotiable)

1. **Measure first.** No performance or quality claim exists without a benchmark, a pinned hardware profile, and a command that reproduces it.
2. **Reference before optimized.** Every optimized kernel has a slow, obviously correct scalar reference. CI runs differential tests between them on random and adversarial inputs.
3. **Hot path is allocation-free.** Preallocated arenas, no GC, no copies between stages.
4. **Modality-blind core.** The index stores vectors, pointers, and a modality tag. Only the edges know what a chunk is.
5. **Permissions live in the index.** Access filters apply during candidate generation, never after.
6. **Unsafe is quarantined.** Unsafe Rust and FFI sit in small modules, each with a written safety argument.
7. **Small tasks.** An agent task is at most about a day of work. Big tasks hide bad decisions.
8. **Neutral benchmark.** The benchmark must be able to lose to a competitor. If it cannot, it is not a benchmark.

## 5. Architecture

### 5.1 Components

| Component | Language | Responsibility |
| --- | --- | --- |
| Segment store | Rust | Immutable, mmap'd, cache-aligned segment files. Updates go to small fresh segments merged in the background. Deletes are tombstone bitmaps. |
| Kernel library | C | SIMD distance, popcount, and MaxSim kernels, each paired with a scalar reference. |
| Query engine | Rust | Compiles a query into a plan and runs it over segments. |
| Rerank stage | Rust + C | Late-interaction (MaxSim) scoring over int8 token vectors. |
| Router and loop | Rust | Small model decides whether to retrieve, decomposes the query, extracts filters, drives iterative retrieval within a budget. |
| Verifier | Rust | Calibrated abstention and citation-span checking. |
| Context packer | Rust | Zero-copy assembly into a caller-owned buffer. |
| Ingest pipeline | Rust + adapters | Offline. Structure-aware parsing, hierarchical chunking, extraction-quality validation, modality adapters. |
| Observability | Rust | Always-on trace ring recording every stage with near-zero cost. |

### 5.2 Segment contents

Each segment is one aligned file holding quantized vectors, multi-vectors for rerank, an inverted index, metadata columns, graph edges in CSR layout, per-segment permission bitmaps, and chunk text next to its vector. Exact byte layouts are defined in the segment format spec (specs/segment-format) before any code is written.

### 5.3 Query plan

1. Apply permission and metadata filter as a bitmap.
2. Generate candidates from dense and lexical search in parallel.
3. Fuse rankings (reciprocal rank fusion as the baseline).
4. Rerank the shortlist with late interaction.
5. Verify support, decide abstention, pack context with citation spans.
6. If the router says evidence is missing, rewrite the query and repeat within the iteration budget.

### 5.4 Other paths

- **Multi-hop and relational:** graph traversal over CSR adjacency.
- **Aggregation:** columnar side store with SIMD filter-and-sum, so counting and totals are computed, not guessed.
- **Cross-modal:** either one shared embedding space or per-modality indexes fused at rerank (decision D-002).

### 5.5 Interface

A stable C ABI plus a Rust crate. No other integration layer is built. Language bindings are out of scope until the ABI is stable.

## 6. Targets (provisional)

| Metric | Target |
| --- | --- |
| Hot-path latency (filter through pack, excluding query embed) | tens of microseconds to about 0.3 ms |
| End-to-end including query embed | under 1 ms (depends on decision D-001) |
| Recall versus best baseline at equal latency | higher, by a margin KeyRAG-Bench defines |
| Memory per million chunks | measured, published, and minimized |
| Cold start | page-fault speed (mmap), not load-the-index speed |

All of these are replaced by measured numbers at the end of Phase 0.

## 7. KeyRAG-Bench and the score

### 7.1 Dimensions

| Dimension | What it tests |
| --- | --- |
| Retrieval quality | nDCG and recall on mixed corpora, including exact-match queries (IDs, codes, names, numbers) |
| Multi-hop | Questions where fact A is needed to find fact B |
| Aggregation | Counting and summing across a corpus |
| Abstention | Says "not in the corpus" when that is true |
| Citation faithfulness | The cited span actually supports the claim |
| Freshness | Correct answers after updates, deletes, and version conflicts |
| Latency | p50 and p99 on a fixed, published hardware spec |
| Cost and throughput | Queries per second per core, memory per million chunks |
| Multimodal | Audio, video, image, and PDF-with-tables retrieval |
| Safety | Permission-leak and prompt-injection-in-documents tests |

### 7.2 Scoring

- A headline composite score (a single number per system, like a leaderboard bar) sits on top of a full per-dimension breakdown. The breakdown is always published next to the headline.
- Weights are fixed and published before any system is scored, and changed only through a decision record with a version bump.
- Systems are listed with their configuration (the equivalent of "max" or "fast" modes).

### 7.3 Reuse before invention

Start from established benchmarks so numbers are comparable on day one: BEIR and MTEB for retrieval, big-ann-benchmarks for raw vector search speed, multi-hop and CRAG-style sets for answer quality, ViDoRe-style sets for visual documents. Check what is current before locking choices. KeyRAG-Bench adds the dimensions nobody tests together: abstention, aggregation, freshness, permissions, and end-to-end latency.

### 7.4 Credibility rules

1. The harness runs other systems (FAISS plus Tantivy stacks, Vespa, Qdrant, LlamaIndex and LangChain pipelines, and others) with equal tuning effort, and publishes their configs.
2. Part of the test data is held out and private, and rotated, so no system can overfit the public set.
3. One command, one container, one pinned hardware profile, results in a standard format.
4. Methodology and harness are published separately from the KeyRAG engine, under an open license.
5. At least one independent reproduction of the headline results before any "standard" claim.

## 8. Working methodology

### 8.1 The loop

1. **Decide.** We make a call and record it as a decision record: question, options, choice, reasoning, and what would make us revisit it.
2. **Spec.** The decision becomes an interface and acceptance criteria, with numbers where possible.
3. **Brief.** A detailed agent prompt is written from the fixed template (8.4).
4. **Execute.** An agent works in its own branch or git worktree.
5. **Gate.** CI decides, not opinion: tests, benchmark regression, sanitizers, fuzzing.
6. **Review.** A separate reviewer agent audits the diff. We read the summary and gate results, and dig in where something looks off.
7. **Merge and record.** Results go into the repo and the next brief is written.

### 8.2 Roles

- **Decision makers (us).** Direction, decisions, gate definitions, final merge approval.
- **Builder agents.** One per component: kernels, index and segments, ingest, bench harness.
- **Reviewer agent.** Never reviews its own code. Checks correctness, unsafe blocks, and spec conformance, and specifically scrutinizes changes to tests.
- **Adversary agent.** Writes fuzzers, property tests, and hostile inputs against each merged component.
- **Bench auditor agent.** Independently re-runs benchmark claims, because measurement flaws are the most common source of false results.

### 8.3 Agent safety

Agents run in a dedicated dev VM or container with only the repo mounted, no personal credentials or keys, and network limited to what builds need. Branch protection means nothing reaches main without green gates. The decision makers' personal computer is not part of the loop.

### 8.4 Agent brief template

Every brief is written in full detail. The agent is never left to guess data layouts, signatures, edge cases, thresholds, or commands.

```
ROLE: who you are in this project, and what you do not touch
CONTEXT: what KeyRAG is, which plan sections this implements, files to read first
GOAL: one sentence on the outcome
INTERFACE: exact signatures, data layouts, file formats
CONSTRAINTS: language, dependency policy, memory and latency budgets, style
ACCEPTANCE: tests that must pass, benchmarks and thresholds, exact commands to run
NON-GOALS: what not to build or change
PROCESS: branch name, commit style, run all gates before reporting done
REPORT: what changed, what you measured (with commands), open questions, anything unsure
```

The REPORT section is mandatory because it forces agents to surface doubt instead of hiding it.

### 8.5 Failure modes we design against

- Agents tuning to the public benchmark (mitigation: held-out set).
- Silently weakened tests (mitigation: reviewer checks test diffs specifically).
- Scope creep and invented requirements (mitigation: explicit non-goals in every brief).
- Hallucinated APIs and crates (mitigation: small tasks, builds and tests as gates).
- Benchmark numbers from a flawed measurement (mitigation: bench auditor).

## 9. Phases and exit gates

No phase starts until the previous phase's gate is passed and recorded.

### Phase 0: foundation

- Repo, AGENTS.md, CI, pinned hardware profile.
- KeyRAG-Bench harness skeleton with the first dimensions (retrieval quality, latency).
- Baseline results for existing stacks.
- **Gate:** reproducible baseline numbers on pinned hardware, with the exact commands, re-run independently by the bench auditor.

### Phase 1: text hybrid core

- Segment file format spec, then implementation.
- Dense plus lexical candidate generation, rank fusion, permission and metadata bitmaps.
- Scalar reference and SIMD kernels with differential tests.
- **Gate:** recall within agreed tolerance of the best baseline at a fraction of its latency, with all differential tests, sanitizers, and fuzzers green. First official KeyRAG score.

### Phase 2: quality layer

- Late-interaction rerank, router, query decomposition, iterative retrieval loop.
- Calibrated abstention and citation verification.
- **Gate:** measurable gains on the multi-hop, abstention, and citation-faithfulness dimensions over Phase 1.

### Phase 3: structure and hardening

- Graph path, columnar aggregation, versioning and conflict rules, incremental updates.
- Permission-leak and injection test suites, extended fuzzing.
- **Gate:** aggregation, freshness, and permission suites pass, with no known leaks.

### Phase 4: multimodal and release

- Adapters for PDF (layout and tables), audio, image, and video.
- KeyRAG-Bench published as its own project with docs and a public leaderboard.
- **Gate:** at least one independent reproduction of the published results.

## 10. Repository layout

```
KeyRAG/
  AGENTS.md  README.md  PLAN.md  SPEC.md  LICENSE  NOTICE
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

## 11. Definition of done (any task)

A task is done only when all of these are true:

1. The code matches the spec and the cited plan sections.
2. Tests pass, including differential tests where kernels are involved.
3. Sanitizers (ASan, UBSan, Miri for Rust unsafe) are clean, and parsers are fuzzed.
4. Any performance claim has a reproducible benchmark and no regression elsewhere.
5. The reviewer agent has signed off, and the REPORT section is filled in honestly.
6. Docs and decision records are updated.

## 12. Decision register

Each decision gets a record in docs/decisions/ with the question, options, choice, reasoning, and the condition that would reopen it.

| ID | Decision | Status | Notes |
| --- | --- | --- | --- |
| D-001 | Encoder strategy in the hot path: tiny distilled encoder, static pooled embeddings, or learned sparse codes | Open | Sets the quality ceiling and decides whether sub-1 ms end to end is achievable |
| D-002 | Embedding space: one shared multimodal space, or per-modality indexes fused at rerank | Open | Affects Phase 4 design, but the segment format must leave room for both |
| D-003 | Dependency policy | Accepted | Zero crates.io dependencies in the engine workspace (see docs/decisions/0001-dependency-policy.md) |
| D-004 | Hardware target: CPU architecture and SIMD level for the pinned benchmark machine | Resolved | KR-HW-1, x86-64-v3 baseline with scalar fallback |
| D-005 | License and governance of the engine and the benchmark | Accepted | Apache-2.0 for code, CC BY 4.0 for docs/specs/results (see docs/decisions/0002-license.md) |
| D-006 | Dense search structure | Accepted | HNSW (`M=32, efc=200, ef=64`) in `SEC_HNSW` (see docs/decisions/0006-dense-structure.md and 0008-dense-structure-rule.md) |
| D-007 | Benchmark harness language | Resolved | Python 3 stdlib core with subprocess adapter protocol (see docs/decisions/0005-bench-harness-language.md) |
| D-010 | Repository visibility | Accepted | Public repository (see docs/decisions/0003-repo-visibility.md) |

## 13. Risks

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Sub-millisecond end to end depends on the encoder choice | Headline claim could fail | Resolve D-001 early with a measured prototype, and report hot-path and end-to-end latency separately |
| Scope is very large | Sprawl, nothing finished | Phase gates, small tasks, explicit non-goals |
| Benchmark looks self-serving | No adoption as a standard | Neutrality rules in 7.4, outside reproduction, separate project |
| Agent output quality | Subtle bugs, false results | Reviewer, adversary, bench auditor, differential tests |
| Small-model quality (router, verifier, reranker) | Quality gains smaller than hoped | Measure each against the benchmark, and ship only what earns its place |
| Agents with machine access | Data loss, credential leaks | Isolated dev VM, repo-only mount, no personal credentials |

## 14. Change log

| Version | Date | Change |
| --- | --- | --- |
| 0.1 | 1 December 2026 | First draft: vision, architecture, benchmark, methodology, phases, decision register |
