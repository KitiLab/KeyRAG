# KeyRAG Phase 2 Design — Quality Layer

**Version:** 0.1  
**Date:** 8 December 2026  
**Status:** Proposed technical design; D-001 remains open until measured  
**Repository baseline inspected:** `KitiLab/KeyRAG` `main` at `54171999125e45efa0db2b6e7fda7547e499cb72`  
**Parent specifications:** `PLAN.md` and `SPEC.md` v0.1, plus `docs/decisions/0001`–`0009`

This document turns the Phase 2 scope in `SPEC.md` §8 and Master Plan §9 into an executable design. It does not rewrite the Phase 1 record or silently alter the published gate thresholds.

## 1. Ground truth and constraints

### 1.1 Phase 1 position

Phase 1 delivered the text hybrid engine, permissions, lifecycle, C ABI, CLI and benchmark adapter. Its recorded gate results are:

- **G1 quality: PASS** on the three real BEIR datasets using cached `bge-small-en-v1.5` vectors.
- **G2 speed: FAIL (0/4)**. The hybrid p50 ratios against `hybrid-rrf` were 60.5% (`scifact`), 28.1% (`nfcorpus`), 154.7% (`fiqa`) and 67.5% (`synth-100000`).
- **G3 index size: PASS (4/4)**; **G4 correctness: PASS**; **G5 reproducibility: PASS**.

The G2 result remains a failure. ADR-0009 explicitly carries the lexical speed debt into Phase 2 without changing G2's thresholds. Phase 2 must not report Phase 1 as a clean five-gate pass or retrospectively soften G2. The `phase1-final` tag and the recorded handoff mean Phase 2 can proceed with that debt explicitly accepted and tracked.

### 1.2 Current machine and measurement boundary

The current developer machine is the ThinkPad E14 on Intel x86_64 macOS Tahoe. `docs/MACOS.md` correctly says that local macOS timings are development references only. The Linux-only hardware-readiness and official gate scripts must not be run on macOS; they exit with code 3. The documented Linux KR-HW-1 data remains a historical reference, not the current local operating system.

No GPU, rented compute, model API, or paid service is assumed. Model training from scratch and large-scale fine-tuning are out of scope. Existing cached `scifact` and `nfcorpus` data can be used. `fiqa` embeddings are not currently present in the documented local cache and take roughly 4.4 hours to regenerate; do not regenerate them without owner approval after an inexpensive screen indicates a candidate is viable.

### 1.3 Repo documentation reconciliation

Before or during the first Phase 2 PR, reconcile these known stale statements without changing technical requirements:

1. `PLAN.md` §10 still describes the old `core/` and `ingest/` layout; `SPEC.md` §9 defines the implemented `crates/` layout and says the Plan must be updated when the spec refines it.
2. `SPEC.md` §3 still says the repository is private and licensing is undecided. The current repository is public, `LICENSE` is Apache-2.0, and ADR-0002 records Apache-2.0 for code and CC BY 4.0 for docs/specs/results.
3. `docs/PHASE1-STATUS.md` predates the later Phase 1 closing and macOS support commits. Verify exact PRs and SHAs from GitHub before updating it.
4. `specs/phase1-gate.md` says every G1–G5 gate must pass, while `docs/PHASE1-REPORT.md` and ADR-0009 record G2 as FAIL and carry the debt. Preserve both facts; do not edit the historical Phase 1 measurements to make them agree.

Do not alter the historical Fedora Linux KR-HW-1 measurement in `SPEC.md` or `docs/HARDWARE.md`; add a note distinguishing the historical benchmark environment from the current macOS development environment.

## 2. Decisions at a glance

| ID | Decision | Phase 2 design |
|---|---|---|
| D-001 | Query encoder strategy | Keep open until Briefs 202–204 measurements. Evaluate a small open transformer against BGE and StaticEmbedder controls. No candidate is preselected as the winner. |
| P2-D2 | Tensor runtime | Extend the existing C11 kernel library and Rust `kr-models` runtime. Scalar reference first; AVX2 second. No VNNI assumption. |
| P2-D3 | `.krm` | Add a version-2 model representation while retaining version-1 read support. Store int8 weights with explicit per-output-channel scale tensors and a deterministic model manifest. |
| P2-D4 | Router | Start with bounded, deterministic decomposition and filter extraction. Do not add an LLM or free-form generative router. Keep the original query in every plan. |
| P2-D5 | Iterative retrieval | At most three total retrieval rounds, subject to the existing provisional 5 ms loop budget and explicit stop conditions. |
| P2-D6 | Sufficiency and abstention | Score evidence coverage and conflicts, calibrate on a held-out split, and expose abstention as a first-class result. Never infer an answer. |
| P2-D7 | Citation verifier | `kr_verify` checks each supplied answer sentence against only the evidence passed by the caller and returns a support status plus exact span or none. |
| P2-D8 | Benchmark data | Use MultiHop-RAG and MuSiQue for multi-hop; SQuAD 2.0 plus a whole-index absence suite for abstention; a locally curated controlled suite plus carefully caveated RAGTruth analysis for citation support. |

## 3. D-001 — encoder experiment and decision rule

### 3.1 Why this decision comes first

Phase 1 shows that the current StaticEmbedder is fast but does not improve hybrid quality: its selected dense fusion weight was zero. Its reported `nDCG@10` was `0.6849` (`scifact`), `0.3229` (`nfcorpus`) and `0.2478` (`fiqa`), versus the Phase 1 BGE-backed KeyRAG results of `0.7300`, `0.3635` and `0.3602` respectively. StaticEmbedder remains a useful latency control, not a quality solution.

The BGE CPU query-embedding baseline is costly: the repo records about 30.162 ms median for single-thread query embedding on SciFact, and Phase 1 end-to-end p50 values of 28.149 ms on SciFact and 15.259 ms on NFCorpus. These are reference measurements, not official bench-ready results.

### 3.2 Candidates

1. **Control — current StaticEmbedder.** Measure it unchanged so that improvements are compared with the current fast path.
2. **Quality reference — `BAAI/bge-small-en-v1.5`.** Use the existing cached vectors and pinned cache revision as the quality ceiling/reference. Do not download or regenerate the BGE corpus cache unnecessarily.
3. **Primary small-transformer candidate — `sentence-transformers/all-MiniLM-L6-v2`.** The current model card identifies an Apache-2.0 model with 22.7M parameters and a 384-dimensional sentence vector. The model card documents mean pooling over the attention mask followed by L2 normalization. Resolve and record an immutable model revision before downloading; never build against floating `main`.
4. **Ablations — 4-layer and 2-layer prefixes of the same MiniLM checkpoint.** These are experiments only, not assumed valid encoders. Report any quality loss caused by dropping upper layers. Do not fine-tune them.
5. **Quantization ablation.** Compare native f32 reference weights with symmetric per-output-channel int8 weights. Keep the unquantized reference for output-drift measurement.

Do not add a learned sparse model to WP-A. If no dense candidate qualifies, the correct decision is “no replacement selected”; WP-B should improve lexical retrieval rather than relabel StaticEmbedder as a win.

### 3.3 Dataset sequence

**Cheap screen:** use the already cached `scifact` and `nfcorpus` datasets. Run BGE, StaticEmbedder and each candidate with identical corpus/query splits, identical engine and ANN settings, and fixed seeds.

**Full decision set:** include `fiqa` only if a candidate passes both cached-set quality and latency screens. Ask the owner before generating the missing FiQA cache; do not automatically launch the documented multi-hour embedding job. A D-001 decision remains provisional until all three real datasets have been measured or the owner explicitly records a scope-limited decision.

### 3.4 Measurements

For every candidate record:

- `nDCG@10`, `Recall@100` and retrieval rank stability on each dataset.
- Query encoding p50, p95 and p99, including tokenization, transformer, pooling and normalization.
- End-to-end query p50/p95, with query embedding included and excluded reported separately.
- Thread counts 1, 2 and 4; batch-1 is the query-path measurement. Batch throughput is reported separately and must not replace batch-1 latency.
- Model file bytes, resident memory, index bytes and any change in retrieval quality after int8 quantization.
- Exact pinned model revision, model-file SHA-256 values, converter command, runtime/compiler versions, hardware manifest and run IDs.

Use the same query set and engine configuration for all candidates. Do not tune fusion weights on the test set. Select any weights on a development split and freeze them before the held-out comparison.

### 3.5 Decision rule — fixed before measurement

A candidate is eligible only if all of these are true:

1. On **each** of `scifact`, `nfcorpus` and `fiqa`, its hybrid `nDCG@10` is no more than **0.020 absolute below** the Phase 1 BGE-backed KeyRAG reference (`0.7300`, `0.3635`, `0.3602`).
2. Its `Recall@100` is no more than **0.020 absolute below** the corresponding BGE-backed KeyRAG result.
3. On KR-HW-1 with four physical cores, query-encoding p50 is **at most 8 ms** and p95 is **at most 15 ms** for the actual benchmark query-length distribution. A **5 ms p50** is the stretch target, not a condition that may be silently substituted after measuring.
4. Quantized output drift stays within the published tolerance, and no scalar/AVX2 differential test fails.
5. No data leakage, model-license or dependency-policy failure is found.

Among eligible candidates, choose the one with the lowest end-to-end p50 while preserving the quality floors. If none qualifies, record that no transformer encoder met D-001. Retain the BGE cached-vector path as the quality reference and StaticEmbedder only as a fast control; do not ship an unqualified encoder as the default.

The quality values above come from the Phase 1 report, whose benchmark machine was marked `NOT READY`. They are fixed comparison references for the experiment, not newly certified leaderboard results. Re-run the full comparison on a bench-ready Linux system before publishing official KeyRAG-Bench claims.

### 3.6 Latency estimate and reasoning

`all-MiniLM-L6-v2` is documented as 22.7M parameters and 384 dimensions, versus the repo's 33.4M-parameter BGE-small reference. A simple parameter-count ratio is about 0.68; this suggests lower compute, but not a linear speedup because attention, memory traffic, tokenizer cost, quantization and AVX2 scheduling are not identical. The CPU has AVX2/FMA/BMI2 but no VNNI, so int8 matrix work uses multiply-add instruction pairs rather than VNNI dot-product instructions.

**Planning estimate only:** expect a quantized MiniLM query to land around **5–15 ms p50 on four physical cores** for short queries, with substantial workload and runtime variance. The 8 ms threshold is deliberately a measured gate, not a claim. If it misses, the correct report is a miss. Do not advertise sub-millisecond end-to-end retrieval on the basis of the parameter-count estimate.

## 4. Native tensor runtime (KR-M01)

### 4.1 Placement and policy

- C11 kernels live in the existing `kernels/` tree and stable `kr_kernels.h` interface.
- Safe Rust wrappers and the model execution graph live in `crates/kr-kernels` and `crates/kr-models` as appropriate.
- Keep the existing zero-crates.io-dependency engine policy. Do not add PyTorch, TensorFlow, ONNX Runtime or another ML framework to the engine.
- Every optimized path has a scalar reference, differential tests, ASan/UBSan coverage and a microbenchmark. Preserve the existing `KR_FORCE_ISA=scalar|avx2` test switch.

### 4.2 Required primitives

Implement and test:

1. f32 matrix multiplication.
2. symmetric int8 × int8 matrix multiplication with i32 accumulation and explicit activation/weight scales.
3. layer normalization (mean, variance, epsilon and affine parameters).
4. stable row-wise softmax (max-subtracted exponentials).
5. GELU using one specified approximation shared by the scalar and AVX2 references.
6. scaled dot-product attention for the model's self-attention layout, composed from the verified matmul, softmax and matmul primitives.

For quantized weights, use symmetric values in `[-127, 127]`; `-128` is forbidden. Weight scales are per output channel. Activations are dynamically quantized per row where the int8 path is selected, and dequantization plus bias addition is explicit. Attention scores, softmax, residual paths and layer normalization may use f32. No silent change of accumulator width or rounding mode is permitted.

The runtime must support the model's actual configuration loaded from the pinned model metadata. Do not hard-code assumed dimensions without validating the downloaded config. The first target is MiniLM-L6-H384; no generic transformer framework is required.

### 4.3 Scratch and allocation rules

All query-time tensor buffers are sized and allocated at model load or scratch initialization. After warm-up, the encoder call must not allocate on the heap. Enforce this with a counting allocator test around the public encoder call. Document maximum sequence length, maximum batch, scratch bytes and failure behavior for unsupported shapes.

### 4.4 Correctness and performance tests

- Differential scalar/AVX2 tests across odd dimensions, zero/one dimensions, non-aligned pointers, extreme values and randomized matrices.
- Integer kernels must match bit-for-bit. Float outputs must use an explicit absolute/relative tolerance and a documented accumulation order.
- Test layer norm, softmax and attention against a small, simple f32 reference implementation, including masks, padding and extreme logits.
- Use the model's pinned ONNX or other independent CPU reference only as an offline development oracle. It must not become a runtime dependency.
- Record kernel throughput and model latency, but mark macOS runs as development-only.

## 5. `.krm` model format v2

Retain `.krm` v1 read support for the existing StaticEmbedder model. Add a v2 representation for transformer weights; do not silently reinterpret v1 tensors.

### 5.1 Compatibility and layout

- New readers accept v1 and v2. A v1 reader must reject v2 clearly rather than partially loading it.
- Keep the existing little-endian, 64-byte-aligned payload convention and CRC32C checks.
- Prefer preserving the existing 64-byte header and 80-byte tensor descriptor. Represent quantization metadata through explicit companion scale tensors and a required versioned model-manifest tensor rather than introducing implicit offsets.
- Use a distinct v2 magic/version pair or another unambiguous version discriminator defined in `specs/model-format.md`; the implementation must never confuse v1 and v2.
- Validate tensor names, dimensions, byte lengths, alignment, scale counts, config values and CRCs before exposing a model handle.

### 5.2 Transformer tensors

The converter writes the pinned model's embeddings, per-layer Q/K/V and output projections, feed-forward projections, normalization parameters, biases, position/token-type embeddings where present, tokenizer vocabulary and configuration. Each int8 weight matrix has a corresponding f32 per-output-channel scale tensor. A versioned manifest records architecture, hidden size, layer count, heads, intermediate size, activation, normalization epsilon, pooling, maximum sequence length, tokenizer settings, source revision, source-file hashes and quantization scheme.

The converter must be deterministic: identical source files, options and tool version produce byte-identical `.krm` output. It must reject unsupported architectures instead of guessing. `.krm` files and source weights remain local and gitignored.

## 6. Reranker design (Briefs 201 and 205; implemented in WP-C)

Use late interaction over token vectors. For query token vectors `q_i` and document token vectors `d_j`, the MaxSim score is:

`MaxSim(q, d) = sum_i max_j dot(q_i, d_j)`

The first implementation reranks a bounded shortlist only; it must not scan all corpus token vectors. The candidate depth and token caps are experiment parameters, fixed before each run and reported with latency and memory.

Store document token vectors in an optional segment section (`SEC_MULTI_VEC`, type `33`, specified in `specs/segment-format.md` and implemented in Brief 201), with per-document offsets and per-token quantization scales. The segment header uses `minor = 1` for `SEC_HNSW` (type 32) alone and `minor = 2` whenever `SEC_MULTI_VEC` (type 33) is present. Existing readers skip unknown optional sections as required by KR-F05; new readers validate `minor >= 2`, all offsets, finite positive scales, `[-127, 127]` range, and zero padding. MaxSim remains opt-in and experimental until Brief 205 evaluates quality, latency, and storage overhead.

The reranker must preserve the Phase 1 retrieval result as a fallback and must report its added latency, memory and quality delta independently. A plausible first cap is 32 query tokens, 16–32 stored document token vectors and a top-50 rerank shortlist; this is a starting experiment, not a performance claim. If memory or latency is unacceptable, reduce the representation or keep reranking opt-in rather than weakening format safety.

## 7. Router and iterative retrieval (Briefs 206 and 207; implemented in WP-C)

### 7.1 Conservative router

KeyRAG does not run a generator. The initial router therefore uses deterministic, explainable operations:

- Keep the original query as the first retrieval path.
- Split only clear conjunctions and relational clauses into at most three subqueries.
- Extract only filters that are explicitly present and parseable (for example, date ranges or known metadata fields); never invent a filter value.
- Preserve the evidence relationship between subqueries so the loop can identify which hop remains unsupported.
- Fall back to the original query when decomposition confidence is low.

If the D-001 encoder qualifies, it may score/rank clause candidates or route templates. It must not generate free-form subqueries or invoke an external LLM. Report the rule/model path used for each decision.

### 7.2 Loop contract

- Maximum: three total rounds, including the initial retrieval.
- Default iterative-loop budget: 5 ms, matching the provisional value in KR-R02. Measure and report router, search and merge time separately. The budget is enforced with a monotonic clock; on expiry, return the best evidence collected so far.
- Stop on sufficient evidence, no new evidence, maximum rounds, or budget exhaustion.
- Deduplicate chunks across rounds and preserve deterministic tie-breaking.
- Apply principal and metadata permissions before candidate generation on every round, not after fusion.
- Record round number, subquery id, candidate counts, new evidence count, budget consumed and stop reason in the trace ring.

Do not silently treat “no new evidence” as “sufficient evidence.” Those are different stop reasons.

## 8. Sufficiency and calibrated abstention (Brief 208)

The sufficiency result must be based on evidence, not on the system's confidence that a plausible answer exists. Inputs include:

- coverage of the requested query facets/subqueries;
- whether required supporting documents or independent evidence sources were retrieved;
- score margins and duplicate evidence;
- contradictions or unresolved version conflicts;
- permission-filtered evidence availability;
- explicit missing-hop and budget-exhaustion reasons.

Expose a calibrated sufficiency score, an answer/abstain decision, and machine-readable reasons. Calibrate on a development split and freeze the threshold before the held-out test. A missing or inaccessible document must not be treated as evidence that the answer is false; it means the index did not supply sufficient evidence.

## 9. Citation verifier API (Brief 209)

`kr_verify` does not generate or rewrite an answer. The caller supplies an answer plus the evidence records it intends to cite. For each answer sentence, return:

- a status: `SUPPORTED`, `CONTRADICTED`, `INSUFFICIENT` or `UNVERIFIABLE`;
- a calibrated support score;
- the cited chunk id and exact byte span when support is found, otherwise no span;
- an explanation code suitable for tracing (for example, `NO_CITATION`, `NO_MATCHING_SPAN`, `CONFLICTING_EVIDENCE`, `INSUFFICIENT_EVIDENCE`).

Validate UTF-8 boundaries and all chunk/span references. The verifier may only cite evidence passed by the caller and visible to that caller's principal. It must not consult hidden index data or outside knowledge. Clearly document that “supported” means supported by the supplied evidence, not proven true in the world.

Start with a deterministic lexical/span/number/entity consistency baseline and a small calibrated scoring layer. Add a model-based entailment component only if it can be measured and run natively within the CPU budget. Cosine similarity alone is not an entailment test and must not be presented as one.

## 10. KeyRAG-Bench Phase 2 data and dimensions

Keep the `kr-adapter/1` command sequence and result format backward compatible. Phase 2 needs answerability and verifier inputs that do not fit the existing TREC-only retrieval output. Add a separate, versioned optional quality-evaluation protocol (proposed `kr-quality/1`) for fixed query/evidence/claim fixtures. Do not add undocumented commands to `kr-adapter/1`. Systems that do not implement an optional dimension are excluded from that dimension and the composite is renormalized as already specified in `SPEC.md` §7.2.

### 10.1 Multi-hop retrieval

- **Primary RAG-specific candidate: MultiHop-RAG.** Its upstream repository describes 2,556 queries with evidence spread across 2–4 documents and declares ODC-BY. Use it as a downloaded development dataset; do not commit its data. The license declaration is from the upstream repository; source-news-text provenance was not independently audited, so do not redistribute it or publish raw examples without further review.
- **Secondary: MuSiQue.** The upstream repository declares CC BY 4.0. It provides composed multi-hop questions and supporting facts. Its README warns that some single-hop component questions in dev/test can overlap the seed datasets. The current MiniLM model card also lists SQuAD 2.0 and Natural Questions among its training sources; therefore, check question/component overlap before treating MiniLM's MuSiQue score as clean generalization evidence.

Report at least `supporting_evidence_recall@k`, `complete_evidence_recall@k` (all required evidence retrieved), and per-hop evidence coverage. Since KeyRAG does not generate answers, do not score answer fluency or claim answer exact-match as a KeyRAG engine metric.

### 10.2 Abstention

- Use the public SQuAD 2.0 dev split as an external paragraph-level no-answer calibration check. The official Stanford site describes more than 50,000 adversarially written unanswerable questions and declares CC BY-SA 4.0. This tests whether a verifier recognizes insufficient evidence in a supplied passage; it is not by itself a whole-index RAG benchmark.
- Add a closed-world whole-index abstention suite built from the multi-hop corpus: answerable questions retain all required evidence; paired unanswerable cases remove the required evidence from the query's index view. Verify absence against the full view and manually inspect a sample for leaked alternate evidence.
- Report AUROC, balanced accuracy, false-answer rate on unanswerable questions, answer coverage on answerable questions, Brier score and expected calibration error (ECE). Never maximize abstention by refusing every question.

### 10.3 Citation faithfulness

- Build a small controlled suite with supported, contradicted and insufficient-evidence claims. Every example has exact source chunk ids and gold byte spans. Use deterministic synthetic cases for edge coverage, plus manually checked natural examples; record the annotation method and disagreement rate.
- RAGTruth is a useful supplemental research corpus: the upstream repository declares MIT and describes word-level hallucination annotations. However, its source information includes examples drawn from other datasets (including MARCO, CNN/DailyMail, recent news and Yelp). The MIT repository license does not by itself prove that every underlying source text is redistributable. Use only after each source corpus's terms are checked; otherwise keep it as a research reference, not a public benchmark dependency.
- Do not use an LLM-as-judge as the only ground truth. No model API or paid annotation service is assumed.

### 10.4 Score governance

Keep the Phase 1 retrieval, latency and memory scores visible. Add Phase 2 multi-hop, abstention and citation-faithfulness results using the already proposed weights in `SPEC.md` §7.2; do not silently change weights. Publish per-dimension counts, confidence intervals where feasible, dataset revision/checksums, license notes, hardware readiness and all system configurations. Unsupported dimensions are marked partial and renormalized exactly as the existing spec states.

## 11. Phase 2 acceptance gates

All thresholds below are proposals to freeze in the Phase 2 gate spec before the corresponding benchmark is measured.

| Gate | Acceptance target |
|---|---|
| Encoder (D-001) | The five eligibility conditions in §3.5 pass on all three real datasets; otherwise record no winner. |
| Retrieval regression | On existing `scifact`, `nfcorpus` and `fiqa` tests, no Phase 2 default configuration loses more than 0.005 absolute `nDCG@10` versus the Phase 1 BGE-backed reference unless the report names an explicitly opt-in quality/speed mode. |
| Lexical speed debt | On a bench-ready paired Linux run, Phase 2 hybrid p50 is at most 75% of the Phase 1 KeyRAG hybrid p50 on each real dataset, while preserving the retrieval regression bound. The original Phase 1 G2 thresholds remain unchanged and the Phase 1 verdict stays FAIL. |
| Multi-hop | `complete_evidence_recall@20` improves by at least 10 percentage points over the Phase 1 single-pass baseline; `supporting_evidence_recall@50` is at least 0.85. Compute the Phase 1 baseline before Phase 2 changes and freeze the dataset splits first. |
| Reranker | Adds at least 0.010 absolute `nDCG@10` on the multi-hop set or improves complete-evidence recall without violating the general retrieval regression bound; report quality, latency and memory together. |
| Router/loop | Never exceeds three rounds or the 5 ms iterative-loop budget; deterministic output; logs every stop reason; no permission bypass; no unsupported subquery silently counted as evidence. |
| Abstention | AUROC at least 0.85, balanced accuracy at least 0.80, ECE at most 0.05, false-answer rate at most 10% on unanswerable cases, and answer coverage at least 70% on answerable cases at the frozen threshold. |
| Citation verification | Sentence support F1 at least 0.85 and unsupported-claim false-accept rate at most 5% at supported-claim coverage of at least 70%; exact returned spans must always lie inside caller-supplied evidence. |
| Correctness/security | CI green; scalar/AVX2 differential tests, ASan/UBSan, Miri, policy rules, ABI check and relevant fuzz tests pass; no permission leaks or out-of-bounds span access. |

If there is no bench-ready Linux machine, record the relevant performance gates as **NOT MEASURED / BLOCKED**, not PASS. The macOS machine may be used for local correctness and development timing only.

## 12. Work packages

### WP-A — Encoder experiment and tensor runtime (this prompt first)

- **Brief 202:** scalar references, C11/AVX2 tensor kernels and native runtime primitives.
- **Brief 203:** deterministic `.krm` v2 converter and `SmallTransformerEncoder` for the pinned MiniLM candidate; reference-output and zero-allocation tests.
- **Brief 204:** run the pre-registered D-001 experiment, publish the comparison, and create the encoder decision record (`docs/decisions/0010-encoder-strategy.md`). A decision may explicitly select no new encoder.

WP-A does not implement MaxSim token storage, the router, iterative loop, abstention or `kr_verify`.

### WP-B — Lexical speed and parallel retrieval

- Implement the ADR-0009 work in order: tighter block-max WAND upper bounds, quantized impact/block-max representation, candidate-depth sweep, then two-thread lexical+dense execution where it pays.
- Every optimized path keeps an exhaustive/scalar reference and byte-identical result tests where applicable.
- Compare back-to-back paired runs on bench-ready Linux; no macOS numbers are official. Do not alter Phase 1 G2 thresholds or its verdict.

### WP-C — Reranker, router, abstention, verifier and Phase 2 gate

- **Brief 201:** multi-vector section and MaxSim storage/kernel path.
- **Brief 205:** late-interaction reranker.
- **Briefs 206–207:** deterministic router, decomposition and budgeted loop.
- **Brief 208:** sufficiency signal and calibrated abstention.
- **Brief 209:** `kr_verify` API and benchmark quality protocol.
- **Brief 210:** Phase 2 gate report with all dimension scores, limits, license notes and explicit NOT MEASURED states.

One independent reviewer performs the Phase 2 review in a fresh session after WP-A, WP-B and WP-C are merged. CI runs for every PR. The reviewer may block only for wrong/leaked results; crash, hang, UB or silent corruption; irreproducible numbers; false/cherry-picked gate statements; secrets, data, unverified licenses or dependency-policy violations. Other findings become backlog issues.

## 13. What is infeasible on this setup

- Training a useful transformer from scratch, training a ColBERT-style model at scale, or training a large verifier/router model.
- Fine-tuning a large encoder on GPU or renting external accelerators.
- Running a generator LLM inside KeyRAG or using a generative model to produce arbitrary decompositions.
- Claiming sub-millisecond end-to-end latency while query encoding is several milliseconds. Keep embedding, retrieval, reranking and full-loop latency separate.
- Official benchmark publication from macOS timings or a thermally/unready Linux run.
- Committing datasets, model weights or generated `.krm` binaries to the repository.
- Treating MIT on a benchmark repository as proof that all embedded third-party source text has the same license.

The design is intentionally conservative: build and measure small native components, ship only those that pass the frozen quality, latency, memory and safety tests.

## 14. External source and license checks (checked 8 December 2026)

- `sentence-transformers/all-MiniLM-L6-v2` model card: Apache-2.0; 384-dimensional embeddings; 22.7M parameters; mean-pooling and normalization procedure. <https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2>
- Sentence Transformers efficiency documentation: confirms the 22.7M parameter count and describes CPU/ONNX inference measurement methodology. <https://www.sbert.net/docs/sentence_transformer/usage/efficiency.html>
- MultiHop-RAG upstream README: 2,556 queries with evidence distributed across 2–4 documents; declares ODC-BY. <https://github.com/yixuantt/MultiHop-RAG>
- MuSiQue upstream README: declares CC BY 4.0 and warns about overlap with its seed single-hop datasets. <https://github.com/stonybrooknlp/musique>
- SQuAD 2.0 official Stanford site: more than 50,000 adversarially written unanswerable questions; dataset distributed under CC BY-SA 4.0. <https://rajpurkar.github.io/SQuAD-explorer/>
- RAGTruth upstream README and LICENSE: repository declares MIT and provides word-level hallucination annotations; underlying source corpora require separate license verification. <https://github.com/ParticleMedia/RAGTruth>
