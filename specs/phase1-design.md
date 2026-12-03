# KeyRAG Phase 1 Design

Version 0.1, 3 December 2026. Implements Master Plan v0.1 and Product Specification v0.1 for Phase 1 (text hybrid core). Status: draft, approved by the owners' delegate. After export this file lives at specs/phase1-design.md and is the input to every Phase 1 work package.

## 1. Purpose and scope

Phase 1 builds the first working KeyRAG engine for text: lexical (BM25) and dense search in one native index, fused into one ranked answer, with permissions built in, crash-safe updates, a C ABI, a CLI, and a benchmark adapter. It ends at the gate in specs/phase1-gate.md.

In scope: segment format, kernels, lexical index, dense index, query engine, permissions and filters, lifecycle, static encoder, API, CLI, bench adapter. Out of scope (later phases): reranking, router, verifier, graph, aggregation, multimodal, multi-writer.

This document records decisions. Byte-exact layouts are produced by the first work package as specs/segment-format.md and specs/kernels.md, derived from sections 4 and 5, with every ambiguity resolved and listed.

## 2. Decisions at a glance

| # | Decision | Why |
| --- | --- | --- |
| D1 | Segment-local 32-bit document ids. Global address is (segment, local id). External string ids live in a doc table. | Compact postings, bitmap-friendly, no global renumbering on merge |
| D2 | Term dictionary is an open-addressing hash table with a fixed in-tree hash, not an FST | One or two cache misses per lookup, trivial deterministic writer, no sorted-order feature needed in Phase 1 |
| D3 | Postings in blocks of 128 documents, bit-packed deltas and term frequencies, with skip data carrying a block-max score bound. BM25 parameters are fixed at build time | Block-max pruning, SIMD-friendly decode |
| D4 | Dense vectors stored as int8 with a per-vector scale, plus 1-bit sign codes. No f32 copy by default | Memory bandwidth is the budget; int8 is near-lossless for ranking, and keeps index bytes inside gate G3 |
| D5 | The ANN structure (flat with binary prefilter, IVF, or graph) is chosen by a measured experiment with a fixed decision rule (section 7) | Closes D-006 with data, not opinion |
| D6 | Permissions and filters use Roaring-style compressed bitmaps (array and bitmap containers) | Fast set algebra, small, deterministic |
| D7 | Integrity checksums are CRC32C, implemented in-tree (table-driven, with an SSE4.2 path) | No dependency, hardware-assisted |
| D8 | Hybrid retrieval is BM25 top 100 plus dense top 100, fused by reciprocal rank fusion with k = 60 | Same recipe as the baseline hybrid-rrf, so quality parity is meaningful |
| D9 | Query vectors come from the caller (for parity runs, the cached bge-small vectors) or from the StaticEmbedder | Separates engine quality from encoder quality (gate G1 versus G1b) |
| D10 | Lifecycle: manifest plus write-ahead log plus in-memory buffer, tiered merging, snapshot readers | Crash safety with plain files |
| D11 | Text analysis matches the baseline (tantivy en\_stem): split on non-alphanumeric characters, lowercase, drop tokens over 40 characters, English Porter2 stemming | Lexical quality parity with the BM25 baseline |
| D12 | The benchmark adapter is a native Rust program speaking kr-adapter/1 | No interpreter overhead in KeyRAG's measured latency |
| D13 | All unsafe code lives in kr-kernels, kr-capi, and files named mmap\*.rs inside kr-format | Keeps policy rule R3 true |

## 3. Data model and identity

- The retrieval unit is a **chunk** (in benchmarks, one corpus document). Fields: external id (UTF-8 string, no whitespace, unique in the index), optional title, text, optional dense vector, optional metadata values, optional permission groups.
- Internal ids: each segment numbers its chunks 0 to n-1 in the order they were added. n is below 2^32.
- Updates replace by external id: the old chunk is tombstoned and a new chunk is added. Each chunk carries a version number (a u64 column).
- Dense vectors have a dimension d fixed per index. Internally padded\_dim = d rounded up to a multiple of 64 (zero-padded). d = 384 needs no padding.

## 4. Segment format v1

One immutable file per segment (extension .krseg). Little-endian. Every section starts at a 64-byte aligned offset.

### 4.1 Layout

Header (128 bytes), section table (48 bytes per section), section data, footer (32 bytes).

### 4.2 Header

Magic KRSEG followed by three zero bytes. Format major (u16), minor (u16), flags (u32), segment id (u64, random at creation), created time (u64, unix ms; excluded from the determinism comparison only through the writer option fixed\_time), number of chunks (u32), number of sections (u32), section table offset (u64), section table length (u64), header CRC32C (u32), reserved zeros to 128 bytes. A reader rejects a newer major version and ignores unknown flags and sections.

### 4.3 Section table entry (48 bytes)

Type (u32), flags (u32), offset (u64), length (u64), CRC32C of the section bytes (u32), reserved (u32), count (u64, section specific), aux (u64, section specific).

### 4.4 Footer (32 bytes)

Magic KRSEGEND, total file length (u64), CRC32C of every byte before the footer (u32), CRC32C of the footer's own preceding fields (u32), reserved.

### 4.5 Sections

| Type | Name | Contents |
| --- | --- | --- |
| 1 | DOC\_IDS | u64 offsets\[n+1\], then a UTF-8 id pool |
| 2 | TEXTS | u64 offsets\[n+1\], then a UTF-8 text pool |
| 3 | TITLES | same layout as TEXTS, optional |
| 4 | DOC\_LEN | u32 token count per chunk |
| 5 | DICT | header (term count, table size as a power of two at most half full, hash seed), then u32 slots holding term id plus one (0 means empty), linear probing. Hash = fmix64(fnv1a64(term bytes)) with the fixed seed. Term bytes sit in the pool referenced by TERM\_META |
| 6 | TERM\_META | per term: document frequency u32, postings offset u64, postings byte length u32, skip entry count u32, term string offset u32 and length u16, and the term pool |
| 7 | POSTINGS | per term: skip entries, then blocks. A block holds up to 128 chunks: a width byte and bit-packed deltas for chunk ids, a width byte and bit-packed term frequencies minus one. The last block may be short. A skip entry per block holds: last chunk id (u32), block byte offset (u32), and a block-max bound (f32) |
| 8 | VEC\_I8 | 64-byte sub-header (d, padded\_dim, rows), f32 scales\[n\], then n rows of padded\_dim signed bytes. Values are within -127 to 127, never -128 |
| 9 | VEC\_BIN | n rows of sign bits (1 where the component is positive), row stride = padded\_dim/8 bytes rounded up to 16 |
| 10 | TOMBSTONES | one bit per chunk, 1 means deleted |
| 11 | PERMS | group table, then one compressed bitmap per group, plus an optional public bitmap |
| 12 | COLUMNS | named typed columns: i64, f64, bool, and categorical (dictionary plus u32 codes) |
| 13 | SEG\_META | BM25 parameters k1 and b (f32), total token count (u64), average document length (f64), analyzer id and version, vector model name and revision (strings), dimension |
| 14 | VEC\_F32 | optional full-precision vectors, written only on request |
| 32 to 39 | reserved | ANN structures, defined by the Phase 1 D-006 decision record as format minor version 1 |

Per-vector int8 quantization is symmetric: scale = max absolute component / 127, q = round(x / scale), clamped to -127 to 127.

### 4.6 Rules

- Writer is deterministic: identical inputs and options give byte-identical files. Sections appear in ascending type order. Padding bytes are zero.
- Reader verifies header, section table, and footer length on open. Section CRCs are verified on demand and by the verify command.
- Open cost does not depend on segment size: no section is read during open apart from the header, table, and footer.
- The reader never reads out of bounds, panics, or hangs on arbitrary bytes. Every offset and length is checked against the file length with overflow-safe arithmetic.

## 5. Kernel library (C)

All kernels have a scalar reference (\_ref) and an AVX2 version (\_avx2), selected once at startup from CPU feature detection. KR\_FORCE\_ISA=scalar forces the reference. Phase 1 kernel set:

| Kernel | Purpose |
| --- | --- |
| i8\_dot\_batch | one query vector against many rows, i32 results. Hot kernel. Uses the abs and sign trick with maddubs then madd, which is exact because inputs never contain -128 (so 2 x 127 x 127 cannot saturate a 16-bit lane). Unrolled for padded\_dim of 384, generic for any multiple of 64. Software prefetch of upcoming rows |
| hamming\_batch | sign-code distance by popcount, many rows |
| f32\_dot | float dot product |
| quantize\_i8, sign\_bits | encode f32 vectors |
| bitunpack128, prefix\_sum | decode posting blocks |
| bm25\_accumulate | term score accumulation over decoded blocks |
| topk\_threshold\_filter, topk\_merge | bounded top-k selection using compare and movemask to skip rows below the current k-th score |
| bitmap\_and, or, andnot, popcount, iterate | filter algebra on dense bitsets |
| crc32c | table-driven with an SSE4.2 path |

Rules: integer kernels match the reference bit for bit; float kernels match within a documented tolerance. Each kernel gets at least one million randomized differential cases plus edge cases (length 0 and 1, unaligned pointers, extreme values), runs clean under ASan and UBSan, and has a microbenchmark. Performance gate for i8\_dot\_batch: at least 70 percent of the single-thread read bandwidth measured in docs/HARDWARE.md for the same working-set size, or a written explanation.

## 6. Lexical index and BM25

- One field per chunk: title, a space, then text, analyzed by decision D11.
- BM25: idf = ln(1 + (N - df + 0.5) / (df + 0.5)); score = idf x tf x (k1 + 1) / (tf + k1 x (1 - b + b x dl / avgdl)); k1 = 1.2, b = 0.75 baked into the segment (SEG\_META). Changing them means rebuilding. N, df, and avgdl are index-wide, summed over live segments when a snapshot is created. Tombstoned chunks still count until merged, the same approximation Lucene uses.
- Exact document length is used. The baseline (tantivy) quantizes lengths to one byte, so tiny score differences are expected and are not a defect.
- Block-max bound per block: the maximum over the block of tf x (k1 + 1) / (tf + k1 x (1 - b + b x dl / avgdl)), multiplied by idf at query time.
- Query evaluation: document-at-a-time with MaxScore and block-max pruning for the top 100. A differential test proves it returns exactly the same top-k as exhaustive scoring (ties broken by smaller chunk id).
- Analyzer: Unicode-aware split on non-alphanumeric characters, lowercase, drop tokens longer than 40 characters, English Porter2 (Snowball) stemmer implemented in-tree. Conformance test: on the SciFact vocabulary, stems agree with the baseline tantivy analyzer for at least 99.9 percent of distinct tokens, disagreements listed in the report.

## 7. Dense index and the D-006 experiment

Candidates (all over the same int8 vectors): (A) exact int8 flat scan; (B) binary prefilter (top 10 x K by Hamming distance) then int8 rescoring; (C) IVF with binary or int8 lists; (D) a graph (HNSW-style) with int8 distances.

Experiment data: SciFact and NFCorpus cached bge vectors, FiQA cached bge vectors when available (about 57,000 real vectors), synthetic hash384 sets at 10k, 100k, and 1M. Metric: ANN recall@100 against exact int8 top-100 over the same vectors, plus hot-path p50 and p99, build time, and index bytes, single thread, paired runs.

Decision rule, applied mechanically: among candidates whose recall@100 relative to exact is at least 99.5 percent on every dataset, pick the one with the lowest p50 at 100k (and report 1M). If none qualifies at 100k, pick the highest recall among those within 2x of the best p50 and record the gap. The outcome is a decision record (docs/decisions/0006-dense-structure.md), a format minor version bump if new sections are needed, and the matching section definitions.

Expectation from the Phase 0 hardware measurements (about 19 GB/s DRAM bandwidth, about 137 ns random access): exact int8 scanning is fine to roughly 20k to 50k chunks, binary prefilter extends that to 100k to 300k, and 1M needs IVF or a graph with batched, prefetched memory access. The experiment confirms or refutes this.

## 8. Permissions, filters, tombstones

- A principal maps to a set of group ids. The allowed set = union of the group bitmaps (plus the public bitmap) minus tombstones, intersected with metadata filters (equality and range on i64 and categorical columns).
- Result: one dense bitset per segment per query (12.5 KB per 100k chunks), computed before candidate generation and used by both the lexical and the dense path.
- A query without a principal is rejected unless the index was opened in open mode (SPEC KR-P02).
- Container types in Phase 1: array (sorted u16, up to 4096 values) and bitmap (8 KiB). Run containers are a later optimization.

## 9. Query engine

Plan per query: build the allowed bitset; analyze text; lexical top 100 and dense top 100 over every live segment; merge the per-segment candidates; reciprocal rank fusion (score = sum of 1 / (60 + rank)); return the top k (k up to 100) with chunk id, external id, fused score, and the per-component ranks. Ties break by external id order of insertion (the lower global ordinal wins), so results are deterministic.

Rules: no heap allocation on the query path (a preallocated per-thread scratch arena sized at open: bitset, accumulators, heaps, decode buffers); a fixed-size trace ring records stage timings and candidate counts per query; results are written to a caller-owned buffer, and the call reports the needed size if it is too small.

## 10. Static encoder and model format

- **StaticEmbedder:** tokenize with the bge WordPiece vocabulary (BERT uncased: lowercase, strip accents, split punctuation, greedy longest match with ## continuation, 100-character word limit, unknown token otherwise), look up one 384-dimension int8 row per token, mean-pool, scale, normalize. Cost is microseconds.
- **Distillation (offline dev tool):** run bge-small-en-v1.5 on every vocabulary token alone, then reduce and weight the outputs (principal-component removal and frequency weighting in the style of Model2Vec) to build the table. Written in Python with fastembed inside the baseline venv, output a .krm file. Quality loss versus bge-small is reported as gate G1b, not gated.
- **WordPiece conformance test:** token ids agree with the reference tokenizer on at least 99.9 percent of 1,000 sampled SciFact and NFCorpus strings, disagreements listed.
- **.krm model file v1:** magic KRM1, version, tensor count; per tensor a 32-byte name, dtype (f32, f16, i8, bytes), up to 4 dimensions, offset, length, CRC32C; data 64-byte aligned; vocabulary stored as a bytes tensor (u32 offsets plus UTF-8 pool).

## 11. Index lifecycle

Index directory: seg-\<id>.krseg files, wal-\<generation>.log, manifest-\<generation>.txt, CURRENT.

- Manifest: text file, first line KRMANIFEST 1, generation, then one line per live segment (file name, chunk count, byte length, CRC32C), then a final CRC line. CURRENT names the live manifest and is replaced atomically (write temp, fsync, rename, fsync directory).
- Writes go to an in-memory buffer and a write-ahead log: records of length (u32), CRC32C (u32), payload (add chunk or delete external id). The buffer is searched by brute force at query time and flushed to a new segment when it reaches a configurable size (default 10,000 chunks) or on request.
- Tiered merging: when 8 segments of similar size exist, merge them into one, dropping tombstoned chunks. int8 vectors and postings are copied, not recomputed.
- Snapshots: a query clones an Arc of the current snapshot (a std lock held only for the clone, nanoseconds, never during the query) and works on it; writers publish a new snapshot after each flush or merge. This refines SPEC KR-L04 from "no locks" to "no lock held during a query".
- Crash safety: a kill -9 at any step leaves a consistent index. Verified by fault injection that stops the process after each numbered write step and then opens the index.
- One writer, many readers in Phase 1.

## 12. API, CLI, bench adapter

- **C ABI:** kr\_open, kr\_close, kr\_add, kr\_delete, kr\_flush, kr\_query, kr\_stats, kr\_trace\_dump, kr\_version, kr\_verify\_index. Opaque handles, error code enum, caller-owned buffers, thread-safe queries. kr\_verify and kr\_aggregate arrive in later phases. Header crates/kr-capi/include/keyrag.h with KR\_ABI\_VERSION\_MAJOR, MINOR, and PATCH; the dormant ABI check (CI rule) activates here.
- **CLI keyrag:** index (from JSONL, optional vector cache or static model), query, add, delete, flush, inspect, verify, trace, and adapter (see below).
- **Bench adapter:** keyrag adapter speaks kr-adapter/1 on stdin and stdout, written in Rust with a small in-tree JSON reader and writer. Config: vectors = bge-cache (read vectors from the embedding cache; query vectors are not timed), static (StaticEmbedder; query embedding is inside the timed call), or none (lexical only); mode = hybrid, lexical, or dense; ann structure per D-006. Timing uses a monotonic clock around exactly the engine call, as the protocol requires. Registered as bench/baselines/keyrag/.

## 13. Work packages

Three packages, each one agent session with one PR per sub-milestone, self-merged on green CI. One independent review after WP3 (the four-blocker rule from Phase 0).

| WP | Contents | Done when |
| --- | --- | --- |
| WP1 foundations | specs/segment-format.md and specs/kernels.md; the SPEC amendments of section 14; the kernel library with differential tests, sanitizer runs, microbenchmarks; CRC32C, bitmap containers; kr-format with mmap, writer and reader for sections 1, 2, 3, 4, 8, 9, 10, 11, 12, 13, deterministic output, a mutation fuzz test | Differential tests green, kernel performance gate met or explained, writer and reader round trip, determinism and fuzz tests pass, CI green |
| WP2 search core | Analyzer and Porter2 with conformance tests; DICT, TERM\_META, POSTINGS writer and reader; BM25 with pruning and its differential test; dense candidates A to D and the D-006 experiment and decision record; WordPiece tokenizer, .krm format, distillation tool, StaticEmbedder; query engine with permissions, filters, and RRF; per-thread scratch and trace ring | Lexical parity with the BM25 baseline, D-006 decided and recorded, engine-parity run on SciFact and NFCorpus within gate G1, CI green |
| WP3 delivery | Lifecycle (WAL, manifest, memtable, flush, merge, snapshots, fault injection); C ABI, header, Rust crate, CLI; bench adapter; paired gate runs against the baselines on a bench-ready machine; gate report | Gates G1 to G5 evaluated and reported, independent review ready |

## 14. Amendments to the Product Specification

WP1 makes these exact edits to SPEC.md and records them in the change log:

1. KR-L04: replace "The query path takes no locks" with "No lock is held during a query; a snapshot is acquired with a brief lock held only to clone a reference".
2. KR-K02 and KR-F02: add "int8 vector components are within -127 to 127; -128 is forbidden".
3. KR-F02: vectors are stored as int8 plus sign codes; a f32 copy is optional.
4. Gate G3 (specs/phase1-gate.md): index bytes are compared like for like. The comparable KeyRAG figure excludes TEXTS and TITLES (the baselines store no content), and includes DOC\_IDS only if the baseline index also stores ids. The builder inspects the baseline adapters, states exactly what each baseline's index\_bytes covers, and records it.
5. Gate G2 uses paired runs: baseline and KeyRAG are measured back to back in the same bench-ready session; the absolute millisecond thresholds in the gate file are indicative only.

## 15. Assumptions and risks

| Item | Note |
| --- | --- |
| Query embedding with bge-small costs about 30 ms single-threaded on this CPU (measured in Phase 0) | End-to-end under 1 ms is impossible with that model. The static encoder (microseconds) is the Phase 1 answer, and decision D-001 in Phase 2 decides what replaces it if quality is not enough |
| Static encoder quality | Expected to be below bge-small. Reported as G1b |
| Porter2 and WordPiece parity | Conformance tests with listed disagreements. Small deviations are acceptable if quality parity holds |
| Graph or IVF search in zero-dependency Rust | The largest implementation risk in WP2. The decision rule favors the simplest structure that meets recall |
| FiQA vectors for the D-006 experiment | Come from the overnight baseline run. Without them the experiment uses SciFact, NFCorpus, and synthetic sets and says so |
| Hot-path numbers on a thermally limited laptop | Paired runs and the ready check control this. Absolute numbers are development references only (decision D-009) |
| Scope | If a package overruns, cut order: run containers, f32 copy, merge tiers, 1M experiment size. Never cut the differential tests, fuzzing, or crash tests |
