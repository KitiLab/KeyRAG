# Phase 1 Status

- **Status:** Closed (`phase1-final` tag at `679dadd725b7ffb943fc03afabf270904daa84f6`).
- **Gate Verdict:** **G1 PASS (3/3)**, **G2 FAIL (0/4)**, **G3 PASS (4/4)**, **G4 PASS**, **G5 PASS**. Per [ADR-0009](decisions/0009-carry-lexical-speed-debt.md), G2 thresholds are unchanged and the lexical speed debt is carried into Phase 2.
- **Last Updated (UTC):** `2026-12-08T00:00:00Z`

## Phase 1 Implementation PRs on `main` (PRs #24–#37, #45–#46)

| PR | Branch / Milestone | Merge Commit (`main`) | Notes |
| :--- | :--- | :--- | :--- |
| `#24` | `phase0/closeout` | `cef0b2b0d53db2935eb34583d3aad503f332cedd` | Phase 0 close-out (C1–C9) |
| `#25` | `phase1/wp1a-specs` | `328651f4bb51ae2e21347b20441ddadf27d8fa5c` | W1a: Phase 1 specs, ADR-0007, SPEC amendments |
| `#26` | `phase1/wp1b-kernels` | `03a84d4f247ffb0f8ef77121258aa014e1fdfe0e` | W1b: C11 kernel library, 1M diff tests, sanitizers, kbench |
| `#27` | `phase1/wp1c-format` | `f371c0a6c18e0b1f9e7073810bdc00b72ba3a71b` | W1c: `kr-kernels` Rust bindings, `kr-format` reader/writer |
| `#28` | `phase1/wp2a-prelude` | `bbb94fe5c6fa977199b14782492b9ec6553cba41` | W2a: prelude, `i8_score_topk` tuning, `i8_score_rows` |
| `#29` | `phase1/wp2b-lexical` | `12d0ca9e9b939e029bfb6865b76c0cdf0d454376` | W2b: Unicode/Porter2 analyzer, lexical BM25 index |
| `#30` | `phase1/wp2c-dense` | `ad2c3544a3bd5546d39e68b3d3cd3952e814bf48` | W2c: dense candidates A–D, D-006, ADR-0006 |
| `#31` | `phase1/wp2d-static-encoder` | `0f2ff5946f2e8d483d9184bda7b2fc005660db28` | W2d: `.krm` v1, WordPiece tokenizer, `StaticEmbedder` |
| `#32` | `phase1/wp2e-engine` | `a84dfa83923ca1b228d66cf3e65dd9862331c74b` | W2e: hybrid search core, trace ring, WP2e eval |
| `#33` | `phase1/fiqa-baselines` | `ce055e1c5fe7ee3a8d4336c9d3d6f8dab29297f0` | FiQA `bge-small` baselines |
| `#34` | `phase1/wp3a-performance` | `64b441fc5009ab1490f1fa3e9564f11d1f93cfa3` | W3a: MaxScore lexical, HNSW heuristic fix, `SEC_HNSW`, ADR-0008 |
| `#35` | `phase1/wp3b-lifecycle` | `e3c3a98dab80e2b7076ef671ba39718e1d5702ff` | W3b: WAL, `KR_FAULT_AT` 1..14, tiered merge, `Arc` snapshots |
| `#36` | `phase1/wp3c-api-cli` | `dcc95c69ff81e2497c16031f19c65a72102d032b` | W3c: JSON module, `kr-capi`, `crates/keyrag`, `crates/kr-cli` |
| `#37` | `phase1/wp3d-adapter-gate` | `56cb5a05bff8f842239c028308fc9c4b4fc0ac68` | W3d: `kr-adapter/1`, 27 paired gate runs, `PHASE1-REPORT.md`, ADR-0009 |
| `#45` | `phase1/closing` | `ca1b9530ee52f0899dd6ed38d409f5260708a900` | Phase 1 closing: permissions, hostile argv, review fixes, ABI `0.3.0` |
| `#46` | `phase1/gate-resume` | `561a968339d65d2d3ad7d8801edc62b200a8923c` | Resumable, readiness-aware `scripts/gate-run.sh` |

## Later Maintenance & Bring-Up PRs on `main` (PRs #47–#49)

| PR | Branch | Merge Commit (`main`) | Notes |
| :--- | :--- | :--- | :--- |
| `#48` | `phase1/macos-bringup` | `679dadd725b7ffb943fc03afabf270904daa84f6` | macOS `x86_64` bring-up and Linux-only tooling guards (`phase1-final` tag) |
| `#49` | `phase1/macos-data` | `46e11ace36dad30ba58c18cfb0c36c0d4722da0f` | macOS baseline lockfile, `regen-embeddings.sh`, `LOCAL-DATA.md` |
| `#47` | `phase1/brief-010-r7-empty-permissions` | `54171999125e45efa0db2b6e7fda7547e499cb72` | CI policy R7 fix for job-level `permissions: {}` |

## W3b Evidence

The fault-injection, torn-WAL and concurrency evidence of the index lifecycle
is produced by the test suite of `crates/kr-engine` and was re-measured
on `KR-HW-1` during Phase 1.

| Evidence | Command | Result |
| :--- | :--- | :--- |
| Fault injection, all 14 steps | `cargo test --offline -p kr-engine --test lifecycle_tests -- --exact test_fault_injection_steps_1_to_14` | `ok. 1 passed; 0 failed` (0.06 s) |
| Torn WAL, every byte offset | `cargo test --offline -p kr-engine --test lifecycle_tests -- --exact test_torn_wal_recovery_every_byte_offset` | `ok. 1 passed; 0 failed` (0.09 s) |
| Concurrency, 4 readers and 1 writer | `cargo test --offline -p kr-engine --test lifecycle_tests -- --exact test_concurrency_4_readers_1_writer` | `ok. 1 passed; 0 failed` (20.01 s) |
| Tiered merge of 8 segments | `cargo test --offline -p kr-engine --test lifecycle_tests -- --exact test_tiered_merge_8_segments` | `ok. 1 passed; 0 failed` (0.01 s) |
| Whole lifecycle suite | `cargo test --offline -p kr-engine --test lifecycle_tests -- --test-threads=1` | `ok. 8 passed; 0 failed` (20.13 s) |

## Resume Commands

Phase 1 is closed. Phase 2 progress and resume instructions are tracked in [PHASE2-STATUS.md](PHASE2-STATUS.md).
