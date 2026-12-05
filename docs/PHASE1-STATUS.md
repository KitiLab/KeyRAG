# Phase 1 Status

- **Current Sub-Milestone:** Phase 1 closing (`phase1/closing`) — review fixes, permission wiring, hostile arguments, owner-run gate script
- **Last Updated (UTC):** `2026-12-05T00:00:00Z`

## Verified Merge Commits on `main` (PRs #24–#37)

| PR | Branch / Milestone | Merge Commit (`main`) | Verified on `main` |
| :--- | :--- | :--- | :--- |
| `#24` | Phase 0 scaffold/baselines | `cef0b2b0d53db2935eb34583d3aad503f332cedd` | `git branch --contains` (`main`) |
| `#25` | W1a: specs & amendments | `328651f4bb51ae2e21347b20441ddadf27d8fa5c` | `git branch --contains` (`main`) |
| `#26` | W1b: kernel library | `03a84d4f247ffb0f8ef77121258aa014e1fdfe0e` | `git branch --contains` (`main`) |
| `#27` | W1c: `kr-kernels` + `kr-format` | `f371c0a6c18e0b1f9e7073810bdc00b72ba3a71b` | `git branch --contains` (`main`) |
| `#28` | W2a: prelude | `bbb94fe5c6fa977199b14782492b9ec6553cba41` | `git branch --contains` (`main`) |
| `#29` | W2b: analyzer & lexical | `12d0ca9e9b939e029bfb6865b76c0cdf0d454376` | `git branch --contains` (`main`) |
| `#30` | W2c: dense & D-006 | `ad2c3544a3bd5546d39e68b3d3cd3952e814bf48` | `git branch --contains` (`main`) |
| `#31` | W2d: static encoder | `0f2ff5946f2e8d483d9184bda7b2fc005660db28` | `git branch --contains` (`main`) |
| `#32` | W2e: query engine | `a84dfa83923ca1b228d66cf3e65dd9862331c74b` | `git branch --contains` (`main`) |
| `#33` | FiQA bge-small baselines | `ce055e1c5fe7ee3a8d4336c9d3d6f8dab29297f0` | `git branch --contains` (`main`) |
| `#34` | W3a: perf, D-006 redo, fusion | `64b441fc5009ab1490f1fa3e9564f11d1f93cfa3` | `git branch --contains` (`main`) |
| `#35` | W3b: index lifecycle | `e3c3a98dab80e2b7076ef671ba39718e1d5702ff` | `git branch --contains` (`main`) |
| `#36` | W3c: C ABI, Rust facade, CLI | `dcc95c69ff81e2497c16031f19c65a72102d032b` | `git log -1 main` (`#36`) |
| `#37` | W3d: adapter & gate runs | `56cb5a05bff8f842239c028308fc9c4b4fc0ac68` | `gh pr view 37` (MERGED 2026-12-04T11:10:11Z) |

## Work Package 3 (`performance, lifecycle, delivery, gate`)

| Sub-Milestone | Branch | Status | Notes |
| :--- | :--- | :--- | :--- |
| W3a: perf, D-006 redo, fusion | `phase1/wp3a-performance` | Merged (`#34`) | MaxScore lexical, HNSW heuristic fix + `SEC_HNSW` (v1.1), ADR-0008, fusion weights, Gate G2 T1/T2 |
| W3b: index lifecycle | `phase1/wp3b-lifecycle` | Merged (`#35`) | `mmap_lock.rs`, `lifecycle.rs` (WAL, `KR_FAULT_AT` 1..14, tiered merge, `Arc` snapshots, concurrency) |
| W3c: C ABI, Rust facade, CLI | `phase1/wp3c-api-cli` | Merged (`#36`) | In-tree JSON module, `kr-capi` (ABI 0.2.0), ABI checker with signature checks, C smoke test, `crates/keyrag`, `crates/kr-cli` |
| W3d: adapter & gate runs | `phase1/wp3d-adapter-gate` | Merged (`#37`) | `keyrag adapter` (`kr-adapter/1`), `bench/baselines/keyrag/adapter.json`, `scripts/dev/make-synth-cache.py`, 27 paired gate runs, `docs/PHASE1-REPORT.md`, `SPEC.md` §6 |
| Phase 1 closing | `phase1/closing` | In progress | Permission groups through CLI/C ABI/manifest, `args_os` hostile-argument handling, review fixes #38–#44, ABI `0.3.0`, owner-run `scripts/gate-run.sh`, ADR-0009 |

## W3b Evidence

The fault-injection, torn-WAL and concurrency evidence of the index lifecycle
is produced by the test suite of `crates/kr-engine` and was re-measured
on this machine. Every number below was copied from the output of the command
shown.

| Evidence | Command | Result |
| :--- | :--- | :--- |
| Fault injection, all 14 steps | `cargo test --offline -p kr-engine --test lifecycle_tests -- --exact test_fault_injection_steps_1_to_14` | `ok. 1 passed; 0 failed` (0.06 s) |
| Torn WAL, every byte offset | `cargo test --offline -p kr-engine --test lifecycle_tests -- --exact test_torn_wal_recovery_every_byte_offset` | `ok. 1 passed; 0 failed` (0.09 s) |
| Concurrency, 4 readers and 1 writer | `cargo test --offline -p kr-engine --test lifecycle_tests -- --exact test_concurrency_4_readers_1_writer` | `ok. 1 passed; 0 failed` (20.01 s) |
| Tiered merge of 8 segments | `cargo test --offline -p kr-engine --test lifecycle_tests -- --exact test_tiered_merge_8_segments` | `ok. 1 passed; 0 failed` (0.01 s) |
| Whole lifecycle suite | `cargo test --offline -p kr-engine --test lifecycle_tests -- --test-threads=1` | `ok. 8 passed; 0 failed` (20.13 s) |

The 14 fault-injection steps are driven by the `KR_FAULT_AT` environment
variable (`crates/kr-engine/src/lifecycle.rs`), which aborts the flush at
a named point. Each step runs in a child process that is expected to die; the
test then reopens the index and checks that the committed state is intact.

## Resume Commands

```bash
git checkout main && git pull --ff-only
# Phase 1 is complete. Next: Phase 2, starting with D-001 (encoder) and the
# lexical speed debt in docs/decisions/0009-carry-lexical-speed-debt.md.
# Re-measure the gate with the owner-run script when the machine is bench-ready:
#   scripts/gate-run.sh
```
