# Phase 1 Status

- **Current Sub-Milestone:** `W3b` (`phase1/wp3b-lifecycle`) — index lifecycle
- **Last Updated (UTC):** `2026-12-04T04:30:00Z`

## Verified Merge Commits on `main` (PRs #24–#33)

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

## Work Package 3 (`performance, lifecycle, delivery, gate`)

| Sub-Milestone | Branch | Status | Notes |
| :--- | :--- | :--- | :--- |
| W3a: perf, D-006 redo, fusion | `phase1/wp3a-performance` | Merged (`#34`) | MaxScore lexical, HNSW heuristic fix + `SEC_HNSW` (v1.1), ADR-0008, fusion weights, Gate G2 T1/T2 |
| W3b: index lifecycle | `phase1/wp3b-lifecycle` | Complete (PR pending) | `mmap_lock.rs`, `lifecycle.rs` (WAL, `KR_FAULT_AT` 1..14, tiered merge, `Arc` snapshots, concurrency) |
| W3c: C ABI, Rust facade, CLI | `phase1/wp3c-api-cli` | Pending | — |
| W3d: adapter & gate runs | `phase1/wp3d-adapter-gate` | Pending | — |

## Resume Commands

```bash
git checkout main && git pull --ff-only
# Ready for Phase 1 Work Package 2 (search core)
```
