# Phase 0 Status

- **Current Milestone:** M3 complete (`phase0/brief-006-baselines` -> PR #13)
- **Next Milestone:** M4 (`phase0/brief-007-gate` — Brief 007)
- **Last Updated (UTC):** `2026-12-02T09:45:00Z`

## Milestones

| Milestone | Branch | Status | Notes |
| :--- | :--- | :--- | :--- |
| M1: Finish harness (Brief 004/004b) | `phase0/brief-004-bench-harness` | Merged (`bc12af9`) | PR #11 merged |
| M2: Datasets (Brief 005) | `phase0/brief-005-datasets` | Merged (`02d5b26`) | PR #12 merged; `scifact`, `nfcorpus`, `fiqa`, `synth-10000/100000/1000000` ready |
| M3: Baselines (Brief 006) | `phase0/brief-006-baselines` | Complete (PR #13) | `R9`, `setup-baselines.sh`, `requirements.lock` (30 pkgs), 5 adapters (`bm25-tantivy`, `dense-flat-faiss`, `dense-hnsw-faiss`, `hybrid-rrf`, `hybrid-rrf-rerank`), BEIR BM25 gates & determinism verified; `bm25-tantivy` all 5 datasets + `hash384` `synth-10000/100000` completed (`--allow-not-ready`, `pkg_temp_c=75C`); `bge-small-en-v1.5` BEIR matrix deferred (1.8 docs/s single-core CPU = ~48h) |
| M4: Phase 0 Gate (Brief 007) | `phase0/brief-007-gate` | Pending | `docs/BASELINES.md`, `docs/baselines/summary.*`, `SPEC.md` §6.1, `specs/phase1-gate.md`, `phase0-candidate` tag |

## Resume Commands

```bash
git checkout main && git pull --ff-only
git checkout -b phase0/brief-007-gate
```
