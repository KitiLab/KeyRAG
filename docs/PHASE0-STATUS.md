# Phase 0 Status

- **Current Milestone:** Phase 0 Final (`M1–M4` + Close-Out complete; `phase0-final` ready)
- **Next Phase:** Phase 1 (`specs/phase1-gate.md`, Brief 101+)
- **Last Updated (UTC):** `2026-12-03T07:50:00Z`

## Milestones

| Milestone | Branch | Status | Notes |
| :--- | :--- | :--- | :--- |
| M1: Finish harness (Brief 004/004b) | `phase0/brief-004-bench-harness` | Merged (`bc12af9`) | PR #11 merged |
| M2: Datasets (Brief 005) | `phase0/brief-005-datasets` | Merged (`02d5b26`) | PR #12 merged; `scifact`, `nfcorpus`, `fiqa`, `synth-10000/100000/1000000` ready |
| M3: Baselines (Brief 006) | `phase0/brief-006-baselines` | Merged (`24f1fc7`) | PR #13 merged; `R9`, `setup-baselines.sh`, `requirements.lock`, 5 adapters, BEIR BM25 gates & determinism verified |
| M4: Phase 0 Gate (Brief 007) | `phase0/brief-007-gate` | Merged (PR #14) | `docs/BASELINES.md`, `docs/baselines/summary.*`, `SPEC.md` §6 updated, `specs/phase1-gate.md` (G1–G5), `phase0-candidate` tag |
| Phase 0 Close-Out | `phase0/closeout` | Final | C1–C9 complete: non-finite/negative checks, R8 `__builtins__`, `embed_in_timer`, `embedding_cache.py`, `embed-speed.py`, `scifact`/`nfcorpus` `bge-small` baselines, `baselines-fiqa-bge.sh`, `phase1-gate.md` approved |

## Resume Commands

```bash
git checkout main && git pull --ff-only
# Ready for Phase 1 Brief 101
# Optional overnight fiqa bge-small run:
# tmux new -d -s fiqa './scripts/baselines-fiqa-bge.sh'
```
