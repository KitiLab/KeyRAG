# Phase 0 Status

- **Current Milestone:** M2 complete (`phase0/brief-005-datasets` -> PR #12)
- **Next Milestone:** M3 (`phase0/brief-006-baselines` — Brief 006)
- **Last Updated (UTC):** `2026-12-02T09:01:00Z`

## Milestones

| Milestone | Branch | Status | Notes |
| :--- | :--- | :--- | :--- |
| M1: Finish harness (Brief 004/004b) | `phase0/brief-004-bench-harness` | Merged (`bc12af9`) | PR #11 merged |
| M2: Datasets (Brief 005) | `phase0/brief-005-datasets` | Complete (PR #12) | `scifact`, `nfcorpus`, `fiqa` fetched & verified; `synth-10000` (1.1s/7.3M), `synth-100000` (10.3s/71M), `synth-1000000` (1m42.8s/707M); `dummy-bm25` ran on `scifact` (0.6622) & `nfcorpus` (0.3062) |
| M3: Baselines (Brief 006) | `phase0/brief-006-baselines` | Pending | `setup-baselines.sh`, `requirements.lock` + `R9`, 5 baseline adapters, matrix runs |
| M4: Phase 0 Gate (Brief 007) | `phase0/brief-007-gate` | Pending | `docs/BASELINES.md`, `docs/baselines/summary.*`, `SPEC.md` §6.1, `specs/phase1-gate.md`, `phase0-candidate` tag |

## Resume Commands

```bash
git checkout main && git pull --ff-only
git checkout -b phase0/brief-006-baselines
```
