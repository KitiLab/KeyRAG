# Phase 0 Status

- **Current Milestone:** M1 complete (`phase0/brief-004-bench-harness` -> PR #11)
- **Next Milestone:** M2 (`phase0/brief-005-datasets` — Brief 005)
- **Last Updated (UTC):** `2026-12-02T07:35:00Z`

## Milestones

| Milestone | Branch | Status | Notes |
| :--- | :--- | :--- | :--- |
| M1: Finish harness (Brief 004/004b) | `phase0/brief-004-bench-harness` | Complete (PR #11) | `F1`–`F8` fixed, `example-shell` conformance passes, 30 harness tests + 36 script tests + `R1`–`R8` pass |
| M2: Datasets (Brief 005) | `phase0/brief-005-datasets` | Pending | `fetch-dataset`, `verify-dataset`, `gen-synth`, `docs/DATASETS.md` |
| M3: Baselines (Brief 006) | `phase0/brief-006-baselines` | Pending | `setup-baselines.sh`, `requirements.lock` + `R9`, 5 baseline adapters, matrix runs |
| M4: Phase 0 Gate (Brief 007) | `phase0/brief-007-gate` | Pending | `docs/BASELINES.md`, `docs/baselines/summary.*`, `SPEC.md` §6.1, `specs/phase1-gate.md`, `phase0-candidate` tag |

## Resume Commands

```bash
git checkout main && git pull --ff-only
git checkout -b phase0/brief-005-datasets
```
