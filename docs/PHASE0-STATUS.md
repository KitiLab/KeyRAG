# Phase 0 Status

- **Current Milestone:** M3a–M3c implemented on `phase0/brief-006-baselines` (blocked on `bench-ready` for M3e official benchmark matrix)
- **Next Step:** Make machine `bench-ready` (`ac_online=true`, `pkg_temp_c < 62.0`), then run M3d/M3e matrix (`scifact`, `nfcorpus`, `fiqa`, `synth-10000`, `synth-100000`) -> PR #13 -> M4 (`phase0/brief-007-gate`)
- **Last Updated (UTC):** `2026-12-02T09:15:00Z`

## Milestones

| Milestone | Branch | Status | Notes |
| :--- | :--- | :--- | :--- |
| M1: Finish harness (Brief 004/004b) | `phase0/brief-004-bench-harness` | Merged (`bc12af9`) | PR #11 merged |
| M2: Datasets (Brief 005) | `phase0/brief-005-datasets` | Merged (`02d5b26`) | PR #12 merged; `scifact`, `nfcorpus`, `fiqa`, `synth-10000/100000/1000000` ready |
| M3: Baselines (Brief 006) | `phase0/brief-006-baselines` | In Progress (Paused at M3e) | `R9`, `setup-baselines.sh`, `requirements.lock` (30 pkgs hashed, Python 3.14 via `uv`), `BAAI/bge-small-en-v1.5` & `Xenova/ms-marco-MiniLM-L-6-v2` cached, 5 adapters + `toy` smoke tests pass. Stopped per Rule 4: `ac_online=False`, `pkg_temp_c=74.0 >= 62.0`. |
| M4: Phase 0 Gate (Brief 007) | `phase0/brief-007-gate` | Pending | `docs/BASELINES.md`, `docs/baselines/summary.*`, `SPEC.md` §6.1, `specs/phase1-gate.md`, `phase0-candidate` tag |

## Resume Commands

```bash
git checkout phase0/brief-006-baselines
python3 scripts/hwcapture.py --check-bench-ready --out /tmp/hw-m3-check.json
# Once ready=true, run M3d/M3e matrix, open PR #13, merge, then proceed to M4.
```
