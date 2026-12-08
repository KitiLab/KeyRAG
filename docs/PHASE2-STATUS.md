# Phase 2 Status

- **Current Work Package:** WP-A complete; next is WP-B (Lexical speed debt per ADR-0009)
- **Last Updated (UTC):** `2026-12-08T11:50:00Z`

## Work Package A Milestones

| Milestone | Branch | Status | PR | Merge SHA (`main`) |
| :--- | :--- | :--- | :--- | :--- |
| M0: Governance & doc sync | `phase2/brief-200-governance-sync` | Merged | `#51` | `136e38d0f08d8ae6205b083f98a1598094ed4a80` |
| M1: Native tensor runtime (Brief 202) | `phase2/brief-202-tensor-runtime` | Merged | `#52` | `effe704f63ec6f7580d206e3e59f3f7bca99f3af` |
| M2: SmallTransformerEncoder & `.krm` v2 (Brief 203) | `phase2/brief-203-minilm-encoder` | Merged | `#53` | `93307d3d7e65110df63c7fc5a362d251445a8485` |
| M3: D-001 experiment & decision (Brief 204) | `phase2/brief-204-encoder-decision` | In PR | — | — |

## D-001 Summary

- **Decision:** [ADR-0010](decisions/0010-encoder-strategy.md) — **OPEN** (no eligible candidate selected; FiQA not regenerated).
- `MiniLM-L6-i8` failed the SciFact `nDCG@10` screen (`0.7029 < 0.7100`) and macOS dev-ref latency (`11.061 ms` p50, `21.448 ms` p95).
- `MiniLM-L6-f32` passed SciFact/NFCorpus quality (`0.7151`, `0.3521`) but missed latency (`28.564 ms` p50 macOS dev ref).
- `KR-HW-1` official Linux measurements remain **NOT MEASURED / BLOCKED** on macOS.

## Resume Instructions for WP-B

```bash
git checkout main && git pull --ff-only
# Start WP-B (lexical speed debt per docs/decisions/0009-carry-lexical-speed-debt.md and specs/phase2-design.md §12):
#   1. Tighter block-max WAND upper bounds
#   2. Quantized impact / block-max representation
#   3. Candidate-depth sweep
#   4. Two-thread lexical + dense execution where it pays
```
