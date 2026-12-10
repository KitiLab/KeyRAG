# Phase 2 Status

- **Current Work Package:** WP-B (Lexical speed debt per ADR-0009)
- **Last Updated (UTC):** `2026-12-10T09:52:00Z`

## Work Package A Milestones (Complete)

| Milestone | Branch | Status | PR | Merge SHA (`main`) |
| :--- | :--- | :--- | :--- | :--- |
| M0: Governance & doc sync | `phase2/brief-200-governance-sync` | Merged | `#51` | `136e38d0f08d8ae6205b083f98a1598094ed4a80` |
| M1: Native tensor runtime (Brief 202) | `phase2/brief-202-tensor-runtime` | Merged | `#52` | `effe704f63ec6f7580d206e3e59f3f7bca99f3af` |
| M2: SmallTransformerEncoder & `.krm` v2 (Brief 203) | `phase2/brief-203-minilm-encoder` | Merged | `#53` | `93307d3d7e65110df63c7fc5a362d251445a8485` |
| M3: D-001 experiment & decision (Brief 204) | `phase2/brief-204-encoder-decision` | Merged | `#54` | `0f733380a5862ba4ee48df50ce0e6c2a592efdf2` |

## Work Package B Milestones

| Milestone | Branch | Status | PR | Merge SHA (`main`) |
| :--- | :--- | :--- | :--- | :--- |
| WPB-01: BM25 init & windowed block-max eval (Brief 211) | `phase2/brief-211-bm25-init` | Merged (CI run `48524073835`) | `#55` | `f487fadb30b9c071ff0b7872c967f0158f423b8d` |
| WPB-02A: Candidate-depth exposure & NFCorpus investigation (Brief 212) | `phase2/brief-212-candidate-depth` | Active | — | — |

## D-001 Summary

- **Decision:** [ADR-0010](decisions/0010-encoder-strategy.md) — **OPEN** (no eligible candidate selected; FiQA not regenerated).
- `KR-HW-1` official Linux measurements remain **NOT MEASURED / BLOCKED** on macOS.

## Resume Instructions for WPB-02B

```bash
git checkout main && git pull --ff-only
# Next: WPB-02B (remaining WP-B lexical speed work per docs/decisions/0009-carry-lexical-speed-debt.md):
#   - Update WPB-02A merge SHA in docs/PHASE2-STATUS.md
#   - Parallel lexical + dense execution scheduler (threads > 1)
#   - Quantized persisted block-max metadata evaluation if warranted
#   - Paired Linux KR-HW-1 evaluation
```
