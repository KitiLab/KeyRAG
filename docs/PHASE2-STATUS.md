# Phase 2 Status

- **Current Work Package:** WP-C (WPC-03 / Brief 205-B: MaxSim reranker integration & empirical qualification)
- **Last Updated (UTC):** `2026-12-12T12:18:20Z`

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
| WPB-02A: Candidate-depth exposure & NFCorpus investigation (Brief 212) | `phase2/brief-212-candidate-depth` | Merged (CI run `48537717128`) | `#56` | `b30dcd2be2b8dacc0404edd766e2928e95ba32a9` |
| WPB-02B: Parallel lexical + dense retrieval (Brief 213) | `phase2/brief-213-parallel-retrieval` | Merged (CI run `48543921375`, 6/6 jobs pass) | `#57` | `6d5fc9af5cc1f66c5d42ee2510922e1bf9e24a97` |
| WPB-03: Persisted block-max metadata investigation (Brief 214) | `phase2/brief-214-quantized-blockmax` | Merged (CI run `48547780542`, 6/6 jobs pass; retained 12B `f32` `SkipEntry`, no format change) | `#58` | `a385bd93179fcedaccecf0d84550ccf2cb80c716` |
| WPB-04: Dense worker hardening & status reconciliation (Brief 215) | `phase2/brief-215-dense-worker-hardening` | Merged (CI run `48553568587`, 6/6 jobs pass) | `#59` | `5941b2a5dcf01ddf5e2ac705814440c2b20b1e6b` |

## Work Package C Milestones

| Milestone | Branch | Status | PR | Merge SHA (`main`) |
| :--- | :--- | :--- | :--- | :--- |
| WPC-01: Multi-vector section 33, token encoder & MaxSim kernel (Brief 201) | `phase2/brief-201-multivector-maxsim` | Merged (CI run `48575541133`, 6/6 jobs pass; opt-in foundation, experimental & disabled by default) | `#60` | `950233d78ee9b3c87ac9a2af734fc706eb114c7c` |
| WPC-02: MaxSim contract hardening & qualification prep (Brief 205-A) | `phase2/brief-205a-maxsim-contract` | Merged (CI run `48591235576`, attempt 2, 6/6 jobs pass; independent reviewer APPROVE) | `#61` | `21fddadccb699c773bdf329df3803ea4a63b09b2` |
| WPC-03: MaxSim reranker integration & empirical qualification (Brief 205-B) | `phase2/brief-205b-maxsim-qualification` | Draft PR open, unmerged; corrected evidence complete (0/144 `nDCG@10` gains, 0/144 `Recall@10` gains; MiniLM-L6-v2 token-vector MaxSim NOT QUALIFIED); automated re-review APPROVE (not human sign-off); final-head CI run `48970865101`, 6/6 jobs passed; owner/human review and merge decision pending | `#62` | — |

## D-001 Summary

- **Decision:** [ADR-0010](decisions/0010-encoder-strategy.md) — **OPEN** (no eligible candidate selected; FiQA not regenerated).
- `KR-HW-1` official Linux measurements remain **NOT MEASURED / BLOCKED** on macOS.

## Resume Instructions for WP-C

```bash
git checkout main && git pull --ff-only
# Current: WPC-03 (Brief 205-B) — corrected qualification experiment complete; PR #62 remains open/draft and unmerged.
# Result preserved: 0/144 nDCG@10 gains and 0/144 Recall@10 gains vs the Phase 1 hybrid baseline;
#   MiniLM-L6-v2 token-vector MaxSim is NOT QUALIFIED. No further tuning of MiniLM-L6-v2 MaxSim is planned.
#   The negative result is retained as research evidence in docs/BRIEF-205B-QUALIFICATION.md §5.
# Automated re-review APPROVE is not human sign-off; owner/human review and merge decision remain pending.
# Note: Section 33 multi-vector storage & MaxSim remain experimental/opt-in and disabled by default in Engine::query.
# ADR-0011 remains Proposed; section-33 v2 is not implemented. Phase 1 G2 historical FAIL remains untouched.
# KR-HW-1 Linux remains NOT MEASURED/BLOCKED.
# Next:
#   - Owner/human decision: retain the experimental code and offline harness, or archive them
#   - Run paired Linux KR-HW-1 benchmarks when a bench-ready Linux host is available
```
