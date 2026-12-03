# Phase 1 Status

- **Current Sub-Milestone:** `W2d` (`phase1/wp2d-static-encoder`) — `.krm` v1, WordPiece, `StaticEmbedder`, distillation
- **Last Updated (UTC):** `2026-12-03T13:12:00Z`

## Work Package 1 (`foundations`) — COMPLETE

| Sub-Milestone | Branch | Status | Notes |
| :--- | :--- | :--- | :--- |
| W1a: specs & amendments | `phase1/wp1a-specs` | Merged (`328651f`) | PR #25 merged |
| W1b: kernel library | `phase1/wp1b-kernels` | Merged (`03a84d4`) | PR #26 merged |
| W1c: `kr-kernels` + `kr-format` | `phase1/wp1c-format` | Merged (`f371c0a`) | PR #27 merged |

## Work Package 2 (`search core`)

| Sub-Milestone | Branch | Status | Notes |
| :--- | :--- | :--- | :--- |
| W2a: prelude | `phase1/wp2a-prelude` | Merged (`bbb94fe`) | PR #28 merged |
| W2b: analyzer & lexical | `phase1/wp2b-lexical` | Merged (`12d0ca9`) | PR #29 merged |
| W2c: dense & D-006 | `phase1/wp2c-dense` | Merged (`ad2c354`) | PR #30 merged |
| W2d: static encoder | `phase1/wp2d-static-encoder` | In Progress | WordPiece 100%, V3 distilled (`7.14 us` / `2.43 us`) |
| W2c: dense & D-006 | `phase1/wp2c-dense` | Pending | — |
| W2d: static encoder | `phase1/wp2d-static-encoder` | Pending | — |
| W2e: query engine | `phase1/wp2e-engine` | Pending | — |

## Resume Commands

```bash
git checkout main && git pull --ff-only
# Ready for Phase 1 Work Package 2 (search core)
```
