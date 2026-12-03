# Phase 1 Status

- **Current Sub-Milestone:** `W1a` (`phase1/wp1a-specs`) — specs & amendments ready for PR/CI
- **Last Updated (UTC):** `2026-12-03T08:48:00Z`

## Work Package 1 (`foundations`)

| Sub-Milestone | Branch | Status | Notes |
| :--- | :--- | :--- | :--- |
| W1a: specs & amendments | `phase1/wp1a-specs` | In Progress | `specs/phase1-design.md` committed (`d3f875a`); `specs/segment-format.md`, `specs/kernels.md`, `docs/decisions/0007-phase1-design-decisions.md`, `SPEC.md` & `specs/phase1-gate.md` amended |
| W1b: kernel library | `phase1/wp1b-kernels` | Pending | C11 kernels, 1M diff tests, sanitizers, `kbench.c`, `docs/KERNELS.md` |
| W1c: `kr-kernels` + `kr-format` | `phase1/wp1c-format` | Pending | Rust FFI wrappers, CRC32C, Roaring bitmaps, mmap, segment reader/writer, 200k fuzz, Miri |

## Resume Commands

```bash
git status
bash scripts/ci/check-policy.sh
```
