# Phase 1 Status

- **Current Sub-Milestone:** `W1c` (`phase1/wp1c-format`) — `kr-kernels` + `kr-format` ready for PR/CI (WP1 complete on merge)
- **Last Updated (UTC):** `2026-12-03T09:18:00Z`

## Work Package 1 (`foundations`)

| Sub-Milestone | Branch | Status | Notes |
| :--- | :--- | :--- | :--- |
| W1a: specs & amendments | `phase1/wp1a-specs` | Merged (`328651f`) | PR #25 merged |
| W1b: kernel library | `phase1/wp1b-kernels` | Merged (`03a84d4`) | PR #26 merged |
| W1c: `kr-kernels` + `kr-format` | `phase1/wp1c-format` | In Progress | `kr-kernels` FFI wrappers + `kr-format` (`crc32c`, `bitmap`, `mmap`, `reader`, `writer`), 200k fuzz + 2,000 round-trip + 100% byte-flip + golden-1.hex |

## Resume Commands

```bash
git checkout main && git pull --ff-only
# Ready for Phase 1 Work Package 2 (search core)
```
