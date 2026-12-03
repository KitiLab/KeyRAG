# Phase 1 Status

- **Current Sub-Milestone:** `W1b` (`phase1/wp1b-kernels`) — C11 kernels, 1M diff tests, sanitizers, `kbench.c`, `docs/KERNELS.md` ready for PR/CI
- **Last Updated (UTC):** `2026-12-03T09:09:00Z`

## Work Package 1 (`foundations`)

| Sub-Milestone | Branch | Status | Notes |
| :--- | :--- | :--- | :--- |
| W1a: specs & amendments | `phase1/wp1a-specs` | Merged (`328651f`) | PR #25 merged |
| W1b: kernel library | `phase1/wp1b-kernels` | In Progress | `kernels/{include,ref,src,tests,bench,Makefile}`, 1M diff tests + ASan/UBSan clean on `gcc` & `clang`, `docs/KERNELS.md` generated (`NOT READY`) |
| W1c: `kr-kernels` + `kr-format` | `phase1/wp1c-format` | Pending | Rust FFI wrappers, CRC32C, Roaring bitmaps, mmap, segment reader/writer, 200k fuzz, Miri |

## Resume Commands

```bash
git status
make -C kernels test && make -C kernels sanitize-test
```
