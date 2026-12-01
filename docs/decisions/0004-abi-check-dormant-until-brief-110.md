# D-0004: ABI Header Check Dormant Until Brief 110

## Title
Keep `scripts/ci/check-abi.sh` Dormant Until `crates/kr-capi/include/keyrag.h` Exists (Brief 110)

## Status
Accepted (2026-12-01)

## Context
SPEC Section 8 lists the ABI header check as part of Phase 0 Brief 003 CI, and SPEC Section 5.11 (`KR-A03`) requires checking the C ABI header in CI. However, `crates/kr-capi` is currently a Phase 0 placeholder with no C header (`crates/kr-capi/include/keyrag.h`) until Phase 1 Brief 110 (`C ABI, Rust crate, CLI`).

## Options
1. **Omit the ABI check until Brief 110** — leaves a gap in Brief 003 CI wiring.
2. **Add a dummy placeholder `keyrag.h` in Phase 0** — creates premature ABI surface before the C ABI is designed.
3. **Wire `scripts/ci/check-abi.sh` into the CI `policy` job now, dormant when `keyrag.h` is absent (`SKIP`), and automatically active the moment `keyrag.h` is added in Brief 110.**

## Decision
Adopt **Option 3**: `scripts/ci/check-abi.sh` runs in the CI `policy` job on every PR. While `crates/kr-capi/include/keyrag.h` does not exist, it prints `SKIP (dormant until Brief 110): no header yet` and exits `0`. Once Brief 110 creates `keyrag.h`, all four checks (C11 `gcc`/`clang` syntax, function symbol parity, ABI version triple parity, and snapshot version bump) enforce automatically without any CI workflow change.

## Consequences
- Brief 003 delivers the complete ABI verification gate and its unit tests in Phase 0.
- No premature C ABI symbols are introduced before Brief 110.

## Revisit when
Phase 1 Brief 110 introduces `crates/kr-capi/include/keyrag.h` (at which point the check activates automatically and this record can be marked implemented).
