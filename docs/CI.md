# Continuous Integration & Repo Guardrails

All pull requests into `main` must pass the `ci-ok` gate in [.github/workflows/ci.yml](../.github/workflows/ci.yml). Relaxing any policy rule requires a new decision record in `docs/decisions/`.

## Review Process

Required GitHub approving reviews on `main` is set to `0` because the repository owners and agents share one GitHub account (`tanhank`) that cannot approve its own pull request. Instead, an independent reviewer agent posts a written verdict comment (`APPROVE` or `REQUEST CHANGES`) on the pull request, and that written `APPROVE` verdict is the mandatory merge gate before every merge.

## Pinned Toolchains

- **Stable Rust:** pinned in [rust-toolchain.toml](../rust-toolchain.toml) (`channel = "1.100.0"`, `profile = "minimal"`, `components = ["rustfmt", "clippy"]`).
- **Miri Nightly:** pinned in [.github/nightly-version](../.github/nightly-version) (`YYYY-MM-DD`, at least 14 days old so `miri` component availability is stable).
- **Upgrade procedure:** bump the version in `rust-toolchain.toml` or `.github/nightly-version` via a dedicated pull request and verify all CI jobs pass; never float `stable` or `nightly` unpinned.

## CI Jobs

| Job | Purpose | Exact Local Command |
| :--- | :--- | :--- |
| `info` | Prints runner CPU model, `avx2`/`avx512f` flags, and compiler versions (informational, never fails). | `lscpu \| grep -E "Model name\|Flags"; rustc --version; cargo --version; gcc --version; clang --version` |
| `rust` | Enforces formatting, strict lints, unit tests, and release build with locked deps using `rust-toolchain.toml`. | `cargo fmt --all --check && cargo clippy --workspace --all-targets --locked -- -D warnings && cargo test --workspace --locked && cargo build --workspace --release --locked` |
| `c` | Compiles C benchmarks and `kr_kernels` with `gcc` and `clang` (`-Werror`), runs 1M differential tests + selftests, and requires ASan + UBSan (`KR_REQUIRE_SANITIZERS=1`). | `make -C kernels/bench both && ./target/kr-bench/membw-gcc --selftest && ./target/kr-bench/membw-clang --selftest && KR_REQUIRE_SANITIZERS=1 make -C kernels/bench sanitize && KR_REQUIRE_AVX2=1 make -C kernels test && KR_REQUIRE_AVX2=1 KR_REQUIRE_SANITIZERS=1 make -C kernels sanitize-test` |
| `miri` | Runs workspace tests under the pinned `nightly` + `miri` toolchain in `.github/nightly-version`. | `cargo +"nightly-$(cat .github/nightly-version)" miri test --workspace` |
| `policy` | Runs repo policy checks (`R1`–`R9`), ABI header check, action SHA pin verification, Python & harness unit tests, and `shellcheck`. | `bash scripts/ci/check-policy.sh && bash scripts/ci/check-abi.sh && bash scripts/ci/verify-action-pins.sh && python3 -m unittest discover -s scripts/tests && python3 -m unittest discover -s bench/harness/tests -t bench/harness && find scripts -name '*.sh' -exec shellcheck -S warning {} +` |
| `ci-ok` | Required branch-protection status check; fails unless `rust`, `c`, `miri`, and `policy` all succeed. | — |

## ABI Check (`scripts/ci/check-abi.sh`)

Enforces SPEC Section 5.11 (`KR-A03`) once `crates/kr-capi/include/keyrag.h` is introduced in Phase 1 Brief 110 (see [D-0004](decisions/0004-abi-check-dormant-until-brief-110.md)):
1. While `crates/kr-capi/include/keyrag.h` does not exist, prints `SKIP (dormant until Brief 110): no header yet` and exits `0`.
2. When present: compiles cleanly under both `gcc` and `clang` with `-std=c11 -fsyntax-only -Wall -Wextra -Werror -pedantic`, verifies `kr_*` function set parity with `pub extern "C" fn kr_*` in `crates/kr-capi/src`, verifies `KR_ABI_VERSION_{MAJOR,MINOR,PATCH}` parity, and requires a version triple bump if `crates/kr-capi/abi/keyrag.h.snapshot` differs from the header.

## Policy Rules (`scripts/ci/check-policy.sh`)

- **R1 (Zero dependencies):** Every tracked `Cargo.toml` at any depth must contain zero crates.io or git dependencies across `[dependencies]`, `[dev-dependencies]`, `[build-dependencies]`, `[workspace.dependencies]`, and `[target.*]` tables. Path dependencies on workspace crates (`kr-*`) are allowed.
- **R2 (Clean lockfile):** `Cargo.lock` must contain no `source =` lines.
- **R3 (`unsafe` quarantine):** After stripping comments and string literals, the `unsafe` keyword in any tracked `.rs` file is permitted only inside `crates/kr-kernels`, `crates/kr-capi`, and `crates/kr-format/src/mmap*.rs`, and every `unsafe` block/`fn`/`impl` there must have a `SAFETY:` or `# Safety` comment within the 5 preceding lines.
- **R4 (No binaries or large files):** No tracked file may have extension `.o`, `.so`, `.a`, `.krseg`, `.krm`, `.bin`, `.db`, or `.sqlite`, or exceed `1 MiB`.
- **R5 (Secret scan):** No tracked file may match GitHub token prefixes, AWS access key prefixes, or PEM private key headers.
- **R6 (Governance files):** `LICENSE`, `NOTICE`, `README.md`, `AGENTS.md`, `PLAN.md`, `SPEC.md`, and `docs/decisions/0001-dependency-policy.md` must exist.
- **R7 (Workflow hygiene):** Every `uses:` in `.github/workflows/*.yml` must pin a 40-hex commit SHA with a trailing version comment; top-level `permissions` must be `contents: read`; job-level `permissions` may only grant `read` or `none` (no scalar `permissions:` or `write`); and `pull_request_target`, `workflow_run`, `self-hosted`, and `secrets.` are banned.
- **R8 (Harness stdlib-only):** Every tracked `.py` file under `bench/harness/kr_bench` may import only Python standard-library modules (`sys.stdlib_module_names`) or `kr_bench` itself.
- **R9 (Hashed baseline lockfiles):** Every tracked `requirements*.lock` file under `bench/` must pin every dependency entry with `--hash=sha256:<64-hex>`.
