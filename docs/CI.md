# Continuous Integration & Repo Guardrails

All pull requests into `main` must pass the `ci-ok` gate in [.github/workflows/ci.yml](../.github/workflows/ci.yml). Relaxing any policy rule requires a new decision record in `docs/decisions/`.

## CI Jobs

| Job | Purpose | Exact Local Command |
| :--- | :--- | :--- |
| `info` | Prints runner CPU model, `avx2`/`avx512f` flags, and compiler versions (informational, never fails). | `lscpu \| grep -E "Model name\|Flags"; rustc --version; cargo --version; gcc --version; clang --version` |
| `rust` | Enforces formatting, strict lints, unit tests, and release build with locked deps. | `cargo fmt --all --check && cargo clippy --workspace --all-targets --locked -- -D warnings && cargo test --workspace --locked && cargo build --workspace --release --locked` |
| `c` | Compiles C benchmarks with `gcc` and `clang` (`-Werror`), runs selftests, and runs ASan + UBSan. | `make -C kernels/bench both && ./target/kr-bench/membw-gcc --selftest && ./target/kr-bench/membw-clang --selftest && make -C kernels/bench sanitize` |
| `miri` | Runs workspace tests under Miri on `nightly` to catch undefined behavior. | `cargo +nightly miri test --workspace` |
| `policy` | Runs repo policy checks (`R1`–`R7`), Python unit tests, and `shellcheck`. | `bash scripts/ci/check-policy.sh && python3 -m unittest discover -s scripts/tests && find scripts -name '*.sh' -exec shellcheck -S warning {} +` |
| `ci-ok` | Required branch-protection status check; fails unless `rust`, `c`, `miri`, and `policy` all succeed. | — |

## Policy Rules (`scripts/ci/check-policy.sh`)

- **R1 (Zero dependencies):** Every `Cargo.toml` (root and `crates/*`) must contain zero crates.io or git dependencies across `[dependencies]`, `[dev-dependencies]`, `[build-dependencies]`, `[workspace.dependencies]`, and `[target.*]` tables. Path dependencies on workspace crates (`kr-*`) are allowed.
- **R2 (Clean lockfile):** `Cargo.lock` must contain no `source =` lines.
- **R3 (`unsafe` quarantine):** The `unsafe` keyword in `crates/**/*.rs` is permitted only inside `crates/kr-kernels`, `crates/kr-capi`, and `crates/kr-format/src/mmap*.rs` (lines containing `unsafe_code` are exempt).
- **R4 (No binaries or large files):** No tracked file may have extension `.o`, `.so`, `.a`, `.krseg`, `.krm`, `.bin`, `.db`, or `.sqlite`, or exceed `1 MiB`.
- **R5 (Secret scan):** No tracked file may match GitHub token (`gho_`, `ghp_`, `github_pat_`), AWS access key (`AKIA...`), or PEM private key patterns.
- **R6 (Governance files):** `LICENSE`, `NOTICE`, `README.md`, `AGENTS.md`, `PLAN.md`, `SPEC.md`, and `docs/decisions/0001-dependency-policy.md` must exist.
- **R7 (Workflow hygiene):** Every `uses:` in `.github/workflows/*.yml` must pin a 40-hex commit SHA with a trailing version comment, and every workflow must declare top-level `permissions: contents: read`.
