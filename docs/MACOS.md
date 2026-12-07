# macOS Bring-Up & Development Guide

This repository supports building and running unit/kernel tests on macOS (Intel `x86_64`, macOS Tahoe). Official KeyRAG-Bench measurements and hardware readiness checks remain Linux-only.

## What Builds and Tests on macOS

- **Rust workspace**:
  - `cargo build --workspace --locked`
  - `cargo test --workspace --locked`
  - `cargo fmt --all --check`
  - `cargo clippy --workspace --all-targets --locked -- -D warnings`
- **C kernels & memory bandwidth selftest**:
  - `make -C kernels test` (note: on macOS, `gcc` is Apple `clang`; both targets invoke Apple `clang`)
  - `make -C kernels sanitize-test` (ASan + UBSan)
  - `make -C kernels/bench both && ./target/kr-bench/membw-clang --selftest && make -C kernels/bench sanitize`
- **Policy & ABI checks**:
  - `bash scripts/ci/check-policy.sh`
  - `bash scripts/ci/check-abi.sh`
- **Python unit tests**:
  - `python3 -m unittest discover -s scripts/tests`
  - `python3 -m unittest discover -s bench/harness/tests -t bench/harness`
  - Linux-only `/proc` process-tree tests (`test_timeout_kills_process_group_and_child_and_rss_sampling`, `test_f2_setsid_child_without_stdout_is_detected_and_killed`, `test_f2_setsid_inherit_stdout_does_not_hang`) and `test_dry_run_skips_completed_entries` (`gate-run.sh`) are skipped via `@unittest.skipIf(sys.platform != "linux", ...)`.
- **Embedding cache & static model regeneration**:
  - `scripts/regen-embeddings.sh [--dry-run] <dataset>...` works on both Linux and macOS. On macOS `x86_64`, it creates `bench/baselines/.venv` with Python `3.13` from `bench/baselines/requirements-macos.lock` (`onnxruntime==1.23.2` instead of Linux `1.32.0`, because `1.32.0` dropped `macosx_x86_64` wheels). See [LOCAL-DATA.md](LOCAL-DATA.md).
  - `scripts/dev/check-dense-quality.py <dataset>` verifies cached `nDCG@10` and `recall@100` using `numpy` + `kr_bench.metrics`.

## What Is Linux-Only

The following scripts require Linux (`/proc`, `/sys`, `taskset`, `cpupower`) and exit immediately with code `3` and `"Linux only: see docs/MACOS.md"` on non-Linux hosts:

- `scripts/doctor.sh`
- `scripts/bench-hw.sh`
- `scripts/bench-kernels.sh`
- `scripts/gate-run.sh`
- `scripts/setup-baselines.sh`

`scripts/hwcapture.py` writes a manifest with `null` hardware fields and `bench_ready.ready = false` (`"reason": "unsupported platform"`), exiting `2` when `--check-bench-ready` is passed.

## Benchmark & Publication Rule

**macOS timings are development references only and MUST NEVER be published as KeyRAG-Bench results.** Official KeyRAG-Bench numbers require a controlled Linux machine (see decision `D-009` in [SPEC.md](../SPEC.md)).
