# Phase 1 Gate Report (`W3d`)

- **Date (UTC):** `2026-12-04`
- **Hardware Profile:** `KR-HW-1` (Intel Core i5-10210U, 4c/8t, AVX2/FMA/BMI2, 15 GiB RAM)
- **Readiness:** `NOT READY` (`ac_online=1`, `governor=powersave`, `turbo_enabled=true` — governor cannot be changed without `sudo`; all paired runs are flagged `bench_ready=false`)
- **Command:** `PYTHONPATH=bench/harness python3 -m kr_bench run --system <sys> --dataset <ds> --config '<cfg>' --passes 5 --warmup 1 --seed 1234 --k 100 --allow-not-ready` (paired and interleaved per dataset, single-threaded, `embed_in_timer=false` for `bge-cache`/`hash384`, `embed_in_timer=true` for `static`)

## 1. Gate Summary

| Gate | Requirement | Result | Status |
| :--- | :--- | :--- | :--- |
| **G1** | Hybrid `nDCG@10 >= hybrid-rrf - 0.01` (`bge-small-en-v1.5`) | `scifact` `0.7300` vs `0.7167` (`+0.0133`); `nfcorpus` `0.3635` vs `0.3607` (`+0.0028`); `fiqa` `0.3602` vs `0.3491` (`+0.0111`) | **PASS** (3/3) |
| **G1b** | `StaticEmbedder` (`w_dense=0.0`, reported not gated) | `scifact` `0.6849` (`-0.0451` vs G1); `nfcorpus` `0.3229` (`-0.0406`); `fiqa` `0.2478` (`-0.1124`) | **REPORTED** |
| **G2 (T1)** | Hybrid `p50 <= 25%` of `hybrid-rrf` (`<= 50%` on `synth-100000`) | `scifact` `0.4910 ms` (target `<= 0.218 ms`); `nfcorpus` `0.1459 ms` (`<= 0.145 ms`); `fiqa` `3.4328 ms` (`<= 0.987 ms`); `synth-100000` `1.0793 ms` (`<= 1.015 ms`) | **FAIL** (0/4) |
| **G2 (T2)** | Stretch `p50 <= 10%` of `hybrid-rrf` | `0.087 / 0.058 / 0.395 / 0.203 ms` | **FAIL** (0/4) |
| **G3** | Like-for-like `index_bytes <= 1.0x` baseline | `scifact` `5.94 MiB` (`0.52x`); `nfcorpus` `4.30 MiB` (`0.53x`); `fiqa` `49.56 MiB` (`0.43x`); `synth-100000` `84.92 MiB` (`0.43x`) | **PASS** (4/4) |
| **G4** | Differential, fuzz, fault injection, permissions, zero-alloc, CI | `83` Rust tests (incl. grouped/principal filtering, kill-9 WAL replay and hostile argv), 11M/compiler kernel diff, C smoke ASan+UBSan, 39 harness tests, `ci-ok` green | **PASS** |
| **G5** | Reproducibility (`--seed 1234`, `kr_bench validate`) | All 27 runs `status=ok`, `invalid=0`, `rank_stable=true` | **PASS** |

## 2. Paired Benchmark Results (`--passes 5 --warmup 1 --seed 1234 --k 100`)

### 2.1 Hybrid (`hybrid-rrf` vs `keyrag` `mode=hybrid`, `HNSW M=32, efc=200, ef=64`)

| Dataset | System | `nDCG@10` | `Recall@100` | `p50 (ms)` | `p99 (ms)` | `index_bytes` (`MiB`) | `peak_rss` (`KiB`) | Run ID |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `scifact` | `hybrid-rrf` | `0.7167` | `0.9633` | `0.8118` | `1.3458` | `12,066,251` (`11.51`) | `104,724` | `20261204T101715Z-2c98be` |
| `scifact` | `keyrag` | **`0.7300`** | `0.9683` | `0.4910` | `1.2266` | **`6,231,870`** (`5.94`) | `106,260` | `20261204T101719Z-bce8c4` |
| `nfcorpus` | `hybrid-rrf` | `0.3607` | `0.3138` | `0.5188` | `0.7238` | `8,575,003` (`8.18`) | `98,700` | `20261204T101749Z-94bb67` |
| `nfcorpus` | `keyrag` | **`0.3635`** | `0.3127` | `0.1459` | `0.4395` | **`4,512,102`** (`4.30`) | `82,856` | `20261204T101752Z-e213c1` |
| `fiqa` | `hybrid-rrf` | `0.3491` | `0.6870` | `2.2184` | `6.4405` | `121,490,627` (`115.86`) | `331,556` | `20261204T101812Z-932a8a` |
| `fiqa` | `keyrag` | **`0.3602`** | `0.6924` | `3.4328` | `11.2110` | **`51,968,285`** (`49.56`) | `662,712` | `20261204T101859Z-b8c391` |
| `synth-100000` | `hybrid-rrf` (`hash384`) | `0.2019` | `0.7468` | `1.5979` | `3.0246` | `206,401,427` (`196.84`) | `494,728` | `20261204T102520Z-8a5d7b` |
| `synth-100000` | `keyrag` (`hash384`) | `0.1797` | `0.6947` | `1.0793` | `2.0418` | **`89,042,936`** (`84.92`) | `1,106,948` | `20261204T102905Z-16bcdd` |

### 2.2 Lexical (`bm25-tantivy` vs `keyrag` `mode=lexical`)

| Dataset | System | `nDCG@10` | `Recall@100` | `p50 (ms)` | `p99 (ms)` | `index_bytes` (`MiB`) | Run ID |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `scifact` | `bm25-tantivy` | `0.6859` | `0.9103` | `0.4232` | `0.7982` | `2,778,315` (`2.65`) | `20261204T101727Z-42b510` |
| `scifact` | `keyrag` | `0.6849` | `0.9213` | `0.4195` | `1.2296` | `2,556,798` (`2.44`) | `20261204T101729Z-3c97bd` |
| `nfcorpus` | `bm25-tantivy` | `0.3158` | `0.2462` | `0.2073` | `0.3609` | `2,064,667` (`1.97`) | `20261204T101757Z-17aa97` |
| `nfcorpus` | `keyrag` | `0.3224` | `0.2475` | `0.0451` | `0.3417` | `1,935,397` (`1.85`) | `20261204T101758Z-93d863` |
| `fiqa` | `bm25-tantivy` | `0.2383` | `0.5344` | `1.7635` | `6.0413` | `18,203,331` (`17.36`) | `20261204T102050Z-805962` |
| `fiqa` | `keyrag` | `0.2478` | `0.5508` | `3.0909` | `10.9594` | `10,864,925` (`10.36`) | `20261204T102103Z-d44809` |
| `synth-100000` | `bm25-tantivy` | `0.3494` | `0.8943` | `0.6296` | `2.0969` | `27,201,427` (`25.94`) | `20261204T103517Z-a0431d` |
| `synth-100000` | `keyrag` | `0.3147` | `0.8553` | `0.4977` | `1.4070` | `17,737,719` (`16.92`) | `20261204T103529Z-d0ba62` |

### 2.3 Dense (`dense-flat-faiss` vs `keyrag` `mode=dense`, `HNSW M=32, efc=200, ef=64`)

| Dataset | System | `nDCG@10` | `Recall@100` | `p50 (ms)` | `p99 (ms)` | `index_bytes` (`MiB`) | Run ID |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `scifact` | `dense-flat-faiss` | `0.7127` | `0.9417` | `0.4509` | `0.5202` | `7,961,088` (`7.59`) | `20261204T101731Z-7191dd` |
| `scifact` | `keyrag` | `0.7127` | `0.9417` | **`0.0976`** | `0.1334` | **`3,684,468`** (`3.51`) | `20261204T101733Z-eabd75` |
| `nfcorpus` | `dense-flat-faiss` | `0.3437` | `0.3109` | `0.3175` | `0.4412` | `5,580,288` (`5.32`) | `20261204T101800Z-432517` |
| `nfcorpus` | `keyrag` | `0.3438` | `0.3110` | **`0.1037`** | `0.1337` | **`2,585,114`** (`2.47`) | `20261204T101802Z-0d22db` |
| `fiqa` | `dense-flat-faiss` | `0.4034` | `0.6960` | `6.0082` | `6.2043` | `88,531,968` (`84.43`) | `20261204T102127Z-90b8d0` |
| `fiqa` | `keyrag` | `0.4034` | `0.6918` | **`0.2527`** | `0.3680` | **`41,112,752`** (`39.21`) | `20261204T102153Z-411577` |
| `synth-100000` | `dense-flat-faiss` (`hash384`) | `0.0001` | `0.0010` | `10.6554` | `10.9698` | `153,600,000` (`146.48`) | `20261204T103549Z-4138a8` |
| `synth-100000` | `keyrag` (`hash384`) | `0.0000` | `0.0013` | **`0.5408`** | `0.6675` | **`71,322,816`** (`68.02`) | `20261204T103659Z-5f64ab` |

### 2.4 G1b (`StaticEmbedder` End-to-End, `w_lexical=1.0`, `w_dense=0.0`)

| Dataset | `nDCG@10` | Delta vs G1 KeyRAG | Delta vs `hybrid-rrf` | `p50 (ms)` | `p99 (ms)` | Run ID |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `scifact` | `0.6849` | `-0.0451` | `-0.0318` | `0.5478` | `1.3717` | `20261204T101740Z-704676` |
| `nfcorpus` | `0.3229` | `-0.0406` | `-0.0378` | `0.1548` | `0.4762` | `20261204T101806Z-a9c8b7` |
| `fiqa` | `0.2478` | `-0.1124` | `-0.1013` | `3.3456` | `11.0736` | `20261204T102330Z-2f0c14` |

## 3. Honest Analysis of Gate Misses (G2)

1. **Dense is already fast (`3.1x`–`23.8x` faster than `dense-flat-faiss`):** KeyRAG HNSW (`M=32, ef=64`) achieves `0.0976 ms` (`scifact`), `0.1037 ms` (`nfcorpus`), `0.2527 ms` (`fiqa`), and `0.5408 ms` (`synth-100000`). The paired ratios (`dense-flat-faiss` p50 / KeyRAG p50) are `0.4509/0.0976 = 4.62x` (`scifact`), `0.3175/0.1037 = 3.06x` (`nfcorpus`), `6.0082/0.2527 = 23.78x` (`fiqa`) and `10.6554/0.5408 = 19.70x` (`synth-100000`), so the lower bound is `3.1x`, not `4.6x`.
2. **Lexical BM25 dominates hybrid latency:** Per-stage profiling in [PERF.md](PERF.md) and the paired lexical runs show lexical search accounts for `85%` of `scifact` (`0.4195 ms` / `0.4910 ms`) and `90%` of `fiqa` (`3.0909 ms` / `3.4328 ms`). On `fiqa`, KeyRAG lexical is `1.75x` slower than `bm25-tantivy` (`3.0909 ms` vs `1.7635 ms`) because common-term posting lists still decode more blocks than Tantivy's block-max WAND/skipping, and lexical + dense execute sequentially on 1 thread.
3. **`nfcorpus` T1 near-miss:** `0.1459 ms` vs `0.145 ms` (`+0.9 us`) on `NOT READY` (`governor=powersave`).
4. **Synthetic `hash384` quality gap:** `synth-100000` `keyrag` lexical (`0.3147` vs `0.3494`) and hybrid (`0.1797` vs `0.2019`) reflect analyzer/tokenization differences on synthetic topic tokens (`synth-100000` is not part of G1).

### 3.1 G2 Result and Carried Debt

G2 T1 (hybrid `p50 <= 25%` of `hybrid-rrf`; `<= 50%` on `synth-100000`) fails
on every dataset. The raw paired ratios are:

| Dataset | KeyRAG hybrid `p50` | `hybrid-rrf` `p50` | Ratio | T1 bar | Result |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `scifact` | `0.4910 ms` | `0.8118 ms` | `0.6049` (`60.5%`) | `<= 25%` | **FAIL** |
| `nfcorpus` | `0.1459 ms` | `0.5188 ms` | `0.2812` (`28.1%`) | `<= 25%` | **FAIL** |
| `fiqa` | `3.4328 ms` | `2.2184 ms` | `1.5474` (`154.7%`) | `<= 25%` | **FAIL** |
| `synth-100000` | `1.0793 ms` | `1.5979 ms` | `0.6754` (`67.5%`) | `<= 50%` | **FAIL** |

T2 (stretch, `<= 10%`) also fails `0/4`. The gates are reported as **FAIL**;
their thresholds are not changed.

Cause: keyword search accounts for `85%` of `scifact` hybrid time
(`0.4195 ms` / `0.4910 ms`) and `90%` of `fiqa` hybrid time
(`3.0909 ms` / `3.4328 ms`). On `fiqa`, KeyRAG lexical is `1.75x` slower than
`bm25-tantivy` (`3.0909 ms` vs `1.7635 ms`): common-term posting lists still
decode more blocks than Tantivy's block-max WAND/skipping, and lexical + dense
execute sequentially on one thread.

Decision: **carry the lexical speed work into Phase 2 after D-001** and keep
the Phase 1 G2 result as-is. See
[ADR-0009](decisions/0009-carry-lexical-speed-debt.md). Candidate improvements,
in priority order:

1. Block-max WAND with tighter upper-bound skipping on high-DF terms.
2. Quantized impact scores so block maxima fit in cache and comparisons are
   cheaper.
3. Tune candidate depth so fewer full postings blocks are decoded for `k = 100`.
4. Run lexical and dense in parallel on two threads when the candidate graph is
   large enough to pay the sync cost.

## 4. Like-for-Like `index_bytes` Definition (G3)

- **`hybrid-rrf`:** Tantivy directory (`doc_id` stored, no `body`) + FAISS HNSW in-memory estimate.
- **`bm25-tantivy`:** Tantivy directory (`doc_id` stored, no `body`).
- **`dense-flat-faiss`:** FAISS in-memory flat vector estimate (no `doc_id`, no text).
- **`keyrag`:** Total bytes under `scratch_dir/index` minus `SEC_TEXTS` and `SEC_TITLES` for `hybrid`/`lexical` (keeps `SEC_DOC_IDS`), and minus `SEC_TEXTS`, `SEC_TITLES`, `SEC_DOC_IDS`, `SEC_DOC_LEN`, `SEC_DICT`, `SEC_TERM_META`, `SEC_POSTINGS` for `dense`.

## 5. Decision D-001 Inputs

- **Quality:** `bge-small-en-v1.5` hybrid (`0.7300` / `0.3635` / `0.3602`) beats `StaticEmbedder` (`0.6849` / `0.3229` / `0.2478`) by `+0.0451`, `+0.0406`, and `+0.1124` `nDCG@10`.
- **Fusion Sweep (`w_lexical=1.0`, RRF `k=60`):** Choosing `w_dense` on `scifact` selected **`w_dense = 0.0`** for `StaticEmbedder` (`0.6849` at `0.0` vs `0.5930` at `1.0`; held-out `nfcorpus` `0.3228` vs `0.2966`, `fiqa` `0.2478` vs `0.1902`). **Static embeddings add zero retrieval quality over lexical BM25 in hybrid RRF.**
- **Latency:** `StaticEmbedder` adds only `~57 us` (`0.5478 ms` vs `0.4910 ms` on `scifact`), whereas single-thread `bge-small-en-v1.5` ONNX query embedding takes `~28–30 ms` (`SPEC.md` §6).

## 6. G4 Test Inventory

| Suite | Command | Count / Result |
| :--- | :--- | :--- |
| Rust workspace tests | `cargo test --workspace --locked` | `83` passed (`kr-capi` 11, `kr-cli` 11, `kr-engine` 16, `kr-format` 8, `kr-index` 9, `kr-ingest` 19, `kr-kernels` 4, `kr-models` 4, doc 1) |
| C11 kernel differential (AVX2 vs scalar) | `KR_REQUIRE_AVX2=1 make -C kernels test` | `37` KATs, `1,000,000` cases/kernel, `11,000,000` total/compiler (`gcc` + `clang`) |
| C11 kernel sanitizers (ASan+UBSan) | `KR_REQUIRE_AVX2=1 KR_REQUIRE_SANITIZERS=1 make -C kernels sanitize-test` | Pass (`c` CI job) |
| C ABI smoke test (ASan+UBSan) | `KR_REQUIRE_SANITIZERS=1 bash scripts/ci/run-c-smoke.sh` | Pass (`gcc` + `clang`, 100 docs) |
| JSON RFC 8259 & fuzz | `crates/kr-ingest/tests/json_tests.rs` | `19` tests (`60+` doc table, `20,000` CI / `200,000` local mutation fuzz) |
| Format fuzz | `crates/kr-format/tests/format_tests.rs` | `20,000` mutation iterations (`50` Miri) |
| Fault injection & torn WAL | `crates/kr-engine/tests/lifecycle_tests.rs` | `14` `KR_FAULT_AT` steps + torn WAL every byte offset + 4R/1W concurrency |
| Permissions & zero-alloc | `engine_tests.rs`, `lifecycle_tests.rs`, `cli_tests.rs`, `c_smoke.c` | `100,000` randomized permission queries (0 leaks); grouped chunks across WAL/flush/merge/reopen/replace/delete and kill -9 replay; CLI and C ABI principal tests; zero-heap-alloc hot-path test |
| Harness unit tests | `python3 -m unittest discover -s bench/harness/tests -t bench/harness` | `39` passed |
| Policy & ABI & Shellcheck | `check-policy.sh`, `check-abi.sh`, `shellcheck` | `R1–R9` pass, `12` ABI exports/signatures match, shellcheck clean |

## 7. Recommendations for Phase 2

1. **D-001 (Encoder):** Do not rely on `StaticEmbedder` for quality; evaluate a small distilled transformer encoder (`2`–`4` layers, int8 quantized via `kr-models`) or learned sparse codes to capture semantic signal within `< 5 ms`.
2. **Lexical MaxScore / Block-Max WAND:** Tighten skipping and SIMD posting-block scoring on high-DF terms (`fiqa` `3.09 ms` -> target `< 1.0 ms`) and optionally run lexical + dense in parallel on 2 threads when `N > 20k`.
3. **Late-Interaction Reranker:** Add `MaxSim` over int8 token vectors (`KR-M05`) on top-`100` hybrid candidates.

## 8. Owner-Run Gate

The gate matrix is run by the owner, interactively, with:

```bash
scripts/gate-run.sh
```

- Before every run it polls `scripts/hwcapture.py --check-bench-ready` every
  `10 s` and waits up to `--max-wait-minutes` (default `5`). It prints one
  status line per minute (package temperature, load average, elapsed). A
  timeout stops the matrix with exit code `2`; readiness is mandatory and
  there is no `--allow-not-ready`.
- Progress is written to `bench/results/gate-state.json` (gitignored). The
  state is keyed by the `git` commit and a hash of the resolved matrix, and
  records every completed `(system, dataset, config)` entry with its run
  directory plus the readiness values (`pkg_temp_c`, `load_avg1`,
  `waited_seconds`).
- A rerun with the same commit and matrix skips completed entries; `--fresh`
  discards the state and starts over, and `--resume` is the default (accepted
  for clarity).
- `--dry-run` performs the availability checks and shows which entries a
  matching state file would skip, without invoking the hardware check or the
  benchmark.
- `scripts/gate-summary.py --state bench/results/gate-state.json` adds the
  total readiness wait and the highest package temperature to
  `docs/PHASE1-GATE-RUN.md`.
