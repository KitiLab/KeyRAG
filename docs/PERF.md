# KeyRAG Engine Performance Profile (`W3a`)

- **Readiness:** `NOT READY` (`ac_online=True`, `governor=powersave`, `load_avg1=1.45`, `pkg_temp_c=65.0`)
- **Command:** `cargo run --release -p kr-engine --example evaluate --locked -- <out_dir> models/static-bge-small-v1.krm` (single thread, `1,000` queries x `5` passes after warmup, `k = 100`, `bge-small-en-v1.5` vectors, exact dense `A`)

## Before Optimizing

### Hot-Path Latency (`ms`) & Trace Cost (`ns/event`)

| Dataset | Lexical p50 (ms) | Dense p50 (ms) | Hybrid p50 (ms) | Hybrid p99 (ms) | Trace (ns/event) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `scifact` | 0.4928 | 0.1143 | 0.6212 | 1.5801 | 26.35 |
| `nfcorpus` | 0.0706 | 0.0893 | 0.1609 | 0.5386 | 27.27 |
| `fiqa` | 3.5657 | 1.3986 | 5.1434 | 15.7847 | 26.33 |

### Per-Stage Breakdown (`us`, `p50 / p99`)

| Dataset | AllowedSet | Analyze | Lexical | Dense | Fusion | Pack |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `scifact` | 0.12 / 0.50 | 11.52 / 24.95 | 475.98 / 1419.64 | 101.02 / 416.70 | 12.56 / 20.01 | 5.33 / 18.81 |
| `nfcorpus` | 0.11 / 0.22 | 2.83 / 11.11 | 58.25 / 417.12 | 78.31 / 173.50 | 12.36 / 14.66 | 4.35 / 14.17 |
| `fiqa` | 0.30 / 0.70 | 10.41 / 21.09 | 3652.21 / 13538.16 | 1427.32 / 2152.24 | 13.51 / 25.15 | 13.58 / 25.89 |

## After Optimizing (`Lexical MaxScore` + `D-HNSW M=32, efc=200, ef=64`)

- **Command:** `cargo run --release -p kr-engine --example evaluate --locked -- <out_dir> models/static-bge-small-v1.krm --hnsw-m 32 --hnsw-efc 200 --hnsw-ef 64` (single thread, `perf` unavailable in container: `perf=no`)
- **TREC Run SHA-256 (`lexical` & `A-exact`):** Identical byte-for-byte before vs after MaxScore optimization across `scifact`, `nfcorpus`, `fiqa` (`diff -u` exit `0`).
- **Two-thread parallel lex/dense:** Skipped per brief (`nfcorpus` lexical `47.15 us < 50 us`).

### Hot-Path Latency (`ms`) & Trace Cost (`ns/event`)

| Dataset | Lexical p50 (ms) | Dense p50 (ms) | Hybrid p50 (ms) | Hybrid p99 (ms) | Trace (ns/event) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `scifact` | 0.4239 | 0.1047 | 0.5561 | 1.3819 | 27.94 |
| `nfcorpus` | 0.0610 | 0.1046 | 0.1649 | 0.4713 | 64.05 |
| `fiqa` | 3.0895 | 0.2499 | 3.3502 | 11.4289 | 27.85 |

### Per-Stage Breakdown (`us`, `p50 / p99`)

| Dataset | AllowedSet | Analyze | Lexical | Dense | Fusion | Pack |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `scifact` | 0.13 / 0.44 | 12.69 / 27.44 | 406.68 / 1206.57 | 102.65 / 346.04 | 14.20 / 23.78 | 5.90 / 19.94 |
| `nfcorpus` | 0.11 / 0.15 | 3.20 / 12.07 | 47.15 / 347.34 | 95.44 / 169.04 | 13.57 / 15.90 | 4.56 / 9.56 |
| `fiqa` | 0.31 / 0.46 | 10.82 / 21.06 | 3000.05 / 11092.78 | 318.07 / 495.52 | 14.50 / 17.58 | 15.65 / 21.42 |

## Fusion Weight Sweep (`w_lexical = 1.0`, RRF `k = 60`)

| Encoder | Tuning Rule | `w_dense = 0` | `w_dense = 0.1` | `w_dense = 0.25` | `w_dense = 0.5` | `w_dense = 1.0` | Chosen Default |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `static` (`scifact`) | Tuned on `scifact` only | **0.6849** | 0.6652 | 0.6477 | 0.6251 | 0.5930 | `w_dense = 0.0` |
| `static` (`nfcorpus`) | Held-out | 0.3228 | 0.3216 | 0.3183 | 0.3106 | 0.2966 | `w_dense = 0.0` |
| `static` (`fiqa`) | Held-out | 0.2478 | 0.2460 | 0.2347 | 0.2159 | 0.1902 | `w_dense = 0.0` |
| `bge` (`scifact`) | Info only (untuned) | 0.6849 | 0.7026 | 0.7161 | 0.7193 | **0.7300** | `w_dense = 1.0` |
| `bge` (`nfcorpus`) | Info only (untuned) | 0.3224 | 0.3441 | 0.3553 | 0.3631 | **0.3635** | `w_dense = 1.0` |
| `bge` (`fiqa`) | Info only (untuned) | 0.2478 | 0.2864 | 0.3135 | 0.3394 | **0.3630** | `w_dense = 1.0` |

## Index Open Time (W3c)

- **Readiness:** `NOT READY` (`ac_online=True`, `governor=powersave`, `load_avg1=0.76`, `pkg_temp_c=74.0`; the governor cannot be changed without `sudo`, so the numbers below are flagged)
- **Command:** `cargo run --release --locked -p kr-engine --example open_bench -- target/bench-open-<scale> <chunks>` (single thread; the index is built once and reused, so the second and later runs measure the open only)
- **Corpus:** synthetic documents of eight dimensions, one chunk each; the index is written by the engine itself, not by the bench harness.

| Chunks | Build (s) | Open (s), warm | Read-only open (s), warm | Segments | Index bytes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `10,000` | `0.2` | `0.0013` | `0.0002` | 1 | `2,353,674` |
| `100,000` | `2.6` | `0.0102` | `0.0025` | 3 | `17,072,284` |
| `1,000,000` | `50.2` | `0.1266` | `0.1176` | 9 | `160,597,199` |

The open of one million chunks takes `126.6 ms` warm and `234.7 ms` on the
first open after the build, when the page cache is still cold. The read-only
open (`IndexHandle::open_read_only`) takes `117.6 ms` and skips the write
lock and the write-ahead log replay. The cost is dominated by reading and
quantizing the vector sections of the nine segments; it grows linearly with
the chunk count.

Repeated runs of the one million chunk index (`open_seconds`): `0.1226`,
`0.1337`, `0.1296`, `0.1266`. Repeated runs of the one hundred thousand chunk
index: `0.0109`, `0.0111`, `0.0099`, `0.0102`.
