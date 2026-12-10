# Kernel Microbenchmarks (`kr_kernels`)

- **ISA:** `avx2`
- **Readiness:** `NOT READY`
- **Result JSON:** `bench/results/kbench-20261203T114325Z.json`
- **Hardware Manifest:** `bench/results/manifests/kbench-20261203T114325Z.json`

## `i8_dot_batch` & `i8_score_topk` vs `docs/HARDWARE.md` 1T Read Bandwidth

| Kernel | Working Set | GB/s | `read_bw` 1T (GB/s) | % of `read_bw` | Cycles/Elem |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `i8_dot_batch` | 16 KiB | 41.09 | 35.84 | 114.6% | 0.051 |
| `i8_score_topk` | 16 KiB | 16.17 | 35.84 | 45.1% | 0.131 |
| `i8_dot_batch` | 32 KiB | 36.11 | 36.34 | 99.4% | 0.058 |
| `i8_score_topk` | 32 KiB | 12.52 | 36.34 | 34.5% | 0.169 |
| `i8_dot_batch` | 128 KiB | 33.88 | 27.45 | 123.4% | 0.062 |
| `i8_score_topk` | 128 KiB | 15.25 | 27.45 | 55.5% | 0.139 |
| `i8_dot_batch` | 256 KiB | 32.40 | 23.80 | 136.1% | 0.065 |
| `i8_score_topk` | 256 KiB | 17.48 | 23.80 | 73.5% | 0.121 |
| `i8_dot_batch` | 1 MiB | 32.35 | 18.74 | 172.6% | 0.065 |
| `i8_score_topk` | 1 MiB | 23.98 | 18.74 | 128.0% | 0.088 |
| `i8_dot_batch` | 4 MiB | 29.44 | 17.66 | 166.7% | 0.072 |
| `i8_score_topk` | 4 MiB | 24.93 | 17.66 | 141.1% | 0.085 |
| `i8_dot_batch` | 8 MiB | 21.24 | 14.08 | 150.9% | 0.099 |
| `i8_score_topk` | 8 MiB | 19.34 | 14.08 | 137.4% | 0.109 |
| `i8_dot_batch` | 32 MiB | 13.13 | 11.26 | 116.6% | 0.161 |
| `i8_score_topk` | 32 MiB | 16.18 | 11.26 | 143.7% | 0.131 |
| `i8_dot_batch` | 128 MiB | 16.76 | 10.87 | 154.2% | 0.126 |
| `i8_score_topk` | 128 MiB | 16.05 | 10.87 | 147.6% | 0.132 |
| `i8_dot_batch` | 512 MiB | 16.45 | 10.73 | 153.3% | 0.128 |
| `i8_score_topk` | 512 MiB | 15.90 | 10.73 | 148.2% | 0.133 |

## All Kernels

| Kernel | Working Set | GB/s | Cycles/Elem |
| :--- | ---: | ---: | ---: |
| `i8_dot_batch` | 16 KiB | 41.09 | 0.051 |
| `i8_score_topk` | 16 KiB | 16.17 | 0.131 |
| `i8_score_rows` | 16 KiB | 38.57 | 0.055 |
| `hamming_batch` | 16 KiB | 3.74 | 0.564 |
| `hamming_scan_topk` | 16 KiB | 1.87 | 1.132 |
| `f32_dot` | 16 KiB | 82.92 | 0.204 |
| `bitmap_and` | 16 KiB | 81.01 | 0.626 |
| `bitmap_popcount` | 16 KiB | 36.30 | 0.466 |
| `crc32c` | 16 KiB | 9.79 | 0.216 |
| `i8_dot_batch` | 32 KiB | 36.11 | 0.058 |
| `i8_score_topk` | 32 KiB | 12.52 | 0.169 |
| `i8_score_rows` | 32 KiB | 32.75 | 0.064 |
| `hamming_batch` | 32 KiB | 3.58 | 0.590 |
| `hamming_scan_topk` | 32 KiB | 2.08 | 1.013 |
| `f32_dot` | 32 KiB | 50.65 | 0.334 |
| `bitmap_and` | 32 KiB | 90.34 | 0.561 |
| `bitmap_popcount` | 32 KiB | 36.33 | 0.465 |
| `crc32c` | 32 KiB | 10.28 | 0.206 |
| `i8_dot_batch` | 128 KiB | 33.88 | 0.062 |
| `i8_score_topk` | 128 KiB | 15.25 | 0.139 |
| `i8_score_rows` | 128 KiB | 28.55 | 0.074 |
| `hamming_batch` | 128 KiB | 3.65 | 0.578 |
| `hamming_scan_topk` | 128 KiB | 2.69 | 0.784 |
| `f32_dot` | 128 KiB | 50.60 | 0.334 |
| `bitmap_and` | 128 KiB | 65.93 | 0.769 |
| `bitmap_popcount` | 128 KiB | 28.81 | 0.586 |
| `crc32c` | 128 KiB | 10.60 | 0.199 |
| `i8_dot_batch` | 256 KiB | 32.40 | 0.065 |
| `i8_score_topk` | 256 KiB | 17.48 | 0.121 |
| `i8_score_rows` | 256 KiB | 26.62 | 0.079 |
| `hamming_batch` | 256 KiB | 3.67 | 0.575 |
| `hamming_scan_topk` | 256 KiB | 2.86 | 0.738 |
| `f32_dot` | 256 KiB | 46.25 | 0.365 |
| `bitmap_and` | 256 KiB | 57.63 | 0.879 |
| `bitmap_popcount` | 256 KiB | 27.04 | 0.625 |
| `crc32c` | 256 KiB | 10.64 | 0.198 |
| `i8_dot_batch` | 1 MiB | 32.35 | 0.065 |
| `i8_score_topk` | 1 MiB | 23.98 | 0.088 |
| `i8_score_rows` | 1 MiB | 21.68 | 0.097 |
| `hamming_batch` | 1 MiB | 3.58 | 0.590 |
| `hamming_scan_topk` | 1 MiB | 3.22 | 0.655 |
| `f32_dot` | 1 MiB | 41.62 | 0.406 |
| `bitmap_and` | 1 MiB | 53.24 | 0.952 |
| `bitmap_popcount` | 1 MiB | 26.42 | 0.639 |
| `crc32c` | 1 MiB | 10.58 | 0.200 |
| `i8_dot_batch` | 4 MiB | 29.44 | 0.072 |
| `i8_score_topk` | 4 MiB | 24.93 | 0.085 |
| `i8_score_rows` | 4 MiB | 19.65 | 0.107 |
| `hamming_batch` | 4 MiB | 3.60 | 0.586 |
| `hamming_scan_topk` | 4 MiB | 3.40 | 0.622 |
| `f32_dot` | 4 MiB | 25.26 | 0.669 |
| `bitmap_and` | 4 MiB | 21.37 | 2.372 |
| `bitmap_popcount` | 4 MiB | 25.29 | 0.668 |
| `crc32c` | 4 MiB | 10.63 | 0.199 |
| `i8_dot_batch` | 8 MiB | 21.24 | 0.099 |
| `i8_score_topk` | 8 MiB | 19.34 | 0.109 |
| `i8_score_rows` | 8 MiB | 20.46 | 0.103 |
| `hamming_batch` | 8 MiB | 3.54 | 0.596 |
| `hamming_scan_topk` | 8 MiB | 3.35 | 0.629 |
| `f32_dot` | 8 MiB | 19.61 | 0.862 |
| `bitmap_and` | 8 MiB | 16.67 | 3.041 |
| `bitmap_popcount` | 8 MiB | 16.80 | 1.006 |
| `crc32c` | 8 MiB | 9.14 | 0.231 |
| `i8_dot_batch` | 32 MiB | 13.13 | 0.161 |
| `i8_score_topk` | 32 MiB | 16.18 | 0.131 |
| `i8_score_rows` | 32 MiB | 18.41 | 0.115 |
| `hamming_batch` | 32 MiB | 3.47 | 0.609 |
| `hamming_scan_topk` | 32 MiB | 3.31 | 0.638 |
| `f32_dot` | 32 MiB | 16.89 | 1.000 |
| `bitmap_and` | 32 MiB | 14.52 | 3.491 |
| `bitmap_popcount` | 32 MiB | 15.29 | 1.105 |
| `crc32c` | 32 MiB | 9.28 | 0.228 |
| `i8_dot_batch` | 128 MiB | 16.76 | 0.126 |
| `i8_score_topk` | 128 MiB | 16.05 | 0.132 |
| `i8_score_rows` | 128 MiB | 18.64 | 0.113 |
| `hamming_batch` | 128 MiB | 3.49 | 0.605 |
| `hamming_scan_topk` | 128 MiB | 3.32 | 0.635 |
| `f32_dot` | 128 MiB | 16.45 | 1.027 |
| `bitmap_and` | 128 MiB | 14.28 | 3.550 |
| `bitmap_popcount` | 128 MiB | 14.49 | 1.166 |
| `crc32c` | 128 MiB | 9.40 | 0.225 |
| `i8_dot_batch` | 512 MiB | 16.45 | 0.128 |
| `i8_score_topk` | 512 MiB | 15.90 | 0.133 |
| `i8_score_rows` | 512 MiB | 14.22 | 0.149 |
| `hamming_batch` | 512 MiB | 3.48 | 0.606 |
| `hamming_scan_topk` | 512 MiB | 3.27 | 0.646 |
| `f32_dot` | 512 MiB | 16.34 | 1.034 |
| `bitmap_and` | 512 MiB | 14.22 | 3.564 |
| `bitmap_popcount` | 512 MiB | 14.92 | 1.132 |
| `crc32c` | 512 MiB | 9.38 | 0.225 |
| `bitunpack128_w9` | 512 B | 1.55 | 5.454 |
| `prefix_sum_128` | 512 B | 13.23 | 0.639 |
| `bm25_accumulate_128` | 2 KiB | 9.45 | 3.576 |
| `quantize_i8_384` | 1 KiB | 3.42 | 2.468 |
| `sign_bits_384` | 1 KiB | 46.69 | 0.181 |
| `topk_threshold_filter_128` | 1 KiB | 7.69 | 2.196 |

## Multi-Vector MaxSim (`kr_i8_maxsim`, Brief 201)

- Signature: `kr_i8_maxsim(q_vecs, q_scales, n_q, d_vecs, d_scales, n_d, padded_dim) -> f32`
- Dimension bound: `KR_MAXSIM_MAX_DIM = 133120` (`floor(INT32_MAX / 16129) = 133144`, largest multiple of 64 is `133120`, where `133120 * 127 * 127 = 2,147,092,480 <= INT32_MAX`). Both Rust wrappers (`MAX_MAXSIM_DIM`) and `kr-format` reject `padded_dim > 133120`; C returns `0.0f`.
- Inputs constrained to `[-127, 127]` (`-128` forbidden); per-token positive finite `f32` scales are multiplied in `double` (`f64`) per `(q_i, d_j)` pair (preventing `0.0 * inf -> NaN` when `q_scale * d_scale > FLT_MAX`), summed in `f64`, and clamped to `[-FLT_MAX, FLT_MAX]`; returns `0.0f` when `n_q == 0 || n_d == 0 || padded_dim == 0`.
- AVX2 intermediate accumulators: `_mm256_maddubs_epi16` produces at most `2 * 16129 = 32258 <= INT16_MAX`; `_mm256_madd_epi16` produces `<= 4 * 16129 = 64516` per 32-bit lane; `acc0 + acc1` across 8 lanes sums at most `dim * 16129 <= 2,147,092,480 <= INT32_MAX`, so no intermediate SIMD or scalar `int32_t` overflow can occur; 1,000,000 randomized differential cases match `kr_i8_maxsim_ref` within `1e-5 + 1e-6 * |ref|`.
