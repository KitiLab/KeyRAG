# Kernel Microbenchmarks (`kr_kernels`)

- **ISA:** `avx2`
- **Readiness:** `NOT READY`
- **Result JSON:** `bench/results/kbench-20261203T085804Z.json`
- **Hardware Manifest:** `bench/results/manifests/kbench-20261203T085804Z.json`

## `i8_dot_batch` & `i8_score_topk` vs `docs/HARDWARE.md` 1T Read Bandwidth

| Kernel | Working Set | GB/s | `read_bw` 1T (GB/s) | % of `read_bw` | Cycles/Elem |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `i8_dot_batch` | 16 KiB | 39.36 | 35.84 | 109.8% | 0.054 |
| `i8_score_topk` | 16 KiB | 15.77 | 35.84 | 44.0% | 0.134 |
| `i8_dot_batch` | 32 KiB | 33.41 | 36.34 | 91.9% | 0.063 |
| `i8_score_topk` | 32 KiB | 11.38 | 36.34 | 31.3% | 0.186 |
| `i8_dot_batch` | 128 KiB | 33.18 | 27.45 | 120.9% | 0.064 |
| `i8_score_topk` | 128 KiB | 15.26 | 27.45 | 55.6% | 0.138 |
| `i8_dot_batch` | 256 KiB | 31.69 | 23.80 | 133.2% | 0.067 |
| `i8_score_topk` | 256 KiB | 16.93 | 23.80 | 71.1% | 0.125 |
| `i8_dot_batch` | 1 MiB | 33.41 | 18.74 | 178.3% | 0.063 |
| `i8_score_topk` | 1 MiB | 19.79 | 18.74 | 105.6% | 0.107 |
| `i8_dot_batch` | 4 MiB | 28.85 | 17.66 | 163.3% | 0.073 |
| `i8_score_topk` | 4 MiB | 20.02 | 17.66 | 113.4% | 0.105 |
| `i8_dot_batch` | 8 MiB | 21.10 | 14.08 | 149.9% | 0.100 |
| `i8_score_topk` | 8 MiB | 15.87 | 14.08 | 112.7% | 0.133 |
| `i8_dot_batch` | 32 MiB | 17.53 | 11.26 | 155.7% | 0.120 |
| `i8_score_topk` | 32 MiB | 14.42 | 11.26 | 128.1% | 0.146 |
| `i8_dot_batch` | 128 MiB | 16.38 | 10.87 | 150.6% | 0.129 |
| `i8_score_topk` | 128 MiB | 14.28 | 10.87 | 131.4% | 0.148 |
| `i8_dot_batch` | 512 MiB | 16.22 | 10.73 | 151.1% | 0.130 |
| `i8_score_topk` | 512 MiB | 14.16 | 10.73 | 131.9% | 0.149 |

## All Kernels

| Kernel | Working Set | GB/s | Cycles/Elem |
| :--- | ---: | ---: | ---: |
| `i8_dot_batch` | 16 KiB | 39.36 | 0.054 |
| `i8_score_topk` | 16 KiB | 15.77 | 0.134 |
| `hamming_batch` | 16 KiB | 3.44 | 0.614 |
| `hamming_scan_topk` | 16 KiB | 1.72 | 1.232 |
| `f32_dot` | 16 KiB | 74.10 | 0.228 |
| `bitmap_and` | 16 KiB | 71.58 | 0.708 |
| `bitmap_popcount` | 16 KiB | 30.90 | 0.547 |
| `crc32c` | 16 KiB | 8.74 | 0.242 |
| `i8_dot_batch` | 32 KiB | 33.41 | 0.063 |
| `i8_score_topk` | 32 KiB | 11.38 | 0.186 |
| `hamming_batch` | 32 KiB | 3.28 | 0.644 |
| `hamming_scan_topk` | 32 KiB | 1.94 | 1.087 |
| `f32_dot` | 32 KiB | 45.83 | 0.369 |
| `bitmap_and` | 32 KiB | 79.82 | 0.635 |
| `bitmap_popcount` | 32 KiB | 33.54 | 0.504 |
| `crc32c` | 32 KiB | 9.45 | 0.224 |
| `i8_dot_batch` | 128 KiB | 33.18 | 0.064 |
| `i8_score_topk` | 128 KiB | 15.26 | 0.138 |
| `hamming_batch` | 128 KiB | 3.34 | 0.632 |
| `hamming_scan_topk` | 128 KiB | 2.52 | 0.837 |
| `f32_dot` | 128 KiB | 47.76 | 0.354 |
| `bitmap_and` | 128 KiB | 59.74 | 0.848 |
| `bitmap_popcount` | 128 KiB | 27.28 | 0.619 |
| `crc32c` | 128 KiB | 10.08 | 0.210 |
| `i8_dot_batch` | 256 KiB | 31.69 | 0.067 |
| `i8_score_topk` | 256 KiB | 16.93 | 0.125 |
| `hamming_batch` | 256 KiB | 3.35 | 0.631 |
| `hamming_scan_topk` | 256 KiB | 2.79 | 0.757 |
| `f32_dot` | 256 KiB | 43.91 | 0.385 |
| `bitmap_and` | 256 KiB | 54.86 | 0.924 |
| `bitmap_popcount` | 256 KiB | 25.60 | 0.660 |
| `crc32c` | 256 KiB | 10.18 | 0.208 |
| `i8_dot_batch` | 1 MiB | 33.41 | 0.063 |
| `i8_score_topk` | 1 MiB | 19.79 | 0.107 |
| `hamming_batch` | 1 MiB | 3.30 | 0.640 |
| `hamming_scan_topk` | 1 MiB | 3.00 | 0.703 |
| `f32_dot` | 1 MiB | 43.17 | 0.391 |
| `bitmap_and` | 1 MiB | 50.02 | 1.013 |
| `bitmap_popcount` | 1 MiB | 25.05 | 0.674 |
| `crc32c` | 1 MiB | 9.94 | 0.213 |
| `i8_dot_batch` | 4 MiB | 28.85 | 0.073 |
| `i8_score_topk` | 4 MiB | 20.02 | 0.105 |
| `hamming_batch` | 4 MiB | 3.32 | 0.636 |
| `hamming_scan_topk` | 4 MiB | 2.68 | 0.787 |
| `f32_dot` | 4 MiB | 24.82 | 0.681 |
| `bitmap_and` | 4 MiB | 22.04 | 2.299 |
| `bitmap_popcount` | 4 MiB | 22.52 | 0.750 |
| `crc32c` | 4 MiB | 9.74 | 0.217 |
| `i8_dot_batch` | 8 MiB | 21.10 | 0.100 |
| `i8_score_topk` | 8 MiB | 15.87 | 0.133 |
| `hamming_batch` | 8 MiB | 3.26 | 0.648 |
| `hamming_scan_topk` | 8 MiB | 3.14 | 0.672 |
| `f32_dot` | 8 MiB | 19.06 | 0.886 |
| `bitmap_and` | 8 MiB | 15.86 | 3.197 |
| `bitmap_popcount` | 8 MiB | 16.33 | 1.034 |
| `crc32c` | 8 MiB | 9.09 | 0.232 |
| `i8_dot_batch` | 32 MiB | 17.53 | 0.120 |
| `i8_score_topk` | 32 MiB | 14.42 | 0.146 |
| `hamming_batch` | 32 MiB | 3.14 | 0.673 |
| `hamming_scan_topk` | 32 MiB | 3.05 | 0.692 |
| `f32_dot` | 32 MiB | 16.93 | 0.998 |
| `bitmap_and` | 32 MiB | 14.36 | 3.531 |
| `bitmap_popcount` | 32 MiB | 14.40 | 1.173 |
| `crc32c` | 32 MiB | 8.89 | 0.237 |
| `i8_dot_batch` | 128 MiB | 16.38 | 0.129 |
| `i8_score_topk` | 128 MiB | 14.28 | 0.148 |
| `hamming_batch` | 128 MiB | 3.19 | 0.661 |
| `hamming_scan_topk` | 128 MiB | 3.10 | 0.682 |
| `f32_dot` | 128 MiB | 17.00 | 0.994 |
| `bitmap_and` | 128 MiB | 14.26 | 3.554 |
| `bitmap_popcount` | 128 MiB | 14.39 | 1.174 |
| `crc32c` | 128 MiB | 9.04 | 0.234 |
| `i8_dot_batch` | 512 MiB | 16.22 | 0.130 |
| `i8_score_topk` | 512 MiB | 14.16 | 0.149 |
| `hamming_batch` | 512 MiB | 3.19 | 0.662 |
| `hamming_scan_topk` | 512 MiB | 2.74 | 0.770 |
| `f32_dot` | 512 MiB | 16.98 | 0.995 |
| `bitmap_and` | 512 MiB | 14.29 | 3.547 |
| `bitmap_popcount` | 512 MiB | 14.22 | 1.188 |
| `crc32c` | 512 MiB | 8.94 | 0.236 |
| `bitunpack128_w9` | 512 B | 1.46 | 5.777 |
| `prefix_sum_128` | 512 B | 11.93 | 0.708 |
| `bm25_accumulate_128` | 2 KiB | 8.81 | 3.837 |
| `quantize_i8_384` | 1 KiB | 3.10 | 2.721 |
| `sign_bits_384` | 1 KiB | 38.22 | 0.221 |
| `topk_threshold_filter_128` | 1 KiB | 6.46 | 2.617 |
