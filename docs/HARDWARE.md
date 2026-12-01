# KR-HW-1 Hardware Measurements

- **Captured (UTC):** `2026-12-01T11:53:40Z`
- **Source result file:** `bench/results/hw-20261201T115340Z.json` (gitignored, reproduced via `./scripts/bench-hw.sh --allow-not-ready`)
- **Profile:** `KR-HW-1` — `Intel(R) Core(TM) i5-10210U CPU @ 1.60GHz` (4 physical cores / 8 threads, `avx2`, `fma`, `bmi2`, no `avx512f`)
- **Measured caches:** L1d `32 KiB`/core, L1i `32 KiB`/core, L2 `256 KiB`/core, L3 `6144 KiB` (`6 MiB`) shared, `64 B` cache line
- **Bench-ready:** `false` (`governors=['powersave']`, `load avg1=3.52`, `pkg_temp_c=73.0°C`, historical `core_throttle_count=11733`; run executed with `--allow-not-ready`)
- **Throttled during run:** `true` (`core_throttle_count` increased during the 11-minute run)
- **Compilers:**
  - `gcc`: `gcc (GCC) 16.2.1 20261029 (Red Hat 16.2.1-3)` (`isa: avx2`, `hugepages: off`)
  - `clang`: `clang version 23.1.5 (Fedora 23.1.5-2.fc45)` (`isa: avx2`, `hugepages: off`)

---

## Measured Bandwidth & Latency (`gcc 16.2.1`, median of 15 reps)

Cache tier mapping per thread uses the measured cache sizes (`L1d = 32 KiB`, `L2 = 256 KiB`, `L3 = 6 MiB` shared across all cores):

| Working Set / Thread | Tier (1T) | `read_bw` 1T (GB/s) | `read_bw` 4T (GB/s) | `read_bw` 8T (GB/s) | `copy_bw` 1T (GB/s) | Latency 1T (ns) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 16 KiB | L1d | 53.34 | 182.27 | 186.02 | 130.92 | 1.69 |
| 32 KiB | L1d | 53.82 | 187.63 | 157.09 | 70.66 | 1.25 |
| 128 KiB | L2 | 44.15 | 149.96 | 140.53 | 62.68 | 4.06 |
| 256 KiB | L2 | 38.55 | 136.72 | 107.19 | 39.34 | 4.76 |
| 1 MiB | L3 | 30.10 | 97.89 | 54.22 | 39.12 | 12.00 |
| 4 MiB | L3 | 28.21 | 23.45 | 20.69 | 18.68 | 15.62 |
| 8 MiB | DRAM | 14.40 | 20.22 | 19.70 | 14.62 | 89.94 |
| 32 MiB | DRAM | 13.94 | 18.91 | 18.98 | 10.99 | 112.81 |
| 128 MiB | DRAM | 13.29 | 18.80 | 18.55 | 11.95 | 123.00 |
| 512 MiB | DRAM | 13.65 | 18.86 | 18.84 | 11.79 | 131.72 |
| 1 GiB | DRAM | 13.65 | 18.84 | SKIP (>4 GiB) | 11.64 | 145.61 |

### `clang 23.1.5` Comparison (median of 15 reps)

| Working Set / Thread | Tier (1T) | `read_bw` 1T (GB/s) | `read_bw` 4T (GB/s) | `read_bw` 8T (GB/s) | `copy_bw` 1T (GB/s) | Latency 1T (ns) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 16 KiB | L1d | 68.95 | 212.51 | 163.77 | 98.45 | 1.16 |
| 32 KiB | L1d | 68.65 | 212.73 | 141.78 | 52.13 | 1.15 |
| 128 KiB | L2 | 48.88 | 169.42 | 137.05 | 30.95 | 3.29 |
| 256 KiB | L2 | 42.84 | 150.04 | 78.44 | 22.24 | 4.66 |
| 1 MiB | L3 | 34.74 | 99.95 | 42.12 | 18.28 | 11.31 |
| 4 MiB | L3 | 29.33 | 23.14 | 20.05 | 6.69 | 19.38 |
| 8 MiB | DRAM | 21.55 | 19.94 | 19.08 | 5.67 | 83.29 |
| 32 MiB | DRAM | 16.23 | 18.74 | 19.02 | 11.28 | 110.38 |
| 128 MiB | DRAM | 15.55 | 16.27 | 19.02 | 9.59 | 122.96 |
| 512 MiB | DRAM | 15.61 | 13.58 | 11.59 | 9.32 | 138.04 |
| 1 GiB | DRAM | 15.65 | 11.56 | SKIP (>4 GiB) | 11.15 | 150.48 |

---

## What Brute Force Costs

> **Note:** The table below is **computed from measured `gcc` read bandwidth**, **not** a measurement of KeyRAG. It assumes 384-dimensional vectors (`int8` = 384 bytes/vector, `binary` = 48 bytes/vector), `1 GB = 1e9 bytes`, and compares against SPEC Section 6 hot-path p50 targets (`10k <= 0.05 ms`, `100k <= 0.20 ms`, `1M <= 0.50 ms`).

| Corpus | Format | Bytes Scanned | Memory Tier (total) | Est. 1T Scan (ms) | Est. 4T Scan (ms) | SPEC Target (ms) | 1T vs Target | 4T vs Target |
| ---: | :--- | ---: | :--- | ---: | ---: | ---: | :--- | :--- |
| 10k | `int8` | 3,840,000 | L3 (4 MiB point) | 0.1361 | 0.1638 | 0.05 | **misses** | **misses** |
| 10k | `binary` | 480,000 | L2/L3 (128 KiB 1T / 1 MiB 4T) | 0.0109 | 0.0049 | 0.05 | **meets** | **meets** |
| 100k | `int8` | 38,400,000 | DRAM (32 MiB point) | 2.7547 | 2.0307 | 0.20 | **misses** | **misses** |
| 100k | `binary` | 4,800,000 | L3 (4 MiB point) | 0.1702 | 0.2047 | 0.20 | **meets** | **misses** |
| 1M | `int8` | 384,000,000 | DRAM (512 MiB point) | 28.1319 | 20.3606 | 0.50 | **misses** | **misses** |
| 1M | `binary` | 48,000,000 | DRAM (32 MiB point) | 3.4433 | 2.5383 | 0.50 | **misses** | **misses** |

This confirms SPEC Section 2.1: at 1M chunks, brute-force `int8` (~20.4 ms at 4T) and even brute-force `binary` (~2.54 ms at 4T) miss the `0.50 ms` target, so pruned search (IVF, graph, or binary prefilter + rescore) is mandatory.

---

## Notes

1. **Cache-to-DRAM bandwidth cliff:** Single-thread `read_bw` drops from ~53–69 GB/s (L1d) to ~39–44 GB/s (L2) to ~28–30 GB/s (L3) and floors at ~13.3–15.6 GB/s in DRAM; multi-thread DRAM `read_bw` saturates dual-channel LPDDR/DDR4 at ~18.8–19.0 GB/s (4T and 8T are identical). Pointer-chasing latency jumps from `15.6 ns` at 4 MiB (L3) to `89.9 ns` at 8 MiB (DRAM) and reaches `145.6 ns` at 1 GiB (TLB pressure).
2. **`gcc` vs `clang` agreement (>= 32 MiB):**
   - At `32 MiB` and `128 MiB`, `gcc` and `clang` `read_bw` agree within **0.2% – 14.5%** (inside the 15% threshold).
   - At `512 MiB` (4T: `18.86` vs `13.58` GB/s, **28.0%**; 8T: `18.84` vs `11.59` GB/s, **38.5%**) and `1 GiB` (4T: `18.84` vs `11.56` GB/s, **38.7%**), `clang` measured lower than `gcc`. Because `membw-clang` ran immediately after ~5.5 minutes of sustained `membw-gcc` load on a `powersave` laptop starting at `73.0°C` (`throttled=true`), the CPU thermally throttled during the multi-threaded large-buffer `clang` pass. In the `--quick` run (`hw-20261201T115239Z.json`), where total run time was 55s, `gcc` and `clang` DRAM `read_bw` at 128 MiB agreed within **6.3% (1T)**, **9.6% (4T)**, and **3.3% (8T)**.
3. **8-thread 1 GiB `read_bw` and `copy_bw` skipped:** Per the 4 GiB total allocation cap, `8 × 1 GiB = 8 GiB` (and `4 × 2 × 1 GiB = 8 GiB` for `copy_bw`) are emitted with `"skipped": true`.
