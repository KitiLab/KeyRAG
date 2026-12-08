# KR-HW-1 Hardware Measurements

> **Environment note:** These measurements were captured on the historical Fedora Linux `KR-HW-1` environment. Local macOS `x86_64` development is documented in [MACOS.md](MACOS.md); macOS timings are development references only.

- **Captured (UTC):** `2026-12-01T13:23:28Z`
- **Source result file:** `bench/results/hw-20261201T132327Z.json` (gitignored, reproduced via `./scripts/bench-hw.sh`)
- **Profile:** `KR-HW-1` — `Intel(R) Core(TM) i5-10210U CPU @ 1.60GHz` (4 physical cores / 8 threads, `avx2`, `fma`, `bmi2`, no `avx512f`)
- **Measured caches:** L1d `32 KiB`/core, L1i `32 KiB`/core, L2 `256 KiB`/core, L3 `6144 KiB` (`6 MiB`) shared, `64 B` cache line
- **Compilers:**
  - `gcc`: `gcc (GCC) 16.2.1 20261029 (Red Hat 16.2.1-3)` (`isa: avx2`, `hugepages: off`)
  - `clang`: `clang version 23.1.5 (Fedora 23.1.5-2.fc45)` (`isa: avx2`, `hugepages: off`)

> The previous Brief 002 run (`hw-20261201T115340Z.json`) was invalid because of thermal throttling.

---

## Run Quality

- **Bench-ready:** `true` (`ac_online=true`, `governor=performance` on all 8 CPUs, `load avg1 < 1.0`, `pkg_temp_c < 62.0°C`)
- **Power profile:** `None` (`powerprofilesctl` not installed; `scaling_governor=performance`, `turbo_enabled=false` via `intel_pstate/no_turbo=1`)
- **Starting package temperature:** `46.0°C` (`total_wait_s=25s`, `hot_points=0`, `throttled_points=0`)
- **Repeatability spread (`./scripts/bench-repeat.sh`, 3× `--quick`, 90s cooldown):**
  - `gcc` 1T `read_bw`: `4 MiB` `[17.95, 17.62, 17.84]` GB/s (**1.82%**), `128 MiB` `[10.91, 10.85, 10.92]` GB/s (**0.63%**), `512 MiB` `[10.78, 10.77, 10.77]` GB/s (**0.12%**)
  - `clang` 1T `read_bw`: `4 MiB` `[18.40, 18.01, 18.05]` GB/s (**2.16%**), `128 MiB` `[10.85, 10.78, 10.84]` GB/s (**0.64%**), `512 MiB` `[10.75, 10.75, 10.74]` GB/s (**0.13%**)
- **Verdict:** `usable as a development reference`

---

## Measured Bandwidth & Latency (`gcc 16.2.1`, median of 9 reps, clean points only)

Cache tier mapping per thread uses the measured cache sizes (`L1d = 32 KiB`, `L2 = 256 KiB`, `L3 = 6 MiB` shared):

| Working Set / Thread | Tier (1T) | `read_bw` 1T (GB/s) | `read_bw` 4T (GB/s) | `read_bw` 8T (GB/s) | `copy_bw` 1T (GB/s) | Latency 1T (ns) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 16 KiB | L1d | 35.84 | 142.84 | 154.50 | 78.17 | 2.52 |
| 32 KiB | L1d | 36.34 | 144.47 | 132.93 | 41.14 | 2.52 |
| 128 KiB | L2 | 27.45 | 113.16 | 113.24 | 33.76 | 7.57 |
| 256 KiB | L2 | 23.80 | 95.43 | 89.63 | 21.00 | 12.39 |
| 1 MiB | L3 | 18.74 | 66.87 | 41.26 | 20.89 | 28.71 |
| 4 MiB | L3 | 17.66 | 23.64 | 20.96 | 14.61 | 32.57 |
| 8 MiB | DRAM | 14.08 | 20.22 | 19.69 | 12.98 | 91.63 |
| 32 MiB | DRAM | 11.26 | 18.86 | 19.04 | 11.34 | 119.89 |
| 128 MiB | DRAM | 10.87 | 18.64 | 18.91 | 10.96 | 136.69 |
| 512 MiB | DRAM | 10.73 | — | — | 10.84 | 146.76 |

### `clang 23.1.5` Comparison (median of 9 reps, clean points only)

| Working Set / Thread | Tier (1T) | `read_bw` 1T (GB/s) | `read_bw` 4T (GB/s) | `read_bw` 8T (GB/s) | `copy_bw` 1T (GB/s) | Latency 1T (ns) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 16 KiB | L1d | 32.63 | 129.82 | 142.21 | 87.60 | 2.52 |
| 32 KiB | L1d | 33.22 | 132.18 | 135.92 | 41.98 | 2.52 |
| 128 KiB | L2 | 28.56 | 117.65 | 118.19 | 32.35 | 7.56 |
| 256 KiB | L2 | 22.99 | 94.16 | 90.78 | 20.94 | 13.60 |
| 1 MiB | L3 | 18.81 | 67.56 | 47.73 | 20.89 | 28.66 |
| 4 MiB | L3 | 17.76 | 23.73 | 20.96 | 14.65 | 32.78 |
| 8 MiB | DRAM | 14.11 | 20.23 | 19.47 | 13.05 | 92.38 |
| 32 MiB | DRAM | 11.28 | 18.85 | 19.05 | 11.37 | 120.53 |
| 128 MiB | DRAM | 10.84 | 18.68 | 18.90 | 10.95 | 137.11 |
| 512 MiB | DRAM | 10.76 | — | — | 10.94 | 146.69 |

---

## Excluded Points

None — all 132 points (`66` `gcc`, `66` `clang`) completed with `hot=false` and `throttled=false`.

---

## What Brute Force Costs

> **Note:** The table below is **computed from measured `gcc` read bandwidth**, **not** a measurement of KeyRAG. It assumes 384-dimensional vectors (`int8` = 384 bytes/vector, `binary` = 48 bytes/vector), `1 GB = 1e9 bytes`, and compares against SPEC Section 6 hot-path p50 targets (`10k <= 0.05 ms`, `100k <= 0.20 ms`, `1M <= 0.50 ms`).

| Corpus | Format | Bytes Scanned | Memory Tier (total) | Est. 1T Scan (ms) | Est. 4T Scan (ms) | SPEC Target (ms) | 1T vs Target | 4T vs Target |
| ---: | :--- | ---: | :--- | ---: | ---: | ---: | :--- | :--- |
| 10k | `int8` | 3,840,000 | L3 (4 MiB point) | 0.2174 | 0.1625 | 0.05 | **misses** | **misses** |
| 10k | `binary` | 480,000 | L2/L3 (128 KiB 1T / 1 MiB 4T) | 0.0175 | 0.0072 | 0.05 | **meets** | **meets** |
| 100k | `int8` | 38,400,000 | DRAM (32 MiB point) | 3.4091 | 2.0364 | 0.20 | **misses** | **misses** |
| 100k | `binary` | 4,800,000 | L3 (4 MiB point) | 0.2717 | 0.2031 | 0.20 | **misses** | **misses** |
| 1M | `int8` | 384,000,000 | DRAM (512 MiB 1T / 128 MiB 4T) | 35.7812 | 20.6011 | 0.50 | **misses** | **misses** |
| 1M | `binary` | 48,000,000 | DRAM (32 MiB point) | 4.2614 | 2.5455 | 0.50 | **misses** | **misses** |

---

## Notes

1. **`gcc` vs `clang` agreement:** At `32 MiB`, `128 MiB`, and `512 MiB`, single-thread `read_bw` differs by **0.11%**, **0.25%**, and **0.24%** respectively (well within the 10% threshold).
2. **Turbo off (`no_turbo=1`) effect:** With turbo disabled, CPU frequency stays near base (`~1.6 GHz`), eliminating thermal throttling (`0` throttled points). Multi-thread DRAM bandwidth still saturates the memory controller at `18.6–19.0 GB/s`, while single-thread L1/L2/L3 and 1T DRAM (`10.7–11.3 GB/s`) scale with the lower core clock.
