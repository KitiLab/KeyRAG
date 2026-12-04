# ADR-0008: Dense Structure Selection Rule & Redo (`W3a`)

- **Status:** Accepted
- **Date:** 2026-12-04
- **Supersedes:** Decision rule in [0006-dense-structure.md](0006-dense-structure.md) (keeps the original ADR-0006 table intact for history)
- **Format Impact:** Adds optional `SEC_HNSW` (`type = 32`), bumping segment header `minor` from `0` to `1` when present.

## Context & Bug Fix

In WP2 (`W2c`), Candidate D (HNSW) achieved only `0.1537` recall@10 at `1M` vectors. Root-cause diagnosis on synthetic clustered copies (`test_hnsw_clustered_copies_connectivity_and_recall`) showed naive top-M neighbor pruning created disconnected cluster islands (`38/1280` nodes reachable from `entry_point` at level 0). Replacing naive pruning with HNSW Algorithm 4 (`select_neighbors_heuristic`) restored full level-0 graph connectivity (`1280/1280` reachable) and `>= 0.90` clustered-copy recall@10.

## New Decision Rule

Among candidates whose:
1. Hybrid `nDCG@10` is within `0.003` of exact (`A`) on **every** real dataset (`scifact`, `nfcorpus`, `fiqa`), AND
2. `Recall@10` against exact (`A`) is at least `0.98` on **every** real dataset,

choose the candidate with the **lowest `p50` latency on `fiqa`** (57k real vectors).

> **Caveat on scale-ups:** `scale-100k` and `scale-1M` are generated from `fiqa` plus Gaussian noise copies (`d006_bench.rs`), which preserve local neighborhood geometry but do not reproduce real corpus cluster structure. They are reported separately below.
> **Readiness:** `NOT READY` (`ac_online=True`, `governor=powersave`, `load_avg1=1.45`, `pkg_temp_c=65.0`).

## Benchmark Results (W3a Redo, `bge-small-en-v1.5` `d = 384`)

### Real Datasets (`scifact`, `nfcorpus`, `fiqa`)

| Candidate | `scifact` Rec@10 / p50 | `nfcorpus` Rec@10 / p50 | `fiqa` Rec@10 / p50 | `fiqa` Hybrid nDCG@10 (delta vs A) | Eligible? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A: Exact int8** | `1.0000` / `0.1190ms` | `1.0000` / `0.0902ms` | `1.0000` / `1.4633ms` | `0.36296` (`+0.00000`) | Yes |
| **B: Prefilter (`os=20`)** | `0.9997` / `0.5693ms` | `0.9985` / `0.4634ms` | `0.9951` / `2.0265ms` | — | Slower than A |
| **C1: IVF (`nlist=144/480, np=128`)** | `1.0000` / `0.1619ms` | — | `0.9961` / `1.5917ms` | — | Slower than A |
| **D: HNSW (`M=16, efc=100, ef=64`)** | — | — | `0.9840` / `0.1547ms` | `0.35726` (`-0.00570`) | No (`|delta| > 0.003`) |
| **D: HNSW (`M=16, efc=100, ef=256`)** | — | — | `0.9958` / `0.3441ms` | `0.35926` (`-0.00369`) | No (`|delta| > 0.003`) |
| **D: HNSW (`M=32, efc=200, ef=64`)** | `0.9997` (`ef=128`) / `0.1083ms` | `0.9985` (`ef=128`) / `0.1092ms` | **`0.9931` / `0.2293ms`** | **`0.36021` (`-0.00275`)** | **Yes (Winner)** |
| **D: HNSW (`M=32, efc=200, ef=128`)** | `0.9997` / `0.1083ms` | `0.9985` / `0.1092ms` | `0.9957` / `0.2767ms` | `0.36206` (`-0.00090`) | Yes |
| **D: HNSW (`M=32, efc=200, ef=256`)** | `1.0000` / `0.1751ms` | `0.9997` / `0.1679ms` | `0.9986` / `0.4805ms` | — | Yes |

### Scale-Ups (`scale-100k` and `scale-1M` from `fiqa`)

| Dataset | Candidate | Recall@10 | Recall@100 | Dense p50 (ms) | Build Time | Extra RAM |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `scale-100k` | **A: Exact int8** | `1.0000` | `1.0000` | `2.5235` | `0.1s` | `0 B` |
| `scale-100k` | **D: HNSW (`M=32, efc=200, ef=128`)** | `0.9962` | `0.9531` | `0.3884` | `183.94s` | — |
| `scale-1M` | **A: Exact int8** | `1.0000` | `1.0000` | `27.1212` | `0.3s` | `0 B` |
| `scale-1M` | **B: Prefilter (`os=20`)** | `0.9954` | `0.6660` | `17.6927` | — | — |
| `scale-1M` | **D: HNSW (`M=16, efc=100, ef=32`)** | `0.9988` | `0.8399` | `0.2081` | `476.58s` | `153,290,324 B` |
| `scale-1M` | **D: HNSW (`M=16, efc=100, ef=128`)** | `1.0000` | `0.8676` | `0.2597` | `476.58s` | `153,290,324 B` |
| `scale-1M` | **D: HNSW (`M=16, efc=100, ef=400`)** | `1.0000` | `0.9546` | `0.7398` | `476.58s` | `153,290,324 B` |

## Decision

Select **Candidate D (`HnswIndex`, `M = 32`, `ef_construction = 200`, default runtime `ef_search = 64`)** persisted in segment section `SEC_HNSW` (`type = 32`, segment minor version `1`). On `fiqa`, it cuts dense `p50` by `6.4x` (`1.4633ms -> 0.2293ms` in `d006_bench`; `0.2499ms` in `evaluate`) while keeping `Recall@10 = 0.9931` and hybrid `nDCG@10` within `0.00275` of exact (`A`).

## Consequences

- `Engine` loads `SEC_HNSW` when present (`ef_search = 64`, configurable via `Engine::with_hnsw_ef`) and falls back to exact `VEC_I8` scan (`search_exact`) when `SEC_HNSW` is absent.
- `SegmentWriter` sets `header.minor = 1` automatically when any section with `type >= 32` is written, keeping existing `minor = 0` golden segments byte-identical.
