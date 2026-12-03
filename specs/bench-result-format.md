# KeyRAG-Bench Result Format, Metrics & Report (`kr-result/1`)

Status: Accepted (Phase 0 Brief 004 / 004b).

## 1. Run Directory Layout

Each run creates `bench/results/<run_id>/`, where `<run_id>` is `<UTC timestamp>-<6-hex>` (e.g. `20261202T061500Z-a1b2c3`), containing:
- `result.json` — canonical run summary (`kr-result/1`)
- `data/corpus.jsonl`, `data/queries.jsonl` — read-only (`0444`) staged copies of dataset inputs (no `qrels.tsv`)
- `.ground_truth/qrels.tsv` — private read-only copy created **only** when `needs_ground_truth: true` and `test_only: true`
- `scratch/` — writable directory passed to `build.scratch_dir`
- `out/` — empty directory passed as `query_batch.out_dir` (partial `run.trec` / `latencies.u64le` removed on failure)
- `run.trec` — final timed pass rankings (moved/kept at run root on success)
- `latencies.u64le` — raw per-query nanosecond latencies (`timed_passes * queries` uint64 LE)
- `adapter.log` — captured `stderr` of the adapter subprocess
- `hw-manifest.json` — hardware manifest (`kr-hw-manifest/1`)

## 2. Result Format (`kr-result/1`) Field Specification

All numeric fields in `result.json` MUST be finite (written with `allow_nan=False`; `NaN`, `Infinity`, and `-Infinity` are rejected by `validate_result`). All `build.*` fields and latency fields MUST be non-negative (`>= 0`).

| Field | Type | Nullable | Notes |
| :--- | :--- | :--- | :--- |
| `schema` | string | No | Must be `"kr-result/1"` |
| `run_id` | string | No | `<YYYYMMDDTHHMMSSZ>-<6hex>` |
| `started_utc` | string | No | ISO-8601 UTC (`YYYY-MM-DDTHH:MM:SSZ`) |
| `finished_utc` | string | No | ISO-8601 UTC (`YYYY-MM-DDTHH:MM:SSZ`) |
| `status` | string | No | `"ok"` or `"error"` |
| `error` | string | Yes | `null` when `status == "ok"`, non-empty string on `"error"` |
| `harness.version` | string | No | `kr_bench.__version__` |
| `harness.git_commit` | string | Yes | Short git SHA or `null` |
| `harness.command_line` | list[str] | No | Invocation argv |
| `harness.seed` | int | No | RNG seed |
| `system.name` | string | No | Adapter name |
| `system.version` | string | Yes | From `hello`, or `null` on pre-hello error |
| `system.mode` | string | No | `"in_process"` or `"service"` |
| `system.test_only` | bool | No | From `adapter.json` |
| `system.ground_truth_exposed` | bool | No | `true` only if `ground_truth_path` was passed |
| `system.adapter_sha256` | string | No | 64-hex SHA-256 of `adapter.json` |
| `system.notes` | string | No | From `hello` |
| `system.config` | object | No | Merged build config (excluding private `ground_truth_path`) |
| `dataset.name` | string | No | Dataset name |
| `dataset.version` | string | No | Dataset version |
| `dataset.sha256` | object | No | 64-hex SHA-256 map (`corpus.jsonl`, `queries.jsonl`, `qrels.tsv`) |
| `dataset.verified_after_run` | bool | No | `true` only if post-run SHA-256 re-check passed |
| `protocol.k` | int | No | Top-k requested (`>= 1`) |
| `protocol.warmup_passes` | int | No | Warm-up passes (`>= 0`) |
| `protocol.timed_passes` | int | No | Timed passes (`>= 1`) |
| `hardware.profile` | string | No | Profile name (e.g. `"KR-HW-1"`) |
| `hardware.bench_ready` | bool | No | From hardware manifest |
| `hardware.source` | string | No | `"measured"` or `"fake"` |
| `hardware.manifest_file` | string | No | `"hw-manifest.json"` |
| `hardware.turbo_enabled` | bool | Yes | From manifest or `null` |
| `hardware.governor` | string | Yes | From manifest or `null` |
| `build.seconds` | float | Yes | Build duration or `null` |
| `build.index_bytes` | int | Yes | Index size or `null` |
| `build.adapter_vmhwm_kib` | int | Yes | Adapter `/proc/<pid>/status` `VmHWM` or `null` |
| `build.peak_rss_kib` | int | Yes | Max summed RSS (KiB) of adapter's whole descendant tree sampled every `100 ms` during `build` and `query_batch`, or `null` |
| `build.sampler_interval_ms` | int | Yes | RSS sampler interval in ms (`100`) or `null` |
| `metrics` | object | Yes | `null` when `status == "error"`; object when `status == "ok"` |
| `metrics.quality.ndcg@10` | float | No | Macro average nDCG@10 |
| `metrics.quality.ndcg@100` | float | No | Macro average nDCG@100 |
| `metrics.quality.recall@10` | float | No | Macro average Recall@10 |
| `metrics.quality.recall@100` | float | No | Macro average Recall@100 |
| `metrics.quality.mrr@10` | float | No | Macro average MRR@10 |
| `metrics.quality.precision@10` | float | No | Macro average Precision@10 |
| `metrics.quality.queries_scored` | int | No | Scored query count (`>= 0`) |
| `metrics.quality.queries_without_relevant` | int | No | Excluded queries with no `score > 0` qrel |
| `metrics.quality.queries_without_results` | int | No | Scored queries with 0 lines in `run.trec` |
| `metrics.latency` | object | No | Pooled over all `timed_passes * N_queries` samples (`n`, `min_ns`, `mean_ns`, `stdev_ns`, `p50_ns`, `p95_ns`, `p99_ns`, `max_ns`) |
| `metrics.rank_stable` | bool | No | From `query_batch` |
| `files` | object | No | Map of `{filename: {"sha256": 64-hex, "bytes": int}}`; always present (possibly partial) on error results |

## 3. Metric Definitions

All rank positions $i$ start at $1$. Quality metrics are macro averages over queries in `queries.jsonl` with at least one `qrels.tsv` row having `score > 0` (others excluded and counted in `queries_without_relevant`). Missing queries in `run.trec` score `0.0` and increment `queries_without_results`.

- **$\text{nDCG}@k$** (linear gain): $\text{DCG}@k = \sum_{i=1}^{\min(k, |R|)} \frac{\text{rel}_i}{\log_2(i + 1)}$, $\text{nDCG}@k = \text{DCG}@k / \text{IDCG}@k$.
- **$\text{Recall}@k$:** $|\{\text{docs in top } k \text{ with } \text{rel} > 0\}| / |\{\text{all docs in qrels with } \text{rel} > 0\}|$.
- **$\text{MRR}@k$:** $1 / r_1$ if first relevant doc is at rank $r_1 \le k$, else $0$.
- **$\text{Precision}@k$:** $|\{\text{docs in top } k \text{ with } \text{rel} > 0\}| / k$.
- **Latency Percentiles:** Pooled across all timed passes; nearest-rank $\text{rank}(p) = \lceil \frac{p}{100} \cdot n \rceil$ on sorted latencies.

## 4. Report Format

`kr_bench report` renders separate Markdown tables:
- One table per `system.mode` (`in_process`, `service`) — never mixed on one table.
- `test_only: true` systems are rendered in a separate table from production (`test_only: false`) systems.
- Columns: `system | dataset | ndcg@10 | recall@100 | p50 | p99 | index size | status | ready`.
- Rows with `hardware.bench_ready == false` are marked `NOT READY`; rows with `hardware.source == "fake"` are marked `FAKE HW`.
