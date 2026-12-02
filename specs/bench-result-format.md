# KeyRAG-Bench Result Format & Metrics (`kr-result/1`)

Status: Accepted (Phase 0 Brief 004).

## 1. Run Directory Layout

Each run creates `bench/results/<run_id>/`, where `<run_id>` is `<UTC timestamp>-<random hex>` (e.g. `20261202T061500Z-a1b2c3`), containing:
- `result.json` — canonical run summary and metrics (`kr-result/1`)
- `run.trec` — final timed pass rankings
- `latencies.u64le` — raw per-query nanosecond latencies (`timed_passes * queries` uint64 LE)
- `adapter.log` — captured `stderr` of the adapter subprocess
- `hw-manifest.json` — hardware manifest captured via `scripts/hwcapture.py`

## 2. `result.json` Schema (`kr-result/1`)

Required top-level fields:
- `schema`: `"kr-result/1"`
- `run_id`: string
- `started_utc`: ISO-8601 UTC string
- `finished_utc`: ISO-8601 UTC string
- `status`: `"ok"` or `"error"`
- `error`: `null` or error message string
- `harness`: `{"version": str, "git_commit": str|null, "command_line": [str, ...], "seed": int}`
- `system`: `{"name": str, "version": str|null, "mode": "in_process"|"service", "test_only": bool, "notes": str, "config": {...}}`
- `dataset`: `{"name": str, "version": str, "sha256": {"corpus.jsonl": str, "queries.jsonl": str, "qrels.tsv": str}}`
- `protocol`: `{"k": int, "warmup_passes": int, "timed_passes": int}`
- `hardware`: `{"profile": str, "bench_ready": bool, "manifest_file": str, "turbo_enabled": bool|null, "governor": str|null}`
- `build`: `{"seconds": float|null, "index_bytes": int|null, "peak_rss_kib": int|null}`
- `metrics`:
  - `quality`:
    - `ndcg@10`: float
    - `ndcg@100`: float
    - `recall@10`: float
    - `recall@100`: float
    - `mrr@10`: float
    - `precision@10`: float
    - `queries_scored`: int
    - `queries_without_relevant`: int
  - `latency`:
    - `n`: int
    - `min_ns`: int
    - `mean_ns`: float
    - `stdev_ns`: float
    - `p50_ns`: int
    - `p95_ns`: int
    - `p99_ns`: int
    - `max_ns`: int
  - `rank_stable`: bool
- `files`: `{ "<filename>": {"sha256": str, "bytes": int}, ... }` for `run.trec`, `latencies.u64le`, `adapter.log`, `hw-manifest.json` when present.

On error (`status: "error"`), `metrics`, `build`, or `files` fields may contain zeroed/null placeholders, but all top-level keys remain present and `result.json` must still validate.

## 3. Metric Definitions

All rank positions $i$ start at $1$. Query IDs present in `qrels` with at least one relevant document ($\text{score} > 0$) are included in quality averages; queries with no relevant document are excluded from all quality averages and counted in `queries_without_relevant`. Query IDs missing from `run.trec` score `0.0` on all metrics.

- **$\text{nDCG}@k$** (linear gain):
  $$\text{DCG}@k = \sum_{i=1}^{\min(k, |R|)} \frac{\text{rel}_i}{\log_2(i + 1)}$$
  where $\text{rel}_i$ is the qrels score of the document at rank $i$ ($0$ if not in qrels).
  $\text{IDCG}@k$ is computed identically over the ideal ordering of all positive qrels scores for that query sorted descending, truncated at $k$.
  $$\text{nDCG}@k = \frac{\text{DCG}@k}{\text{IDCG}@k}$$

- **$\text{Recall}@k$**:
  $$\text{Recall}@k = \frac{|\{\text{docs in top } k \text{ with } \text{rel} > 0\}|}{|\{\text{all docs in qrels with } \text{rel} > 0\}|}$$

- **$\text{MRR}@k$**:
  $$\text{MRR}@k = \begin{cases} \frac{1}{r_1} & \text{if first relevant doc appears at rank } r_1 \le k \\ 0 & \text{otherwise} \end{cases}$$

- **$\text{Precision}@k$**:
  $$\text{Precision}@k = \frac{|\{\text{docs in top } k \text{ with } \text{rel} > 0\}|}{k}$$

- **Latency Percentiles (Nearest-Rank):**
  Given $n > 0$ sorted latencies $L_1 \le L_2 \le \dots \le L_n$ (1-indexed):
  $$\text{rank}(p) = \left\lceil \frac{p}{100} \cdot n \right\rceil, \quad p \in \{50, 95, 99\}$$
  Sample standard deviation uses $n - 1$ denominator when $n > 1$ (and $0.0$ when $n \le 1$).
