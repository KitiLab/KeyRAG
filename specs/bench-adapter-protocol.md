# KeyRAG-Bench Adapter Protocol (`kr-adapter/1`)

Status: Accepted (Phase 0 Brief 004 / 004b).

## Trust Model

Adapters are **trusted local code** executed inside the developer or CI environment. The harness protects against **accidents, protocol drift, silent data corruption, and sloppy implementations** (bad JSON, extra stdout lines, wrong ranks, stale processes, accidental dataset writes), **not** against a deliberately malicious adapter attempting OS-level sandbox escapes.

## 1. Response Correlation

- Every control message sent on `stdin` is a single-line UTF-8 JSON object carrying an integer `"id"` starting at `1` and increasing by `1` for each command.
- Every response on `stdout` MUST be a single-line UTF-8 JSON object echoing the exact same `"id"` integer.
- Exactly **one** response line is permitted per command. Missing `"id"`, mismatched `"id"`, extra lines, or non-JSON lines on `stdout` are fatal protocol errors.
- Any diagnostic or logging output from the adapter MUST go to `stderr`, which the harness captures to `adapter.log`.
- Unknown fields in requests or responses are ignored unless otherwise specified. Adapters MUST NOT read `stdin` outside the protocol loop.

## 2. `hello` Command & Identity Verification

Harness sends:
```json
{"id": 1, "cmd": "hello", "protocol": "kr-adapter/1"}
```
Adapter responds with required fields:
- `ok`: `true` (or `false` with `"error": "..."`)
- `id`: integer matching request `id`
- `protocol`: string, MUST equal `"kr-adapter/1"`
- `name`: non-empty string, MUST match `adapter.json` `"name"`
- `version`: string
- `mode`: `"in_process"` or `"service"`, MUST match `adapter.json` `"mode"`
- `test_only`: boolean
- `language`: non-empty string (e.g. `"Python 3 stdlib"`, `"Rust"`, `"C11"`)
- `notes`: string (may be empty `""`)

Any missing field, wrong type, or `name`/`mode` mismatch against `adapter.json` is an error.

## 3. Service Mode

- A `"service"` mode adapter is **still a local subprocess** speaking `kr-adapter/1` over `stdin`/`stdout`.
- In service mode, the adapter itself manages or connects to the local service (over loopback network or Unix socket). The harness **never** contacts the service directly.
- The `hello` response in `"service"` mode MUST additionally include `"endpoint"` (non-empty string, e.g. `"http://127.0.0.1:8080"`).
- Measured query latencies in `"service"` mode MUST include the full local network/socket round-trip time.

## 4. Process Cleanup

- The harness spawns the adapter in its own session and process group (`start_new_session=True`).
- Adapters MUST NOT create processes outside that process group (no `setsid`, no daemonizing).
- On `shutdown`, timeout, or error, the harness sends `SIGTERM` to the process group, waits up to `5` seconds, and then sends `SIGKILL` to the process group.
- After every run, the harness verifies that no process belonging to the adapter's process group survives; any surviving process turns the run into `status: "error"`.
- A non-zero exit code after `shutdown`, or failing to exit within `10` seconds of the `shutdown` response, is an error.

## 5. Timeouts

- Default per-command timeouts:
  - `hello`: `10 s`
  - `load_corpus`: `600 s`
  - `build`: `3600 s`
  - `query_batch`: `3600 s`
  - `shutdown`: `10 s`
- Overridable via repeatable CLI flag `--timeout CMD=SECONDS` (e.g. `--timeout build=5`).
- On timeout, the harness kills the process group, discards partial output, and records `status: "error"` naming the timed-out phase.

## 6. Paths & `load_corpus`

- The harness always sends **absolute paths** to the adapter.
- Request: `{"id": N, "cmd": "load_corpus", "path": "<abs/staged/corpus.jsonl>"}`
- Response: `{"ok": true, "id": N, "docs": <int>, "seconds": <number>}`
- `docs` MUST equal the exact number of documents in `corpus.jsonl`; mismatch is an error.

## 7. `build` Command

- Request: `{"id": N, "cmd": "build", "seed": <int>, "scratch_dir": "<abs writable dir>", "config": {...}}`
- The adapter may write persistent index files **only** under `scratch_dir`.
- Response: `{"ok": true, "id": N, "seconds": <number>, "index_bytes": <int|null>}`
- `index_bytes` is the total bytes of persistent index files written under `scratch_dir`, or the adapter's own estimate of its in-memory index size if it writes none, or `null` if unknown; the adapter states which in `notes`.
- The objective memory metric is `peak_rss_kib`, measured externally by the harness.

## 8. `query_batch` Preconditions

Before sending `query_batch`, the harness validates:
- `k >= 1`
- `timed_passes >= 1`
- `warmup_passes >= 0`
`k` greater than the corpus size is allowed (the adapter returns up to `|corpus|` results).

Request:
```json
{
  "id": N,
  "cmd": "query_batch",
  "queries_path": "<abs/staged/queries.jsonl>",
  "k": 100,
  "warmup_passes": 1,
  "timed_passes": 3,
  "out_dir": "<abs/run_dir>"
}
```
Response: `{"ok": true, "id": N, "queries": <int>, "passes": <int>, "rank_stable": <bool>}`. `queries` must match `queries.jsonl` count and `passes` must match `timed_passes`.

## 9. Timing Boundary

- The monotonic timer starts **immediately before** the call that submits the query **TEXT** to the system and stops when the final ranked list (at most `k` document IDs with scores) is available in the adapter's memory.
- Everything the system does for a query (tokenization, embedding, candidate search, fusion, reranking) is **inside** the timer.
- Reading queries from `queries.jsonl` and writing `run.trec` / `latencies.u64le` to disk are **outside** the timer.
- Runtime overheads of the adapter's language (garbage collection, interpreter) are part of that system's measured latency.
- A measured latency of `0 ns` is **invalid** and treated as a protocol error.

## 10. `run.trec` Rules

Every violation of the rules below is a fatal protocol error:
- Exactly `6` fields per non-empty line, separated by a single ASCII space or a tab (`qid Q0 docid rank score runname`).
- Field 2 MUST be the literal `"Q0"`.
- `qid` MUST exist in `queries.jsonl`.
- `docid` MUST exist in `corpus.jsonl`.
- `rank` MUST be an integer starting at `1` and contiguous (`1, 2, ..., m`) per query.
- At most `k` lines per query.
- No duplicate `docid` within the same query.
- `score` MUST be a finite floating-point number and non-increasing with rank (`score[r] >= score[r+1]`).
- All lines for a given `qid` MUST appear in a single contiguous block.
- A query with `0` lines in `run.trec` is allowed, scores `0.0` on all metrics, and increments `queries_without_results`.

## 11. `rank_stable` Definition

`rank_stable` is `true` if and only if, for **every** query, the ordered list of `docid`s is identical across **every** timed pass (scores may differ in trailing digits).

## 12. Output Files Synchronization

- Both `run.trec` and `latencies.u64le` MUST be completely written and flushed **before** the `query_batch` JSON response is written to `stdout`.
- `latencies.u64le` MUST be exact length `timed_passes * N_queries * 8` bytes (little-endian `uint64` nanoseconds, ordered pass-by-pass then query file order). Any other byte length or any `0` value is a protocol error.

## 13. Dataset Constraints & Staging

Validated by the harness **before** any adapter process is spawned (violation = dataset error, exit code `2`, no adapter started):
- `corpus.jsonl` and `queries.jsonl` IDs (`_id`) must be unique within each file and contain no whitespace.
- All dataset files (`corpus.jsonl`, `queries.jsonl`, `qrels.tsv`, `dataset.json`) must be valid UTF-8.
- `qrels.tsv` must have a header line and `3` tab-separated columns (`query-id`, `corpus-id`, `score`) with integer `score >= 0`.
- Every `qrels.tsv` `query-id` MUST exist in `queries.jsonl`.
- Every `qrels.tsv` `corpus-id` MUST exist in `corpus.jsonl`.
- No duplicate `(query-id, corpus-id)` pair in `qrels.tsv`.
- SHA-256 digests and `docs`/`queries` counts must match `dataset.json`.
- **Per-run staging:** Before launching the adapter, the harness stages `bench/results/<run_id>/data/` containing **only** `corpus.jsonl` and `queries.jsonl` (hard-linked when on the same filesystem, otherwise copied), with permissions `0444` (read-only). `qrels.tsv` is never staged and never passed to normal adapters. Only when `adapter.json` has `needs_ground_truth: true` and `test_only: true` does the harness pass `"ground_truth_path"` (a private copy of `qrels.tsv`) in `build.config` and record `system.ground_truth_exposed: true`.
- After `shutdown`, the harness re-verifies the SHA-256 of both the staged files and the original dataset files; any change produces `status: "error"` (`"dataset modified during run"`).

## 14. Scoring Set

Quality metrics (`nDCG@10`, `nDCG@100`, `Recall@10`, `Recall@100`, `MRR@10`, `Precision@10`) are **macro averages** over queries in `queries.jsonl` that have at least one `qrels.tsv` row with `score > 0`. Queries without such a row are excluded from all quality averages and counted in `queries_without_relevant`.

## 15. Registry Schema (`bench/baselines/<name>/adapter.json`)

Strict schema (unknown keys are an error):
- `name`: string, MUST equal the directory name `<name>`
- `command`: list of non-empty strings (argv relative to `bench/baselines/<name>/`)
- `mode`: `"in_process"` or `"service"`
- `test_only`: boolean
- `needs_ground_truth`: optional boolean (default `false`; may be `true` **only** if `test_only` is `true`)
- `description`: string
- `default_config`: JSON object
- `env`: optional JSON object mapping string keys to string values

The result records the SHA-256 of `adapter.json` and the repository `git_commit`.
