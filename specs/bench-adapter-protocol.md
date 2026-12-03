# KeyRAG-Bench Adapter Protocol (`kr-adapter/1`)

Status: Accepted (Phase 0 Brief 004 / 004b).

## Trust Model & Filesystem Boundary

Adapters are **trusted local code** executed inside the developer or CI environment. The harness protects against **accidents, protocol drift, silent data corruption, and sloppy implementations** (bad JSON, extra stdout lines, wrong ranks, stale processes, accidental dataset writes), **not** against a deliberately malicious adapter.

- **Filesystem trust boundary:** The harness does **not** sandbox adapters; an adapter can read any file the OS user can, including `bench/datasets/*/qrels.tsv`. Adapters MUST NOT read `bench/datasets/` directly. Results from systems that read ground truth are invalid by convention, and only `test_only: true` + `needs_ground_truth: true` adapters (such as `dummy-oracle`) are allowed to receive `ground_truth_path`.

## 1. Response Correlation & Command Sequence

- Every control message sent on `stdin` is a single-line UTF-8 JSON object carrying an integer `"id"` starting at `1` and increasing by `1` for each command.
- **Command sequence:** The harness sends **exactly** `hello`, `load_corpus`, `build`, `query_batch`, `shutdown` — each once, in that exact order.
- Every response on `stdout` MUST be a single-line UTF-8 JSON object echoing the exact same `"id"` integer.
- Exactly **one** response line is permitted per command. Missing `"id"`, mismatched `"id"`, extra lines, or non-JSON lines on `stdout` are fatal protocol errors.
- An `{"ok": false, "id": N, "error": "..."}` response ends the run immediately with `status: "error"`; the harness then sends `SIGTERM` to the adapter and its descendants.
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
- On `shutdown`, timeout, or error, the harness collects **all** descendants of the adapter via the `/proc` `ppid` chain (as well as the process group), sends `SIGTERM`, waits up to `5` seconds, and then sends `SIGKILL`.
- After every run, the harness verifies that no descendant or process-group member survives; any surviving process turns the run into `status: "error"` (`"adapter left processes running"`).
- A non-zero exit code after `shutdown`, or failing to exit within `10` seconds of the `shutdown` response, is an error.
- Pipe reads use a selector with a deadline (`select`/`selectors`) rather than blocking until pipe EOF, and the harness closes its pipe ends after killing the process tree.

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
- Required response fields: `ok` (`true`), `id` (`N`), `docs` (integer), `seconds` (finite number `>= 0`). Non-finite (`NaN`, `Infinity`, `-Infinity`) or negative values in `seconds` are fatal protocol errors (`status: "error"`).
- `docs` MUST equal the exact number of documents in `corpus.jsonl`; mismatch is an error.

## 7. `build` Command

- Request: `{"id": N, "cmd": "build", "seed": <int>, "scratch_dir": "<abs writable dir>", "config": {...}}`
- The adapter may write persistent index files **only** under `scratch_dir`.
- Required response fields: `ok` (`true`), `id` (`N`), `seconds` (finite number `>= 0`), `index_bytes` (`int >= 0` or `null`). Non-finite (`NaN`, `Infinity`, `-Infinity`) or negative values in `seconds`, `index_bytes`, or any `build.*` field are fatal protocol errors (`status: "error"`).
- `index_bytes` is the total bytes of persistent index files written under `scratch_dir`, or the adapter's own estimate of its in-memory index size if it writes none, or `null` if unknown; the adapter states which in `notes`.
- The objective memory metric is `peak_rss_kib`, measured externally by the harness.

## 8. `query_batch` Preconditions & `shutdown`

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
Required response fields: `ok` (`true`), `id` (`N`), `queries` (int matching `queries.jsonl` count), `passes` (int matching `timed_passes`), `rank_stable` (bool).

`shutdown`:
- Request: `{"id": N, "cmd": "shutdown"}`
- Required response fields: `ok` (`true`), `id` (`N`). Then the adapter exits `0`.

## 9. Timing Boundary

- The monotonic timer starts **immediately before** the call that submits the query **TEXT** to the system and stops when the final ranked list (at most `k` document IDs with scores) is available in the adapter's memory.
- Everything the system does for a query (tokenization, embedding, candidate search, fusion, reranking) is **inside** the timer.
- Reading queries from `queries.jsonl` and writing `run.trec` / `latencies.u64le` to disk are **outside** the timer.
- Runtime overheads of the adapter's language (garbage collection, interpreter) are part of that system's measured latency.
- A measured latency of `0 ns`, or any non-finite or negative latency, is **invalid** and treated as a protocol error (`status: "error"`).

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

`rank_stable` is `true` if and only if, for **every** query, the ordered list of `docid`s is identical across **every** timed pass (scores may differ in trailing digits). `rank_stable` is reported by the adapter and is **not** verified by the harness.

## 12. Output Files Synchronization & Lifecycle

- The harness creates an empty `out_dir` (or clean output location) before sending `query_batch`, and removes partial `run.trec` / `latencies.u64le` outputs on failure.
- Both `run.trec` and `latencies.u64le` MUST be completely written and flushed **before** the `query_batch` JSON response is written to `stdout`.
- `latencies.u64le` MUST be exact length `timed_passes * N_queries * 8` bytes (little-endian `uint64` nanoseconds, ordered pass-by-pass then query file order). Any other byte length or any `0` value is a protocol error.

## 13. Dataset Record Schemas, Constraints & Staging

Record schemas (UTF-8, LF line endings, one JSON object per non-empty line, any valid JSON whitespace permitted; blank lines ignored):
- `corpus.jsonl`: `{"_id": "<str>", "title": "<str, may be empty>", "text": "<str>"}`
- `queries.jsonl`: `{"_id": "<str>", "text": "<str>"}`

Validated by the harness **before** any adapter process is spawned (violation = dataset error, exit code `2`, no adapter started):
- `corpus.jsonl` and `queries.jsonl` IDs (`_id`) must be unique within each file and contain no whitespace.
- All dataset files (`corpus.jsonl`, `queries.jsonl`, `qrels.tsv`, `dataset.json`) must be valid UTF-8.
- `qrels.tsv` first line MUST be **exact** literal `"query-id\tcorpus-id\tscore"`; blank lines are ignored; all remaining lines must have `3` tab-separated columns with integer `score >= 0`. Anything else is a dataset error (`exit 2`).
- Every `qrels.tsv` `query-id` MUST exist in `queries.jsonl`.
- Every `qrels.tsv` `corpus-id` MUST exist in `corpus.jsonl`.
- No duplicate `(query-id, corpus-id)` pair in `qrels.tsv`.
- SHA-256 digests and `docs`/`queries` counts must match `dataset.json`.
- **Per-run staging:** Before launching the adapter, the harness copies (`shutil.copyfile`, never hard links) `corpus.jsonl` and `queries.jsonl` into `bench/results/<run_id>/data/` and applies `chmod 0444` to the copies only. `qrels.tsv` is never staged and never passed to normal adapters. Only when `adapter.json` has `needs_ground_truth: true` and `test_only: true` does the harness pass `"ground_truth_path"` (a private copy under `.ground_truth/`) in `build.config` and record `system.ground_truth_exposed: true`.
- After `shutdown` (and on error paths in `finally`), the harness re-verifies the SHA-256 of both the staged files and the original dataset files; any change produces `status: "error"` (`"dataset modified during run"`).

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
