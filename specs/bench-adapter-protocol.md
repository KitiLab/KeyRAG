# KeyRAG-Bench Adapter Protocol (`kr-adapter/1`)

Status: Accepted (Phase 0 Brief 004).

## 1. Transport & Framing

- A system under test is an executable (the **adapter**) launched by the harness as a subprocess in its own process group.
- Control messages are **single-line UTF-8 JSON objects** written to the adapter's `stdin`.
- Each control message receives **exactly one single-line UTF-8 JSON response** on `stdout`.
- `stdout` carries **only** protocol responses. Any diagnostic or logging output from the adapter must go to `stderr`, which the harness captures to `adapter.log`.
- Unknown JSON fields in requests or responses must be ignored (forward compatibility).
- Adapters must **not** read from `stdin` outside the protocol loop.
- **Latency ownership:** The harness never times queries itself. Each adapter measures its own per-query latency around the single search call using a monotonic clock (`time.perf_counter_ns()` in Python, `std::time::Instant` in Rust, `CLOCK_MONOTONIC` in C). GC pauses and runtime overhead of the adapter's language are part of that system's measured latency; the adapter's language is recorded in `notes`.

## 2. Response Envelope & Timeouts

- Success: `{"ok": true, ...}`
- Failure: `{"ok": false, "error": "text"}`
- Default per-command timeouts (enforced by the harness):
  - `hello`: `10 s`
  - `load_corpus`: `600 s`
  - `build`: `3600 s`
  - `query_batch`: `3600 s`
  - `shutdown`: `10 s`
- On timeout, crash, non-JSON `stdout`, or protocol violation, the harness kills the adapter's process group and records a result with `status: "error"`.

## 3. Commands

### `hello`
Request:
```json
{"cmd": "hello", "protocol": "kr-adapter/1"}
```
Response:
```json
{
  "ok": true,
  "name": "dummy-bm25",
  "version": "0.1.0",
  "mode": "in_process",
  "test_only": true,
  "notes": "Python 3 stdlib; pure-Python BM25"
}
```
- `mode`: `"in_process"` or `"service"`.
- `test_only`: `true` for synthetic/dummy systems, `false` for real baselines and KeyRAG.

### `load_corpus`
Request:
```json
{"cmd": "load_corpus", "path": "/abs/or/rel/corpus.jsonl"}
```
Response:
```json
{"ok": true, "docs": 200, "seconds": 0.012}
```

### `build`
Request:
```json
{"cmd": "build", "config": {}}
```
Response:
```json
{"ok": true, "seconds": 0.045, "index_bytes": 12345}
```
- `index_bytes` may be `null` if not applicable.

### `query_batch`
Request:
```json
{
  "cmd": "query_batch",
  "queries_path": "/abs/or/rel/queries.jsonl",
  "k": 100,
  "warmup_passes": 1,
  "timed_passes": 3,
  "out_dir": "/abs/or/rel/run_dir"
}
```
Behavior:
1. Run `warmup_passes` full passes over all queries **in file order**; discard warm-up results and timings.
2. Run `timed_passes` full passes over all queries **in file order**, timing each single search call with a monotonic clock.
3. Write two files into `out_dir`:
   - `run.trec`: rankings from the **final timed pass** in TREC format (`qid Q0 docid rank score runname`), ranks starting at `1`, up to `k` lines per query.
   - `latencies.u64le`: little-endian unsigned 64-bit integer nanoseconds (`<Q`), containing `timed_passes * N_queries` values ordered pass by pass, then by query file order.
Response:
```json
{"ok": true, "queries": 20, "passes": 3, "rank_stable": true}
```
- `rank_stable`: `false` if rankings differed between any two timed passes, `true` otherwise.

### `shutdown`
Request:
```json
{"cmd": "shutdown"}
```
Response:
```json
{"ok": true}
```
After sending the response, the adapter exits with code `0`.

## 4. System Registry (`bench/baselines/<name>/adapter.json`)

Each registered system lives under `bench/baselines/<name>/` and provides `adapter.json`:
```json
{
  "name": "dummy-bm25",
  "command": ["python3", "adapter.py"],
  "mode": "in_process",
  "test_only": true,
  "description": "Pure-Python BM25 (k1=1.2, b=0.75)",
  "default_config": {}
}
```
`command` argv[0] / script paths are resolved relative to `bench/baselines/<name>/`.

## 5. Dataset Format (`bench/datasets/<name>/`)

Each dataset directory contains:
- `corpus.jsonl`: one JSON object per line `{"_id": "...", "title": "...", "text": "..."}`.
- `queries.jsonl`: one JSON object per line `{"_id": "...", "text": "..."}`.
- `qrels.tsv`: BEIR-style tab-separated file with header `query-id\tcorpus-id\tscore`.
- `dataset.json`:
```json
{
  "name": "toy",
  "version": "1",
  "license": "CC0-1.0",
  "description": "...",
  "docs": 200,
  "queries": 20,
  "sha256": {
    "corpus.jsonl": "...",
    "queries.jsonl": "...",
    "qrels.tsv": "..."
  }
}
```
The harness verifies document count, query count, and all three SHA-256 digests before every run.
