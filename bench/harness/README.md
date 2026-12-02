# KeyRAG-Bench Harness (`kr_bench`)

Python 3 standard-library-only benchmark runner implementing `kr-adapter/1` and `kr-result/1`.

## Quickstart

Run from `bench/harness` (or with `PYTHONPATH=bench/harness`):

```bash
# 1. Oracle upper-bound check (nDCG@10 = 1.0)
PYTHONPATH=bench/harness python3 -m kr_bench run --system dummy-oracle --dataset toy --allow-not-ready

# 2. Seeded random lower-bound check
PYTHONPATH=bench/harness python3 -m kr_bench run --system dummy-random --dataset toy --allow-not-ready

# 3. Pure-Python BM25 check
PYTHONPATH=bench/harness python3 -m kr_bench run --system dummy-bm25 --dataset toy --allow-not-ready
```

Inspect and compare results:

```bash
PYTHONPATH=bench/harness python3 -m kr_bench validate bench/results/<run_id>
PYTHONPATH=bench/harness python3 -m kr_bench report bench/results/<run_id_1> bench/results/<run_id_2>
```

## Adding a System

1. Create `bench/baselines/<system-name>/adapter.json` (see [specs/bench-adapter-protocol.md](../../specs/bench-adapter-protocol.md)).
2. Implement an executable speaking `kr-adapter/1` on `stdin`/`stdout` (Python adapters can subclass `kr_bench.adapter_sdk.BaseAdapter`).
3. Verify with `PYTHONPATH=bench/harness python3 -m kr_bench list-systems` and run against `toy`.
