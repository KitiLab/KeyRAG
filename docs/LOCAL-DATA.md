# Local-Only Data & Regeneration Guide

All items below are gitignored (see [.gitignore](../.gitignore)) and live only on a developer machine.

## Current Local State (macOS `x86_64` Dev Machine)

| Artifact | Path | Status | Measured Time / Notes |
| :--- | :--- | :--- | :--- |
| `scifact` dataset + cache | `bench/datasets/scifact/`, `bench/baselines/.cache/embeddings/scifact-aa8f8b060edb/` | Present | `1972.61 s` corpus + `9.45 s` query (`4` corpus / `1` query threads); `nDCG@10=0.7127` (`+0.0000` vs `0.7127`) |
| `nfcorpus` dataset + cache | `bench/datasets/nfcorpus/`, `bench/baselines/.cache/embeddings/nfcorpus-aa8f8b060edb/` | Present | `1224.00 s` corpus + `5.58 s` query (`4` corpus / `1` query threads); `nDCG@10=0.3436` (`-0.0001` vs `0.3437`) |
| Static encoder model | `models/static-bge-small-v1.krm` (`11.72 MiB`) | Present | `~135 s` (`tools/distill_static.py`, V3); `static_eval` `scifact` `nDCG@10=0.4494` (`-0.0006` vs `0.4500`) |
| Baseline Python venv | `bench/baselines/.venv/` | Present | Python `3.13.18` from `bench/baselines/requirements-macos.lock` |
| `fiqa` dataset + cache | `bench/datasets/fiqa/`, `bench/baselines/.cache/embeddings/fiqa-aa8f8b060edb/` | Not generated | Run `./scripts/regen-embeddings.sh fiqa` (or `./scripts/baselines-fiqa-bge.sh` on Linux) |
| Synthetic datasets / caches | `bench/datasets/synth-*/`, `bench/baselines/.cache/embeddings/synth-*-hash384/` | Not generated | On-demand via `gen-synth` and `scripts/dev/make-synth-cache.py` |
| Raw benchmark results | `bench/results/` | Logs only | Controlled Linux machine required for official runs (`D-009`) |

## Lockfile Difference & `onnxruntime` Version

- **Linux (`bench/baselines/requirements.lock`)**: Python `3.14`, `onnxruntime==1.32.0`.
- **macOS `x86_64` (`bench/baselines/requirements-macos.lock`)**: Python `3.13`, `onnxruntime==1.23.2` (the newest `onnxruntime` release with `macosx_13_0_x86_64` wheels that satisfies `fastembed==0.9.1`, uploaded `2025-10-27`; `fastembed==0.9.1` requires `onnxruntime>=1.24.2` on Python `3.14+`, which has no `x86_64` macOS wheel). All 29 other packages match `requirements.lock` versions with PyPI-verified sha256 hashes.
- **Important**: Embeddings regenerated on macOS used `onnxruntime==1.23.2` rather than the original Linux `onnxruntime==1.32.0`. Cosine quality matches within `0.0001` `nDCG@10` on both `scifact` and `nfcorpus`.

## Regeneration Commands & Time Estimates

| Artifact | Regeneration Command | Time Estimate (from [BASELINES.md](BASELINES.md) / Measured) |
| :--- | :--- | :--- |
| Embedding caches (`scifact`, `nfcorpus`) | `./scripts/regen-embeddings.sh scifact nfcorpus` | Measured on macOS: `~33 min` (`scifact`), `~21 min` (`nfcorpus`); Linux ref: `1425 s` / `1141 s` |
| Embedding cache (`fiqa`, 57,638 docs) | `./scripts/regen-embeddings.sh fiqa` | `~4.4 hours` on 4 cores (`3.64 docs/s` in [BASELINES.md](BASELINES.md)) |
| Static encoder (`models/static-bge-small-v1.krm`) | `bench/baselines/.venv/bin/python3 tools/distill_static.py` | `~2.3 min` (measured on macOS) |
| Synthetic datasets (`synth-10000`, `synth-100000`) | `PYTHONPATH=bench/harness python3 -m kr_bench gen-synth --docs <N> --queries 500 --seed 1234 --topics 50` | Seconds |
| `hash384` synthetic embedding cache | `python3 scripts/dev/make-synth-cache.py` | Seconds |
| Dense cache quality check | `bench/baselines/.venv/bin/python3 scripts/dev/check-dense-quality.py <dataset>` | Seconds |
