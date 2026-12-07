# Local-Only Data & Regeneration Guide

All items below are gitignored (see [.gitignore](../.gitignore)) and live only on a developer machine.

## Gitignored Local Artifacts

| Artifact | Path | Regeneration Command | Time Estimate (from [BASELINES.md](BASELINES.md)) |
| :--- | :--- | :--- | :--- |
| BEIR datasets (`scifact`, `nfcorpus`, `fiqa`) | `bench/datasets/{scifact,nfcorpus,fiqa}/` | `PYTHONPATH=bench/harness python3 -m kr_bench fetch-beir <dataset>` | Network download (seconds–minutes) |
| Synthetic datasets (`synth-10000`, `synth-100000`) | `bench/datasets/synth-*/` | `PYTHONPATH=bench/harness python3 -m kr_bench gen-synth --docs <N> --queries 500 --seed 1234 --topics 50` | Seconds |
| Static encoder model | `models/static-bge-small-v1.krm` | See `kr-models` static-encoder conversion tooling ([models.md](models.md)) | Seconds–minutes |
| `bge-small-en-v1.5` embedding cache (`scifact`) | `bench/baselines/.cache/embeddings/scifact-aa8f8b060edb/` | `PYTHONPATH=bench/harness python3 -m kr_bench run --system dense-flat-faiss --dataset scifact --config '{"embed_in_timer":false,"use_cache":true}' --passes 5 --warmup 1 --seed 1234 --k 100 --allow-not-ready` | ~24 min (`1425 s` corpus embedding for 5,183 docs at `3.64 docs/s` on 4 threads) |
| `bge-small-en-v1.5` embedding cache (`nfcorpus`) | `bench/baselines/.cache/embeddings/nfcorpus-aa8f8b060edb/` | Same command with `--dataset nfcorpus` | ~19 min (`1141 s` build for 3,633 docs) |
| `bge-small-en-v1.5` embedding cache (`fiqa`) | `bench/baselines/.cache/embeddings/fiqa-aa8f8b060edb/` | `./scripts/baselines-fiqa-bge.sh` (or same `kr_bench run` with `--dataset fiqa`) | ~4.4 hours (57,638 docs at `3.64 docs/s` on 4 threads) |
| `hash384` synthetic embedding cache | `bench/baselines/.cache/embeddings/synth-*-hash384/` | `python3 scripts/dev/make-synth-cache.py` | Seconds |
| Baseline Python venv | `bench/baselines/.venv/` | `./scripts/setup-baselines.sh` (Linux only) | ~1–2 min |
| Raw benchmark results & manifests | `bench/results/` | `kr_bench run ...` / `scripts/gate-run.sh` (Linux only) | Varies by matrix |

## macOS `x86_64` Baseline Wheel Check

Testing `bench/baselines/requirements.lock` (30 sha256-pinned packages) in a temporary Python `3.14.10` venv on macOS `x86_64` (`pip install --dry-run --require-hashes --no-deps -r bench/baselines/requirements.lock`) shows:

- **29 / 30 packages** have macOS `x86_64`, `universal2`, or `py3-none-any` wheels.
- **Blocked by 1 package**: `onnxruntime==1.32.0` has no macOS `x86_64` wheel on PyPI (only `macosx_14_0_arm64` wheels are published for macOS in `1.32.0`).

### Options for Regenerating Embedding Caches

1. **Controlled Linux machine** (recommended): run `./scripts/setup-baselines.sh` and the commands above on Linux (`KR-HW-1` or equivalent).
2. **Older pinned `onnxruntime` version**: pin an older `onnxruntime` release that still shipped `macosx_*_x86_64` wheels (e.g. via a separate dev lockfile—never modify `bench/baselines/requirements.lock` without a Linux CI/baseline update).
3. **Windows / Linux VM / container**: generate `bench/baselines/.cache/embeddings/` on Windows or a Linux `x86_64` environment and copy the cache directory if needed for local Rust evaluation.
