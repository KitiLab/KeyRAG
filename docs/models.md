# Models

SPEC `KR-M07` requires that only permissively licensed weights are used and
that every license is recorded here. This file lists the weights Phase 1 uses,
where they come from, and the license that was actually checked on the source
page. Nothing is redistributed by this repository.

## Embedding model used by the baselines and the gates

| Field | Value |
| :--- | :--- |
| Model | `BAAI/bge-small-en-v1.5` |
| Source | <https://huggingface.co/BAAI/bge-small-en-v1.5> |
| License | MIT (model card: "FlagEmbedding is licensed under the MIT License. The released models can be used for commercial purposes free of charge") |
| License checked | `2026-12-05` on the Hugging Face model card |
| Parameters / dimension | `33.4M` / `384` |
| Query instruction | `Represent this sentence for searching relevant passages: ` (queries only; passages get no instruction) |
| Pinned revision used by the cache | `aa8f8b060edb00e03bfdd08813a2949946c8ba55` |
| Cache location | `bench/baselines/.cache/embeddings/<dataset>-aa8f8b060edb/` (untracked) |

The pinned revision is the directory name suffix of the Phase 0/1 embedding
caches and the revision recorded by `bench/baselines/_shared.py`
(`get_model_revision`). The cache is untracked (`bench/baselines/.cache/` is
git-ignored) and is rebuilt with `./scripts/setup-baselines.sh` plus the
per-dataset baseline runs in [BASELINES.md](BASELINES.md).

## ONNX port used by `fastembed`

The Python baselines embed through `fastembed`, which loads
`Qdrant/bge-small-en-v1.5-onnx-Q`:

| Field | Value |
| :--- | :--- |
| Model | `Qdrant/bge-small-en-v1.5-onnx-Q` |
| Source | <https://huggingface.co/Qdrant/bge-small-en-v1.5-onnx-Q> |
| License | MIT |
| License checked | `2026-12-05` on the Hugging Face model card |
| Upstream | Quantized ONNX port of `BAAI/bge-small-en-v1.5` |
| Local revision | `aa8f8b060edb00e03bfdd08813a2949946c8ba55` (cache snapshot) |

The ONNX port is MIT like the upstream weights; the model card does not add a
separate restriction. The snapshot files live under
`bench/baselines/.cache/models--Qdrant--bge-small-en-v1.5-onnx-Q/`, which is
also untracked.

## `models/static-bge-small-v1.krm`

`models/static-bge-small-v1.krm` is a KeyRAG `.krm` file produced by the Phase 1
static-encoder work (SPEC `KR-M03`/`KR-M04`); it is not a redistributed
third-party checkpoint and it is not tracked (`*.krm` is git-ignored). It was
derived from `BAAI/bge-small-en-v1.5`, so the MIT terms above apply to the
result as well. Rebuild it with the static-encoder tooling in `kr-models`; the
exact conversion command is recorded in [ENGINE.md](ENGINE.md) and
[PERF.md](PERF.md).

## Datasets

Dataset licenses are separate from model licenses and are tracked in
[DATASETS.md](DATASETS.md).
