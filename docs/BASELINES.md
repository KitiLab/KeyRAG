# Phase 0 Baselines

This document records the Phase 0 baseline measurements collected with `kr_bench` on `KR-HW-1` (`Intel(R) Core(TM) i5-10210U CPU @ 1.60GHz`, 4 physical cores / 8 threads, 15 GiB RAM).

## 1. Environment & Pinned Software

- **Setup**: `./scripts/setup-baselines.sh` (Python `3.14.10` isolated venv in `bench/baselines/.venv/`)
- **Lockfile**: `bench/baselines/requirements.lock` (30 packages, all `--hash=sha256:` pinned, `R9` enforced; zero `torch` / `sentence-transformers`)
- **Key Versions**: `tantivy==0.27.0`, `faiss-cpu==1.16.0`, `numpy==2.5.5`, `fastembed==0.9.1`, `onnxruntime==1.32.0`
- **Embedding Cache**: `bench/baselines/.cache/embeddings/<dataset>-aa8f8b060edb/` (`vectors.f32le`, `ids.txt`, `query_vectors.f32le`, `query_ids.txt`, `meta.json`) populated for `scifact` and `nfcorpus` using `BAAI/bge-small-en-v1.5` (384-d).
- **Threading & Timing Modes**:
  - `embed_in_timer: false` (default): query embeddings are precomputed/cached during `build` (using `1` thread); the query timer measures **search only**.
  - `embed_in_timer: true`: the query timer measures **1-thread query embedding + search**.
  - Corpus embedding at `build` time uses `4` threads (`corpus_threads=4`), and query embedding uses `1` thread (`query_threads=1`). FAISS (`faiss.omp_set_num_threads(1)`) and Tantivy (`num_threads=1`) run single-threaded.

## 2. Commands

```bash
# Measure bge-small-en-v1.5 embedding speed on scifact
bench/baselines/.venv/bin/python3 bench/baselines/embed-speed.py

# bge-small-en-v1.5 matrix on scifact and nfcorpus (first run per dataset populates embedding cache)
for ds in scifact nfcorpus; do
  PYTHONPATH=bench/harness python3 -m kr_bench run --system dense-flat-faiss --dataset "$ds" --config '{"embed_in_timer":false,"use_cache":true}' --passes 5 --warmup 1 --seed 1234 --k 100 --allow-not-ready
  PYTHONPATH=bench/harness python3 -m kr_bench run --system dense-flat-faiss --dataset "$ds" --config '{"embed_in_timer":true,"use_cache":true}' --passes 5 --warmup 1 --seed 1234 --k 100 --allow-not-ready
  PYTHONPATH=bench/harness python3 -m kr_bench run --system dense-hnsw-faiss --dataset "$ds" --config '{"ef_search":64,"embed_in_timer":false,"use_cache":true}' --passes 5 --warmup 1 --seed 1234 --k 100 --allow-not-ready
  PYTHONPATH=bench/harness python3 -m kr_bench run --system dense-hnsw-faiss --dataset "$ds" --config '{"ef_search":128,"embed_in_timer":false,"use_cache":true}' --passes 5 --warmup 1 --seed 1234 --k 100 --allow-not-ready
  PYTHONPATH=bench/harness python3 -m kr_bench run --system hybrid-rrf --dataset "$ds" --config '{"embed_in_timer":false,"use_cache":true}' --passes 5 --warmup 1 --seed 1234 --k 100 --allow-not-ready
  PYTHONPATH=bench/harness python3 -m kr_bench run --system hybrid-rrf --dataset "$ds" --config '{"embed_in_timer":true,"use_cache":true}' --passes 5 --warmup 1 --seed 1234 --k 100 --allow-not-ready
done
```

## 3. Observed Results

See [summary.md](baselines/summary.md) and [summary.json](baselines/summary.json) for full metrics.

### Embedding Speed (`bench/baselines/embed-speed.py` on `scifact`)

```json
{
  "dataset": "scifact",
  "model": "BAAI/bge-small-en-v1.5",
  "corpus_docs": 5183,
  "corpus_threads": 4,
  "corpus_seconds": 1425.019,
  "corpus_docs_per_s": 3.64,
  "queries_measured": 200,
  "query_threads": 1,
  "query_median_ms": 30.162,
  "query_p95_ms": 48.113
}
```

### BEIR BM25 Sanity Gates (`bm25-tantivy`, tolerance `±0.03`)

| Dataset | Observed nDCG@10 | BEIR Reference nDCG@10 | Delta | Status |
| :--- | ---: | ---: | ---: | :--- |
| `scifact` | `0.6859` | `0.665` | `+0.0209` | PASS |
| `nfcorpus` | `0.3158` | `0.325` | `-0.0092` | PASS |
| `fiqa` | `0.2383` | `0.236` | `+0.0023` | PASS |

### `BAAI/bge-small-en-v1.5` Sanity Gates (`dense-flat-faiss`, tolerance `±0.03`)

| Dataset | Observed nDCG@10 | MTEB Reference nDCG@10 | Delta | Status |
| :--- | ---: | ---: | ---: | :--- |
| `scifact` | `0.7127` | `0.713` | `-0.0003` | PASS |
| `nfcorpus` | `0.3437` | `0.341` | `+0.0027` | PASS |

### `scifact` & `nfcorpus` (`BAAI/bge-small-en-v1.5`, `--passes 5 --warmup 1 --seed 1234 --k 100`)

| Dataset | System | Config | nDCG@10 | Recall@100 | p50 (ms) | p95 (ms) | Index (MiB) | Build (s) | Peak RSS (MiB) | Run ID |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `scifact` | `dense-flat-faiss` | `embed_in_timer=false` (cold cache) | 0.7127 | 0.9417 | 0.545 | 0.576 | 7.59 | 1574.09 | 2450.6 | `20261203T070049Z-ff7764` |
| `scifact` | `dense-flat-faiss` | `embed_in_timer=true` (cached corpus) | 0.7127 | 0.9417 | 28.074 | 43.928 | 7.59 | 0.57 | 305.8 | `20261203T072705Z-5caf93` |
| `scifact` | `dense-hnsw-faiss` | `ef_search=64, embed_in_timer=false` | 0.7089 | 0.9300 | 0.199 | 0.235 | 8.86 | 1.14 | 75.1 | `20261203T072800Z-32f015` |
| `scifact` | `dense-hnsw-faiss` | `ef_search=128, embed_in_timer=false` | 0.7127 | 0.9417 | 0.296 | 0.346 | 8.86 | 1.22 | 75.2 | `20261203T072802Z-a9895e` |
| `scifact` | `hybrid-rrf` | `embed_in_timer=false` | 0.7167 | 0.9633 | 0.870 | 1.162 | 11.51 | 1.81 | 102.8 | `20261203T072805Z-baf595` |
| `scifact` | `hybrid-rrf` | `embed_in_timer=true` | 0.7167 | 0.9633 | 28.149 | 44.042 | 11.51 | 2.44 | 337.9 | `20261203T072809Z-438306` |
| `nfcorpus` | `dense-flat-faiss` | `embed_in_timer=false` (cold cache) | 0.3437 | 0.3109 | 0.370 | 0.426 | 5.32 | 1141.07 | 2488.8 | `20261203T072906Z-503477` |
| `nfcorpus` | `dense-flat-faiss` | `embed_in_timer=true` (cached corpus) | 0.3437 | 0.3109 | 16.043 | 23.136 | 5.32 | 0.61 | 303.5 | `20261203T074809Z-f50060` |
| `nfcorpus` | `dense-hnsw-faiss` | `ef_search=64, embed_in_timer=false` | 0.3432 | 0.3140 | 0.177 | 0.207 | 6.21 | 0.64 | 67.7 | `20261203T074843Z-4a4179` |
| `nfcorpus` | `dense-hnsw-faiss` | `ef_search=128, embed_in_timer=false` | 0.3425 | 0.3134 | 0.238 | 0.273 | 6.21 | 0.64 | 67.6 | `20261203T074844Z-85cd3d` |
| `nfcorpus` | `hybrid-rrf` | `embed_in_timer=false` | 0.3607 | 0.3138 | 0.581 | 0.720 | 8.18 | 1.15 | 96.6 | `20261203T074846Z-f7deb1` |
| `nfcorpus` | `hybrid-rrf` | `embed_in_timer=true` | 0.3607 | 0.3138 | 15.259 | 21.262 | 8.18 | 1.62 | 339.8 | `20261203T074849Z-1e9b7c` |

### Synthetic Scaling (`synth-10000` & `synth-100000`, `hash384`)

| System | Dataset | p50 (ms) | p99 (ms) | QPS | Peak RSS (MiB) | Index (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `bm25-tantivy` | `synth-10000` | 0.108 | 0.251 | 7736.4 | 80.4 | 3.11 |
| `bm25-tantivy` | `synth-100000` | 0.285 | 1.712 | 1901.8 | 209.2 | 25.94 |
| `dense-flat-faiss` (`hash384`) | `synth-10000` | 1.051 | 4.374 | 879.7 | 101.3 | 14.65 |
| `dense-flat-faiss` (`hash384`) | `synth-100000` | 10.959 | 11.315 | 91.2 | 443.1 | 146.48 |
| `dense-hnsw-faiss` (`hash384`) | `synth-10000` | 0.606 | 0.718 | 1631.5 | 105.0 | 17.09 |
| `dense-hnsw-faiss` (`hash384`) | `synth-100000` | 0.845 | 1.068 | 1165.1 | 471.5 | 170.90 |
| `hybrid-rrf` (`hash384`) | `synth-10000` | 1.205 | 1.410 | 818.1 | 121.7 | 20.20 |
| `hybrid-rrf` (`hash384`) | `synth-100000` | 2.029 | 3.646 | 442.7 | 495.4 | 196.84 |

### Determinism Verification

Repeated runs on `scifact` (`--seed 1234`, `--k 100`, `--passes 5`) produced byte-identical `run.trec` outputs and `rank_stable=true`:
- `bm25-tantivy`: `20261203T074924Z-c4dc9f` vs `20261203T074926Z-82285a`, `run.trec` SHA-256 `bb856c7e5d1661a1080c8b6e824617c19ac025f0a7b1ff219c8086479adf8a47`.
- `dense-flat-faiss` (`embed_in_timer=false`): `20261203T070049Z-ff7764` vs `20261203T074922Z-0d1c2a`, `run.trec` SHA-256 `77141d3402d428b3b3d76fe430808720ed476e7600068f3290f37cfb815c0c3d`.

## 4. Documented Deviations

1. **`--allow-not-ready` flag used**: `scaling_governor=performance` was set, but `pkg_temp_c=73.0` (`>= 62.0` °C) on the Intel i5-10210U under sustained `performance` governor. All `hw-manifest.json` files record `bench_ready.ready=false` truthfully.
2. **`fiqa` `bge-small-en-v1.5` deferred to overnight run**: `fiqa` (57,638 docs) at measured `3.64 docs/s` (4 threads) requires ~4.4 hours for corpus embedding; `scripts/baselines-fiqa-bge.sh` is provided for overnight execution in `tmux`.
