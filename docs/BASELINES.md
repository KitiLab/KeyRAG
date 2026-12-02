# Phase 0 Baselines

This document records the Phase 0 baseline measurements collected with `kr_bench` on `KR-HW-1` (`Intel(R) Core(TM) i5-10210U CPU @ 1.60GHz`, 4 physical cores / 8 threads, 16 GiB RAM, Fedora Linux 45).

## 1. Environment & Pinned Software

- **Setup**: `./scripts/setup-baselines.sh` (Python `3.14.10` isolated venv in `bench/baselines/.venv/`)
- **Lockfile**: `bench/baselines/requirements.lock` (30 packages, all `--hash=sha256:` pinned, `R9` enforced; zero `torch` / `sentence-transformers`)
- **Key Versions**: `tantivy==0.27.0`, `faiss-cpu==1.16.0`, `numpy==2.5.5`, `fastembed==0.9.1`, `onnxruntime==1.32.0`
- **Cached Models** (`bench/baselines/.cache/`): `BAAI/bge-small-en-v1.5` (384-d), `Xenova/ms-marco-MiniLM-L-6-v2`
- **Threading**: Single-threaded execution (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `faiss.omp_set_num_threads(1)`, Tantivy `num_threads=1`)

## 2. Commands

```bash
# BM25 across BEIR + synthetic datasets
for ds in scifact nfcorpus fiqa synth-10000 synth-100000; do
  PYTHONPATH=bench/harness python3 -m kr_bench run --system bm25-tantivy --dataset "$ds" --k 10 --warmup 1 --passes 5 --seed 1234 --allow-not-ready
done

# Dense & Hybrid (hash384) on synthetic scaling datasets
for sys in dense-flat-faiss dense-hnsw-faiss hybrid-rrf; do
  for ds in synth-10000 synth-100000; do
    PYTHONPATH=bench/harness python3 -m kr_bench run --system "$sys" --dataset "$ds" --config '{"embedder":"hash384"}' --k 10 --warmup 1 --passes 5 --seed 1234 --allow-not-ready
  done
done
```

## 3. Observed Results

See [summary.md](baselines/summary.md) and [summary.json](baselines/summary.json) for full metrics.

### BEIR BM25 Sanity Gates (`bm25-tantivy`, tolerance `±0.03`)

| Dataset | Observed nDCG@10 | BEIR Reference nDCG@10 | Delta | Status |
| :--- | ---: | ---: | ---: | :--- |
| `scifact` | `0.6859` | `0.665` | `+0.0209` | PASS |
| `nfcorpus` | `0.3158` | `0.325` | `-0.0092` | PASS |
| `fiqa` | `0.2383` | `0.236` | `+0.0023` | PASS |

### Synthetic Scaling (`synth-10000` & `synth-100000`)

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

Repeated runs on `scifact` (`--seed 1234`) produced byte-identical `run.trec` outputs and `rank_stable=true` across all 5 passes for both `bm25-tantivy` (`20261202T093258Z-569695` vs `20261202T093324Z-48b882`) and `dense-flat-faiss` (`20261202T094246Z-782814` vs `20261202T094248Z-e7ab23`).

## 4. Documented Deviations

1. **`--allow-not-ready` flag used**: `hwcapture.py --check-bench-ready` passed `ac_online=True`, `governor=performance`, and `load_avg1=0.48`, but reported `pkg_temp_c=75.0` (threshold `< 62.0` °C) on the Intel i5-10210U under sustained `performance` governor. All `hardware.json` manifests record `bench_ready.ready=false` truthfully.
2. **`bge-small-en-v1.5` & `hybrid-rrf-rerank` BEIR runs deferred**: Single-threaded CPU ONNX throughput for `BAAI/bge-small-en-v1.5` on `KR-HW-1` was measured at `1.8 docs/s` (200 `scifact` docs in `108.88s`), projecting ~48 hours for the full 4-adapter BEIR matrix (`fiqa` alone has 57,638 docs). All 5 adapters were smoke-tested end-to-end on `toy` (`status=ok`), and `dense-flat-faiss`, `dense-hnsw-faiss`, and `hybrid-rrf` were benchmarked on `synth-10000` and `synth-100000` using `hash384`.
