#!/usr/bin/env bash
# Owner-run Phase 1 gate matrix (W3d). Do not run this from an automated agent;
# run it interactively on a bench-ready machine.
#
# What it does:
#   1. Refuses to run unless `scripts/hwcapture.py --check-bench-ready` passes.
#   2. Builds the release `keyrag` adapter.
#   3. Runs the paired/interleaved matrix (hybrid, lexical, dense + G1b static)
#      on scifact, nfcorpus, fiqa, plus synth-100000 only when its hash384
#      embedding cache exists.
#   4. Renders docs/PHASE1-GATE-RUN.md with scripts/gate-summary.py.
#
# `--dry-run` prints the planned commands, performs the availability checks,
# and never invokes the hardware gate, the benchmark, or the summary writer.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PASSES=5
WARMUP=1
SEED=1234
K=100
OUT_DOC="docs/PHASE1-GATE-RUN.md"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) DRY_RUN=1 ;;
        --out) OUT_DOC="${2:?--out needs a path}"; shift ;;
        -h|--help)
            sed -n '1,20p' "${BASH_SOURCE[0]}"
            exit 0
            ;;
        *)
            printf 'unknown argument: %s\n' "$1" >&2
            exit 1
            ;;
    esac
    shift
done

require_dataset() {
    local ds="$1"
    local dir="bench/datasets/$ds"
    if [[ ! -f "$dir/corpus.jsonl" || ! -f "$dir/queries.jsonl" ]]; then
        printf 'ERROR: dataset %s is missing under %s\n' "$ds" "$dir" >&2
        printf '       fetch it with: python3 -m kr_bench fetch-dataset %s\n' "$ds" >&2
        exit 1
    fi
}

# True when a hash384 cache matches the synth-100000 corpus sha256.
synth_cache_ready() {
    python3 - "$ROOT_DIR" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
corpus = root / "bench" / "datasets" / "synth-100000" / "corpus.jsonl"
cache_root = root / "bench" / "baselines" / ".cache" / "embeddings"
if not corpus.is_file():
    sys.exit(1)

digest = hashlib.sha256()
with corpus.open("rb") as handle:
    for chunk in iter(lambda: handle.read(1 << 20), b""):
        digest.update(chunk)
want = digest.hexdigest()

for cache in sorted(cache_root.glob("*")):
    try:
        meta = json.loads((cache / "meta.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        continue
    sha = (meta.get("dataset_sha256") or {}).get("corpus.jsonl")
    if meta.get("model") == "hash384" and meta.get("dimension") == 384 and sha == want:
        sys.exit(0)
sys.exit(1)
PY
}

run_bench() {
    local system="$1" dataset="$2" config="$3"
    printf 'RUN  %s  %s  %s\n' "$system" "$dataset" "$config" >&2
    local output
    if ! output="$(
        PYTHONPATH="$ROOT_DIR/bench/harness" python3 -m kr_bench run \
            --system "$system" --dataset "$dataset" --config "$config" \
            --passes "$PASSES" --warmup "$WARMUP" --seed "$SEED" --k "$K"
    )"; then
        printf 'ERROR: run failed: %s on %s\n' "$system" "$dataset" >&2
        exit 1
    fi
    printf '%s\n' "$output"
    local run_dir
    run_dir="$(printf '%s\n' "$output" | sed -n 's/^run_dir=//p' | tail -n 1)"
    if [[ -z "$run_dir" ]]; then
        printf 'ERROR: no run_dir in the output of %s on %s\n' "$system" "$dataset" >&2
        exit 1
    fi
    RUN_DIRS+=("$run_dir")
}

# The pairstore: each entry is "system|dataset|config".
PAIRS=()
add_plan() { PAIRS+=("$1|$2|$3"); }

build_plan() {
    local datasets=("scifact" "nfcorpus" "fiqa")
    require_dataset scifact
    require_dataset nfcorpus
    require_dataset fiqa
    if [[ -f bench/datasets/synth-100000/corpus.jsonl ]] && synth_cache_ready; then
        datasets+=("synth-100000")
    else
        printf 'SKIP synth-100000 (missing dataset or hash384 cache)\n' >&2
    fi

    local i=0
    local ds
    for ds in "${datasets[@]}"; do
        local base_cfg base_lex base_dense key_hybrid key_lex key_dense
        if [[ "$ds" == "synth-100000" ]]; then
            base_cfg='{"embedder":"hash384","embed_in_timer":false,"use_cache":false}'
            base_lex='{"tokenizer":"en_stem"}'
            base_dense='{"embedder":"hash384","embed_in_timer":false,"use_cache":false}'
        else
            base_cfg='{"embed_in_timer":false,"use_cache":true}'
            base_lex='{"tokenizer":"en_stem"}'
            base_dense='{"embed_in_timer":false,"use_cache":true}'
        fi
        key_hybrid='{"mode":"hybrid","vectors":"bge-cache","dense":"hnsw","hnsw_ef":64,"w_lexical":1.0,"w_dense":1.0}'
        key_lex='{"mode":"lexical","vectors":"none"}'
        key_dense='{"mode":"dense","vectors":"bge-cache","dense":"hnsw","hnsw_ef":64}'

        # Alternate which side of each pair runs first to spread thermal drift.
        if (( i % 2 == 0 )); then
            add_plan hybrid-rrf "$ds" "$base_cfg"
            add_plan keyrag "$ds" "$key_hybrid"
            add_plan bm25-tantivy "$ds" "$base_lex"
            add_plan keyrag "$ds" "$key_lex"
            add_plan dense-flat-faiss "$ds" "$base_dense"
            add_plan keyrag "$ds" "$key_dense"
        else
            add_plan keyrag "$ds" "$key_hybrid"
            add_plan hybrid-rrf "$ds" "$base_cfg"
            add_plan keyrag "$ds" "$key_lex"
            add_plan bm25-tantivy "$ds" "$base_lex"
            add_plan keyrag "$ds" "$key_dense"
            add_plan dense-flat-faiss "$ds" "$base_dense"
        fi
        if [[ "$ds" != "synth-100000" ]]; then
            add_plan keyrag "$ds" '{"mode":"hybrid","vectors":"static","w_lexical":1.0,"w_dense":0.0}'
        fi
        i=$((i + 1))
    done
}

build_plan

if (( DRY_RUN == 1 )); then
    printf 'DRY RUN: %d runs planned (hardware gate and benchmark not invoked)\n' "${#PAIRS[@]}"
    for entry in "${PAIRS[@]}"; do
        IFS='|' read -r system dataset config <<< "$entry"
        printf 'PYTHONPATH=bench/harness python3 -m kr_bench run --system %s --dataset %s --config %q --passes %s --warmup %s --seed %s --k %s\n' \
            "$system" "$dataset" "$config" "$PASSES" "$WARMUP" "$SEED" "$K"
    done
    printf 'gate-summary: python3 scripts/gate-summary.py <run_dir>... --out %s\n' "$OUT_DOC"
    exit 0
fi

printf 'Checking bench readiness...\n'
if ! python3 scripts/hwcapture.py --check-bench-ready; then
    printf 'Refusing to run: the machine is not bench-ready.\n' >&2
    exit 2
fi

printf 'Building release keyrag adapter...\n'
cargo build --release --locked -p keyrag

RUN_DIRS=()
for entry in "${PAIRS[@]}"; do
    IFS='|' read -r system dataset config <<< "$entry"
    run_bench "$system" "$dataset" "$config"
done

python3 scripts/gate-summary.py "${RUN_DIRS[@]}" --out "$OUT_DOC"
printf 'wrote %s\n' "$OUT_DOC"
