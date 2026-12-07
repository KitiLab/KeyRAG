#!/usr/bin/env bash
# Owner-run Phase 1 gate matrix (W3d). Do not run this from an automated agent;
# run it interactively on a bench-ready machine.
#
# What it does:
#   1. Waits for the hardware readiness check before every run
#      (`scripts/hwcapture.py --check-bench-ready`), polling every 10 seconds
#      up to `--max-wait-minutes` (default 5).
#   2. Builds the release `keyrag` adapter.
#   3. Runs the paired/interleaved matrix (hybrid, lexical, dense + G1b static)
#      on scifact, nfcorpus, fiqa, plus synth-100000 only when its hash384
#      embedding cache exists.
#   4. Records progress in `bench/results/gate-state.json` (gitignored) so a
#      crashed or stopped matrix resumes where it left off.
#   5. Renders docs/PHASE1-GATE-RUN.md with scripts/gate-summary.py.
#
# Readiness is mandatory: there is no `--allow-not-ready`.
#
# `--dry-run` prints the planned commands, performs the availability checks,
# shows entries that a matching state file would skip, and never invokes the
# hardware gate, the benchmark, or the summary writer.
set -euo pipefail

if [[ "$(uname -s)" != "Linux" ]]; then
    echo "Linux only: see docs/MACOS.md" >&2
    exit 3
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PASSES=5
WARMUP=1
SEED=1234
K=100
OUT_DOC="docs/PHASE1-GATE-RUN.md"
STATE_FILE="${KR_GATE_STATE:-bench/results/gate-state.json}"
POLL_SECONDS="${KR_GATE_POLL_SECONDS:-10}"
STATUS_SECONDS="${KR_GATE_STATUS_SECONDS:-60}"
MAX_WAIT_MINUTES=5
DRY_RUN=0
FRESH=0
PRINT_PLAN_JSON=0

usage() {
    sed -n '1,24p' "${BASH_SOURCE[0]}"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) DRY_RUN=1 ;;
        --fresh) FRESH=1 ;;
        --resume) : ;;
        --max-wait-minutes)
            MAX_WAIT_MINUTES="${2:?--max-wait-minutes needs a value}"
            shift
            ;;
        --out)
            OUT_DOC="${2:?--out needs a path}"
            shift
            ;;
        --print-plan-json) PRINT_PLAN_JSON=1 ;;
        --allow-not-ready)
            printf 'ERROR: readiness is mandatory; --allow-not-ready is not supported.\n' >&2
            exit 1
            ;;
        -h|--help)
            usage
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
    local system="$1" dataset="$2" config="$3" readiness="$4"
    printf 'RUN  %s  %s  %s\n' "$system" "$dataset" "$config" >&2
    local output
    if ! output="$(
        PYTHONPATH="$ROOT_DIR/bench/harness" python3 -m kr_bench run \
            --system "$system" --dataset "$dataset" --config "$config" \
            --passes "$PASSES" --warmup "$WARMUP" --seed "$SEED" --k "$K"
    )"; then
        printf 'ERROR: run failed: %s on %s\n' "$system" "$dataset" >&2
        return 1
    fi
    printf '%s\n' "$output"
    local run_dir
    run_dir="$(printf '%s\n' "$output" | sed -n 's/^run_dir=//p' | tail -n 1)"
    if [[ -z "$run_dir" ]]; then
        printf 'ERROR: no run_dir in the output of %s on %s\n' "$system" "$dataset" >&2
        return 1
    fi
    python3 scripts/gate_state.py record \
        --state "$STATE_FILE" \
        --commit "$COMMIT" \
        --matrix-hash "$MATRIX_HASH" \
        --entry "$system|$dataset|$config" \
        --run-dir "$run_dir" \
        --readiness "$readiness" >/dev/null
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

if (( PRINT_PLAN_JSON == 1 )); then
    python3 - "${PAIRS[@]}" <<'PY'
import json
import sys

print(json.dumps([entry.split("|", 2) for entry in sys.argv[1:]], indent=2))
PY
    exit 0
fi

COMMIT="$(git rev-parse HEAD)"
MATRIX_HASH="$(python3 scripts/gate_state.py hash "${PAIRS[@]}")"

if (( DRY_RUN == 1 )); then
    PREPARE_OUT="$(python3 scripts/gate_state.py prepare \
        --state "$STATE_FILE" \
        --commit "$COMMIT" \
        --matrix-hash "$MATRIX_HASH" \
        --dry-run)"
    printf 'STATE: %s (%s)\n' "$PREPARE_OUT" "$STATE_FILE"
    planned=0
    skipped=0
    for entry in "${PAIRS[@]}"; do
        if python3 scripts/gate_state.py is-done \
            --state "$STATE_FILE" \
            --commit "$COMMIT" \
            --matrix-hash "$MATRIX_HASH" \
            --entry "$entry"; then
            printf 'SKIP %s (already complete)\n' "$entry"
            skipped=$((skipped + 1))
            continue
        fi
        IFS='|' read -r system dataset config <<< "$entry"
        printf 'PYTHONPATH=bench/harness python3 -m kr_bench run --system %s --dataset %s --config %q --passes %s --warmup %s --seed %s --k %s\n' \
            "$system" "$dataset" "$config" "$PASSES" "$WARMUP" "$SEED" "$K"
        planned=$((planned + 1))
    done
    printf 'DRY RUN: %d planned, %d skipped (hardware gate and benchmark not invoked)\n' \
        "$planned" "$skipped"
    printf 'gate-summary: python3 scripts/gate-summary.py <run_dir>... --state %s --out %s\n' \
        "$STATE_FILE" "$OUT_DOC"
    exit 0
fi

FRESH_ARGS=()
if (( FRESH == 1 )); then
    FRESH_ARGS+=(--fresh)
fi
PREPARE_OUT="$(python3 scripts/gate_state.py prepare \
    --state "$STATE_FILE" \
    --commit "$COMMIT" \
    --matrix-hash "$MATRIX_HASH" \
    "${FRESH_ARGS[@]}")"
printf 'STATE: %s (%s)\n' "$PREPARE_OUT" "$STATE_FILE"

printf 'Building release keyrag adapter...\n'
cargo build --release --locked -p keyrag

for entry in "${PAIRS[@]}"; do
    if python3 scripts/gate_state.py is-done \
        --state "$STATE_FILE" \
        --commit "$COMMIT" \
        --matrix-hash "$MATRIX_HASH" \
        --entry "$entry"; then
        printf 'SKIP %s (already complete)\n' "$entry"
        continue
    fi
    IFS='|' read -r system dataset config <<< "$entry"
    if ! READY_JSON="$(python3 scripts/gate_state.py wait \
        --hwcapture scripts/hwcapture.py \
        --max-wait-minutes "$MAX_WAIT_MINUTES" \
        --poll-seconds "$POLL_SECONDS" \
        --status-seconds "$STATUS_SECONDS")"; then
        printf 'ERROR: stopped before %s on %s; state kept at %s\n' "$system" "$dataset" "$STATE_FILE" >&2
        printf '       rerun the same command to resume, or pass --fresh to start over.\n' >&2
        exit 2
    fi
    run_bench "$system" "$dataset" "$config" "$READY_JSON"
done

RUN_DIRS=()
while IFS= read -r run_dir; do
    [[ -n "$run_dir" ]] && RUN_DIRS+=("$run_dir")
done < <(python3 scripts/gate_state.py run-dirs --state "$STATE_FILE")

if (( ${#RUN_DIRS[@]} == 0 )); then
    printf 'ERROR: no completed runs in %s\n' "$STATE_FILE" >&2
    exit 1
fi

python3 scripts/gate-summary.py "${RUN_DIRS[@]}" --state "$STATE_FILE" --out "$OUT_DOC"
printf 'wrote %s\n' "$OUT_DOC"
