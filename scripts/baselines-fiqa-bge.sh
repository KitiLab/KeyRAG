#!/usr/bin/env bash
# Run the bge-small baseline matrix on fiqa (intended for overnight tmux execution).
set -euo pipefail

DRY_RUN=0
ALLOW_NOT_READY=0
for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN=1 ;;
        --allow-not-ready) ALLOW_NOT_READY=1 ;;
        *)
            echo "Unknown argument: $arg" >&2
            exit 2
            ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
LOG_DIR="${REPO_ROOT}/bench/results/logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/baselines-fiqa-bge-$(date -u +%Y%m%dT%H%M%SZ).log"

EXTRA_FLAG=""
if [[ "${ALLOW_NOT_READY}" -eq 1 ]]; then
    EXTRA_FLAG="--allow-not-ready"
fi

CMDS=(
    "PYTHONPATH=bench/harness python3 -m kr_bench run --system dense-flat-faiss --dataset fiqa --config '{\"embed_in_timer\":false,\"use_cache\":true}' --passes 5 --warmup 1 --seed 1234 --k 100 ${EXTRA_FLAG}"
    "PYTHONPATH=bench/harness python3 -m kr_bench run --system dense-flat-faiss --dataset fiqa --config '{\"embed_in_timer\":true,\"use_cache\":true}' --passes 5 --warmup 1 --seed 1234 --k 100 ${EXTRA_FLAG}"
    "PYTHONPATH=bench/harness python3 -m kr_bench run --system dense-hnsw-faiss --dataset fiqa --config '{\"ef_search\":64,\"embed_in_timer\":false,\"use_cache\":true}' --passes 5 --warmup 1 --seed 1234 --k 100 ${EXTRA_FLAG}"
    "PYTHONPATH=bench/harness python3 -m kr_bench run --system dense-hnsw-faiss --dataset fiqa --config '{\"ef_search\":128,\"embed_in_timer\":false,\"use_cache\":true}' --passes 5 --warmup 1 --seed 1234 --k 100 ${EXTRA_FLAG}"
    "PYTHONPATH=bench/harness python3 -m kr_bench run --system hybrid-rrf --dataset fiqa --config '{\"embed_in_timer\":false,\"use_cache\":true}' --passes 5 --warmup 1 --seed 1234 --k 100 ${EXTRA_FLAG}"
    "PYTHONPATH=bench/harness python3 -m kr_bench run --system hybrid-rrf --dataset fiqa --config '{\"embed_in_timer\":true,\"use_cache\":true}' --passes 5 --warmup 1 --seed 1234 --k 100 ${EXTRA_FLAG}"
    "python3 scripts/make-baseline-summary.py"
)

if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[DRY-RUN] Log target: ${LOG_FILE}"
    for cmd in "${CMDS[@]}"; do
        echo "[DRY-RUN] ${cmd}"
    done
    exit 0
fi

cd "${REPO_ROOT}"
{
    echo "=== Starting fiqa bge-small matrix at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
    for cmd in "${CMDS[@]}"; do
        echo "+ ${cmd}"
        eval "${cmd}"
    done
    echo "=== Finished fiqa bge-small matrix at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
} >"${LOG_FILE}" 2>&1
