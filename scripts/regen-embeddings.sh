#!/usr/bin/env bash
# Regenerate baseline embedding caches for one or more datasets (works on Linux and macOS).
set -euo pipefail

DRY_RUN=0
DATASETS=()

usage() {
    cat <<'EOF'
Usage: scripts/regen-embeddings.sh [--dry-run] <dataset> [<dataset> ...]
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        -*)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
        *)
            DATASETS+=("$1")
            shift
            ;;
    esac
done

if [[ ${#DATASETS[@]} -eq 0 ]]; then
    echo "ERROR: at least one dataset name is required" >&2
    usage >&2
    exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BASELINES_DIR="${REPO_ROOT}/bench/baselines"
VENV_DIR="${BASELINES_DIR}/.venv"
PY_CACHE_DIR="${BASELINES_DIR}/.cache/python"

UNAME_S="$(uname -s)"
case "${UNAME_S}" in
    Linux)
        PY_VER="3.14"
        LOCK_FILE="${BASELINES_DIR}/requirements.lock"
        ;;
    Darwin)
        PY_VER="3.13"
        LOCK_FILE="${BASELINES_DIR}/requirements-macos.lock"
        ;;
    *)
        echo "Unsupported platform: ${UNAME_S}" >&2
        exit 3
        ;;
esac

if [[ ! -f "${LOCK_FILE}" ]]; then
    echo "ERROR: missing lockfile: ${LOCK_FILE}" >&2
    exit 1
fi

if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "DRY-RUN platform=${UNAME_S} python=${PY_VER} lockfile=${LOCK_FILE}"
    echo "DRY-RUN venv: ${VENV_DIR}/bin/python3 -m pip install --require-hashes --no-deps -r ${LOCK_FILE}"
    for ds in "${DATASETS[@]}"; do
        corpus="${REPO_ROOT}/bench/datasets/${ds}/corpus.jsonl"
        if [[ ! -f "${corpus}" ]]; then
            echo "DRY-RUN fetch: PYTHONPATH=${REPO_ROOT}/bench/harness python3 -m kr_bench fetch-dataset ${ds}"
        else
            echo "DRY-RUN dataset present: ${corpus}"
        fi
        echo "DRY-RUN embed: ${VENV_DIR}/bin/python3 _shared.prepare_embeddings dataset=${ds}"
    done
    exit 0
fi

STAMP_FILE="${VENV_DIR}/.lock-sha256"
LOCK_HASH="$(shasum -a 256 "${LOCK_FILE}" 2>/dev/null | awk '{print $1}' || sha256sum "${LOCK_FILE}" | awk '{print $1}')"
NEED_VENV=1
if [[ -x "${VENV_DIR}/bin/python3" && -f "${STAMP_FILE}" ]] && [[ "$(cat "${STAMP_FILE}")" == "${LOCK_HASH}" ]]; then
    NEED_VENV=0
fi

if [[ "${NEED_VENV}" -eq 1 ]]; then
    rm -rf "${VENV_DIR}"
    if command -v uv >/dev/null 2>&1; then
        export UV_PYTHON_INSTALL_DIR="${PY_CACHE_DIR}"
        uv python install "${PY_VER}"
        uv venv --python "${PY_VER}" --seed "${VENV_DIR}"
    elif command -v "python${PY_VER}" >/dev/null 2>&1; then
        "python${PY_VER}" -m venv "${VENV_DIR}"
    else
        echo "ERROR: uv or python${PY_VER} is required to create ${VENV_DIR}" >&2
        exit 1
    fi
    "${VENV_DIR}/bin/python3" -m pip install --require-hashes --no-deps -r "${LOCK_FILE}"
    printf "%s\n" "${LOCK_HASH}" > "${STAMP_FILE}"
fi

for ds in "${DATASETS[@]}"; do
    corpus="${REPO_ROOT}/bench/datasets/${ds}/corpus.jsonl"
    if [[ ! -f "${corpus}" ]]; then
        PYTHONPATH="${REPO_ROOT}/bench/harness" python3 -m kr_bench fetch-dataset "${ds}"
    fi
    PYTHONPATH="${BASELINES_DIR}:${REPO_ROOT}/bench/harness" "${VENV_DIR}/bin/python3" - "${corpus}" "${ds}" <<'PY'
import sys
from pathlib import Path
from _shared import BGE_MODEL, load_corpus_records, prepare_embeddings

corpus_path = Path(sys.argv[1])
ds = sys.argv[2]
records = load_corpus_records(corpus_path)
doc_ids = [r[0] for r in records]
doc_texts = [r[1] for r in records]
_, _, _, dim, notes = prepare_embeddings(
    doc_ids=doc_ids,
    doc_texts=doc_texts,
    corpus_path=corpus_path,
    config={
        "embedder": BGE_MODEL,
        "use_cache": True,
        "embed_in_timer": False,
        "_dataset": ds,
    },
    base_notes="regen-embeddings:",
)
print(f"dataset={ds} docs={len(doc_ids)} dim={dim} {notes}")
PY
done
