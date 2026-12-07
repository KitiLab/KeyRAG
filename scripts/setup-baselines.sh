#!/usr/bin/env bash
# 创建或重建基线适配器使用的隔离 Python 虚拟环境，仅安装带 sha256 校验的锁定依赖。
set -euo pipefail

if [[ "$(uname -s)" != "Linux" ]]; then
    echo "Linux only: see docs/MACOS.md" >&2
    exit 3
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BASELINES_DIR="${REPO_ROOT}/bench/baselines"
VENV_DIR="${BASELINES_DIR}/.venv"
LOCK_FILE="${BASELINES_DIR}/requirements.lock"
PY_CACHE_DIR="${BASELINES_DIR}/.cache/python"

if [[ ! -f "${LOCK_FILE}" ]]; then
    echo "ERROR: missing lockfile: ${LOCK_FILE}" >&2
    exit 1
fi

rm -rf "${VENV_DIR}"

# 优先使用 uv 创建 Python 3.14 虚拟环境（onnxruntime 尚未提供 cp315 轮子），否则回退到系统 python3.14/python3。
if command -v uv >/dev/null 2>&1; then
    export UV_PYTHON_INSTALL_DIR="${PY_CACHE_DIR}"
    uv python install 3.14
    uv venv --python 3.14 --seed "${VENV_DIR}"
elif command -v python3.14 >/dev/null 2>&1; then
    python3.14 -m venv "${VENV_DIR}"
else
    python3 -m venv "${VENV_DIR}"
fi

"${VENV_DIR}/bin/python3" -m pip install --require-hashes --no-deps -r "${LOCK_FILE}"
echo "Baselines venv ready at ${VENV_DIR}"
