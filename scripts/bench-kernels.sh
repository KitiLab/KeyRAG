#!/usr/bin/env bash
# Kernel microbenchmark runner: checks bench-ready (waits up to 10m, then proceeds NOT READY),
# saves JSON under bench/results/, and generates docs/KERNELS.md.
set -euo pipefail

if [[ "$(uname -s)" != "Linux" ]]; then
    echo "Linux only: see docs/MACOS.md" >&2
    exit 3
fi

WAIT_MINS="${KR_WAIT_READY_MINS:-10}"
ALLOW_NOT_READY=0
for arg in "$@"; do
    case "$arg" in
        --allow-not-ready) ALLOW_NOT_READY=1; WAIT_MINS=0 ;;
        --quick) WAIT_MINS=0 ;;
        *) echo "Unknown arg: $arg" >&2; exit 2 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

TS="$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p bench/results/manifests
MANIFEST="bench/results/manifests/kbench-${TS}.json"
OUT_JSON="bench/results/kbench-${TS}.json"

READY_STR="NOT READY"
if [[ "${ALLOW_NOT_READY}" -eq 0 ]]; then
    DEADLINE=$(( $(date +%s) + WAIT_MINS * 60 ))
    while true; do
        if python3 scripts/hwcapture.py --profile KR-HW-1 --out "${MANIFEST}" --check-bench-ready >/dev/null 2>&1; then
            READY_STR="READY"
            break
        fi
        NOW="$(date +%s)"
        if (( NOW >= DEADLINE )); then
            python3 scripts/hwcapture.py --profile KR-HW-1 --out "${MANIFEST}" >/dev/null 2>&1 || true
            READY_STR="NOT READY"
            break
        fi
        sleep 10
    done
else
    if python3 scripts/hwcapture.py --profile KR-HW-1 --out "${MANIFEST}" --check-bench-ready >/dev/null 2>&1; then
        READY_STR="READY"
    fi
fi

make -C kernels all >/dev/null
gcc -std=c11 -O3 -Wall -Wextra -Werror -ffp-contract=off -Ikernels/include kernels/bench/kbench.c target/kr-kernels/libkr_kernels.a -lm -o target/kr-kernels/kbench

taskset -c 0 ./target/kr-kernels/kbench > "${OUT_JSON}"

python3 - "${OUT_JSON}" "${MANIFEST}" "${READY_STR}" docs/KERNELS.md <<'PY'
import json
import sys
from pathlib import Path

out_json, manifest_path, ready_str, md_path = sys.argv[1:5]
data = json.loads(Path(out_json).read_text(encoding="utf-8"))

# Single-thread read bandwidth from docs/HARDWARE.md (gcc 16.2.1, KR-HW-1)
HW_READ_BW_1T = {
    16 * 1024: 35.84,
    32 * 1024: 36.34,
    128 * 1024: 27.45,
    256 * 1024: 23.80,
    1024 * 1024: 18.74,
    4 * 1024 * 1024: 17.66,
    8 * 1024 * 1024: 14.08,
    32 * 1024 * 1024: 11.26,
    128 * 1024 * 1024: 10.87,
    512 * 1024 * 1024: 10.73,
}

def fmt_ws(b: int) -> str:
    if b >= 1024 * 1024:
        return f"{b // (1024 * 1024)} MiB"
    if b >= 1024:
        return f"{b // 1024} KiB"
    return f"{b} B"

lines = [
    "# Kernel Microbenchmarks (`kr_kernels`)",
    "",
    f"- **ISA:** `{data['isa']}`",
    f"- **Readiness:** `{ready_str}`",
    f"- **Result JSON:** `{out_json}`",
    f"- **Hardware Manifest:** `{manifest_path}`",
    "",
    "## `i8_dot_batch` & `i8_score_topk` vs `docs/HARDWARE.md` 1T Read Bandwidth",
    "",
    "| Kernel | Working Set | GB/s | `read_bw` 1T (GB/s) | % of `read_bw` | Cycles/Elem |",
    "| :--- | ---: | ---: | ---: | ---: | ---: |",
]

for row in data["results"]:
    k = row["kernel"]
    ws = row["working_set_bytes"]
    if k in ("i8_dot_batch", "i8_score_topk") and ws in HW_READ_BW_1T:
        hw = HW_READ_BW_1T[ws]
        pct = 100.0 * row["gb_per_s"] / hw
        lines.append(f"| `{k}` | {fmt_ws(ws)} | {row['gb_per_s']:.2f} | {hw:.2f} | {pct:.1f}% | {row['cycles_per_elem']:.3f} |")

lines.extend([
    "",
    "## All Kernels",
    "",
    "| Kernel | Working Set | GB/s | Cycles/Elem |",
    "| :--- | ---: | ---: | ---: |",
])

for row in data["results"]:
    lines.append(f"| `{row['kernel']}` | {fmt_ws(row['working_set_bytes'])} | {row['gb_per_s']:.2f} | {row['cycles_per_elem']:.3f} |")

Path(md_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Wrote {md_path} ({ready_str})")
PY
