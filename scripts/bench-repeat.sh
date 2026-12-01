#!/usr/bin/env bash
# 重复性测试脚本：间隔 90 秒连续运行三次 bench-hw.sh --quick，并计算 4 MiB / 128 MiB / 512 MiB 的离散度。
set -euo pipefail

RESULTS=()
for run_idx in 1 2 3; do
    echo "=== Repeatability run ${run_idx}/3 ==="
    out_log="$(./scripts/bench-hw.sh --quick "$@")"
    printf "%s\n" "$out_log"
    res_file="$(printf "%s\n" "$out_log" | awk '/^Wrote /{print $2}' | tail -n 1)"
    RESULTS+=("$res_file")
    if (( run_idx < 3 )); then
        echo "Cooling down 90s before next run..."
        sleep 90
    fi
done

python3 - "${RESULTS[@]}" <<'PY'
import json
import statistics
import sys

files = sys.argv[1:]
docs = [json.load(open(f, encoding="utf-8")) for f in files]
targets = [
    ("4 MiB", 4 * 1024 * 1024),
    ("128 MiB", 128 * 1024 * 1024),
    ("512 MiB", 512 * 1024 * 1024),
]

print("\n=== Repeatability Spread (single-thread read_bw) ===")
for comp_key, comp_label in [("membw_gcc", "gcc"), ("membw_clang", "clang")]:
    for label, sz in targets:
        vals = []
        for d in docs:
            for t in d[comp_key]["tests"]:
                if t["kind"] == "read_bw" and t["threads"] == 1 and t["size_bytes"] == sz and not t["skipped"]:
                    vals.append(t["median"])
                    break
        if len(vals) == 3:
            med = statistics.median(vals)
            spread = ((max(vals) - min(vals)) / med * 100.0) if med > 0 else 0.0
            print(f"[{comp_label}] {label:8s}: values={[round(v, 2) for v in vals]} GB/s | spread={spread:.2f}%")
        else:
            print(f"[{comp_label}] {label:8s}: incomplete values={vals}")
PY
