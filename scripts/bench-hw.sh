#!/usr/bin/env bash
# 硬件基准测试编排脚本：采集硬件指纹、校验测试环境、运行 gcc/clang 内存带宽与延迟基准并汇总输出。
set -euo pipefail

ALLOW_NOT_READY=0
QUICK_FLAG=""
PROFILE="KR-HW-1"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --allow-not-ready)
            ALLOW_NOT_READY=1
            shift
            ;;
        --quick)
            QUICK_FLAG="--quick"
            shift
            ;;
        --profile)
            PROFILE="${2:-KR-HW-1}"
            shift 2
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

TS="$(date -u +%Y%m%dT%H%M%SZ)"
MANIFEST_TMP="bench/results/manifests/hw-${TS}.json"
GCC_TMP="bench/results/.tmp-membw-gcc-${TS}.json"
CLANG_TMP="bench/results/.tmp-membw-clang-${TS}.json"
COMBINED_OUT="bench/results/hw-${TS}.json"

mkdir -p bench/results/manifests

# 1. 运行 hwcapture.py --check-bench-ready 并记录退出状态
READY_RC=0
python3 scripts/hwcapture.py --profile "$PROFILE" --out "$MANIFEST_TMP" --check-bench-ready || READY_RC=$?

# 校验电池电量 >= 20% 且已接入交流电（除非 --allow-not-ready）
POWER_CHECK_RC=0
python3 - "$MANIFEST_TMP" <<'PY' || POWER_CHECK_RC=$?
import json, sys
m = json.load(open(sys.argv[1], encoding="utf-8"))
p = m.get("power", {})
ac = p.get("ac_online")
bat = p.get("battery_percent")
if ac is False or (bat is not None and bat < 20):
    print(f"Power check failed: ac_online={ac}, battery_percent={bat}", file=sys.stderr)
    sys.exit(2)
PY

if (( READY_RC != 0 || POWER_CHECK_RC != 0 )) && (( ALLOW_NOT_READY == 0 )); then
    echo "Aborting: machine is not bench-ready (pass --allow-not-ready to override)." >&2
    exit 2
fi

BENCH_READY_BOOL="false"
if (( READY_RC == 0 )); then
    BENCH_READY_BOOL="true"
fi

# 2. 读取基准测试前的热节流计数器
read_throttle_json() {
    python3 - <<'PY'
import json
from pathlib import Path
counts = {}
for p in sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*")):
    f = p / "thermal_throttle" / "core_throttle_count"
    if f.is_file():
        try:
            counts[p.name] = int(f.read_text().strip())
        except Exception:
            pass
print(json.dumps(counts, sort_keys=True))
PY
}

THROTTLE_BEFORE="$(read_throttle_json)"

# 3. 使用 gcc 与 clang 编译 membw
make -C kernels/bench both

# 4. 运行两个编译产物的自检
./target/kr-bench/membw-gcc --selftest
./target/kr-bench/membw-clang --selftest

# 计算用于 taskset 的 CPU 列表（与 membw 自动选择逻辑一致：先物理核首线程，再超线程兄弟）
CPU_LIST="$(python3 - "$MANIFEST_TMP" <<'PY'
import json, sys
m = json.load(open(sys.argv[1], encoding="utf-8"))
c2t = m.get("topology", {}).get("core_to_threads", {})
pri, sec = [], []
for k in sorted(c2t.keys(), key=lambda x: int(x)):
    th = c2t[k]
    if th:
        pri.append(th[0])
        sec.extend(th[1:])
cpus = pri + sec
print(",".join(str(c) for c in cpus) if cpus else "0")
PY
)"

# 5. 在 taskset 绑核下运行 gcc 构建
echo "Running membw-gcc under taskset -c ${CPU_LIST} ${QUICK_FLAG} ..."
taskset -c "$CPU_LIST" ./target/kr-bench/membw-gcc $QUICK_FLAG --cpus "$CPU_LIST" --out "$GCC_TMP"

# 6. 在 taskset 绑核下运行 clang 构建
echo "Running membw-clang under taskset -c ${CPU_LIST} ${QUICK_FLAG} ..."
taskset -c "$CPU_LIST" ./target/kr-bench/membw-clang $QUICK_FLAG --cpus "$CPU_LIST" --out "$CLANG_TMP"

# 7. 读取基准测试后的热节流计数器
THROTTLE_AFTER="$(read_throttle_json)"

# 8. 合并写入单一结果 JSON 文件并清理临时分片
python3 - "$MANIFEST_TMP" "$GCC_TMP" "$CLANG_TMP" "$COMBINED_OUT" "$BENCH_READY_BOOL" "$THROTTLE_BEFORE" "$THROTTLE_AFTER" <<'PY'
import json, sys

manifest_p, gcc_p, clang_p, out_p, ready_s, tb_s, ta_s = sys.argv[1:8]
manifest = json.load(open(manifest_p, encoding="utf-8"))
membw_gcc = json.load(open(gcc_p, encoding="utf-8"))
membw_clang = json.load(open(clang_p, encoding="utf-8"))
tb = json.loads(tb_s)
ta = json.loads(ta_s)

throttled = any(ta.get(k, 0) > tb.get(k, 0) for k in set(tb) | set(ta))
combined = {
    "schema": "kr-hw-bench/1",
    "captured_utc": manifest.get("captured_utc"),
    "bench_ready": (ready_s == "true"),
    "throttled": throttled,
    "throttle_before": tb,
    "throttle_after": ta,
    "manifest": manifest,
    "membw_gcc": membw_gcc,
    "membw_clang": membw_clang,
}
with open(out_p, "w", encoding="utf-8") as f:
    json.dump(combined, f, sort_keys=True, indent=2)
    f.write("\n")

# 打印人类可读摘要
print(f"\n=== Hardware Bench Summary ({out_p}) ===")
print(f"bench_ready={combined['bench_ready']}  throttled={throttled}")
for label, res in [("gcc", membw_gcc), ("clang", membw_clang)]:
    by_key = {(t["kind"], t["threads"], t["size_bytes"]): t for t in res["tests"] if not t["skipped"]}
    l1 = by_key.get(("read_bw", 1, 16384), {}).get("median", 0)
    l2 = by_key.get(("read_bw", 1, 131072), {}).get("median", 0)
    l3 = by_key.get(("read_bw", 1, 4194304), {}).get("median", 0)
    dram1 = by_key.get(("read_bw", 1, 134217728), {}).get("median", 0)
    dram4 = by_key.get(("read_bw", 4, 134217728), {}).get("median", 0)
    dram8 = by_key.get(("read_bw", 8, 134217728), {}).get("median", 0)
    lat = by_key.get(("latency", 1, 134217728), {}).get("median", 0)
    print(f"[{label}] read_bw 1T: L1={l1:.2f}, L2={l2:.2f}, L3={l3:.2f}, DRAM(128M)={dram1:.2f} GB/s | "
          f"4T={dram4:.2f}, 8T={dram8:.2f} GB/s | DRAM lat={lat:.2f} ns")
PY

rm -f "$GCC_TMP" "$CLANG_TMP"
echo "Wrote $COMBINED_OUT"
