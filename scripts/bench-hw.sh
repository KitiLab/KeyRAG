#!/usr/bin/env bash
# 硬件基准测试编排脚本：就绪轮询等待、冷却、交替运行 gcc/clang 并执行每点温度门控与总等待预算控制。
set -euo pipefail

if [[ "$(uname -s)" != "Linux" ]]; then
    echo "Linux only: see docs/MACOS.md" >&2
    exit 3
fi

ALLOW_NOT_READY=0
QUICK_FLAG=""
COOLDOWN=60
WAIT_READY_MINS=10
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
        --cooldown)
            COOLDOWN="${2:-60}"
            shift 2
            ;;
        --wait-ready)
            WAIT_READY_MINS="${2:-10}"
            shift 2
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
WAIT_SAMPLES_TMP="bench/results/.tmp-wait-${TS}.json"
COMBINED_OUT="bench/results/hw-${TS}.json"

mkdir -p bench/results/manifests

# 1. 就绪轮询等待（每 10 秒一次，最长 WAIT_READY_MINS 分钟）
WAIT_RC=0
python3 - "$PROFILE" "$MANIFEST_TMP" "$WAIT_SAMPLES_TMP" "$WAIT_READY_MINS" "$ALLOW_NOT_READY" <<'PY' || WAIT_RC=$?
import json
import subprocess
import sys
import time

profile, manifest_p, samples_p, wait_mins_s, allow_s = sys.argv[1:6]
max_wait_s = int(wait_mins_s) * 60
allow_not_ready = (allow_s == "1")

samples = []
t_start = time.monotonic()
ready = False

while True:
    elapsed = int(round(time.monotonic() - t_start))
    res = subprocess.run(
        ["python3", "scripts/hwcapture.py", "--profile", profile, "--out", manifest_p, "--check-bench-ready"],
        capture_output=True,
        text=True,
        check=False,
    )
    m = json.load(open(manifest_p, encoding="utf-8"))
    temp = m.get("thermal", {}).get("pkg_temp_c")
    avg1 = m.get("load", {}).get("avg1")
    p = m.get("power", {})
    ac = p.get("ac_online")
    bat = p.get("battery_percent")
    power_ok = (ac is not False) and (bat is None or bat >= 20)

    samples.append({"elapsed_s": elapsed, "pkg_temp_c": temp, "load_avg1": avg1})
    if res.returncode == 0 and power_ok:
        ready = True
        break
    if allow_not_ready or elapsed >= max_wait_s:
        if res.stderr:
            sys.stderr.write(res.stderr)
        break
    time.sleep(10)

with open(samples_p, "w", encoding="utf-8") as f:
    json.dump(samples, f)

if not ready and not allow_not_ready:
    print(f"\nStill not bench-ready after {max_wait_s}s. Last reading: pkg_temp_c={samples[-1]['pkg_temp_c']} C, load_avg1={samples[-1]['load_avg1']}", file=sys.stderr)
    print("\nelapsed_s | pkg_temp_c | load_avg1", file=sys.stderr)
    for s in samples:
        print(f"{s['elapsed_s']:9d} | {str(s['pkg_temp_c']):10s} | {str(s['load_avg1'])}", file=sys.stderr)
    ps_out = subprocess.check_output(["ps", "-eo", "pid,pcpu,pmem,etime,comm", "--sort=-pcpu"], text=True).splitlines()[:9]
    print("\nTop processes by CPU:", file=sys.stderr)
    for line in ps_out:
        print("  " + line, file=sys.stderr)
    sys.exit(2)
PY

if (( WAIT_RC != 0 )); then
    rm -f "$WAIT_SAMPLES_TMP"
    exit "$WAIT_RC"
fi

BENCH_READY_BOOL="true"
if (( ALLOW_NOT_READY == 1 )); then
    # 检查最后一次采集是否就绪
    BENCH_READY_BOOL="$(python3 -c "import json; print('true' if json.load(open('$MANIFEST_TMP'))['bench_ready']['ready'] else 'false')")"
fi

# 2. 预检后冷却等待
if (( COOLDOWN > 0 )); then
    echo "Cooldown: sleeping ${COOLDOWN}s before starting benchmark..."
    sleep "$COOLDOWN"
fi

# 3. 编译并自检
make -C kernels/bench both
./target/kr-bench/membw-gcc --selftest
./target/kr-bench/membw-clang --selftest

# 4. 计算 CPU 亲和列表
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

# 5. 交替执行每个测试点（gcc/clang 轮流先跑），带 62°C 温度门控（单点<=90s，总等待预算<=600s）
python3 - "$MANIFEST_TMP" "$WAIT_SAMPLES_TMP" "$COMBINED_OUT" "$BENCH_READY_BOOL" "$CPU_LIST" "$QUICK_FLAG" <<'PY'
import json
import subprocess
import sys
import time
from pathlib import Path

manifest_p, samples_p, out_p, ready_s, cpu_list, quick_flag = sys.argv[1:7]
manifest = json.load(open(manifest_p, encoding="utf-8"))
wait_samples = json.load(open(samples_p, encoding="utf-8"))

def find_pkg_temp_path():
    for z in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        t = z / "type"
        if t.is_file() and t.read_text().strip() == "x86_pkg_temp":
            return z / "temp"
    return None

PKG_TEMP_PATH = find_pkg_temp_path()

def read_pkg_temp_c():
    if PKG_TEMP_PATH is None:
        return None
    try:
        return round(int(PKG_TEMP_PATH.read_text().strip()) / 1000.0, 2)
    except Exception:
        return None

def read_avg_mhz():
    vals = []
    for p in sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_cur_freq")):
        try:
            vals.append(int(p.read_text().strip()) / 1000.0)
        except Exception:
            pass
    return round(sum(vals) / len(vals), 2) if vals else None

def read_throttles():
    counts = {}
    for p in sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*")):
        f = p / "thermal_throttle" / "core_throttle_count"
        if f.is_file():
            try:
                counts[p.name] = int(f.read_text().strip())
            except Exception:
                pass
    return counts

TOTAL_WAIT_BUDGET_S = 600
total_wait_s = 0

def thermal_gate():
    global total_wait_s
    wait_s = 0
    t = read_pkg_temp_c()
    while t is not None and t > 62.0 and wait_s < 90 and total_wait_s < TOTAL_WAIT_BUDGET_S:
        time.sleep(5)
        wait_s += 5
        total_wait_s += 5
        t = read_pkg_temp_c()
    hot = (t is not None and t > 62.0)
    return wait_s, hot

points_raw = subprocess.check_output(
    ["./target/kr-bench/membw-gcc", "--list-points"], text=True
).splitlines()
points = [p.strip() for p in points_raw if p.strip()]

gcc_meta = None
clang_meta = None
gcc_tests = []
clang_tests = []

for idx, pt in enumerate(points):
    order = ("gcc", "clang") if idx % 2 == 0 else ("clang", "gcc")
    for comp in order:
        wait_s, hot = thermal_gate()
        temp_before = read_pkg_temp_c()
        mhz_before = read_avg_mhz()
        thr_before = read_throttles()

        cmd = [
            "taskset", "-c", cpu_list,
            f"./target/kr-bench/membw-{comp}",
            "--cpus", cpu_list,
            "--only", pt,
        ]
        if quick_flag:
            cmd.append(quick_flag)
        out_json = subprocess.check_output(cmd, text=True)
        parsed = json.loads(out_json)

        temp_after = read_pkg_temp_c()
        mhz_after = read_avg_mhz()
        thr_after = read_throttles()
        throttled = any(thr_after.get(k, 0) > thr_before.get(k, 0) for k in set(thr_before) | set(thr_after))

        if comp == "gcc" and gcc_meta is None:
            gcc_meta = {k: v for k, v in parsed.items() if k != "tests"}
        elif comp == "clang" and clang_meta is None:
            clang_meta = {k: v for k, v in parsed.items() if k != "tests"}

        entry = dict(parsed["tests"][0])
        entry.update({
            "compiler": parsed.get("compiler", comp),
            "temp_before_c": temp_before,
            "temp_after_c": temp_after,
            "mhz_before": mhz_before,
            "mhz_after": mhz_after,
            "wait_s": wait_s,
            "hot": hot,
            "throttled": throttled,
        })
        if comp == "gcc":
            gcc_tests.append(entry)
        else:
            clang_tests.append(entry)

gcc_doc = dict(gcc_meta or {})
gcc_doc["tests"] = gcc_tests
clang_doc = dict(clang_meta or {})
clang_doc["tests"] = clang_tests

any_throttled = any(t["throttled"] for t in gcc_tests + clang_tests)
any_hot = any(t["hot"] for t in gcc_tests + clang_tests)

combined = {
    "schema": "kr-hw-bench/1",
    "captured_utc": manifest.get("captured_utc"),
    "bench_ready": (ready_s == "true"),
    "throttled": any_throttled,
    "hot": any_hot,
    "total_wait_s": total_wait_s,
    "wait_samples": wait_samples,
    "manifest": manifest,
    "membw_gcc": gcc_doc,
    "membw_clang": clang_doc,
}

with open(out_p, "w", encoding="utf-8") as f:
    json.dump(combined, f, sort_keys=True, indent=2)
    f.write("\n")

hot_cnt = sum(1 for t in gcc_tests + clang_tests if t["hot"])
thr_cnt = sum(1 for t in gcc_tests + clang_tests if t["throttled"])
print(f"\n=== Hardware Bench Summary ({out_p}) ===")
print(f"bench_ready={combined['bench_ready']}  total_wait_s={total_wait_s}  hot_points={hot_cnt}  throttled_points={thr_cnt}")
for label, res in [("gcc", gcc_doc), ("clang", clang_doc)]:
    by_key = {(t["kind"], t["threads"], t["size_bytes"]): t for t in res["tests"] if not t["skipped"]}
    l1 = by_key.get(("read_bw", 1, 16384), {}).get("median", 0)
    l2 = by_key.get(("read_bw", 1, 131072), {}).get("median", 0)
    l3 = by_key.get(("read_bw", 1, 4194304), {}).get("median", 0)
    d1 = by_key.get(("read_bw", 1, 134217728), {}).get("median", 0)
    d4 = by_key.get(("read_bw", 4, 134217728), {}).get("median", 0)
    d8 = by_key.get(("read_bw", 8, 134217728), {}).get("median", 0)
    lat = by_key.get(("latency", 1, 134217728), {}).get("median", 0)
    print(f"[{label}] read_bw 1T: L1={l1:.2f}, L2={l2:.2f}, L3={l3:.2f}, DRAM(128M)={d1:.2f} GB/s | "
          f"4T={d4:.2f}, 8T={d8:.2f} GB/s | DRAM lat={lat:.2f} ns")
PY

rm -f "$WAIT_SAMPLES_TMP"
echo "Wrote $COMBINED_OUT"
