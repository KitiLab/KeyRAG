#!/usr/bin/env python3
"""硬件与环境指纹采集工具（仅使用 Python 标准库）。"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

TARGET_FLAGS = (
    "sse4_2",
    "avx",
    "avx2",
    "fma",
    "bmi1",
    "bmi2",
    "popcnt",
    "avx512f",
    "avx512vnni",
    "avx_vnni",
    "aes",
)


def read_text_safe(path: str | Path) -> str | None:
    """安全读取文本文件，缺失或不可读时返回 None。"""
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def run_cmd_safe(args: list[str], timeout: float = 5.0) -> str | None:
    """安全执行外部命令并返回标准输出首行或全文，失败返回 None。"""
    try:
        res = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if res.returncode != 0:
            return None
        return res.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def parse_cpuinfo_flags(text: str | None) -> dict[str, bool]:
    """从 /proc/cpuinfo 文本中解析目标指令集标志位。"""
    present: set[str] = set()
    if text:
        for line in text.splitlines():
            if line.lower().startswith("flags"):
                _, _, rhs = line.partition(":")
                present.update(rhs.strip().split())
                break
    return {flag: (flag in present) for flag in TARGET_FLAGS}


def parse_cpuinfo_meta(text: str | None) -> dict[str, Any]:
    """从 /proc/cpuinfo 解析 CPU 基础标识字段。"""
    meta: dict[str, Any] = {
        "model": None,
        "vendor": None,
        "family": None,
        "model_id": None,
        "stepping": None,
    }
    if not text:
        return meta
    for line in text.splitlines():
        if not line.strip():
            break
        key, sep, val = line.partition(":")
        if not sep:
            continue
        k = key.strip().lower()
        v = val.strip()
        if k == "model name" and meta["model"] is None:
            meta["model"] = v
        elif k == "vendor_id" and meta["vendor"] is None:
            meta["vendor"] = v
        elif k == "cpu family" and meta["family"] is None:
            meta["family"] = _to_int(v)
        elif k == "model" and meta["model_id"] is None:
            meta["model_id"] = _to_int(v)
        elif k == "stepping" and meta["stepping"] is None:
            meta["stepping"] = _to_int(v)
    return meta


def parse_lscpu_output(text: str | None) -> dict[str, Any]:
    """从 lscpu 输出解析拓扑与频率摘要。"""
    out: dict[str, Any] = {
        "sockets": None,
        "cores_physical": None,
        "threads": None,
        "max_mhz": None,
        "base_mhz": None,
    }
    if not text:
        return out
    kv: dict[str, str] = {}
    for line in text.splitlines():
        k, sep, v = line.partition(":")
        if sep:
            kv[k.strip().lower()] = v.strip()
    sockets = _to_int(kv.get("socket(s)"))
    cores_per_socket = _to_int(kv.get("core(s) per socket"))
    threads = _to_int(kv.get("cpu(s)"))
    out["sockets"] = sockets
    if sockets is not None and cores_per_socket is not None:
        out["cores_physical"] = sockets * cores_per_socket
    out["threads"] = threads
    out["max_mhz"] = _to_float(kv.get("cpu max mhz"))
    return out


def parse_cache_size_kib(text: str | None) -> int | None:
    """将 sysfs 缓存大小字符串（如 '32K'、'6144K'、'6M'）转换为 KiB 整数。"""
    if not text:
        return None
    s = text.strip().upper()
    m = re.fullmatch(r"(\d+)\s*([KMG]?)", s)
    if not m:
        return None
    val = int(m.group(1))
    unit = m.group(2)
    if unit in ("", "K"):
        return val
    if unit == "M":
        return val * 1024
    if unit == "G":
        return val * 1024 * 1024
    return None


def parse_cpu_list(text: str | None) -> list[int]:
    """解析 Linux CPU 列表字符串（支持 '0,4' 和 '0-3' 混合格式）。"""
    if not text:
        return []
    result: list[int] = []
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, _, hi_s = part.partition("-")
            lo, hi = _to_int(lo_s), _to_int(hi_s)
            if lo is not None and hi is not None and lo <= hi:
                result.extend(range(lo, hi + 1))
        else:
            v = _to_int(part)
            if v is not None:
                result.append(v)
    return sorted(set(result))


def parse_no_turbo(text: str | None) -> bool | None:
    """解析 intel_pstate/no_turbo（'0' 表示开启睿频，'1' 表示关闭）。"""
    if text is None:
        return None
    val = _to_int(text)
    if val is None:
        return None
    return val == 0


def parse_ac_online(text: str | None) -> bool | None:
    """解析电源 online 文件（'1' 为接入交流电，'0' 为未接入）。"""
    if text is None:
        return None
    val = _to_int(text)
    if val is None:
        return None
    return val == 1


def parse_meminfo(text: str | None) -> dict[str, int | None]:
    """从 /proc/meminfo 解析总内存与交换空间（KiB）。"""
    res: dict[str, int | None] = {"total_kib": None, "swap_total_kib": None}
    if not text:
        return res
    for line in text.splitlines():
        k, sep, v = line.partition(":")
        if not sep:
            continue
        kl = k.strip()
        num = _to_int(v.strip().split()[0]) if v.strip() else None
        if kl == "MemTotal":
            res["total_kib"] = num
        elif kl == "SwapTotal":
            res["swap_total_kib"] = num
    return res


def parse_thp_enabled(text: str | None) -> str | None:
    """从 transparent_hugepage/enabled 提取当前方括号选中的模式。"""
    if not text:
        return None
    m = re.search(r"\[([^\]]+)\]", text)
    return m.group(1) if m else text.strip()


def parse_os_release(text: str | None) -> dict[str, str | None]:
    """解析 /etc/os-release 中的系统名称与版本。"""
    res: dict[str, str | None] = {"name": None, "version": None}
    if not text:
        return res
    kv: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        kv[k.strip()] = v.strip().strip('"').strip("'")
    res["name"] = kv.get("NAME")
    res["version"] = kv.get("VERSION_ID") or kv.get("VERSION")
    return res


def parse_loadavg(text: str | None) -> dict[str, float | None]:
    """解析 /proc/loadavg 前三项负载均值。"""
    res: dict[str, float | None] = {"avg1": None, "avg5": None, "avg15": None}
    if not text:
        return res
    parts = text.split()
    if len(parts) >= 3:
        res["avg1"] = _to_float(parts[0])
        res["avg5"] = _to_float(parts[1])
        res["avg15"] = _to_float(parts[2])
    return res


def parse_mountinfo_for_path(mounts_text: str | None, target_path: str) -> tuple[str | None, str | None]:
    """从 /proc/mounts 匹配目标路径所属的最长挂载点及其文件系统类型与选项。"""
    if not mounts_text:
        return None, None
    resolved = os.path.realpath(target_path)
    best_len = -1
    best_fs: str | None = None
    best_opts: str | None = None
    for line in mounts_text.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        mp = parts[1].replace("\\040", " ")
        fstype = parts[2]
        opts = parts[3]
        if resolved == mp or (mp == "/") or resolved.startswith(mp.rstrip("/") + "/"):
            if len(mp) > best_len:
                best_len = len(mp)
                best_fs = fstype
                best_opts = opts
    return best_fs, best_opts


def evaluate_bench_ready(manifest: dict[str, Any]) -> dict[str, Any]:
    """评估当前机器是否满足基准测试就绪条件。"""
    checks: list[dict[str, Any]] = []

    ac = manifest.get("power", {}).get("ac_online")
    checks.append(
        {
            "name": "ac_online",
            "ok": ac is True,
            "detail": f"ac_online={ac}",
        }
    )

    govs = manifest.get("frequency", {}).get("governor_by_cpu") or {}
    power_prof = manifest.get("frequency", {}).get("power_profile")
    gov_ok = (bool(govs) and all(v == "performance" for v in govs.values())) or (
        power_prof == "performance"
    )
    unique_govs = sorted(set(govs.values())) if govs else []
    checks.append(
        {
            "name": "governor",
            "ok": gov_ok,
            "detail": f"governors={unique_govs}, power_profile={power_prof}",
        }
    )

    avg1 = manifest.get("load", {}).get("avg1")
    load_ok = avg1 is not None and avg1 < 1.0
    checks.append(
        {
            "name": "load_avg1",
            "ok": load_ok,
            "detail": f"avg1={avg1} (threshold < 1.0)",
        }
    )

    pkg_temp = manifest.get("thermal", {}).get("pkg_temp_c")
    if pkg_temp is None:
        checks.append(
            {
                "name": "pkg_temp_c",
                "ok": True,
                "detail": "unreadable (warn only)",
            }
        )
    else:
        checks.append(
            {
                "name": "pkg_temp_c",
                "ok": pkg_temp < 62.0,
                "detail": f"pkg_temp_c={pkg_temp} (threshold < 62.0)",
            }
        )

    ready = all(c["ok"] for c in checks)
    return {"ready": ready, "checks": checks}


def _to_int(val: str | None) -> int | None:
    if val is None:
        return None
    try:
        return int(val.strip())
    except ValueError:
        return None


def _to_float(val: str | None) -> float | None:
    if val is None:
        return None
    try:
        return float(val.strip())
    except ValueError:
        return None


def _collect_cache() -> dict[str, int | None]:
    cache = {
        "l1d_kib_per_core": None,
        "l1i_kib_per_core": None,
        "l2_kib_per_core": None,
        "l3_kib_shared": None,
        "line_bytes": None,
    }
    base = Path("/sys/devices/system/cpu/cpu0/cache")
    if not base.is_dir():
        return cache
    for idx_dir in sorted(base.glob("index*")):
        level = _to_int(read_text_safe(idx_dir / "level"))
        ctype = (read_text_safe(idx_dir / "type") or "").lower()
        size_kib = parse_cache_size_kib(read_text_safe(idx_dir / "size"))
        line_bytes = _to_int(read_text_safe(idx_dir / "coherency_line_size"))
        if line_bytes is not None and cache["line_bytes"] is None:
            cache["line_bytes"] = line_bytes
        if level == 1 and ctype == "data":
            cache["l1d_kib_per_core"] = size_kib
        elif level == 1 and ctype == "instruction":
            cache["l1i_kib_per_core"] = size_kib
        elif level == 2:
            cache["l2_kib_per_core"] = size_kib
        elif level == 3:
            cache["l3_kib_shared"] = size_kib
    return cache


def _collect_topology() -> dict[str, dict[str, list[int]]]:
    core_to_threads: dict[str, list[int]] = {}
    cpu_base = Path("/sys/devices/system/cpu")
    if not cpu_base.is_dir():
        return {"core_to_threads": core_to_threads}
    seen_groups: set[tuple[int, ...]] = set()
    cpu_dirs = sorted(
        (p for p in cpu_base.glob("cpu[0-9]*") if p.is_dir()),
        key=lambda p: int(p.name[3:]),
    )
    core_idx = 0
    for cdir in cpu_dirs:
        siblings = parse_cpu_list(read_text_safe(cdir / "topology" / "thread_siblings_list"))
        if not siblings:
            continue
        key = tuple(siblings)
        if key not in seen_groups:
            seen_groups.add(key)
            core_to_threads[str(core_idx)] = siblings
            core_idx += 1
    return {"core_to_threads": core_to_threads}


def _collect_frequency() -> dict[str, Any]:
    cpu_base = Path("/sys/devices/system/cpu")
    cpu_dirs = sorted(
        (p for p in cpu_base.glob("cpu[0-9]*") if p.is_dir()),
        key=lambda p: int(p.name[3:]),
    )
    driver = read_text_safe(cpu_base / "cpu0" / "cpufreq" / "scaling_driver")
    epp = read_text_safe(cpu_base / "cpu0" / "cpufreq" / "energy_performance_preference")
    base_khz = _to_int(read_text_safe(cpu_base / "cpu0" / "cpufreq" / "base_frequency"))
    min_khz = _to_int(read_text_safe(cpu_base / "cpu0" / "cpufreq" / "cpuinfo_min_freq"))
    max_khz = _to_int(read_text_safe(cpu_base / "cpu0" / "cpufreq" / "cpuinfo_max_freq"))

    gov_by_cpu: dict[str, str | None] = {}
    cur_mhz_vals: list[float] = []
    for cdir in cpu_dirs:
        gov = read_text_safe(cdir / "cpufreq" / "scaling_governor")
        if gov is not None:
            gov_by_cpu[cdir.name] = gov
        cur_khz = _to_int(read_text_safe(cdir / "cpufreq" / "scaling_cur_freq"))
        if cur_khz is not None:
            cur_mhz_vals.append(cur_khz / 1000.0)

    turbo_enabled = parse_no_turbo(read_text_safe(cpu_base / "intel_pstate" / "no_turbo"))
    power_profile = run_cmd_safe(["powerprofilesctl", "get"]) if shutil.which("powerprofilesctl") else None

    return {
        "driver": driver,
        "governor_by_cpu": gov_by_cpu,
        "min_mhz": round(min_khz / 1000.0, 2) if min_khz is not None else None,
        "max_mhz": round(max_khz / 1000.0, 2) if max_khz is not None else None,
        "cur_mhz_avg": round(sum(cur_mhz_vals) / len(cur_mhz_vals), 2) if cur_mhz_vals else None,
        "turbo_enabled": turbo_enabled,
        "epp": epp,
        "power_profile": power_profile,
        "_base_mhz": round(base_khz / 1000.0, 2) if base_khz is not None else None,
    }


def _collect_thermal() -> dict[str, Any]:
    pkg_temp_c: float | None = None
    therm_base = Path("/sys/class/thermal")
    if therm_base.is_dir():
        for zdir in sorted(therm_base.glob("thermal_zone*")):
            ztype = read_text_safe(zdir / "type")
            if ztype == "x86_pkg_temp":
                mdeg = _to_int(read_text_safe(zdir / "temp"))
                if mdeg is not None:
                    pkg_temp_c = round(mdeg / 1000.0, 2)
                break

    throttle_counts: dict[str, int] = {}
    cpu_base = Path("/sys/devices/system/cpu")
    if cpu_base.is_dir():
        for cdir in sorted((p for p in cpu_base.glob("cpu[0-9]*") if p.is_dir()), key=lambda p: int(p.name[3:])):
            cnt = _to_int(read_text_safe(cdir / "thermal_throttle" / "core_throttle_count"))
            if cnt is not None:
                throttle_counts[cdir.name] = cnt

    return {
        "pkg_temp_c": pkg_temp_c,
        "throttle_counts": throttle_counts,
        "throttle_counts_note": "cumulative since boot, informational",
    }


def _collect_power() -> dict[str, Any]:
    ac_online: bool | None = None
    battery_percent: int | None = None
    ps_base = Path("/sys/class/power_supply")
    if ps_base.is_dir():
        for pdir in sorted(ps_base.iterdir()):
            ptype = (read_text_safe(pdir / "type") or "").lower()
            if ptype == "mains" and ac_online is None:
                ac_online = parse_ac_online(read_text_safe(pdir / "online"))
            elif ptype == "battery" and battery_percent is None:
                battery_percent = _to_int(read_text_safe(pdir / "capacity"))
    return {"ac_online": ac_online, "battery_percent": battery_percent}


def _collect_toolchain() -> dict[str, str | None]:
    cmds = {
        "rustc": ["rustc", "--version"],
        "cargo": ["cargo", "--version"],
        "gcc": ["gcc", "--version"],
        "clang": ["clang", "--version"],
        "python3": ["python3", "--version"],
        "make": ["make", "--version"],
    }
    res: dict[str, str | None] = {}
    for name, argv in cmds.items():
        if not shutil.which(argv[0]):
            res[name] = None
            continue
        out = run_cmd_safe(argv)
        res[name] = out.splitlines()[0] if out else None
    return res


def collect_manifest(profile: str = "unnamed", repo_dir: str = ".") -> dict[str, Any]:
    """采集完整的硬件与环境清单字典。"""
    captured_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    prof = profile or "unnamed"
    if not sys.platform.startswith("linux"):
        return {
            "schema": "kr-hw-manifest/1",
            "captured_utc": captured_utc,
            "profile": prof,
            "cpu": {
                "model": None,
                "vendor": None,
                "family": None,
                "model_id": None,
                "stepping": None,
                "sockets": None,
                "cores_physical": None,
                "threads": None,
                "base_mhz": None,
                "max_mhz": None,
                "flags": {flag: None for flag in TARGET_FLAGS},
            },
            "cache": {
                "l1d_kib_per_core": None,
                "l1i_kib_per_core": None,
                "l2_kib_per_core": None,
                "l3_kib_shared": None,
                "line_bytes": None,
            },
            "topology": {
                "sockets": None,
                "cores_physical": None,
                "threads": None,
                "numa_nodes": None,
                "smt_siblings": None,
            },
            "frequency": {
                "governor_by_cpu": None,
                "power_profile": None,
                "no_turbo": None,
                "cur_mhz_by_cpu": None,
                "min_mhz": None,
                "max_mhz": None,
            },
            "thermal": {
                "pkg_temp_c": None,
                "throttle_counts": None,
                "throttle_counts_note": "unsupported platform",
            },
            "power": {"ac_online": None, "battery_percent": None},
            "memory": {
                "total_kib": None,
                "swap_total_kib": None,
                "thp": None,
                "channels": None,
            },
            "kernel": {"release": None, "arch": None},
            "os": {"name": None, "version": None},
            "storage": {
                "repo_fs_type": None,
                "repo_fs_mount_options": None,
                "tmpfs_path": None,
                "tmpfs_free_kib": None,
            },
            "toolchain": None,
            "load": {"avg1": None, "avg5": None, "avg15": None},
            "bench_ready": {
                "ready": False,
                "reason": "unsupported platform",
                "checks": [
                    {
                        "name": "platform",
                        "ok": False,
                        "detail": f"unsupported platform: {sys.platform}",
                    }
                ],
            },
        }

    cpuinfo_text = read_text_safe("/proc/cpuinfo")
    cpu_meta = parse_cpuinfo_meta(cpuinfo_text)
    cpu_flags = parse_cpuinfo_flags(cpuinfo_text)
    lscpu_meta = parse_lscpu_output(run_cmd_safe(["lscpu"]))

    freq_raw = _collect_frequency()
    base_mhz = freq_raw.pop("_base_mhz", None)
    max_mhz = lscpu_meta["max_mhz"] if lscpu_meta["max_mhz"] is not None else freq_raw["max_mhz"]

    meminfo = parse_meminfo(read_text_safe("/proc/meminfo"))
    thp = parse_thp_enabled(read_text_safe("/sys/kernel/mm/transparent_hugepage/enabled"))

    uname_res = platform.uname()
    os_rel = parse_os_release(read_text_safe("/etc/os-release"))

    mounts_text = read_text_safe("/proc/mounts")
    repo_fs_type, repo_fs_opts = parse_mountinfo_for_path(mounts_text, repo_dir)
    tmpfs_free_kib: int | None = None
    if Path("/dev/shm").exists():
        try:
            st = os.statvfs("/dev/shm")
            tmpfs_free_kib = (st.f_bavail * st.f_frsize) // 1024
        except OSError:
            tmpfs_free_kib = None

    manifest: dict[str, Any] = {
        "schema": "kr-hw-manifest/1",
        "captured_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "profile": profile or "unnamed",
        "cpu": {
            "model": cpu_meta["model"],
            "vendor": cpu_meta["vendor"],
            "family": cpu_meta["family"],
            "model_id": cpu_meta["model_id"],
            "stepping": cpu_meta["stepping"],
            "sockets": lscpu_meta["sockets"],
            "cores_physical": lscpu_meta["cores_physical"],
            "threads": lscpu_meta["threads"],
            "base_mhz": base_mhz,
            "max_mhz": max_mhz,
            "flags": cpu_flags,
        },
        "cache": _collect_cache(),
        "topology": _collect_topology(),
        "frequency": freq_raw,
        "thermal": _collect_thermal(),
        "power": _collect_power(),
        "memory": {
            "total_kib": meminfo["total_kib"],
            "swap_total_kib": meminfo["swap_total_kib"],
            "thp": thp,
            "channels": None,
        },
        "kernel": {
            "release": uname_res.release or None,
            "arch": uname_res.machine or None,
        },
        "os": os_rel,
        "storage": {
            "repo_fs_type": repo_fs_type,
            "repo_fs_mount_options": repo_fs_opts,
            "tmpfs_path": "/dev/shm",
            "tmpfs_free_kib": tmpfs_free_kib,
        },
        "toolchain": _collect_toolchain(),
        "load": parse_loadavg(read_text_safe("/proc/loadavg")),
    }
    manifest["bench_ready"] = evaluate_bench_ready(manifest)
    return manifest


def print_bench_fix_instructions(bench_ready: dict[str, Any]) -> None:
    """以纯文本形式打印基准测试就绪修复建议（绝不自动执行）。"""
    if bench_ready.get("reason") == "unsupported platform":
        print("Machine is NOT bench-ready: unsupported platform (Linux only; see docs/MACOS.md)", file=sys.stderr)
        return
    print("Machine is NOT bench-ready:", file=sys.stderr)
    for chk in bench_ready.get("checks", []):
        if not chk.get("ok"):
            print(f"  - {chk['name']}: {chk['detail']}", file=sys.stderr)
    print("\nSuggested fixes (text only, not executed):", file=sys.stderr)
    print('  1. "echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor"', file=sys.stderr)
    print('  2. "powerprofilesctl set performance" (undo: "powerprofilesctl set balanced")', file=sys.stderr)
    print(
        '  3. alternative: "sudo cpupower frequency-set -g performance" '
        '(undo: "sudo cpupower frequency-set -g powerprofile-default or powersave")',
        file=sys.stderr,
    )
    print('  4. "plug in AC power", "wait for pkg_temp_c < 62.0 C", "close heavy applications (load avg1 < 1.0)"', file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Capture KeyRAG hardware and environment manifest.")
    parser.add_argument("--out", help="Output JSON file path.")
    parser.add_argument("--profile", default="unnamed", help="Hardware profile name.")
    parser.add_argument(
        "--check-bench-ready",
        action="store_true",
        help="Evaluate bench-ready checks and exit 2 if not ready.",
    )
    parser.add_argument("--print", dest="print_json", action="store_true", help="Print JSON to stdout.")
    args = parser.parse_args(argv)

    manifest = collect_manifest(profile=args.profile)
    payload = json.dumps(manifest, sort_keys=True, indent=2) + "\n"

    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = Path(args.out) if args.out else Path(f"bench/results/manifests/hw-{ts}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(payload, encoding="utf-8")

    if args.print_json:
        sys.stdout.write(payload)

    if args.check_bench_ready:
        if not manifest["bench_ready"]["ready"]:
            print_bench_fix_instructions(manifest["bench_ready"])
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
