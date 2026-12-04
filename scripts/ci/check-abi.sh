#!/usr/bin/env bash
# C ABI 头文件一致性检查脚本（在 Brief 110 引入 keyrag.h 前保持休眠 SKIP）。
set -euo pipefail

ROOT_DIR="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$ROOT_DIR"

HEADER="crates/kr-capi/include/keyrag.h"
RUST_SRC_DIR="crates/kr-capi/src"
SNAPSHOT="crates/kr-capi/abi/keyrag.h.snapshot"

if [[ ! -f "$HEADER" ]]; then
    echo "SKIP (dormant until Brief 110): no header yet"
    exit 0
fi

# 1. 使用 gcc 与 clang 进行 C11 严格语法检查
TMP_C="$(mktemp /tmp/kr-abi-check-XXXXXX.c)"
trap 'rm -f "$TMP_C"' EXIT
printf '#include "%s/%s"\nint main(void) { return 0; }\n' "$ROOT_DIR" "$HEADER" > "$TMP_C"

for cc in gcc clang; do
    if command -v "$cc" >/dev/null 2>&1; then
        "$cc" -std=c11 -fsyntax-only -Wall -Wextra -Werror -pedantic "$TMP_C"
    else
        echo "FAIL: compiler '$cc' not found" >&2
        exit 1
    fi
done

# 2-4. 校验函数集合、ABI 版本三元组及快照变更版本递增规则
python3 - "$HEADER" "$RUST_SRC_DIR" "$SNAPSHOT" <<'PY'
import glob
import os
import re
import sys

header_path, rust_dir, snapshot_path = sys.argv[1:4]
header_txt = open(header_path, "r", encoding="utf-8").read()

# 解析头文件中的 kr_* 函数声明（匹配 kr_name(params) ;）
c_fn_re = re.compile(r"\b(kr_[a-z0-9_]+)\s*\(([^;]*)\)\s*;")
c_sigs = {}
for name, args in c_fn_re.findall(header_txt):
    arg_s = args.strip()
    c_sigs[name] = 0 if arg_s in ("", "void") else len([a for a in arg_s.split(",") if a.strip()])
c_fns = set(c_sigs.keys())

# 解析 crates/kr-capi/src/**/*.rs 中的 pub extern "C" fn kr_* 及 #[no_mangle]
rust_fns = set()
rust_sigs = {}
rust_fn_re = re.compile(r'(#\[no_mangle\]\s*)?pub\s+extern\s+"C"\s+fn\s+(kr_[a-z0-9_]+)\s*\(([^)]*)\)')
rust_txt_all = []
for rs in sorted(glob.glob(os.path.join(rust_dir, "**", "*.rs"), recursive=True)):
    txt = open(rs, "r", encoding="utf-8").read()
    rust_txt_all.append(txt)
    for no_mangle, name, args in rust_fn_re.findall(txt):
        if not no_mangle:
            print(f"FAIL: missing #[no_mangle] on {name}", file=sys.stderr)
            sys.exit(1)
        rust_fns.add(name)
        arg_s = args.strip()
        rust_sigs[name] = 0 if not arg_s else len([a for a in arg_s.split(",") if a.strip()])
rust_combined = "\n".join(rust_txt_all)

if c_fns != rust_fns:
    only_c = sorted(c_fns - rust_fns)
    only_r = sorted(rust_fns - c_fns)
    print(f"FAIL: ABI function mismatch: only_in_header={only_c}, only_in_rust={only_r}", file=sys.stderr)
    sys.exit(1)

for name in sorted(c_fns):
    if c_sigs[name] != rust_sigs.get(name):
        print(f"FAIL: ABI param count mismatch for {name}: header={c_sigs[name]} != rust={rust_sigs.get(name)}", file=sys.stderr)
        sys.exit(1)

def parse_c_triple(txt):
    vals = {}
    for part in ("MAJOR", "MINOR", "PATCH"):
        m = re.search(rf"^\s*#\s*define\s+KR_ABI_VERSION_{part}\s+(\d+)\b", txt, re.M)
        if not m:
            return None
        vals[part] = int(m.group(1))
    return (vals["MAJOR"], vals["MINOR"], vals["PATCH"])

def parse_rust_triple(txt):
    vals = {}
    for part in ("MAJOR", "MINOR", "PATCH"):
        m = re.search(rf"\bconst\s+KR_ABI_VERSION_{part}\s*:\s*\w+\s*=\s*(\d+)\b", txt)
        if not m:
            return None
        vals[part] = int(m.group(1))
    return (vals["MAJOR"], vals["MINOR"], vals["PATCH"])

c_ver = parse_c_triple(header_txt)
r_ver = parse_rust_triple(rust_combined)
if c_ver is None or r_ver is None:
    print(f"FAIL: missing KR_ABI_VERSION_{{MAJOR,MINOR,PATCH}} (c={c_ver}, rust={r_ver})", file=sys.stderr)
    sys.exit(1)
if c_ver != r_ver:
    print(f"FAIL: ABI version mismatch: header={c_ver} != rust={r_ver}", file=sys.stderr)
    sys.exit(1)

if os.path.isfile(snapshot_path):
    snap_txt = open(snapshot_path, "r", encoding="utf-8").read()
    if snap_txt != header_txt:
        snap_ver = parse_c_triple(snap_txt)
        if snap_ver == c_ver:
            print(f"FAIL: header changed relative to {snapshot_path} but version triple {c_ver} was not bumped", file=sys.stderr)
            sys.exit(1)

print(f"PASS  ABI header check ({len(c_fns)} functions, version={c_ver[0]}.{c_ver[1]}.{c_ver[2]})")
PY
