#!/usr/bin/env bash
# 仓库策略门禁脚本：检查 R1-R7 合规性（零依赖、unsafe 隔离、大文件/产物、密钥泄露、必需文档、工作流固定 SHA 与最小权限）。
set -euo pipefail

ROOT_DIR="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$ROOT_DIR"

FAILED=0

report_pass() {
    printf "PASS  %s: %s\n" "$1" "$2"
}

report_fail() {
    FAILED=1
    printf "FAIL  %s: %s\n" "$1" "$2"
}

# R1: 零 crates.io / git 依赖检查（仅允许 workspace 内 kr-* path 依赖）
if python3 - <<'PY'
import glob
import sys
import tomllib

bad = []
toml_files = ["Cargo.toml"] + sorted(glob.glob("crates/*/Cargo.toml"))

def check_dep_table(path, section, tbl):
    if not isinstance(tbl, dict):
        return
    for name, spec in tbl.items():
        if isinstance(spec, dict):
            has_path = "path" in spec
            has_git = "git" in spec
            has_reg = "registry" in spec
            has_ver = "version" in spec
            if name.startswith("kr-") and has_path and not has_git and not has_reg and not has_ver:
                continue
        bad.append(f"{path} [{section}] {name}={spec!r}")

for p in toml_files:
    try:
        with open(p, "rb") as f:
            data = tomllib.load(f)
    except FileNotFoundError:
        continue
    for sec in ("dependencies", "dev-dependencies", "build-dependencies"):
        check_dep_table(p, sec, data.get(sec))
    ws = data.get("workspace", {})
    if isinstance(ws, dict):
        check_dep_table(p, "workspace.dependencies", ws.get("dependencies"))
    target = data.get("target", {})
    if isinstance(target, dict):
        for tname, ttbl in target.items():
            if isinstance(ttbl, dict):
                for sec in ("dependencies", "dev-dependencies", "build-dependencies"):
                    check_dep_table(p, f"target.{tname}.{sec}", ttbl.get(sec))

if bad:
    for item in bad:
        print(f"  violation: {item}", file=sys.stderr)
    sys.exit(1)
PY
then
    report_pass "R1" "zero crates.io/git dependencies"
else
    report_fail "R1" "disallowed dependency found in Cargo.toml"
fi

# R2: Cargo.lock 不得包含 source = 行
if [[ -f Cargo.lock ]]; then
    if grep -n '^source =' Cargo.lock >/dev/null 2>&1; then
        report_fail "R2" "Cargo.lock contains 'source =' line"
    else
        report_pass "R2" "Cargo.lock has no external source"
    fi
else
    report_pass "R2" "Cargo.lock absent (no external sources)"
fi

# R3: crates/**/*.rs 中 unsafe 仅允许出现在 kr-kernels、kr-capi、kr-format/src/mmap*.rs（含 unsafe_code 的行豁免）
if python3 - <<'PY'
import re
import subprocess
import sys

files = subprocess.check_output(["git", "ls-files", "crates"], text=True).splitlines()
bad = []
word_re = re.compile(r"\bunsafe\b")

for p in files:
    if not p.endswith(".rs"):
        continue
    allowed = (
        p.startswith("crates/kr-kernels/")
        or p.startswith("crates/kr-capi/")
        or (p.startswith("crates/kr-format/src/mmap") and p.endswith(".rs"))
    )
    if allowed:
        continue
    try:
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            for lineno, line in enumerate(f, 1):
                if "unsafe_code" in line:
                    continue
                if word_re.search(line):
                    bad.append(f"{p}:{lineno}: {line.strip()}")
    except OSError:
        pass

if bad:
    for b in bad:
        print(f"  violation: {b}", file=sys.stderr)
    sys.exit(1)
PY
then
    report_pass "R3" "unsafe quarantined to allowed crates/modules"
else
    report_fail "R3" "unsafe found outside kr-kernels, kr-capi, and kr-format/src/mmap*.rs"
fi

# R4: 禁止跟踪二进制/产物扩展名或超过 1 MiB 的文件
if python3 - <<'PY'
import os
import subprocess
import sys

bad_exts = (".o", ".so", ".a", ".krseg", ".krm", ".bin", ".db", ".sqlite")
max_bytes = 1024 * 1024
files = subprocess.check_output(["git", "ls-files"], text=True).splitlines()
bad = []

for p in files:
    if not os.path.isfile(p):
        continue
    if p.endswith(bad_exts):
        bad.append(f"disallowed extension: {p}")
    sz = os.path.getsize(p)
    if sz > max_bytes:
        bad.append(f"exceeds 1 MiB ({sz} bytes): {p}")

if bad:
    for b in bad:
        print(f"  violation: {b}", file=sys.stderr)
    sys.exit(1)
PY
then
    report_pass "R4" "no disallowed binary extensions or >1 MiB tracked files"
else
    report_fail "R4" "disallowed tracked file or >1 MiB file detected"
fi

# R5: 密钥扫描（模式由片段拼接，避免脚本自匹配）
if python3 - <<'PY'
import re
import subprocess
import sys

patterns = [
    re.compile("gho" + "_" + r"[A-Za-z0-9]{20,}"),
    re.compile("ghp" + "_" + r"[A-Za-z0-9]{20,}"),
    re.compile("github_" + "pat_"),
    re.compile("AK" + "IA" + r"[A-Z0-9]{16}"),
    re.compile("-----BEGIN " + r"(?:[A-Z0-9 ]+ )?PRIVATE KEY" + "-----"),
]

files = subprocess.check_output(["git", "ls-files"], text=True).splitlines()
bad = []
for p in files:
    try:
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            for lineno, line in enumerate(f, 1):
                for pat in patterns:
                    if pat.search(line):
                        bad.append(f"{p}:{lineno}")
                        break
    except OSError:
        pass

if bad:
    for b in bad:
        print(f"  secret pattern match: {b}", file=sys.stderr)
    sys.exit(1)
PY
then
    report_pass "R5" "no secret patterns in tracked files"
else
    report_fail "R5" "potential secret pattern found in tracked files"
fi

# R6: 必需文档与决策记录存在性检查
R6_MISSING=()
for req in LICENSE NOTICE README.md AGENTS.md PLAN.md SPEC.md docs/decisions/0001-dependency-policy.md; do
    if [[ ! -f "$req" ]]; then
        R6_MISSING+=("$req")
    fi
done
if (( ${#R6_MISSING[@]} == 0 )); then
    report_pass "R6" "all required governance files exist"
else
    report_fail "R6" "missing required files: ${R6_MISSING[*]}"
fi

# R7: GitHub Actions 工作流固定 40 位 hex SHA（含版本注释）及顶层最小权限检查
if python3 - <<'PY'
import glob
import re
import sys

workflows = sorted(glob.glob(".github/workflows/*.yml") + glob.glob(".github/workflows/*.yaml"))
uses_re = re.compile(r"^\s*(?:-\s*)?uses:\s*([^\s#]+)(?:\s+#\s*(.+))?$")
sha_re = re.compile(r"^[^@]+@[0-9a-f]{40}$")
bad = []

for wf in workflows:
    with open(wf, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()

    # 检查顶层 permissions 块是否仅授予 contents: read
    top_perms = {}
    in_perm = False
    for line in lines:
        if re.match(r"^permissions:\s*$", line):
            in_perm = True
            continue
        if in_perm:
            if line and not line[0].isspace():
                in_perm = False
            elif line.strip() and not line.strip().startswith("#"):
                k, _, v = line.strip().partition(":")
                top_perms[k.strip()] = v.strip()
    if top_perms != {"contents": "read"}:
        bad.append(f"{wf}: top-level permissions must be strictly 'contents: read' (got {top_perms!r})")

    # 检查所有 uses: 行
    for lineno, line in enumerate(lines, 1):
        m = uses_re.match(line)
        if not m:
            continue
        target, comment = m.group(1), (m.group(2) or "").strip()
        if not sha_re.match(target) or not comment:
            bad.append(f"{wf}:{lineno}: uses must be pinned to 40-hex SHA with trailing version comment")

if bad:
    for b in bad:
        print(f"  violation: {b}", file=sys.stderr)
    sys.exit(1)
PY
then
    report_pass "R7" "workflows pinned to 40-hex SHA with contents: read permissions"
else
    report_fail "R7" "workflow hygiene violation"
fi

if (( FAILED != 0 )); then
    exit 1
fi
exit 0
