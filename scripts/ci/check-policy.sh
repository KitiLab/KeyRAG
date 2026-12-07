#!/usr/bin/env bash
# 仓库策略门禁脚本：检查 R1-R7 合规性（零依赖、unsafe 隔离与 SAFETY 注释、产物/密钥、必需文档、工作流权限与固定 SHA）。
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

# R1: 零 crates.io / git 依赖检查（覆盖仓库任意深度的被跟踪 Cargo.toml，仅允许 workspace 内 kr-* path 依赖）
if python3 - <<'PY'
import re
import subprocess
import sys

try:
    import tomllib
except ImportError:
    tomllib = None

bad = []
tracked = subprocess.check_output(["git", "ls-files"], text=True).splitlines()
toml_files = sorted(p for p in tracked if p == "Cargo.toml" or p.endswith("/Cargo.toml"))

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

def parse_dep_sections_py39(raw_bytes):
    # Minimal fallback for Python <3.11 without tomllib.
    text = raw_bytes.decode("utf-8")
    sec = None
    dep_secs = ("dependencies", "dev-dependencies", "build-dependencies", "workspace.dependencies")
    for line in text.splitlines():
        s = line.split("#", 1)[0].strip()
        if not s:
            continue
        m = re.match(r"^\[([^\[\]]+)\]$", s)
        if m:
            sec = m.group(1).strip()
            continue
        if sec is None:
            continue
        is_dep = sec in dep_secs or (sec.startswith("target.") and any(sec.endswith("." + d) for d in ("dependencies", "dev-dependencies", "build-dependencies")))
        if not is_dep or "=" not in s:
            continue
        name, _, val = s.partition("=")
        name = name.strip().strip('"').strip("'")
        val = val.strip()
        if name.startswith("kr-") and "path" in val and not any(k in val for k in ("git", "registry", "version")):
            continue
        bad.append(f"{p} [{sec}] {name}={val!r}")

for p in toml_files:
    try:
        with open(p, "rb") as f:
            raw = f.read()
    except FileNotFoundError:
        continue
    if tomllib is None:
        parse_dep_sections_py39(raw)
        continue
    data = tomllib.loads(raw.decode("utf-8"))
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
    report_pass "R1" "zero crates.io/git dependencies across all tracked Cargo.toml"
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

# R3: 剥离注释与字符串字面量后检查全仓库被跟踪 .rs 文件中的 unsafe，并验证允许路径内每个 unsafe 均有 SAFETY 注释
if python3 - <<'PY'
import re
import subprocess
import sys

def strip_comments_and_strings(src: str) -> str:
    """将 Rust 源码中的注释与字符串字面量替换为空格，保留换行符以维持行号对齐。"""
    out = []
    i = 0
    n = len(src)
    block_depth = 0
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if block_depth > 0:
            if ch == "/" and nxt == "*":
                block_depth += 1
                out.append("  ")
                i += 2
            elif ch == "*" and nxt == "/":
                block_depth -= 1
                out.append("  ")
                i += 2
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
        elif ch == "/" and nxt == "/":
            out.append("  ")
            i += 2
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
        elif ch == "/" and nxt == "*":
            block_depth = 1
            out.append("  ")
            i += 2
        elif ch == "r" and (nxt == '"' or nxt == "#"):
            # 原始字符串 r"..." / r#"..."#
            j = i + 1
            hashes = 0
            while j < n and src[j] == "#":
                hashes += 1
                j += 1
            if j < n and src[j] == '"':
                out.extend(" " * (j - i + 1))
                i = j + 1
                while i < n:
                    if src[i] == '"':
                        if src[i + 1 : i + 1 + hashes] == "#" * hashes:
                            out.extend(" " * (1 + hashes))
                            i += 1 + hashes
                            break
                    out.append("\n" if src[i] == "\n" else " ")
                    i += 1
            else:
                out.append(ch)
                i += 1
        elif ch == '"':
            out.append(" ")
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    out.append(" ")
                    out.append("\n" if src[i + 1] == "\n" else " ")
                    i += 2
                elif src[i] == '"':
                    out.append(" ")
                    i += 1
                    break
                else:
                    out.append("\n" if src[i] == "\n" else " ")
                    i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)

tracked = subprocess.check_output(["git", "ls-files"], text=True).splitlines()
rs_files = sorted(p for p in tracked if p.endswith(".rs"))
bad = []
word_re = re.compile(r"\bunsafe\b")
unsafe_item_re = re.compile(r"\bunsafe\s*(?:\{|fn\b|impl\b)")

for p in rs_files:
    allowed = (
        p.startswith("crates/kr-kernels/")
        or p.startswith("crates/kr-capi/")
        or (p.startswith("crates/kr-format/src/mmap") and p.endswith(".rs"))
    )
    try:
        raw = open(p, "r", encoding="utf-8", errors="replace").read()
    except OSError:
        continue
    raw_lines = raw.splitlines()
    stripped_lines = strip_comments_and_strings(raw).splitlines()

    for idx, line in enumerate(stripped_lines):
        lineno = idx + 1
        if not allowed:
            if word_re.search(line):
                bad.append(f"{p}:{lineno}: disallowed unsafe: {raw_lines[idx].strip()}")
        else:
            if unsafe_item_re.search(line):
                start = max(0, idx - 5)
                window = "\n".join(raw_lines[start:idx])
                if "SAFETY:" not in window and "# Safety" not in window:
                    bad.append(f"{p}:{lineno}: missing SAFETY: or # Safety comment within 5 preceding lines")

if bad:
    for b in bad:
        print(f"  violation: {b}", file=sys.stderr)
    sys.exit(1)
PY
then
    report_pass "R3" "unsafe quarantined with SAFETY comments across all tracked .rs"
else
    report_fail "R3" "unsafe policy violation"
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

# R7: GitHub Actions 工作流卫生检查（所有层级的 permissions 块、禁用危险触发器/runner/secrets、40 位 SHA 固定）
if python3 - <<'PY'
import glob
import re
import sys

workflows = sorted(glob.glob(".github/workflows/*.yml") + glob.glob(".github/workflows/*.yaml"))
uses_re = re.compile(r"^\s*(?:-\s*)?uses:\s*([^\s#]+)(?:\s+#\s*(.+))?$")
sha_re = re.compile(r"^[^@]+@[0-9a-f]{40}$")
perm_line_re = re.compile(r"^(\s*)permissions:\s*(.*)$")
banned_re = re.compile(r"(?:pull_request_target|workflow_run|self-hosted|secrets\.)")
bad = []

for wf in workflows:
    with open(wf, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()

    # 1. 禁用模式检查
    for lineno, line in enumerate(lines, 1):
        stripped = line.split("#", 1)[0]
        m_ban = banned_re.search(stripped)
        if m_ban:
            bad.append(f"{wf}:{lineno}: banned pattern '{m_ban.group(0)}'")

    # 2. 检查所有 permissions: 块（顶层必须为 contents: read，Job 层仅允许 read 或 none，禁止标量或 write）
    has_top_perm = False
    i = 0
    while i < len(lines):
        line = lines[i]
        m = perm_line_re.match(line)
        if not m:
            i += 1
            continue
        indent = len(m.group(1))
        inline_val = m.group(2).split("#", 1)[0].strip()
        if "".join(inline_val.split()) == "{}":
            # job 层 {} 表示撤销全部权限，是合法的限制性写法；顶层仍必须显式 contents: read
            if indent == 0:
                has_top_perm = True
                bad.append(f"{wf}:{i+1}: top-level permissions must be strictly 'contents: read' (got {{}})")
            i += 1
            continue
        if inline_val:
            bad.append(f"{wf}:{i+1}: scalar permissions '{inline_val}' is forbidden")
            i += 1
            continue
        block = {}
        j = i + 1
        while j < len(lines):
            sub = lines[j]
            if not sub.strip() or sub.strip().startswith("#"):
                j += 1
                continue
            sub_indent = len(sub) - len(sub.lstrip(" "))
            if sub_indent <= indent:
                break
            if ":" in sub:
                k, _, v = sub.strip().partition(":")
                v_clean = v.split("#", 1)[0].strip().strip("'\"")
                block[k.strip()] = v_clean
            j += 1

        if indent == 0:
            has_top_perm = True
            if block != {"contents": "read"}:
                bad.append(f"{wf}:{i+1}: top-level permissions must be strictly 'contents: read' (got {block!r})")
        else:
            if not block:
                bad.append(f"{wf}:{i+1}: empty job-level permissions block")
            for k, v in block.items():
                if v not in ("read", "none"):
                    bad.append(f"{wf}:{i+1}: job-level permission '{k}: {v}' must be 'read' or 'none'")
        i = j

    if not has_top_perm:
        bad.append(f"{wf}: missing top-level permissions: contents: read block")

    # 3. 检查所有 uses: 行是否固定 40 位 hex SHA 并附带版本注释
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
    report_pass "R7" "workflows pinned, least-privilege permissions verified, no banned patterns"
else
    report_fail "R7" "workflow hygiene violation"
fi

# R8: bench/harness/kr_bench 下所有 .py 文件仅允许导入 Python 标准库或 kr_bench 自身
if python3 - <<'PY'
import ast
import subprocess
import sys

tracked = subprocess.check_output(["git", "ls-files", "bench/harness/kr_bench"], text=True).splitlines()
py_files = sorted(p for p in tracked if p.endswith(".py"))
stdlib_names = getattr(sys, "stdlib_module_names", None)
if stdlib_names is None:
    import os
    import sysconfig

    names = set(sys.builtin_module_names)
    stdlib_dir = sysconfig.get_path("stdlib")
    if stdlib_dir and os.path.isdir(stdlib_dir):
        for entry in os.listdir(stdlib_dir):
            if entry in ("site-packages", "dist-packages", "__pycache__"):
                continue
            if entry.endswith(".py"):
                names.add(entry[:-3])
            elif os.path.isdir(os.path.join(stdlib_dir, entry)):
                names.add(entry)
        dyn = os.path.join(stdlib_dir, "lib-dynload")
        if os.path.isdir(dyn):
            for entry in os.listdir(dyn):
                if entry.endswith(".so"):
                    names.add(entry.split(".", 1)[0])
    stdlib_names = frozenset(names)
allowed_top = set(stdlib_names) | {"kr_bench", "__future__"}
bad = []

for p in py_files:
    try:
        src = open(p, "r", encoding="utf-8").read()
        tree = ast.parse(src, filename=p)
    except Exception as exc:
        bad.append(f"{p}: parse error: {exc}")
        continue
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top in ("importlib", "builtins") or top not in allowed_top:
                    bad.append(f"{p}:{node.lineno}: disallowed import '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                top = node.module.split(".", 1)[0]
                if top in ("importlib", "builtins") or top not in allowed_top:
                    bad.append(f"{p}:{node.lineno}: disallowed import from '{node.module}'")
        elif isinstance(node, ast.Name):
            if node.id in ("__import__", "exec", "eval", "compile", "__builtins__", "builtins"):
                bad.append(f"{p}:{node.lineno}: disallowed dynamic name '{node.id}'")
        elif isinstance(node, ast.Attribute):
            if node.attr in ("__builtins__", "builtins", "__import__"):
                bad.append(f"{p}:{node.lineno}: disallowed dynamic attribute '{node.attr}'")
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in ("getattr", "setattr", "globals", "vars"):
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and "__import__" in arg.value:
                        bad.append(f"{p}:{node.lineno}: disallowed dynamic import lookup via '{fn.id}()'")

if bad:
    for b in bad:
        print(f"  violation: {b}", file=sys.stderr)
    sys.exit(1)
PY
then
    report_pass "R8" "bench/harness/kr_bench imports only stdlib or kr_bench"
else
    report_fail "R8" "third-party import found in bench/harness/kr_bench"
fi

# R9: bench/ 下所有受跟踪的 requirements*.lock 必须为每条依赖提供 --hash=sha256:
if python3 - <<'PY'
import re
import subprocess
import sys

tracked = subprocess.check_output(["git", "ls-files", "bench"], text=True).splitlines()
lockfiles = sorted(
    p for p in tracked
    if p.split("/")[-1].startswith("requirements") and p.endswith(".lock")
)
bad = []

for lf in lockfiles:
    try:
        raw_lines = open(lf, "r", encoding="utf-8").read().splitlines()
    except OSError as exc:
        bad.append(f"{lf}: read error: {exc}")
        continue

    entries = []
    buf = []
    start_lineno = None
    for idx, raw in enumerate(raw_lines, start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            if buf and not buf[-1].endswith("\\"):
                entries.append((start_lineno, " ".join(buf)))
                buf = []
                start_lineno = None
            continue
        if start_lineno is None:
            start_lineno = idx
        cont = line.endswith("\\")
        part = line[:-1].strip() if cont else line
        # 保留条目内每部分，去掉末尾反斜杠后合并判断
        buf.append(part)
        if not cont:
            entries.append((start_lineno, " ".join(buf)))
            buf = []
            start_lineno = None
    if buf:
        entries.append((start_lineno, " ".join(buf)))

    for lineno, entry in entries:
        if "--hash=sha256:" not in entry:
            bad.append(f"{lf}:{lineno}: requirement missing --hash=sha256: ({entry[:60]})")
        elif not re.search(r"--hash=sha256:[0-9a-f]{64}\b", entry):
            bad.append(f"{lf}:{lineno}: invalid sha256 hash format")

if bad:
    for b in bad:
        print(f"  violation: {b}", file=sys.stderr)
    sys.exit(1)
PY
then
    report_pass "R9" "all bench requirements*.lock entries pinned with sha256 hashes"
else
    report_fail "R9" "unhashed requirement in bench requirements*.lock"
fi

if (( FAILED != 0 )); then
    exit 1
fi
exit 0
