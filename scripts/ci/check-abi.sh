#!/usr/bin/env bash
# C ABI consistency check for crates/kr-capi.
#
# The check fails when:
#   1. The header is missing.
#   2. The header does not compile under gcc and clang with
#      -std=c11 -pedantic -Wall -Wextra -Werror.
#   3. The set of C functions differs from the set of Rust exports.
#   4. A Rust export is missing #[no_mangle].
#   5. A function differs in argument count, in per-argument pointer-ness or
#      in return pointer-ness between the header and the Rust declaration.
#   6. The ABI version triple differs between the header and Rust.
#   7. The header changed without a version bump.
set -euo pipefail

ROOT_DIR="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$ROOT_DIR"

HEADER="crates/kr-capi/include/keyrag.h"
INCLUDE_DIR="crates/kr-capi/include"
RUST_SRC_DIR="crates/kr-capi/src"
SNAPSHOT="crates/kr-capi/abi/keyrag.h.snapshot"

if [[ ! -f "$HEADER" ]]; then
    echo "FAIL: the C ABI header is missing: $HEADER" >&2
    exit 1
fi

# 1. Compile the header with gcc and clang.
TMP_DIR="$(mktemp -d /tmp/kr-abi-check-XXXXXX)"
trap 'rm -rf "$TMP_DIR"' EXIT
printf '#include "keyrag.h"\nint main(void) { return 0; }\n' > "$TMP_DIR/abi_check.c"

for cc in gcc clang; do
    if ! command -v "$cc" >/dev/null 2>&1; then
        echo "FAIL: compiler '$cc' not found" >&2
        exit 1
    fi
    "$cc" -std=c11 -pedantic -Wall -Wextra -Werror -I "$INCLUDE_DIR" \
        -c "$TMP_DIR/abi_check.c" -o "$TMP_DIR/abi_check-$cc.o"
done

# 2-7. Function set, attributes, signatures, versions and snapshot.
python3 - "$HEADER" "$RUST_SRC_DIR" "$SNAPSHOT" <<'PY'
import glob
import os
import re
import sys

header_path, rust_dir, snapshot_path = sys.argv[1:4]
header_txt = open(header_path, "r", encoding="utf-8").read()

# --- C side -----------------------------------------------------------------

c_fn_re = re.compile(
    r"(?P<ret>[A-Za-z_][A-Za-z0-9_ \t\*]*?)\b(?P<name>kr_[a-z0-9_]+)\s*"
    r"\((?P<args>[^;]*?)\)\s*;",
    re.S,
)


def split_args(text):
    text = text.strip()
    if text == "" or text == "void":
        return []
    return [a.strip() for a in text.split(",") if a.strip()]


def c_is_pointer(text):
    text = text.strip()
    if text in ("", "void"):
        return False
    return "*" in text


c_sigs = {}
for m in c_fn_re.finditer(header_txt):
    name = m.group("name")
    if name in c_sigs:
        print(f"FAIL: duplicate C declaration of {name}", file=sys.stderr)
        sys.exit(1)
    args = split_args(m.group("args"))
    c_sigs[name] = {
        "args": [c_is_pointer(a) for a in args],
        "ret": c_is_pointer(m.group("ret")),
    }
c_fns = set(c_sigs)

# --- Rust side --------------------------------------------------------------

rust_fn_re = re.compile(
    r"(?P<attr>#\[no_mangle\]\s*)?pub\s+(?:unsafe\s+)?extern\s+\"C\"\s+fn\s+"
    r"(?P<name>kr_[a-z0-9_]+)\s*\((?P<args>[^)]*)\)(?P<tail>[^{;]*)",
    re.S,
)


def rust_arg_type(text):
    text = text.strip()
    if ":" in text:
        text = text.rsplit(":", 1)[1]
    return text.strip()


def rust_is_pointer(text):
    text = text.strip()
    if text in ("", "()"):
        return False
    return text.startswith("*")


rust_sigs = {}
rust_txt_all = []
for rs in sorted(glob.glob(os.path.join(rust_dir, "**", "*.rs"), recursive=True)):
    txt = open(rs, "r", encoding="utf-8").read()
    rust_txt_all.append(txt)
    for m in rust_fn_re.finditer(txt):
        name = m.group("name")
        if not m.group("attr"):
            print(f"FAIL: missing #[no_mangle] on {name}", file=sys.stderr)
            sys.exit(1)
        if name in rust_sigs:
            print(f"FAIL: duplicate Rust export of {name}", file=sys.stderr)
            sys.exit(1)
        args = split_args(m.group("args"))
        tail = m.group("tail")
        ret_m = re.search(r"->\s*([A-Za-z0-9_:*& \t]+)", tail)
        ret = ret_m.group(1).strip() if ret_m else "()"
        rust_sigs[name] = {
            "args": [rust_is_pointer(rust_arg_type(a)) for a in args],
            "ret": rust_is_pointer(ret),
        }
rust_fns = set(rust_sigs)
rust_combined = "\n".join(rust_txt_all)

# --- Comparisons ------------------------------------------------------------

if not c_fns:
    print("FAIL: no kr_* function found in the header", file=sys.stderr)
    sys.exit(1)

if c_fns != rust_fns:
    only_c = sorted(c_fns - rust_fns)
    only_r = sorted(rust_fns - c_fns)
    print(
        f"FAIL: ABI function mismatch: only_in_header={only_c}, only_in_rust={only_r}",
        file=sys.stderr,
    )
    sys.exit(1)

for name in sorted(c_fns):
    c_sig = c_sigs[name]
    r_sig = rust_sigs[name]
    if len(c_sig["args"]) != len(r_sig["args"]):
        print(
            f"FAIL: ABI argument count mismatch for {name}: "
            f"header={len(c_sig['args'])} != rust={len(r_sig['args'])}",
            file=sys.stderr,
        )
        sys.exit(1)
    for idx, (c_ptr, r_ptr) in enumerate(zip(c_sig["args"], r_sig["args"])):
        if c_ptr != r_ptr:
            print(
                f"FAIL: ABI pointer-ness mismatch for {name} argument {idx}: "
                f"header={c_ptr} != rust={r_ptr}",
                file=sys.stderr,
            )
            sys.exit(1)
    if c_sig["ret"] != r_sig["ret"]:
        print(
            f"FAIL: ABI return pointer-ness mismatch for {name}: "
            f"header={c_sig['ret']} != rust={r_sig['ret']}",
            file=sys.stderr,
        )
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
    print(
        f"FAIL: missing KR_ABI_VERSION_{{MAJOR,MINOR,PATCH}} (c={c_ver}, rust={r_ver})",
        file=sys.stderr,
    )
    sys.exit(1)
if c_ver != r_ver:
    print(f"FAIL: ABI version mismatch: header={c_ver} != rust={r_ver}", file=sys.stderr)
    sys.exit(1)

if os.path.isfile(snapshot_path):
    snap_txt = open(snapshot_path, "r", encoding="utf-8").read()
    if snap_txt != header_txt:
        snap_ver = parse_c_triple(snap_txt)
        if snap_ver == c_ver:
            print(
                f"FAIL: header changed relative to {snapshot_path} but version triple "
                f"{c_ver} was not bumped",
                file=sys.stderr,
            )
            sys.exit(1)

print(
    f"PASS  ABI header check ({len(c_fns)} functions, signatures and versions match, "
    f"version={c_ver[0]}.{c_ver[1]}.{c_ver[2]})"
)
PY
