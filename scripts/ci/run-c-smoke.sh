#!/usr/bin/env bash
# Builds and runs the C smoke test against the KeyRAG static library.
#
# Usage:
#   scripts/ci/run-c-smoke.sh [--sanitize] [--release]
#
# The smoke test is compiled with -std=c11 -pedantic -Wall -Wextra -Werror
# against the static library, once with gcc and once with clang, and both
# binaries are executed. With --sanitize the same sources are built with
# AddressSanitizer and UndefinedBehaviorSanitizer enabled.
set -euo pipefail

ROOT_DIR="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$ROOT_DIR"

SANITIZE=0
PROFILE="debug"
LABEL=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --sanitize)
            SANITIZE=1
            LABEL=" + sanitizers"
            ;;
        --release)
            PROFILE="release"
            ;;
        -h|--help)
            echo "usage: $0 [--sanitize] [--release]"
            exit 0
            ;;
        *)
            echo "unknown argument: $1" >&2
            exit 2
            ;;
    esac
    shift
done

CARGO_ARGS=(--locked -p kr-capi)
if [[ "$PROFILE" == "release" ]]; then
    CARGO_ARGS+=(--release)
fi
cargo build "${CARGO_ARGS[@]}"

STATIC_LIB="target/${PROFILE}/libkr_capi.a"
if [[ ! -f "$STATIC_LIB" ]]; then
    echo "FAIL: static library not found at ${STATIC_LIB}" >&2
    exit 1
fi

SOURCE="crates/kr-capi/tests/c_smoke.c"
INCLUDE_DIR="crates/kr-capi/include"

CFLAGS=(-std=c11 -pedantic -Wall -Wextra -Werror -I "$INCLUDE_DIR")
LDFLAGS=(-lpthread -ldl -lm)
if [[ "$SANITIZE" == "1" ]]; then
    CFLAGS+=(-g -O1 "-fsanitize=address,undefined" -fno-omit-frame-pointer)
    LDFLAGS+=("-fsanitize=address,undefined")
fi

WORK_DIR="$(mktemp -d /tmp/kr-c-smoke-XXXXXX)"
trap 'rm -rf "$WORK_DIR"' EXIT

for cc in gcc clang; do
    if ! command -v "$cc" >/dev/null 2>&1; then
        echo "FAIL: compiler '$cc' not found" >&2
        exit 1
    fi
    BIN="${WORK_DIR}/c_smoke-$cc"
    "$cc" "${CFLAGS[@]}" "$SOURCE" "$STATIC_LIB" "${LDFLAGS[@]}" -o "$BIN"
    IDX_DIR="${WORK_DIR}/idx-$cc"
    rm -rf "$IDX_DIR"
    if [[ "$SANITIZE" == "1" ]]; then
        ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=print_stacktrace=1 "$BIN" "$IDX_DIR"
    else
        "$BIN" "$IDX_DIR"
    fi
    echo "PASS  c_smoke ($cc$LABEL)"
done
