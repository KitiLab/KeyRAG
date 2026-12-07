#!/usr/bin/env bash
# 开发环境诊断脚本：检查必需与可选工具链、共享内存、Git 与 GitHub 认证状态。
set -euo pipefail

if [[ "$(uname -s)" != "Linux" ]]; then
    echo "Linux only: see docs/MACOS.md" >&2
    exit 3
fi

PASS_COUNT=0
WARN_COUNT=0
FAIL_COUNT=0

# 判断工具是否在 KR_DOCTOR_FAKE_MISSING 环境变量中（逗号分隔）
is_fake_missing() {
    local target="$1"
    local fake_list="${KR_DOCTOR_FAKE_MISSING:-}"
    [[ -z "$fake_list" ]] && return 1
    local IFS=','
    for item in $fake_list; do
        item="${item#"${item%%[![:space:]]*}"}"
        item="${item%"${item##*[![:space:]]}"}"
        if [[ "$item" == "$target" ]]; then
            return 0
        fi
    done
    return 1
}

log_pass() {
    PASS_COUNT=$((PASS_COUNT + 1))
    printf "PASS  %-28s %s\n" "$1" "$2"
}

log_warn() {
    WARN_COUNT=$((WARN_COUNT + 1))
    printf "WARN  %-28s %s\n" "$1" "$2"
    if [[ -n "${3:-}" ]]; then
        printf "      hint: %s\n" "$3"
    fi
}

log_fail() {
    FAIL_COUNT=$((FAIL_COUNT + 1))
    printf "FAIL  %-28s %s\n" "$1" "$2"
}

get_version() {
    local cmd="$1"
    case "$cmd" in
        rustc) rustc --version 2>/dev/null | head -n 1 ;;
        cargo) cargo --version 2>/dev/null | head -n 1 ;;
        gcc) gcc --version 2>/dev/null | head -n 1 ;;
        clang) clang --version 2>/dev/null | head -n 1 ;;
        make) make --version 2>/dev/null | head -n 1 ;;
        python3) python3 --version 2>/dev/null | head -n 1 ;;
        git) git --version 2>/dev/null | head -n 1 ;;
        gh) gh --version 2>/dev/null | head -n 1 ;;
        taskset) taskset --version 2>/dev/null | head -n 1 ;;
        perf) perf --version 2>/dev/null | head -n 1 ;;
        valgrind) valgrind --version 2>/dev/null | head -n 1 ;;
        rustup) rustup --version 2>/dev/null | head -n 1 ;;
        cargo-fuzz) cargo fuzz --version 2>/dev/null | head -n 1 || echo "installed" ;;
        shellcheck) shellcheck --version 2>/dev/null | awk '/^version:/{print "shellcheck " $2; found=1} END{if(!found) exit 1}' ;;
        powerprofilesctl) powerprofilesctl --version 2>/dev/null | head -n 1 || echo "installed" ;;
        cpupower) cpupower --version 2>/dev/null | head -n 1 ;;
        *) "$cmd" --version 2>/dev/null | head -n 1 ;;
    esac
}

check_required() {
    local cmd="$1"
    if is_fake_missing "$cmd" || ! command -v "$cmd" >/dev/null 2>&1; then
        log_fail "$cmd" "missing (required)"
        return
    fi
    local ver
    ver="$(get_version "$cmd" || echo "present")"
    log_pass "$cmd" "$ver"
}

check_optional() {
    local cmd="$1"
    local hint="$2"
    if [[ "$cmd" == "cargo-fuzz" ]]; then
        if is_fake_missing "cargo-fuzz" || ! cargo fuzz --version >/dev/null 2>&1; then
            log_warn "$cmd" "missing (optional)" "$hint"
            return
        fi
        local ver
        ver="$(get_version "$cmd" || echo "present")"
        log_pass "$cmd" "$ver"
        return
    fi
    if is_fake_missing "$cmd" || ! command -v "$cmd" >/dev/null 2>&1; then
        log_warn "$cmd" "missing (optional)" "$hint"
        return
    fi
    local ver
    ver="$(get_version "$cmd" || echo "present")"
    log_pass "$cmd" "$ver"
}

check_nightly_miri() {
    local label="nightly+miri"
    local hint="$label: Rust unsafe undefined behavior checker (Miri)"
    if is_fake_missing "rustup" || is_fake_missing "miri" || is_fake_missing "nightly" || ! command -v rustup >/dev/null 2>&1; then
        log_warn "$label" "missing (optional)" "$hint"
        return
    fi
    if rustup toolchain list 2>/dev/null | grep -q "nightly" && rustup component list --toolchain nightly --installed 2>/dev/null | grep -q "miri"; then
        local ver
        ver="$(rustc +nightly --version 2>/dev/null | head -n 1 || echo "nightly+miri")"
        log_pass "$label" "$ver"
    else
        log_warn "$label" "missing (optional)" "$hint"
    fi
}

check_dev_shm() {
    local label="/dev/shm"
    if [[ ! -d /dev/shm ]]; then
        log_warn "$label" "missing" "$label: tmpfs needed for compute-bound benchmarks"
        return
    fi
    local fstype avail_kib
    fstype="$(df -T -P /dev/shm 2>/dev/null | awk 'NR==2{print $2}')"
    avail_kib="$(df -P -k /dev/shm 2>/dev/null | awk 'NR==2{print $4}')"
    if [[ "$fstype" == "tmpfs" ]] && [[ -n "$avail_kib" ]] && (( avail_kib >= 4194304 )); then
        local gib
        gib="$(awk -v k="$avail_kib" 'BEGIN{printf "%.2f GiB", k/1048576}')"
        log_pass "$label" "tmpfs, ${gib} free (>= 4 GiB)"
    else
        log_warn "$label" "type=${fstype:-unknown}, free_kib=${avail_kib:-0}" "$label: tmpfs with >= 4 GiB free needed for benchmarks"
    fi
}

check_gh_auth() {
    local label="gh-auth"
    if is_fake_missing "gh" || ! command -v gh >/dev/null 2>&1; then
        log_warn "$label" "gh missing" "$label: GitHub CLI authentication for PR workflow"
        return
    fi
    local out account
    if out="$(gh auth status 2>&1)"; then
        account="$(printf "%s\n" "$out" | sed -n 's/.*account \([^ ]*\).*/\1/p' | head -n 1)"
        log_pass "$label" "authenticated as ${account:-unknown}"
    else
        log_warn "$label" "not authenticated" "$label: GitHub CLI authentication for PR workflow"
    fi
}

check_git_identity() {
    local label="git-identity"
    if is_fake_missing "git" || ! command -v git >/dev/null 2>&1; then
        log_warn "$label" "git missing" "$label: git user.name and user.email for commits"
        return
    fi
    local uname uemail
    uname="$(git config user.name 2>/dev/null || true)"
    uemail="$(git config user.email 2>/dev/null || true)"
    if [[ -n "$uname" && -n "$uemail" ]]; then
        log_pass "$label" "${uname} <${uemail}>"
    else
        log_warn "$label" "user.name or user.email unset" "$label: git user.name and user.email required for commits"
    fi
}

# 必需工具检查
for tool in rustc cargo gcc clang make python3 git gh taskset; do
    check_required "$tool"
done

# 可选工具检查
check_optional "perf" "perf: hardware performance counter profiling"
check_optional "valgrind" "valgrind: memory error and leak checking"
check_optional "rustup" "rustup: Rust toolchain and component manager"
check_nightly_miri
check_optional "cargo-fuzz" "cargo-fuzz: libFuzzer-based fuzz testing for Rust parsers"
check_optional "shellcheck" "shellcheck: static analysis for shell scripts"
check_optional "powerprofilesctl" "powerprofilesctl: query and switch desktop power profiles"
check_optional "cpupower" "cpupower: inspect and configure CPU frequency governors"

# 环境状态检查
check_dev_shm
check_gh_auth
check_git_identity

printf "\nSUMMARY: %d passed, %d warnings, %d failed\n" "$PASS_COUNT" "$WARN_COUNT" "$FAIL_COUNT"
if (( FAIL_COUNT > 0 )); then
    exit 1
fi
exit 0
