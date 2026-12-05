#!/usr/bin/env python3
"""Resumable state and readiness polling for ``scripts/gate-run.sh``.

The owner-run gate is a long matrix. This helper keeps the resumable state in
``bench/results/gate-state.json`` and implements the readiness wait loop so the
shell script stays small and the logic is unit-testable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence, TextIO

SCHEMA = "kr-gate-state/1"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical_config(config: str) -> Any:
    try:
        return json.loads(config)
    except json.JSONDecodeError:
        return config


def split_entry(entry: str) -> tuple[str, str, str]:
    """Splits a ``system|dataset|config`` matrix entry."""
    parts = entry.split("|", 2)
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"invalid matrix entry: {entry!r}")
    return parts[0], parts[1], parts[2]


def matrix_hash(entries: Sequence[str]) -> str:
    """Returns a stable hash of the resolved matrix.

    Config objects are canonicalised so key order or whitespace differences do
    not invalidate a resumable state file.
    """
    canonical: list[list[Any]] = []
    for entry in entries:
        system, dataset, config = split_entry(entry)
        canonical.append([system, dataset, _canonical_config(config)])
    blob = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def new_state(commit: str, mhash: str) -> dict[str, Any]:
    now = _now()
    return {
        "schema": SCHEMA,
        "commit": commit,
        "matrix_hash": mhash,
        "created_at": now,
        "updated_at": now,
        "completed": [],
    }


def load_state(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        return None
    if not isinstance(data.get("completed"), list):
        return None
    return data


def save_state(path: Path, state: dict[str, Any]) -> None:
    state["updated_at"] = _now()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def state_matches(state: dict[str, Any], commit: str, mhash: str) -> bool:
    return state.get("commit") == commit and state.get("matrix_hash") == mhash


def completed_keys(state: dict[str, Any]) -> set[tuple[str, str, str]]:
    keys: set[tuple[str, str, str]] = set()
    for item in state.get("completed", []):
        if not isinstance(item, dict):
            continue
        try:
            keys.add((str(item["system"]), str(item["dataset"]), str(item["config"])))
        except KeyError:
            continue
    return keys


def prepare(
    path: Path,
    commit: str,
    mhash: str,
    *,
    fresh: bool = False,
    dry_run: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Selects a resumable state or creates a new one.

    Returns ``(mode, state)`` where mode is ``resume`` or ``new``. With
    ``fresh`` the previous state is discarded. With ``dry_run`` nothing is
    written and a mismatched state is reported as ``new``.
    """
    existing = load_state(path)
    if fresh and not dry_run:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        existing = None
    if existing is not None and not fresh and state_matches(existing, commit, mhash):
        return "resume", existing
    state = new_state(commit, mhash)
    if not dry_run:
        save_state(path, state)
    return "new", state


def record(
    path: Path,
    commit: str,
    mhash: str,
    entry: str,
    run_dir: str,
    readiness: dict[str, Any] | None,
) -> dict[str, Any]:
    """Appends or replaces one completed entry and persists the state."""
    state = load_state(path)
    if state is None or not state_matches(state, commit, mhash):
        state = new_state(commit, mhash)
    system, dataset, config = split_entry(entry)
    completed = [
        item
        for item in state["completed"]
        if (item.get("system"), item.get("dataset"), item.get("config"))
        != (system, dataset, config)
    ]
    completed.append(
        {
            "system": system,
            "dataset": dataset,
            "config": config,
            "run_dir": run_dir,
            "readiness": readiness or {},
        }
    )
    state["completed"] = completed
    save_state(path, state)
    return state


def is_done(path: Path, commit: str, mhash: str, entry: str) -> bool:
    state = load_state(path)
    if state is None or not state_matches(state, commit, mhash):
        return False
    try:
        return split_entry(entry) in completed_keys(state)
    except ValueError:
        return False


def run_dirs(path: Path) -> list[str]:
    state = load_state(path)
    if state is None:
        return []
    out: list[str] = []
    for item in state["completed"]:
        run_dir = item.get("run_dir") if isinstance(item, dict) else None
        if isinstance(run_dir, str) and run_dir:
            out.append(run_dir)
    return out


def readiness_summary(path: Path) -> tuple[float, float | None]:
    """Returns the total wait seconds and the highest package temperature."""
    state = load_state(path)
    if state is None:
        return 0.0, None
    total = 0.0
    hottest: float | None = None
    for item in state["completed"]:
        readiness = item.get("readiness") if isinstance(item, dict) else None
        if not isinstance(readiness, dict):
            continue
        waited = readiness.get("waited_seconds")
        if isinstance(waited, (int, float)):
            total += float(waited)
        temp = readiness.get("pkg_temp_c")
        if isinstance(temp, (int, float)):
            hottest = float(temp) if hottest is None else max(hottest, float(temp))
    return round(total, 3), hottest


def _readiness_values(stdout: str) -> dict[str, Any]:
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError:
        return {}
    if not isinstance(data, dict):
        return {}
    thermal = data.get("thermal") or {}
    load = data.get("load") or {}
    return {
        "pkg_temp_c": thermal.get("pkg_temp_c") if isinstance(thermal, dict) else None,
        "load_avg1": load.get("avg1") if isinstance(load, dict) else None,
    }


def wait_for_ready(
    *,
    hwcapture: Path,
    max_wait_minutes: float,
    poll_seconds: float,
    status_seconds: float,
    run: Callable[..., Any] = subprocess.run,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    stderr: TextIO = sys.stderr,
) -> tuple[int, dict[str, Any] | None]:
    """Polls ``hwcapture --check-bench-ready`` until it passes or times out.

    Returns ``(0, values)`` when ready and ``(2, None)`` on timeout. Status
    lines go to ``stderr``; the success payload goes to stdout as JSON.
    """
    started = monotonic()
    last_status = -1e9
    last_values: dict[str, Any] = {}
    last_stderr = ""
    limit = max(0.0, max_wait_minutes * 60.0)
    cmd = [
        sys.executable,
        str(hwcapture),
        "--check-bench-ready",
        "--print",
        "--out",
        os.devnull,
    ]
    while True:
        try:
            proc = run(cmd, capture_output=True, text=True, check=False)
        except OSError as exc:
            print(f"ERROR: cannot run the readiness check: {exc}", file=stderr)
            return 2, None
        last_values = _readiness_values(proc.stdout)
        if proc.stderr:
            last_stderr = proc.stderr.strip()
        elapsed = monotonic() - started
        if proc.returncode == 0:
            values = {
                "pkg_temp_c": last_values.get("pkg_temp_c"),
                "load_avg1": last_values.get("load_avg1"),
                "waited_seconds": round(elapsed, 3),
            }
            print(json.dumps(values))
            return 0, values
        if elapsed >= limit:
            print(
                f"ERROR: machine still not bench-ready after {elapsed:.1f}s "
                f"(limit {max_wait_minutes:g} min).",
                file=stderr,
            )
            if last_stderr:
                print(last_stderr, file=stderr)
            print("Suggested fixes (text only, not executed):", file=stderr)
            print("  1. set the CPU governor to performance", file=stderr)
            print("  2. plug in AC power", file=stderr)
            print("  3. wait for pkg_temp_c < 62.0 C and load avg1 < 1.0", file=stderr)
            return 2, None
        if elapsed - last_status >= status_seconds:
            print(
                "WAIT {:d}s: pkg_temp_c={} load_avg1={} (max {:g} min)".format(
                    int(elapsed),
                    last_values.get("pkg_temp_c", "?"),
                    last_values.get("load_avg1", "?"),
                    max_wait_minutes,
                ),
                file=stderr,
            )
            last_status = elapsed
        sleep(min(poll_seconds, max(0.0, limit - elapsed)))


def _cli_wait(args: argparse.Namespace) -> int:
    code, _values = wait_for_ready(
        hwcapture=Path(args.hwcapture),
        max_wait_minutes=args.max_wait_minutes,
        poll_seconds=args.poll_seconds,
        status_seconds=args.status_seconds,
    )
    return code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_hash = sub.add_parser("hash", help="Print the matrix definition hash.")
    p_hash.add_argument("entries", nargs="+", metavar="SYSTEM|DATASET|CONFIG")

    p_prepare = sub.add_parser("prepare", help="Select or create the state file.")
    p_prepare.add_argument("--state", type=Path, required=True)
    p_prepare.add_argument("--commit", required=True)
    p_prepare.add_argument("--matrix-hash", required=True)
    p_prepare.add_argument("--fresh", action="store_true")
    p_prepare.add_argument("--dry-run", action="store_true")

    p_done = sub.add_parser("is-done", help="Exit 0 when an entry is complete.")
    p_done.add_argument("--state", type=Path, required=True)
    p_done.add_argument("--commit", required=True)
    p_done.add_argument("--matrix-hash", required=True)
    p_done.add_argument("--entry", required=True)

    p_record = sub.add_parser("record", help="Record one finished run.")
    p_record.add_argument("--state", type=Path, required=True)
    p_record.add_argument("--commit", required=True)
    p_record.add_argument("--matrix-hash", required=True)
    p_record.add_argument("--entry", required=True)
    p_record.add_argument("--run-dir", required=True)
    p_record.add_argument("--readiness", default="{}")

    p_dirs = sub.add_parser("run-dirs", help="Print completed run directories.")
    p_dirs.add_argument("--state", type=Path, required=True)

    p_summary = sub.add_parser("summary", help="Print wait seconds and max temperature.")
    p_summary.add_argument("--state", type=Path, required=True)

    p_wait = sub.add_parser("wait", help="Poll the readiness check.")
    p_wait.add_argument("--hwcapture", default="scripts/hwcapture.py")
    p_wait.add_argument("--max-wait-minutes", type=float, default=5.0)
    p_wait.add_argument("--poll-seconds", type=float, default=10.0)
    p_wait.add_argument("--status-seconds", type=float, default=60.0)

    args = parser.parse_args(argv)

    try:
        if args.command == "hash":
            print(matrix_hash(args.entries))
            return 0
        if args.command == "prepare":
            mode, state = prepare(
                args.state,
                args.commit,
                args.matrix_hash,
                fresh=args.fresh,
                dry_run=args.dry_run,
            )
            print(f"{mode} completed={len(state['completed'])}")
            return 0
        if args.command == "is-done":
            return 0 if is_done(args.state, args.commit, args.matrix_hash, args.entry) else 1
        if args.command == "record":
            try:
                readiness = json.loads(args.readiness)
            except json.JSONDecodeError:
                readiness = {}
            record(
                args.state,
                args.commit,
                args.matrix_hash,
                args.entry,
                args.run_dir,
                readiness,
            )
            return 0
        if args.command == "run-dirs":
            for directory in run_dirs(args.state):
                print(directory)
            return 0
        if args.command == "summary":
            total, hottest = readiness_summary(args.state)
            print(json.dumps({"total_waited_seconds": total, "max_pkg_temp_c": hottest}))
            return 0
        if args.command == "wait":
            return _cli_wait(args)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
