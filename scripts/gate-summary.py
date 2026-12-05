#!/usr/bin/env python3
"""Render the owner-run Phase 1 gate report from kr-result/1 directories.

The script is intentionally dependency free: it reads the ``result.json``
files produced by ``kr_bench run`` and writes a Markdown report with the
per-dataset quality/latency table and the G2 T1/T2 ratios. It does not run
benchmarks and it does not need the harness on ``PYTHONPATH``.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DATASET_ORDER = ["scifact", "nfcorpus", "fiqa", "synth-100000"]
GENERIC_COMMAND = (
    "PYTHONPATH=bench/harness python3 -m kr_bench run --system <sys> "
    "--dataset <ds> --config '<cfg>' --passes 5 --warmup 1 --seed 1234 --k 100"
)


def load_result(path: Path) -> dict[str, Any]:
    """Loads one result directory (or a direct result.json path)."""
    res_file = path if path.name == "result.json" else path / "result.json"
    try:
        data = json.loads(res_file.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"missing {res_file}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {res_file}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{res_file} does not hold a JSON object")
    if data.get("schema") != "kr-result/1":
        raise ValueError(f"{res_file} is not a kr-result/1 document")
    return data


def _dataset_rank(name: str) -> int:
    try:
        return DATASET_ORDER.index(name)
    except ValueError:
        return len(DATASET_ORDER)


def _ms(ns: Any) -> str:
    try:
        return f"{int(ns) / 1_000_000:.4f}"
    except (TypeError, ValueError):
        return "-"


def _bytes(value: Any) -> str:
    try:
        n = int(value)
    except (TypeError, ValueError):
        return "-"
    return f"{n:,} ({n / (1024 * 1024):.2f} MiB)"


def _hybrid_keyrag(result: dict[str, Any]) -> bool:
    system = result.get("system") or {}
    config = system.get("config") or {}
    return (
        system.get("name") == "keyrag"
        and config.get("mode") == "hybrid"
        and config.get("vectors") != "static"
    )


def _readiness(results: list[dict[str, Any]]) -> str:
    flags: list[bool] = []
    governors: set[str] = set()
    for result in results:
        hw = result.get("hardware") or {}
        flags.append(bool(hw.get("bench_ready")))
        governor = hw.get("governor")
        if isinstance(governor, str) and governor:
            governors.add(governor)
    ready = bool(flags) and all(flags)
    label = "READY" if ready else "NOT READY"
    if governors:
        label += f" (`governor={', '.join(sorted(governors))}`)"
    return label


def load_gate_state(path: Path) -> dict[str, Any] | None:
    """Loads a kr-gate-state/1 document, or None when it is absent/invalid."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or data.get("schema") != "kr-gate-state/1":
        return None
    return data


def state_readiness(state: dict[str, Any] | None) -> tuple[float | None, float | None]:
    """Returns (total wait seconds, highest package temperature)."""
    if state is None:
        return None, None
    total = 0.0
    hottest: float | None = None
    seen = False
    for item in state.get("completed") or []:
        readiness = item.get("readiness") if isinstance(item, dict) else None
        if not isinstance(readiness, dict):
            continue
        seen = True
        waited = readiness.get("waited_seconds")
        if isinstance(waited, (int, float)):
            total += float(waited)
        temp = readiness.get("pkg_temp_c")
        if isinstance(temp, (int, float)):
            hottest = float(temp) if hottest is None else max(hottest, float(temp))
    return (round(total, 3), hottest) if seen else (None, None)


def render_report(
    results: list[dict[str, Any]],
    *,
    date: str | None = None,
    command: str = GENERIC_COMMAND,
    waited_seconds: float | None = None,
    max_temp_c: float | None = None,
) -> str:
    """Renders the Markdown gate report for a set of valid result documents."""
    if not results:
        raise ValueError("no results to render")
    when = date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    lines: list[str] = [
        "# Phase 1 Gate Run (owner-run)",
        "",
        f"- **Date (UTC):** `{when}`",
        f"- **Readiness:** {_readiness(results)}",
        f"- **Command:** `{command}`",
        f"- **Runs:** `{len(results)}`",
    ]
    if waited_seconds is not None:
        lines.append(f"- **Readiness wait:** `{waited_seconds:.1f} s` total")
    if max_temp_c is not None:
        lines.append(f"- **Highest package temperature:** `{max_temp_c:.2f} C`")
    lines += [
        "",
        "## Per-dataset results",
        "",
        "| Dataset | System | `nDCG@10` | `Recall@100` | `p50 (ms)` | `p99 (ms)` | `index_bytes` | Run ID |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]

    ordered = sorted(
        results,
        key=lambda r: (
            _dataset_rank(str((r.get("dataset") or {}).get("name", ""))),
            str((r.get("dataset") or {}).get("name", "")),
            str((r.get("system") or {}).get("name", "")),
        ),
    )
    for result in ordered:
        quality = (result.get("metrics") or {}).get("quality") or {}
        latency = (result.get("metrics") or {}).get("latency") or {}
        dataset = (result.get("dataset") or {}).get("name", "-")
        system = (result.get("system") or {}).get("name", "-")
        lines.append(
            "| `{ds}` | `{sys}` | `{ndcg}` | `{recall}` | `{p50}` | `{p99}` | {size} | `{run}` |".format(
                ds=dataset,
                sys=system,
                ndcg=f"{quality.get('ndcg@10', float('nan')):.4f}",
                recall=f"{quality.get('recall@100', float('nan')):.4f}",
                p50=_ms(latency.get("p50_ns")),
                p99=_ms(latency.get("p99_ns")),
                size=_bytes((result.get("build") or {}).get("index_bytes")),
                run=result.get("run_id", "-"),
            )
        )

    lines += [
        "",
        "## G2 T1 / T2 ratios (hybrid)",
        "",
        "T1 is `keyrag p50 <= 25%` of `hybrid-rrf` (`<= 50%` on `synth-100000`);",
        "T2 is the stretch tier `<= 10%`.",
        "",
        "| Dataset | `keyrag p50 (ms)` | `hybrid-rrf p50 (ms)` | Ratio | T1 bar | T1 | T2 |",
        "| :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]

    by_dataset: dict[str, dict[str, dict[str, Any]]] = {}
    for result in results:
        name = str((result.get("dataset") or {}).get("name", ""))
        system = str((result.get("system") or {}).get("name", ""))
        by_dataset.setdefault(name, {})[system] = result

    for dataset in sorted(by_dataset, key=lambda d: (_dataset_rank(d), d)):
        systems = by_dataset[dataset]
        baseline = systems.get("hybrid-rrf")
        keyrag = next(
            (r for r in systems.values() if _hybrid_keyrag(r)),
            None,
        )
        if baseline is None or keyrag is None:
            lines.append(f"| `{dataset}` | - | - | - | - | MISSING | MISSING |")
            continue
        base_ns = ((baseline.get("metrics") or {}).get("latency") or {}).get("p50_ns")
        key_ns = ((keyrag.get("metrics") or {}).get("latency") or {}).get("p50_ns")
        if not isinstance(base_ns, int) or not isinstance(key_ns, int) or base_ns <= 0:
            lines.append(f"| `{dataset}` | - | - | - | - | MISSING | MISSING |")
            continue
        ratio = key_ns / base_ns
        t1_bar = 0.50 if dataset == "synth-100000" else 0.25
        t1 = "PASS" if ratio <= t1_bar else "FAIL"
        t2 = "PASS" if ratio <= 0.10 else "FAIL"
        lines.append(
            f"| `{dataset}` | `{key_ns / 1_000_000:.4f}` | "
            f"`{base_ns / 1_000_000:.4f}` | `{ratio:.4f}` | "
            f"`<= {int(t1_bar * 100)}%` | **{t1}** | **{t2}** |"
        )

    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render the owner-run Phase 1 gate report from result directories."
    )
    parser.add_argument("result_dirs", nargs="+", type=Path)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs/PHASE1-GATE-RUN.md"),
        help="Output Markdown path (default: docs/PHASE1-GATE-RUN.md).",
    )
    parser.add_argument("--date", default=None, help="Override the header date (UTC).")
    parser.add_argument(
        "--state",
        type=Path,
        default=Path("bench/results/gate-state.json"),
        help="Gate state file for wait/temperature totals.",
    )
    args = parser.parse_args(argv)

    try:
        results = [load_result(path) for path in args.result_dirs]
        waited, hottest = state_readiness(load_gate_state(args.state))
        report = render_report(
            results,
            date=args.date,
            waited_seconds=waited,
            max_temp_c=hottest,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
