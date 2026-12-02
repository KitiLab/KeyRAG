"""Markdown 评测汇总报告生成模块（按 mode 与 test_only 分表渲染，校验失败行不崩溃）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from kr_bench.result import validate_result


def _fmt_bytes(n: int | None) -> str:
    if n is None:
        return "-"
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KiB"
    return f"{n / (1024 * 1024):.1f} MiB"


def _fmt_ns(ns: int) -> str:
    if ns < 1_000:
        return f"{ns} ns"
    if ns < 1_000_000:
        return f"{ns / 1_000:.2f} us"
    return f"{ns / 1_000_000:.2f} ms"


def _ready_label(hw: dict[str, Any]) -> str:
    flags: list[str] = []
    if not hw.get("bench_ready"):
        flags.append("NOT READY")
    if hw.get("source") == "fake":
        flags.append("FAKE HW")
    return ", ".join(flags) if flags else "OK"


def format_markdown_report(result_dirs: list[Path]) -> str:
    """按 (mode, test_only) 分组输出独立 Markdown 表格，绝不混排；无效结果标为 INVALID。"""
    headers = [
        "system",
        "dataset",
        "ndcg@10",
        "recall@100",
        "p50",
        "p99",
        "index size",
        "status",
        "ready",
    ]
    groups: dict[tuple[str, bool], list[list[str]]] = {}
    invalid_rows: list[list[str]] = []

    for rdir in result_dirs:
        res_file = rdir / "result.json"
        try:
            data = json.loads(res_file.read_text(encoding="utf-8"))
            validate_result(data)
        except Exception as exc:
            invalid_rows.append([rdir.name, "-", "-", "-", "-", "-", "-", f"INVALID ({exc})", "-"])
            continue

        mode = str(data["system"]["mode"])
        test_only = bool(data["system"]["test_only"])
        metrics = data.get("metrics")
        if metrics is not None:
            q = metrics["quality"]
            lat = metrics["latency"]
            ndcg10 = f"{q['ndcg@10']:.4f}"
            rec100 = f"{q['recall@100']:.4f}"
            p50 = _fmt_ns(int(lat["p50_ns"]))
            p99 = _fmt_ns(int(lat["p99_ns"]))
        else:
            ndcg10 = rec100 = p50 = p99 = "-"

        row = [
            str(data["system"]["name"]),
            str(data["dataset"]["name"]),
            ndcg10,
            rec100,
            p50,
            p99,
            _fmt_bytes(data["build"].get("index_bytes")),
            str(data["status"]),
            _ready_label(data["hardware"]),
        ]
        groups.setdefault((mode, test_only), []).append(row)

    sections: list[str] = []
    for (mode, test_only), rows in sorted(groups.items(), key=lambda x: (x[0][1], x[0][0])):
        title = f"### {mode}" + (" (test_only)" if test_only else "")
        table = [
            title,
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for row in rows:
            table.append("| " + " | ".join(row) + " |")
        sections.append("\n".join(table))

    if invalid_rows:
        table = [
            "### invalid",
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for row in invalid_rows:
            table.append("| " + " | ".join(row) + " |")
        sections.append("\n".join(table))

    return "\n\n".join(sections)
