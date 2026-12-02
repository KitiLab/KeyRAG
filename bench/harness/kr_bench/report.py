"""Markdown 评测汇总报告生成模块。"""

from __future__ import annotations

import json
from pathlib import Path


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


def format_markdown_report(result_dirs: list[Path]) -> str:
    """读取一个或多个结果目录的 result.json，输出 Markdown 对比表格。"""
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
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for rdir in result_dirs:
        data = json.loads((rdir / "result.json").read_text(encoding="utf-8"))
        q = data["metrics"]["quality"]
        lat = data["metrics"]["latency"]
        ready_lbl = "OK" if data["hardware"].get("bench_ready") else "NOT READY"
        row = [
            str(data["system"]["name"]),
            str(data["dataset"]["name"]),
            f"{q['ndcg@10']:.4f}",
            f"{q['recall@100']:.4f}",
            _fmt_ns(int(lat["p50_ns"])),
            _fmt_ns(int(lat["p99_ns"])),
            _fmt_bytes(data["build"].get("index_bytes")),
            str(data["status"]),
            ready_lbl,
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)
