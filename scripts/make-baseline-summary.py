#!/usr/bin/env python3
"""Generate docs/baselines/summary.json and docs/baselines/summary.md from bench/results/*/result.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _round4(v: float | None) -> float | None:
    return round(float(v), 4) if v is not None else None


def _round3(v: float | None) -> float | None:
    return round(float(v), 3) if v is not None else None


def _run_entry(res: dict[str, Any]) -> dict[str, Any]:
    q = res["metrics"]["quality"]
    lat = res["metrics"]["latency"]
    b = res["build"]
    p50_ms = lat["p50_ns"] / 1e6
    mean_s = lat["mean_ns"] / 1e9
    qps = (1.0 / mean_s) if mean_s > 0 else 0.0
    trec_sha = res.get("files", {}).get("run.trec", {}).get("sha256")
    return {
        "run_id": res["run_id"],
        "system": res["system"]["name"],
        "config": res["system"]["config"],
        "dataset": res["dataset"]["name"],
        "queries_scored": q["queries_scored"],
        "queries_without_relevant": q["queries_without_relevant"],
        "queries_without_results": q["queries_without_results"],
        "ndcg@10": _round4(q["ndcg@10"]),
        "ndcg@100": _round4(q["ndcg@100"]),
        "recall@10": _round4(q["recall@10"]),
        "recall@100": _round4(q["recall@100"]),
        "mrr@10": _round4(q["mrr@10"]),
        "precision@10": _round4(q["precision@10"]),
        "p50_ms": _round3(p50_ms),
        "p95_ms": _round3(lat["p95_ns"] / 1e6),
        "p99_ms": _round3(lat["p99_ns"] / 1e6),
        "qps": round(qps, 2),
        "build_seconds": _round3(b.get("seconds")),
        "peak_rss_mib": round(b["peak_rss_kib"] / 1024.0, 2) if b.get("peak_rss_kib") is not None else None,
        "index_mib": round(b["index_bytes"] / (1024.0 * 1024.0), 2) if b.get("index_bytes") is not None else None,
        "rank_stable": res["metrics"]["rank_stable"],
        "run_trec_sha256": trec_sha,
    }


def _find_determinism_pairs(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for e in entries:
        sha = e.get("run_trec_sha256")
        if not sha:
            continue
        key = (e["system"], e["dataset"], json.dumps(e["config"], sort_keys=True))
        by_key.setdefault(key, []).append(e)
    pairs: list[dict[str, Any]] = []
    for (sys_name, ds_name, _), group in sorted(by_key.items()):
        if len(group) >= 2:
            a, b = group[-2], group[-1]
            pairs.append(
                {
                    "system": sys_name,
                    "dataset": ds_name,
                    "run_ids": [a["run_id"], b["run_id"]],
                    "run_trec_sha256": [a["run_trec_sha256"], b["run_trec_sha256"]],
                    "byte_identical": a["run_trec_sha256"] == b["run_trec_sha256"],
                }
            )
    return pairs


def _render_md(runs: list[dict[str, Any]]) -> str:
    lines = [
        "# Phase 0 Baseline Summary",
        "",
        "| Run ID | System | Dataset | Embedder | embed_in_timer | nDCG@10 | Recall@100 | p50 (ms) | p95 (ms) | p99 (ms) | Build (s) | Peak RSS (MiB) | Index (MiB) |",
        "| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in runs:
        cfg = r.get("config") or {}
        emb = cfg.get("embedder", "-")
        eit = str(cfg.get("embed_in_timer", "-")).lower() if "embed_in_timer" in cfg else "-"
        ndcg10 = f"{r['ndcg@10']:.4f}" if r.get("ndcg@10") is not None else "-"
        rec100 = f"{r['recall@100']:.4f}" if r.get("recall@100") is not None else "-"
        p50 = f"{r['p50_ms']:.3f}" if r.get("p50_ms") is not None else "-"
        p95 = f"{r['p95_ms']:.3f}" if r.get("p95_ms") is not None else "-"
        p99 = f"{r['p99_ms']:.3f}" if r.get("p99_ms") is not None else "-"
        bs = f"{r['build_seconds']:.2f}" if r.get("build_seconds") is not None else "-"
        rss = f"{r['peak_rss_mib']:.1f}" if r.get("peak_rss_mib") is not None else "-"
        idx = f"{r['index_mib']:.2f}" if r.get("index_mib") is not None else "-"
        lines.append(
            f"| `{r['run_id']}` | `{r['system']}` | `{r['dataset']}` | `{emb}` | `{eit}` | {ndcg10} | {rec100} | {p50} | {p95} | {p99} | {bs} | {rss} | {idx} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate docs/baselines/summary.{json,md}")
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[1]))
    args = parser.parse_args()
    root = Path(args.repo_root).resolve()

    summary_json_path = root / "docs" / "baselines" / "summary.json"
    summary_md_path = root / "docs" / "baselines" / "summary.md"

    existing_by_id: dict[str, dict[str, Any]] = {}
    existing_doc: dict[str, Any] = {}
    if summary_json_path.is_file():
        existing_doc = json.loads(summary_json_path.read_text(encoding="utf-8"))
        for r in existing_doc.get("runs", []):
            existing_by_id[r["run_id"]] = r

    results_dir = root / "bench" / "results"
    bench_ready = existing_doc.get("bench_ready", False)
    if results_dir.is_dir():
        for res_file in sorted(results_dir.glob("*/result.json")):
            res = json.loads(res_file.read_text(encoding="utf-8"))
            if res.get("status") != "ok":
                continue
            if res.get("system", {}).get("test_only"):
                continue
            if res.get("dataset", {}).get("name") == "toy":
                continue
            entry = _run_entry(res)
            existing_by_id[entry["run_id"]] = entry
            bench_ready = bool(res.get("hardware", {}).get("bench_ready", bench_ready))

    runs = sorted(existing_by_id.values(), key=lambda r: (r["dataset"], r["system"], r["run_id"]))
    out_doc = {
        "schema": "kr-baseline-summary/2",
        "hardware_profile": existing_doc.get("hardware_profile", "KR-HW-1"),
        "bench_ready": bench_ready,
        "determinism_runs": _find_determinism_pairs(runs),
        "runs": runs,
    }
    summary_json_path.parent.mkdir(parents=True, exist_ok=True)
    summary_json_path.write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")
    summary_md_path.write_text(_render_md(runs), encoding="utf-8")
    print(f"Wrote {len(runs)} runs to {summary_json_path} and {summary_md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
