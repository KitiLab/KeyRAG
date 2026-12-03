"""kr_bench 命令行接口。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from kr_bench.dataset import DatasetError, load_and_verify_dataset
from kr_bench.dataset_tools import fetch_dataset, generate_synth_dataset, load_dataset_registry
from kr_bench.metrics import compute_quality_metrics, parse_trec_run
from kr_bench.registry import discover_datasets, discover_systems, find_repo_root
from kr_bench.report import format_markdown_report
from kr_bench.result import validate_result
from kr_bench.runner import PreflightError, run_benchmark
from kr_bench.toy_dataset import ensure_toy_dataset


def _parse_timeouts(items: list[str] | None) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in items or []:
        cmd, sep, val = item.partition("=")
        if not sep or not cmd:
            raise ValueError(f"invalid --timeout '{item}' (expected CMD=SECONDS)")
        sec = float(val)
        if sec <= 0:
            raise ValueError(f"--timeout seconds must be > 0, got {sec}")
        out[cmd] = sec
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kr_bench", description="KeyRAG-Bench harness CLI")
    sub = parser.add_subparsers(dest="subcmd", required=True)

    sub.add_parser("list-systems", help="List registered systems under bench/baselines/")
    sub.add_parser("list-datasets", help="List registered and fetched datasets under bench/datasets/")

    p_fetch = sub.add_parser("fetch-dataset", help="Download and convert a BEIR dataset")
    p_fetch.add_argument("name")
    p_fetch.add_argument("--source-url", default=None)

    p_ver = sub.add_parser("verify-dataset", help="Verify an installed dataset")
    p_ver.add_argument("name")

    p_synth = sub.add_parser("gen-synth", help="Generate a deterministic synthetic scaling dataset")
    p_synth.add_argument("--docs", type=int, required=True)
    p_synth.add_argument("--queries", type=int, default=500)
    p_synth.add_argument("--seed", type=int, default=1234)
    p_synth.add_argument("--topics", type=int, default=50)

    p_run = sub.add_parser("run", help="Run a system against a dataset")
    p_run.add_argument("--system", required=True)
    p_run.add_argument("--dataset", required=True)
    p_run.add_argument("--config", default=None, help="JSON object overriding adapter default_config")
    p_run.add_argument("--k", type=int, default=100)
    p_run.add_argument("--warmup", type=int, default=1)
    p_run.add_argument("--passes", type=int, default=3)
    p_run.add_argument("--seed", type=int, default=1234)
    p_run.add_argument("--cpus", default=None, help="CPU list for taskset pinning")
    p_run.add_argument("--timeout", action="append", default=None, help="Override timeout: CMD=SECONDS")
    p_run.add_argument("--allow-not-ready", action="store_true")

    p_val = sub.add_parser("validate", help="Validate a result directory")
    p_val.add_argument("result_dir", type=Path)

    p_rep = sub.add_parser("report", help="Render Markdown table from result directories")
    p_rep.add_argument("result_dirs", nargs="+", type=Path)

    p_score = sub.add_parser("score-run", help="Score a TREC run file against a dataset")
    p_score.add_argument("dataset")
    p_score.add_argument("run_file", type=Path)

    args = parser.parse_args(argv)
    root = find_repo_root()

    if args.subcmd == "list-systems":
        systems = discover_systems(root)
        for name, meta in systems.items():
            print(f"{name}\t{meta['mode']}\ttest_only={meta['test_only']}\t{meta['description']}")
        return 0

    if args.subcmd == "list-datasets":
        ensure_toy_dataset(root / "bench" / "datasets" / "toy")
        datasets = discover_datasets(root)
        reg = load_dataset_registry()
        for name in sorted(set(datasets.keys()) | set(reg.keys())):
            if name in datasets:
                meta = datasets[name]
                print(f"{name}\tready\tv{meta.get('version', '1')}\tdocs={meta.get('docs')}\tqueries={meta.get('queries')}")
            else:
                r = reg[name]
                print(f"{name}\tnot-fetched\t-\tdocs={r.get('expected_docs')}\tqueries={r.get('expected_queries')}")
        return 0

    if args.subcmd == "fetch-dataset":
        try:
            out_dir = fetch_dataset(args.name, root, source_url=args.source_url)
            print(f"READY: {args.name} -> {out_dir}")
        except DatasetError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        return 0

    if args.subcmd == "verify-dataset":
        ds_dir = root / "bench" / "datasets" / args.name
        try:
            loaded = load_and_verify_dataset(ds_dir)
            print(f"VERIFIED: {args.name} (docs={len(loaded.corpus_ids)}, queries={len(loaded.query_ids)})")
        except DatasetError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        return 0

    if args.subcmd == "gen-synth":
        try:
            out_dir = generate_synth_dataset(
                root,
                docs=args.docs,
                queries=args.queries,
                seed=args.seed,
                topics=args.topics,
            )
            print(f"GENERATED: {out_dir}")
        except DatasetError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        return 0

    if args.subcmd == "run":
        try:
            cfg_override = json.loads(args.config) if args.config else None
            timeouts = _parse_timeouts(args.timeout)
        except Exception as exc:
            print(f"PREFLIGHT ERROR: {exc}", file=sys.stderr)
            return 2

        try:
            run_dir, result = run_benchmark(
                args.system,
                args.dataset,
                config_override=cfg_override,
                k=args.k,
                warmup_passes=args.warmup,
                timed_passes=args.passes,
                seed=args.seed,
                cpus=args.cpus,
                allow_not_ready=args.allow_not_ready,
                timeouts=timeouts,
                repo_root=root,
            )
        except PreflightError as exc:
            print(f"PREFLIGHT ERROR: {exc}", file=sys.stderr)
            return 2
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

        print(f"run_dir={run_dir}")
        if result["status"] != "ok":
            print(f"status=error error={result['error']}", file=sys.stderr)
            return 1
        print(
            f"status={result['status']} ndcg@10={result['metrics']['quality']['ndcg@10']:.4f} "
            f"p50_ns={result['metrics']['latency']['p50_ns']}"
        )
        return 0

    if args.subcmd == "validate":
        res_file = args.result_dir / "result.json"
        if not res_file.is_file():
            print(f"ERROR: missing {res_file}", file=sys.stderr)
            return 1
        try:
            data = json.loads(res_file.read_text(encoding="utf-8"))
            validate_result(data)
        except Exception as exc:
            print(f"INVALID: {exc}", file=sys.stderr)
            return 1
        print(f"VALID: {res_file}")
        return 0

    if args.subcmd == "report":
        print(format_markdown_report(args.result_dirs))
        return 0

    if args.subcmd == "score-run":
        ds_dir = root / "bench" / "datasets" / args.dataset
        loaded = load_and_verify_dataset(ds_dir)
        rankings = parse_trec_run(args.run_file)
        metrics = compute_quality_metrics(loaded.qrels, rankings, query_ids=loaded.query_ids)
        print(json.dumps(metrics, indent=2, sort_keys=True))
        return 0

    return 2
