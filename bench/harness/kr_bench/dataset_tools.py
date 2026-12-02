"""数据集下载、BEIR 解包校验（含 zip-slip 防护）与流式合成扩展数据集生成器。"""

from __future__ import annotations

import bisect
import datetime
import hashlib
import heapq
import json
import random
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from kr_bench.dataset import DatasetError, load_and_verify_dataset, sha256_file

REGISTRY_PATH = Path(__file__).resolve().parent / "dataset_registry.json"


def load_dataset_registry(registry_path: Path | None = None) -> dict[str, dict[str, Any]]:
    p = registry_path or REGISTRY_PATH
    return json.loads(p.read_text(encoding="utf-8"))


def save_dataset_registry(reg: dict[str, dict[str, Any]], registry_path: Path | None = None) -> None:
    p = registry_path or REGISTRY_PATH
    p.write_text(json.dumps(reg, indent=2) + "\n", encoding="utf-8")


def _safe_extract_zip(zip_path: Path, extract_dir: Path) -> None:
    """安全解压 zip，拒绝绝对路径或包含 .. 的 zip-slip 成员。"""
    extract_root = extract_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            member = info.filename
            if member.startswith("/") or member.startswith("\\") or ".." in Path(member).parts:
                raise DatasetError(f"zip-slip rejected member path: {member!r}")
            dest = (extract_root / member).resolve()
            if dest != extract_root and extract_root not in dest.parents:
                raise DatasetError(f"zip-slip escaped extract dir: {member!r}")
        zf.extractall(extract_root)


def fetch_dataset(
    name: str,
    repo_root: Path,
    *,
    source_url: str | None = None,
    registry_path: Path | None = None,
) -> Path:
    """下载、TOFU/校验归档 SHA-256、安全解压并转换为 KeyRAG-Bench 格式。"""
    reg_p = registry_path or REGISTRY_PATH
    reg = load_dataset_registry(reg_p)
    if name not in reg:
        raise DatasetError(f"dataset {name!r} not in registry ({sorted(reg.keys())})")
    entry = reg[name]
    url = source_url or entry["source_url"]

    dl_dir = repo_root / "bench" / "datasets" / "_downloads"
    dl_dir.mkdir(parents=True, exist_ok=True)
    archive_path = dl_dir / f"{name}.zip"

    print(f"Downloading {name} from {url} ...", file=sys.stderr)
    last_exc: Exception | None = None
    for attempt in range(1, 4):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp, archive_path.open("wb") as out_f:
                expected_len_s = resp.headers.get("Content-Length") if hasattr(resp, "headers") and resp.headers else None
                shutil.copyfileobj(resp, out_f)
            if expected_len_s is not None and archive_path.stat().st_size != int(expected_len_s):
                raise DatasetError(
                    f"incomplete download for {name}: expected {expected_len_s} bytes, got {archive_path.stat().st_size}"
                )
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
            print(f"Download attempt {attempt}/3 failed for {name}: {exc}", file=sys.stderr)
    if last_exc is not None:
        raise DatasetError(f"download failed for {name}: {last_exc}") from last_exc

    actual_archive_sha = sha256_file(archive_path)
    expected_archive_sha = entry.get("archive_sha256")
    if expected_archive_sha is not None and actual_archive_sha != expected_archive_sha:
        raise DatasetError(
            f"archive SHA-256 mismatch for {name}: expected {expected_archive_sha}, got {actual_archive_sha}"
        )

    extract_tmp = dl_dir / f"_extract_{name}"
    if extract_tmp.exists():
        shutil.rmtree(extract_tmp)
    extract_tmp.mkdir(parents=True)
    try:
        _safe_extract_zip(archive_path, extract_tmp)

        # BEIR 解压目录通常为 <extract_tmp>/<name>/ 或直接位于根目录
        src_root = extract_tmp / name if (extract_tmp / name / "corpus.jsonl").is_file() else extract_tmp
        for req in ("corpus.jsonl", "queries.jsonl", "qrels/test.tsv"):
            if not (src_root / req).is_file():
                raise DatasetError(f"extracted archive for {name} missing {req}")

        out_dir = repo_root / "bench" / "datasets" / name
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)

        # 1. 解析 qrels/test.tsv（标准化表头并过滤空行）
        test_qids: set[str] = set()
        qrels_out = out_dir / "qrels.tsv"
        with (src_root / "qrels" / "test.tsv").open("r", encoding="utf-8") as qin, qrels_out.open("w", encoding="utf-8", newline="\n") as qout:
            qout.write("query-id\tcorpus-id\tscore\n")
            first = True
            for line in qin:
                s = line.strip()
                if not s:
                    continue
                parts = s.split("\t")
                if first and parts[0] == "query-id":
                    first = False
                    continue
                first = False
                if len(parts) != 3:
                    raise DatasetError(f"invalid qrels row in {name}: {s!r}")
                qid, did, sc_s = parts
                sc = int(sc_s)
                if sc < 0:
                    raise DatasetError(f"negative qrels score in {name}: {sc}")
                test_qids.add(qid)
                qout.write(f"{qid}\t{did}\t{sc}\n")

        # 2. 转换 corpus.jsonl（仅保留 _id, title, text）
        doc_count = 0
        corpus_out = out_dir / "corpus.jsonl"
        with (src_root / "corpus.jsonl").open("r", encoding="utf-8") as cin, corpus_out.open("w", encoding="utf-8", newline="\n") as cout:
            for line in cin:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                rec = {
                    "_id": str(obj["_id"]),
                    "title": str(obj.get("title", "")),
                    "text": str(obj.get("text", "")),
                }
                cout.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                doc_count += 1

        # 3. 过滤 queries.jsonl 仅保留出现在 test-split qrels 中的查询
        query_count = 0
        queries_out = out_dir / "queries.jsonl"
        with (src_root / "queries.jsonl").open("r", encoding="utf-8") as qin, queries_out.open("w", encoding="utf-8", newline="\n") as qout:
            for line in qin:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                qid = str(obj["_id"])
                if qid not in test_qids:
                    continue
                rec = {"_id": qid, "text": str(obj.get("text", ""))}
                qout.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                query_count += 1

        exp_docs = entry.get("expected_docs")
        exp_queries = entry.get("expected_queries")
        if exp_docs is not None and doc_count != exp_docs:
            raise DatasetError(f"{name} docs sanity count mismatch: expected {exp_docs}, got {doc_count}")
        if exp_queries is not None and query_count != exp_queries:
            raise DatasetError(f"{name} test queries sanity count mismatch: expected {exp_queries}, got {query_count}")

        manifest = {
            "name": name,
            "version": "beir-1",
            "license": entry.get("license", "unverified"),
            "source_url": url,
            "retrieved_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "archive_sha256": actual_archive_sha,
            "docs": doc_count,
            "queries": query_count,
            "sha256": {
                "corpus.jsonl": sha256_file(corpus_out),
                "queries.jsonl": sha256_file(queries_out),
                "qrels.tsv": sha256_file(qrels_out),
            },
        }
        (out_dir / "dataset.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        load_and_verify_dataset(out_dir)
        if expected_archive_sha is None:
            print(
                f"NOTICE [TOFU]: First download for {name}; recording archive_sha256={actual_archive_sha} in {reg_p}",
                file=sys.stderr,
            )
            entry["archive_sha256"] = actual_archive_sha
            save_dataset_registry(reg, reg_p)
        return out_dir
    finally:
        shutil.rmtree(extract_tmp, ignore_errors=True)


def _zipf_cdf(n: int) -> list[float]:
    weights = [1.0 / (i + 1) for i in range(n)]
    total = sum(weights)
    cdf: list[float] = []
    acc = 0.0
    for w in weights:
        acc += w / total
        cdf.append(acc)
    cdf[-1] = 1.0
    return cdf


def _sample_zipf(rng: random.Random, cdf: list[float], vocab: list[str]) -> str:
    idx = bisect.bisect_left(cdf, rng.random())
    if idx >= len(vocab):
        idx = len(vocab) - 1
    return vocab[idx]


def generate_synth_dataset(
    repo_root: Path,
    *,
    docs: int,
    queries: int = 500,
    seed: int = 1234,
    topics: int = 50,
) -> Path:
    """流式确定性生成 synth-<N> 数据集（不将全量语料留在内存中）。"""
    if docs < 1 or queries < 1 or topics < 1:
        raise DatasetError("docs, queries, and topics must be >= 1")

    name = f"synth-{docs}"
    out_dir = repo_root / "bench" / "datasets" / name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    rng = random.Random(seed)
    global_vocab = [f"gw{i}" for i in range(50000)]
    global_cdf = _zipf_cdf(50000)
    topic_vocabs = [[f"t{t}w{i}" for i in range(300)] for t in range(topics)]
    topic_cdf = _zipf_cdf(300)
    filler_vocab = [f"fl{i}" for i in range(100)]

    # 1. 先生成 Q 条查询（体积极小，常驻内存供流式重叠计算）
    query_records: list[tuple[str, int, set[str], str]] = []
    queries_by_topic: dict[int, list[int]] = {}
    for q_idx in range(queries):
        t = q_idx % topics
        q_len_topic = rng.randint(6, 10)
        q_len_global = rng.randint(1, 2)
        # 从主题最高频词（前 30 个）抽取 6-10 个词，外加 1-2 个全局词
        t_words = [rng.choice(topic_vocabs[t][:30]) for _ in range(q_len_topic)]
        g_words = [_sample_zipf(rng, global_cdf, global_vocab) for _ in range(q_len_global)]
        all_qw = t_words + g_words
        qid = f"sq-{q_idx:05d}"
        query_records.append((qid, t, set(all_qw), " ".join(all_qw)))
        queries_by_topic.setdefault(t, []).append(q_idx)

    queries_p = out_dir / "queries.jsonl"
    with queries_p.open("w", encoding="utf-8", newline="\n") as qf:
        for qid, _t, _qset, qtext in query_records:
            qf.write(json.dumps({"_id": qid, "text": qtext}, separators=(",", ":")) + "\n")

    # 2. 流式写入 corpus.jsonl，同时为每条查询维护前 10 重叠度的最小堆
    top_heaps: list[list[tuple[int, str]]] = [[] for _ in range(queries)]
    corpus_p = out_dir / "corpus.jsonl"
    with corpus_p.open("w", encoding="utf-8", newline="\n") as cf:
        for d_idx in range(docs):
            t = d_idx % topics
            d_len = rng.randint(80, 150)
            n_topic = int(round(d_len * 0.60))
            n_global = int(round(d_len * 0.25))
            n_filler = max(0, d_len - n_topic - n_global)

            words = (
                [_sample_zipf(rng, topic_cdf, topic_vocabs[t]) for _ in range(n_topic)]
                + [_sample_zipf(rng, global_cdf, global_vocab) for _ in range(n_global)]
                + [rng.choice(filler_vocab) for _ in range(n_filler)]
            )
            rng.shuffle(words)
            doc_id = f"sd-{d_idx:07d}"
            cf.write(json.dumps({"_id": doc_id, "title": "", "text": " ".join(words)}, separators=(",", ":")) + "\n")

            doc_wset = set(words)
            for q_idx in queries_by_topic.get(t, ()):
                overlap = len(doc_wset & query_records[q_idx][2])
                heap = top_heaps[q_idx]
                item = (overlap, doc_id)
                if len(heap) < 10:
                    heapq.heappush(heap, item)
                elif item > heap[0]:
                    heapq.heapreplace(heap, item)

    # 3. 写入 qrels.tsv（每条查询取重叠度前 10 篇，前 5 篇 grade=2，其余 grade=1）
    qrels_p = out_dir / "qrels.tsv"
    with qrels_p.open("w", encoding="utf-8", newline="\n") as rf:
        rf.write("query-id\tcorpus-id\tscore\n")
        for q_idx, (qid, _t, _qset, _qtext) in enumerate(query_records):
            ranked = sorted(top_heaps[q_idx], key=lambda x: (-x[0], x[1]))
            for rank_i, (_ov, did) in enumerate(ranked):
                grade = 2 if rank_i < 5 else 1
                rf.write(f"{qid}\t{did}\t{grade}\n")

    manifest = {
        "name": name,
        "version": f"synth-seed-{seed}-t{topics}",
        "license": "CC0-1.0",
        "description": f"Synthetic Zipf scaling dataset ({docs} docs, {queries} queries, {topics} topics, seed={seed})",
        "docs": docs,
        "queries": queries,
        "sha256": {
            "corpus.jsonl": sha256_file(corpus_p),
            "queries.jsonl": sha256_file(queries_p),
            "qrels.tsv": sha256_file(qrels_p),
        },
    }
    (out_dir / "dataset.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    load_and_verify_dataset(out_dir)
    return out_dir
