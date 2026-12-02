"""确定性合成 Toy 数据集生成器（200 篇文档、20 条查询、10 个主题）。"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_toy_dataset(target_dir: Path, seed: int = 1234) -> Path:
    """若目标目录尚无 dataset.json，则使用固定种子确定性生成 toy 数据集。"""
    if (target_dir / "dataset.json").is_file():
        return target_dir

    target_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # 10 个主题，每个主题 30 个专属词 + 共享填充词，保证 BM25 显著优于随机基线
    num_topics = 10
    topic_vocab = [[f"t{t}kw{w}" for w in range(30)] for t in range(num_topics)]
    filler_vocab = [f"common{w}" for w in range(40)]

    docs_per_topic = 20
    corpus_lines: list[str] = []
    doc_topics: dict[str, int] = {}
    doc_grade_hint: dict[str, int] = {}

    for t in range(num_topics):
        for d in range(docs_per_topic):
            doc_idx = t * docs_per_topic + d
            doc_id = f"doc-{doc_idx:04d}"
            doc_topics[doc_id] = t
            # 前 10 篇使用更多核心主题词（qrels 等级 2），后 10 篇使用较少主题词（等级 1）
            grade = 2 if d < 10 else 1
            doc_grade_hint[doc_id] = grade

            kw_count = 14 if grade == 2 else 6
            kw_words = [rng.choice(topic_vocab[t][:15] if grade == 2 else topic_vocab[t][10:]) for _ in range(kw_count)]
            fill_words = [rng.choice(filler_vocab) for _ in range(18)]
            tokens = kw_words + fill_words
            rng.shuffle(tokens)
            title = f"Topic {t} Document {d} " + " ".join(kw_words[:3])
            text = " ".join(tokens)
            corpus_lines.append(json.dumps({"_id": doc_id, "title": title, "text": text}, separators=(",", ":")))

    queries_lines: list[str] = []
    qrel_lines: list[str] = ["query-id\tcorpus-id\tscore"]
    for t in range(num_topics):
        for q_sub in range(2):
            q_idx = t * 2 + q_sub
            qid = f"q-{q_idx:03d}"
            # 查询包含该主题的高频关键词，使 BM25 能准确召回对应主题文档
            q_words = topic_vocab[t][q_sub * 4 : q_sub * 4 + 6] + [rng.choice(filler_vocab)]
            queries_lines.append(json.dumps({"_id": qid, "text": " ".join(q_words)}, separators=(",", ":")))
            for d in range(docs_per_topic):
                doc_id = f"doc-{t * docs_per_topic + d:04d}"
                qrel_lines.append(f"{qid}\t{doc_id}\t{doc_grade_hint[doc_id]}")

    corpus_p = target_dir / "corpus.jsonl"
    queries_p = target_dir / "queries.jsonl"
    qrels_p = target_dir / "qrels.tsv"

    corpus_p.write_text("\n".join(corpus_lines) + "\n", encoding="utf-8")
    queries_p.write_text("\n".join(queries_lines) + "\n", encoding="utf-8")
    qrels_p.write_text("\n".join(qrel_lines) + "\n", encoding="utf-8")

    manifest = {
        "name": "toy",
        "version": "1",
        "license": "CC0-1.0",
        "description": "Deterministic 200-doc / 20-query / 10-topic synthetic benchmark dataset",
        "docs": len(corpus_lines),
        "queries": len(queries_lines),
        "sha256": {
            "corpus.jsonl": _sha256_file(corpus_p),
            "queries.jsonl": _sha256_file(queries_p),
            "qrels.tsv": _sha256_file(qrels_p),
        },
    }
    (target_dir / "dataset.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target_dir
