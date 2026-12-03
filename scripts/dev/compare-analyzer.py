#!/usr/bin/env python3
"""Compare kr-models analyzer against tantivy en_stem on BEIR datasets."""

import json
import subprocess
import sys
from pathlib import Path

import tantivy


def build_tantivy_analyzer():
    return (
        tantivy.TextAnalyzerBuilder(tantivy.Tokenizer.simple())
        .filter(tantivy.Filter.remove_long(40))
        .filter(tantivy.Filter.lowercase())
        .filter(tantivy.Filter.stemmer("english"))
        .build()
    )


def compare_dataset(dataset: str, bin_path: Path):
    corpus_path = Path("bench/datasets") / dataset / "corpus.jsonl"
    if not corpus_path.exists():
        print(f"SKIP {dataset}: {corpus_path} not found")
        return

    docs = []
    with corpus_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            title = (row.get("title") or "").replace("\n", " ").replace("\r", " ")
            text = (row.get("text") or "").replace("\n", " ").replace("\r", " ")
            docs.append(f"{title} {text}")

    ta = build_tantivy_analyzer()
    tantivy_seqs = [ta.analyze(d) for d in docs]

    proc = subprocess.run(
        [str(bin_path)],
        input="\n".join(docs) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    rust_lines = proc.stdout.splitlines()
    assert len(rust_lines) == len(docs), f"line mismatch: {len(rust_lines)} vs {len(docs)}"
    rust_seqs = [ln.split(" ") if ln else [] for ln in rust_lines]

    ident_docs = sum(1 for a, b in zip(tantivy_seqs, rust_seqs) if a == b)

    # Collect distinct raw alphanumeric words and their stems
    word_pairs = {}
    for d in docs:
        buf = []
        for ch in d:
            if ch.isalnum():
                buf.append(ch)
            elif buf:
                w = "".join(buf)
                buf.clear()
                if len(w.encode("utf-8")) < 40 and w not in word_pairs:
                    word_pairs[w] = None
        if buf:
            w = "".join(buf)
            if len(w.encode("utf-8")) < 40 and w not in word_pairs:
                word_pairs[w] = None

    words = list(word_pairs.keys())
    ta_stems = [ta.analyze(w) for w in words]
    proc_w = subprocess.run(
        [str(bin_path)],
        input="\n".join(words) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    rust_w_lines = proc_w.stdout.splitlines()
    assert len(rust_w_lines) == len(words)

    disagreements = []
    agree_words = 0
    for w, t_seq, r_line in zip(words, ta_stems, rust_w_lines):
        t_tok = t_seq[0] if t_seq else ""
        if t_tok == r_line:
            agree_words += 1
        else:
            disagreements.append((w, t_tok, r_line))

    doc_pct = 100.0 * ident_docs / len(docs)
    word_pct = 100.0 * agree_words / len(words)
    print(f"=== {dataset} ===")
    print(f"documents: {ident_docs}/{len(docs)} ({doc_pct:.4f}%)")
    print(f"distinct_words: {agree_words}/{len(words)} ({word_pct:.4f}%)")
    print(f"disagreements: {len(disagreements)}")
    for w, t_tok, r_tok in disagreements[:200]:
        print(f"  {w!r}: tantivy={t_tok!r} kr={r_tok!r}")


def main():
    subprocess.run(
        ["cargo", "build", "--release", "-p", "kr-models", "--example", "analyze", "--locked"],
        check=True,
    )
    bin_path = Path("target/release/examples/analyze")
    datasets = sys.argv[1:] or ["scifact", "nfcorpus"]
    for ds in datasets:
        compare_dataset(ds, bin_path)


if __name__ == "__main__":
    main()
