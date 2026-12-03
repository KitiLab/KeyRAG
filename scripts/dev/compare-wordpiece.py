#!/usr/bin/env python3
"""Compare kr-models WordPieceTokenizer against fastembed bge-small-en-v1.5 tokenizer."""

import json
import random
import subprocess
import tempfile
from pathlib import Path

from fastembed import TextEmbedding


def load_strings(datasets):
    pool = []
    for ds in datasets:
        for fn in ("corpus.jsonl", "queries.jsonl"):
            p = Path("bench/datasets") / ds / fn
            if not p.exists():
                continue
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    t = (row.get("title") or "").strip()
                    x = (row.get("text") or "").strip()
                    s = f"{t} {x}".strip() if t else x
                    s = s.replace("\n", " ").replace("\r", " ")
                    if s:
                        pool.append(s)
    return pool


def main():
    model = TextEmbedding("BAAI/bge-small-en-v1.5")
    tok = model.model.tokenizer
    vocab = tok.get_vocab()
    inv_vocab = [""] * len(vocab)
    for k, v in vocab.items():
        inv_vocab[v] = k

    pool = load_strings(["scifact", "nfcorpus"])
    rng = random.Random(1234)
    samples = rng.sample(pool, 1000)

    subprocess.run(
        ["cargo", "build", "--release", "-p", "kr-models", "--example", "wordpiece", "--locked"],
        check=True,
    )

    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt") as vf:
        vf.write("\n".join(inv_vocab) + "\n")
        vf.flush()

        proc = subprocess.run(
            ["target/release/examples/wordpiece", vf.name],
            input="\n".join(samples) + "\n",
            text=True,
            capture_output=True,
            check=True,
        )
    rust_lines = proc.stdout.splitlines()
    assert len(rust_lines) == len(samples)

    # Disable truncation/padding and strip [CLS], [SEP] from reference
    tok.no_truncation()
    tok.no_padding()
    agree = 0
    disagree = []
    for s, r_line in zip(samples, rust_lines):
        enc = tok.encode(s, add_special_tokens=False)
        ref_ids = enc.ids
        kr_ids = [int(x) for x in r_line.split()] if r_line else []
        if ref_ids == kr_ids:
            agree += 1
        else:
            disagree.append((s[:100], ref_ids[:16], kr_ids[:16]))

    pct = 100.0 * agree / len(samples)
    print(f"WordPiece agreement: {agree}/{len(samples)} ({pct:.2f}%)")
    for s, r, k in disagree[:20]:
        print(f"  MISMATCH: {s!r}\n    ref={r}\n    kr ={k}")


if __name__ == "__main__":
    main()
