#!/usr/bin/env python3
"""Distill BAAI/bge-small-en-v1.5 vocabulary embeddings into models/static-bge-small-v1.krm."""

import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

sys.path.insert(0, str(Path("bench/harness").resolve()))
from kr_bench.dataset import load_and_verify_dataset
from kr_bench.metrics import compute_quality_metrics

KRM_MAGIC = b"KRM1"
KRM_VERSION = 1


def crc32c(data: bytes) -> int:
    # Pure-Python Castagnoli CRC32C (reflected poly 0x82F63B78)
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ 0x82F63B78 if (crc & 1) else (crc >> 1)
    return crc ^ 0xFFFFFFFF


def write_krm(path: Path, tensors: list[tuple[str, int, list[int], bytes]]) -> None:
    count = len(tensors)
    table_bytes = count * 80
    data_start = ((64 + table_bytes + 63) // 64) * 64
    cur = data_start
    descs = []
    for name, dtype, dims, payload in tensors:
        off = cur
        crc = crc32c(payload)
        d4 = (dims + [0, 0, 0, 0])[:4]
        descs.append((name, dtype, len(dims), d4, off, len(payload), crc, payload))
        cur = ((cur + len(payload) + 63) // 64) * 64

    buf = bytearray(cur)
    buf[0:4] = KRM_MAGIC
    struct.pack_into("<II", buf, 4, KRM_VERSION, count)
    struct.pack_into("<I", buf, 12, crc32c(bytes(buf[0:12])))

    for i, (name, dtype, ndim, d4, off, length, crc, payload) in enumerate(descs):
        base = 64 + i * 80
        nb = name.encode("utf-8")[:32]
        buf[base : base + len(nb)] = nb
        struct.pack_into("<II4IQQI", buf, base + 32, dtype, ndim, *d4, off, length, crc)
        buf[off : off + length] = payload

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))


def embed_vocab_tokens(model: TextEmbedding, vocab_size: int, batch_size: int = 512) -> np.ndarray:
    inner = model.model
    sess = inner.model
    input_names = [inp.name for inp in sess.get_inputs()]
    cls_id = 101
    sep_id = 102
    dim = 384
    out = np.zeros((vocab_size, dim), dtype=np.float32)

    for start in range(0, vocab_size, batch_size):
        end = min(start + batch_size, vocab_size)
        bs = end - start
        ids = np.zeros((bs, 3), dtype=np.int64)
        ids[:, 0] = cls_id
        ids[:, 1] = np.arange(start, end, dtype=np.int64)
        ids[:, 2] = sep_id
        mask = np.ones((bs, 3), dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in input_names:
            feeds["token_type_ids"] = np.zeros((bs, 3), dtype=np.int64)
        res = sess.run(None, feeds)[0]
        # CLS token pooling (index 0)
        cls_vecs = res[:, 0, :]
        norms = np.linalg.norm(cls_vecs, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        out[start:end] = cls_vecs / norms
        if (start // batch_size) % 10 == 0:
            print(f"  embedded {end}/{vocab_size} tokens", file=sys.stderr)
    return out


def load_beir_texts(ds_name: str):
    ds_dir = Path("bench/datasets") / ds_name
    ds = load_and_verify_dataset(ds_dir)
    cids, ctexts = [], []
    with (ds_dir / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            cids.append(row["_id"])
            t = (row.get("title") or "").strip()
            x = (row.get("text") or "").strip()
            ctexts.append(f"{t} {x}".strip() if t else x)
    qmap = {}
    with (ds_dir / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            qmap[row["_id"]] = (row.get("text") or "").strip()
    qids = list(ds.query_ids)
    qtexts = [qmap[qid] for qid in qids]
    return ds.qrels, cids, ctexts, qids, qtexts


def eval_variant(
    ds_name: str,
    tok,
    table: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, float]:
    qrels, corpus_ids, corpus_texts, query_ids, q_texts = load_beir_texts(ds_name)
    tok.no_truncation()
    tok.no_padding()

    def encode_batch(texts: list[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), table.shape[1]), dtype=np.float32)
        for i, t in enumerate(texts):
            ids = tok.encode(t, add_special_tokens=False).ids
            if not ids:
                continue
            w = weights[ids]
            v = (table[ids] * w[:, None]).sum(axis=0)
            tw = float(w.sum())
            if tw > 0.0:
                v /= tw
            n = float(np.linalg.norm(v))
            if n > 0.0:
                vecs[i] = v / n
        return vecs

    c_vecs = encode_batch(corpus_texts)
    q_vecs = encode_batch(q_texts)

    scores = q_vecs @ c_vecs.T
    rankings = {}
    for qi, qid in enumerate(query_ids):
        row = scores[qi]
        top_idx = np.argpartition(-row, min(100, len(row) - 1))[:100]
        top_idx = top_idx[np.argsort(-row[top_idx], kind="stable")]
        rankings[qid] = [corpus_ids[idx] for idx in top_idx]

    m = compute_quality_metrics(qrels, rankings, query_ids=query_ids)
    return float(m["ndcg@10"]), float(m["recall@100"])


def main():
    model = TextEmbedding("BAAI/bge-small-en-v1.5")
    tok = model.model.tokenizer
    vocab = tok.get_vocab()
    vocab_size = len(vocab)
    inv_vocab = [""] * vocab_size
    for k, v in vocab.items():
        inv_vocab[v] = k

    print(f"Distilling {vocab_size} tokens from BAAI/bge-small-en-v1.5...", file=sys.stderr)
    raw = embed_vocab_tokens(model, vocab_size)

    # V1: mean-center only
    mean = raw.mean(axis=0, keepdims=True)
    v1 = raw - mean

    # V2: mean-center + remove PC1
    _, _, vt = np.linalg.svd(v1, full_matrices=False)
    pc1 = vt[0:1, :]  # shape (1, 384)
    v2 = v1 - (v1 @ pc1.T) @ pc1

    # IDF weights from scifact corpus
    _, _, sci_texts, _, _ = load_beir_texts("scifact")
    tok.no_truncation()
    tok.no_padding()
    df = np.zeros(vocab_size, dtype=np.float64)
    n_docs = len(sci_texts)
    for txt in sci_texts:
        for tid in set(tok.encode(txt, add_special_tokens=False).ids):
            df[tid] += 1.0
    idf_weights = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
    # Suppress special tokens [PAD]=0, [UNK]=100, [CLS]=101, [SEP]=102
    for sid in (0, 100, 101, 102):
        idf_weights[sid] = 0.0
    ones = np.ones(vocab_size, dtype=np.float32)
    for sid in (0, 100, 101, 102):
        ones[sid] = 0.0

    # Evaluate V1, V2, V3 on SciFact ONLY for selection
    sci_v1 = eval_variant("scifact", tok, v1, ones)
    sci_v2 = eval_variant("scifact", tok, v2, ones)
    sci_v3 = eval_variant("scifact", tok, v2, idf_weights)

    candidates = [
        ("V1 (mean-center)", v1, ones, sci_v1),
        ("V2 (mean-center - PC1)", v2, ones, sci_v2),
        ("V3 (V2 + SciFact IDF)", v2, idf_weights, sci_v3),
    ]
    best_name, best_table, best_w, _ = max(candidates, key=lambda c: c[3][0])

    print("\n| Variant | SciFact nDCG@10 | SciFact R@100 | NFCorpus (held-out) nDCG@10 | NFCorpus R@100 |")
    print("| :--- | ---: | ---: | ---: | ---: |")
    for name, tbl, w, (sn, sr) in candidates:
        nn, nr = eval_variant("nfcorpus", tok, tbl, w)
        mark = " **CHOSEN**" if name == best_name else ""
        print(f"| {name}{mark} | {sn:.4f} | {sr:.4f} | {nn:.4f} | {nr:.4f} |")

    # Quantize chosen table to int8 (-127..=127) with per-row f32 scale
    max_abs = np.max(np.abs(best_table), axis=1)
    scales = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
    q_rows = np.clip(np.round(best_table / scales[:, None]), -127, 127).astype(np.int8)

    # Pack vocab bytes tensor: u32 count, u32 offsets[count+1], utf8 pool
    pool = bytearray()
    offsets = [0]
    for s in inv_vocab:
        pool.extend(s.encode("utf-8"))
        offsets.append(len(pool))
    vocab_tensor = struct.pack("<I", vocab_size) + struct.pack(f"<{vocab_size + 1}I", *offsets) + bytes(pool)

    meta_str = (
        f"model=BAAI/bge-small-en-v1.5\n"
        f"revision=aa8f8b060edb\n"
        f"variant={best_name}\n"
        f"vocab_size={vocab_size}\n"
        f"dim=384\n"
    ).encode("utf-8")

    out_path = Path("models/static-bge-small-v1.krm")
    write_krm(
        out_path,
        [
            ("vocab", 3, [vocab_size], vocab_tensor),
            ("embeddings", 2, [vocab_size, 384], q_rows.tobytes()),
            ("scales", 0, [vocab_size], scales.astype("<f4").tobytes()),
            ("weights", 0, [vocab_size], best_w.astype("<f4").tobytes()),
            ("metadata", 3, [len(meta_str)], meta_str),
        ],
    )
    print(f"\nWrote {out_path} ({out_path.stat().st_size / (1024 * 1024):.2f} MiB)", file=sys.stderr)


if __name__ == "__main__":
    main()
