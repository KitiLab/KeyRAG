#!/usr/bin/env python3
"""Deterministically convert a pinned BERT/MiniLM HuggingFace directory into .krm v2."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

KRM_MAGIC = b"KRM1"
KRM_VERSION_2 = 2
DTYPE_F32 = 0
DTYPE_I8 = 2
DTYPE_BYTES = 3

# Castagnoli CRC32C lookup table (reflected poly 0x82F63B78)
_CRC_TABLE = []
for _i in range(256):
    _c = _i
    for _ in range(8):
        _c = (_c >> 1) ^ 0x82F63B78 if (_c & 1) else (_c >> 1)
    _CRC_TABLE.append(_c)


def crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    tbl = _CRC_TABLE
    for b in data:
        crc = tbl[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_safetensors(path: Path) -> dict[str, np.ndarray]:
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError("safetensors file too small")
    hdr_len = struct.unpack("<Q", raw[:8])[0]
    hdr_end = 8 + hdr_len
    if hdr_end > len(raw):
        raise ValueError("safetensors header out of bounds")
    hdr = json.loads(raw[8:hdr_end].decode("utf-8"))
    data_buf = memoryview(raw)[hdr_end:]
    tensors = {}
    for name, info in hdr.items():
        if name == "__metadata__":
            continue
        dtype = info["dtype"]
        shape = info["shape"]
        start, end = info["data_offsets"]
        if dtype == "F32":
            arr = np.frombuffer(data_buf[start:end], dtype="<f4").reshape(shape).copy()
        elif dtype == "I64":
            arr = np.frombuffer(data_buf[start:end], dtype="<i8").reshape(shape).copy()
        else:
            raise ValueError(f"unsupported safetensors dtype {dtype} for {name}")
        tensors[name] = arr
    return tensors


def pack_vocab_tensor(vocab_path: Path, expected_size: int) -> bytes:
    lines = vocab_path.read_text(encoding="utf-8").splitlines()
    if len(lines) != expected_size:
        raise ValueError(f"vocab size {len(lines)} != config {expected_size}")
    pool = bytearray()
    offsets = [0]
    for tok in lines:
        pool.extend(tok.encode("utf-8"))
        offsets.append(len(pool))
    out = bytearray(4 + len(offsets) * 4 + len(pool))
    struct.pack_into("<I", out, 0, len(lines))
    struct.pack_into(f"<{len(offsets)}I", out, 4, *offsets)
    out[4 + len(offsets) * 4 :] = pool
    return bytes(out)


def quantize_per_channel_i8(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if weight.ndim != 2:
        raise ValueError("weight must be 2D")
    max_abs = np.max(np.abs(weight), axis=1)
    scales = np.where((max_abs > 0.0) & np.isfinite(max_abs), max_abs / 127.0, 1.0).astype("<f4")
    inv = (1.0 / scales)[:, None]
    q = np.clip(np.rint(weight * inv), -127.0, 127.0).astype(np.int8)
    if np.any(q == -128):
        raise ValueError("forbidden -128 produced")
    return q, scales


def write_krm_v2(path: Path, tensors: list[tuple[str, int, list[int], bytes]]) -> None:
    count = len(tensors)
    table_bytes = count * 80
    data_start = ((64 + table_bytes + 63) // 64) * 64
    cur = data_start
    descs = []
    for name, dtype, dims, payload in tensors:
        if len(name.encode("utf-8")) > 32:
            raise ValueError(f"tensor name too long: {name}")
        off = cur
        crc = crc32c(payload)
        d4 = (dims + [0, 0, 0, 0])[:4]
        descs.append((name, dtype, len(dims), d4, off, len(payload), crc, payload))
        cur = ((cur + len(payload) + 63) // 64) * 64

    buf = bytearray(cur)
    buf[0:4] = KRM_MAGIC
    struct.pack_into("<II", buf, 4, KRM_VERSION_2, count)
    struct.pack_into("<I", buf, 12, crc32c(bytes(buf[0:12])))

    for i, (name, dtype, ndim, d4, off, length, crc, payload) in enumerate(descs):
        base = 64 + i * 80
        nb = name.encode("utf-8")
        buf[base : base + len(nb)] = nb
        struct.pack_into("<II4IQQI", buf, base + 32, dtype, ndim, *d4, off, length, crc)
        buf[off : off + length] = payload

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--quant", choices=["f32", "int8"], default="int8")
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--revision", default="1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
    args = ap.parse_args()

    cfg = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    if cfg.get("model_type") != "bert" or cfg.get("hidden_act") != "gelu":
        raise ValueError("unsupported model architecture; expected bert + gelu")

    pool_cfg = json.loads((args.model_dir / "1_Pooling" / "config.json").read_text(encoding="utf-8"))
    if not pool_cfg.get("pooling_mode_mean_tokens"):
        raise ValueError("expected pooling_mode_mean_tokens=true")

    sb_cfg_path = args.model_dir / "sentence_bert_config.json"
    max_seq_len = cfg["max_position_embeddings"]
    if sb_cfg_path.exists():
        sb_cfg = json.loads(sb_cfg_path.read_text(encoding="utf-8"))
        max_seq_len = int(sb_cfg.get("max_seq_length", max_seq_len))

    full_layers = int(cfg["num_hidden_layers"])
    num_layers = full_layers if args.layers is None else args.layers
    if num_layers <= 0 or num_layers > full_layers:
        raise ValueError(f"invalid --layers {num_layers} for model with {full_layers} layers")

    st = load_safetensors(args.model_dir / "model.safetensors")
    quant_mode = "int8_per_channel" if args.quant == "int8" else "none"

    manifest_lines = [
        "format_version=2",
        f"architecture={cfg['model_type']}",
        f"hidden_size={cfg['hidden_size']}",
        f"num_hidden_layers={num_layers}",
        f"num_attention_heads={cfg['num_attention_heads']}",
        f"intermediate_size={cfg['intermediate_size']}",
        f"hidden_act={cfg['hidden_act']}",
        f"layer_norm_eps={cfg['layer_norm_eps']}",
        f"max_position_embeddings={cfg['max_position_embeddings']}",
        f"max_seq_length={max_seq_len}",
        f"type_vocab_size={cfg['type_vocab_size']}",
        f"vocab_size={cfg['vocab_size']}",
        f"pad_token_id={cfg.get('pad_token_id', 0)}",
        "pooling=mean",
        "normalize=l2",
        f"quantization={quant_mode}",
        "source_model=sentence-transformers/all-MiniLM-L6-v2",
        f"source_revision={args.revision}",
        f"source_sha256_safetensors={sha256_file(args.model_dir / 'model.safetensors')}",
        f"source_sha256_config={sha256_file(args.model_dir / 'config.json')}",
        f"source_sha256_vocab={sha256_file(args.model_dir / 'vocab.txt')}",
    ]
    manifest_bytes = ("\n".join(manifest_lines) + "\n").encode("utf-8")
    vocab_bytes = pack_vocab_tensor(args.model_dir / "vocab.txt", int(cfg["vocab_size"]))

    tensors: list[tuple[str, int, list[int], bytes]] = [
        ("manifest", DTYPE_BYTES, [len(manifest_bytes)], manifest_bytes),
        ("vocab", DTYPE_BYTES, [int(cfg["vocab_size"])], vocab_bytes),
    ]

    def add_f32(name: str, src_key: str) -> None:
        arr = st[src_key].astype("<f4")
        tensors.append((name, DTYPE_F32, list(arr.shape), arr.tobytes()))

    add_f32("emb.word", "embeddings.word_embeddings.weight")
    add_f32("emb.pos", "embeddings.position_embeddings.weight")
    add_f32("emb.type", "embeddings.token_type_embeddings.weight")
    add_f32("emb.ln.w", "embeddings.LayerNorm.weight")
    add_f32("emb.ln.b", "embeddings.LayerNorm.bias")

    def add_linear(prefix: str, st_prefix: str) -> None:
        w = st[f"{st_prefix}.weight"].astype("<f4")
        b = st[f"{st_prefix}.bias"].astype("<f4")
        if args.quant == "int8":
            q, s = quantize_per_channel_i8(w)
            tensors.append((f"{prefix}.w", DTYPE_I8, list(q.shape), q.tobytes()))
            tensors.append((f"{prefix}.s", DTYPE_F32, list(s.shape), s.tobytes()))
        else:
            tensors.append((f"{prefix}.w", DTYPE_F32, list(w.shape), w.tobytes()))
        tensors.append((f"{prefix}.b", DTYPE_F32, list(b.shape), b.tobytes()))

    for i in range(num_layers):
        lp = f"encoder.layer.{i}"
        add_linear(f"l{i}.q", f"{lp}.attention.self.query")
        add_linear(f"l{i}.k", f"{lp}.attention.self.key")
        add_linear(f"l{i}.v", f"{lp}.attention.self.value")
        add_linear(f"l{i}.o", f"{lp}.attention.output.dense")
        add_f32(f"l{i}.ln1.w", f"{lp}.attention.output.LayerNorm.weight")
        add_f32(f"l{i}.ln1.b", f"{lp}.attention.output.LayerNorm.bias")
        add_linear(f"l{i}.ff1", f"{lp}.intermediate.dense")
        add_linear(f"l{i}.ff2", f"{lp}.output.dense")
        add_f32(f"l{i}.ln2.w", f"{lp}.output.LayerNorm.weight")
        add_f32(f"l{i}.ln2.b", f"{lp}.output.LayerNorm.bias")

    write_krm_v2(args.out, tensors)
    print(f"Wrote {args.out} ({args.out.stat().st_size} bytes, {len(tensors)} tensors, quant={quant_mode}, layers={num_layers})")


if __name__ == "__main__":
    main()
