# KeyRAG Model Format (`.krm` v1 and v2)

Little-endian binary format for static embedding tables (`v1`) and transformer encoders (`v2`), designed for zero-copy `mmap` and integrity verification via CRC32C (Castagnoli).

## Layout
1. **Header** (`64` bytes at offset `0`)
2. **Tensor Table** (`tensor_count * 80` bytes starting at offset `64`, zero-padded to a 64-byte boundary)
3. **Tensor Payloads** (each payload starts at a 64-byte aligned offset)

## Header (`64` bytes)
| Offset | Size | Type | Field | Meaning |
| ---: | ---: | :--- | :--- | :--- |
| `0` | `4` | `[u8; 4]` | `magic` | `b"KRM1"` |
| `4` | `4` | `u32` | `version` | `1` (static encoder) or `2` (transformer encoder) |
| `8` | `4` | `u32` | `tensor_count` | Number of tensor descriptors |
| `12` | `4` | `u32` | `header_crc32c` | CRC32C of bytes `[0..12)` |
| `16` | `48` | `[u8; 48]` | `reserved` | Zeroes |

**Compatibility rule:**
- Readers supporting v1 and v2 accept `version` `1` or `2` and reject any other version with `UnsupportedVersion`.
- v1-only consumers (e.g., `StaticEmbedder`) MUST reject `version != 1` clearly rather than partially loading v2 files.
- Readers MUST validate tensor name uniqueness, `ndim` (`1..=4`), non-overlapping payload ranges, 64-byte alignment, payload byte lengths matching `dtype * product(dims)` (for `F32`/`F16`/`I8`), and CRC32C checksums before exposing a model handle.

## Tensor Table Entry (`80` bytes)
| Offset | Size | Type | Field | Meaning |
| ---: | ---: | :--- | :--- | :--- |
| `0` | `32` | `[u8; 32]` | `name` | UTF-8 tensor name, zero-padded |
| `32` | `4` | `u32` | `dtype` | `0 = f32`, `1 = f16`, `2 = i8`, `3 = bytes` |
| `36` | `4` | `u32` | `ndim` | `1..=4` |
| `40` | `16` | `[u32; 4]` | `dims` | Dimension sizes (`0` for unused dims) |
| `56` | `8` | `u64` | `offset` | 64-byte aligned byte offset from start of file |
| `64` | `8` | `u64` | `length` | Payload byte length |
| `72` | `4` | `u32` | `crc32c` | CRC32C of payload `[offset .. offset + length)` |
| `76` | `4` | `u32` | `reserved` | `0` |

## Static Encoder Tensors (`static-bge-small-v1.krm`)
- `vocab` (`dtype = bytes`, `ndim = 1`, `dims = [vocab_size]`): `count: u32`, `offsets: [u32; count + 1]`, UTF-8 token pool.
- `embeddings` (`dtype = i8`, `ndim = 2`, `dims = [vocab_size, dim]`): row-major signed `int8` rows (`-127..=127`).
- `scales` (`dtype = f32`, `ndim = 1`, `dims = [vocab_size]`): per-token quantization scale.
- `weights` (`dtype = f32`, `ndim = 1`, `dims = [vocab_size]`): per-token weighting factor (`1.0` for unweighted, IDF weight for weighted).
- `metadata` (`dtype = bytes`, `ndim = 1`, `dims = [len]`): UTF-8 key=value lines recording `model`, `revision`, `variant`, `vocab_size`, `dim`.

## Regeneration
`models/static-bge-small-v1.krm` (`11.72 MiB`) exceeds the `1 MiB` tracked-file policy limit (`R4`) and is gitignored (`*.krm`). Regenerate locally with:
```bash
bench/baselines/.venv/bin/python3 tools/distill_static.py
```

## Transformer Encoder Tensors (`.krm` v2)

### Required Tensors
- `manifest` (`dtype = bytes`, `ndim = 1`, `dims = [len]`): UTF-8 `key=value\n` lines recording:
  - `format_version=2`
  - `architecture=bert`
  - `hidden_size`, `num_hidden_layers`, `num_attention_heads`, `intermediate_size`
  - `hidden_act` (`gelu`), `layer_norm_eps`, `max_position_embeddings`, `max_seq_length`
  - `type_vocab_size`, `vocab_size`, `pad_token_id`
  - `pooling` (`mean`), `normalize` (`l2`)
  - `quantization` (`none` or `int8_per_channel`)
  - `source_model`, `source_revision`, and `source_sha256_*` hashes
- `vocab` (`dtype = bytes`, `ndim = 1`, `dims = [vocab_size]`): `count: u32`, `offsets: [u32; count + 1]`, UTF-8 token pool.
- Token/position/type embeddings (`dtype = f32`):
  - `emb.word` (`[vocab_size, hidden_size]`)
  - `emb.pos` (`[max_position_embeddings, hidden_size]`)
  - `emb.type` (`[type_vocab_size, hidden_size]`)
  - `emb.ln.w` (`[hidden_size]`), `emb.ln.b` (`[hidden_size]`)

### Per-Layer Tensors (`i = 0 .. num_hidden_layers - 1`)
- Attention projections (`q`, `k`, `v`, `o`) and feed-forward projections (`ff1`, `ff2`):
  - `l{i}.{proj}.w`: `[out_dim, in_dim]`, `dtype = f32` (when `quantization=none`) or `dtype = i8` in `[-127, 127]` (`-128` forbidden, when `quantization=int8_per_channel`).
  - `l{i}.{proj}.b`: `[out_dim]`, `dtype = f32`.
  - `l{i}.{proj}.s` (required when `quantization=int8_per_channel`): `[out_dim]`, `dtype = f32` per-output-channel symmetric scale (`max_abs_row / 127.0f`, or `1.0f` if row is all zero).
- Layer norms:
  - `l{i}.ln1.w`, `l{i}.ln1.b` (`[hidden_size]`, `dtype = f32`)
  - `l{i}.ln2.w`, `l{i}.ln2.b` (`[hidden_size]`, `dtype = f32`)

### Conversion
Deterministic offline conversion from pinned HuggingFace `safetensors` weights:
```bash
python3 tools/convert_transformer.py --model-dir <hf_dir> --out <out.krm> --quant <f32|int8> [--layers <n>]
```
