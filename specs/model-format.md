# KeyRAG Model Format (`.krm` v1)

Little-endian binary format for static embedding tables and tokenizers, designed for zero-copy `mmap` and integrity verification via CRC32C (Castagnoli).

## Layout
1. **Header** (`64` bytes at offset `0`)
2. **Tensor Table** (`tensor_count * 80` bytes starting at offset `64`, zero-padded to a 64-byte boundary)
3. **Tensor Payloads** (each payload starts at a 64-byte aligned offset)

## Header (`64` bytes)
| Offset | Size | Type | Field | Meaning |
| ---: | ---: | :--- | :--- | :--- |
| `0` | `4` | `[u8; 4]` | `magic` | `b"KRM1"` |
| `4` | `4` | `u32` | `version` | `1` |
| `8` | `4` | `u32` | `tensor_count` | Number of tensor descriptors |
| `12` | `4` | `u32` | `header_crc32c` | CRC32C of bytes `[0..12)` |
| `16` | `48` | `[u8; 48]` | `reserved` | Zeroes |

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
