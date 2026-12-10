# KeyRAG Segment Format v1 (`KRSEG`)

Status: Accepted (Phase 1 WP1a). Implements [phase1-design.md](phase1-design.md) §3–§4 and [SPEC.md](../SPEC.md) §5.2 (`KR-F01`–`KR-F08`).

## 1. General Rules

- **Byte order:** All multi-byte integers and IEEE-754 floats (`f32`, `f64`) are **little-endian**.
- **File layout:** `Header (128 B)` → `Section Table (48 B * num_sections)` → `Section Data (each 64-byte aligned)` → `Footer (32 B)`.
- **Alignment & padding:** Every section `offset` MUST be a multiple of `64` (`offset % 64 == 0`). All padding bytes between the end of the section table and the first section, between sections, and between the last section and the footer MUST be `0x00`. The footer starts immediately after the 64-byte-padded end of the last section (or at offset `align64(128 + 48 * num_sections)` when `num_sections == 0`).
- **Determinism:** Sections MUST appear in strictly ascending `type` order. All reserved fields and padding bytes MUST be zero.

## 2. Checksums (`CRC32C`)

- **Algorithm:** CRC-32C (Castagnoli), reflected input and reflected output.
- **Polynomial:** `0x1EDC6F41` normal (`0x82F63B78` reflected).
- **Init:** `0xFFFFFFFF`.
- **XorOut:** `0xFFFFFFFF`.
- **Check value:** `crc32c("123456789") == 0xE3069283`.

## 3. Header (128 bytes, offset `0`)

| Offset | Size | Type | Field | Meaning |
| ---: | ---: | :--- | :--- | :--- |
| `0` | `8` | `[u8; 8]` | `magic` | `"KRSEG\0\0\0"` (`4B 52 53 45 47 00 00 00`) |
| `8` | `2` | `u16` | `major` | Format major version (`1`). Reader rejects `major > 1` or `major == 0`. |
| `10` | `2` | `u16` | `minor` | Format minor version (`0` in WP1; `1` when `SEC_HNSW` type 32 is present without type 33; `2` when `SEC_MULTI_VEC` type 33 is present). |
| `12` | `4` | `u32` | `flags` | Feature/option bitflags (bit `0`: `HAS_F32_COPY`; unknown bits ignored). |
| `16` | `8` | `u64` | `segment_id` | Segment identifier (random at creation; deterministic when `fixed_id` / `fixed_time` is set). |
| `24` | `8` | `u64` | `created_ms` | Creation timestamp in Unix milliseconds (`0` or caller-supplied `fixed_time` for determinism). |
| `32` | `4` | `u32` | `num_chunks` | Number of chunks `n` in this segment (`n < 2^32`). |
| `36` | `4` | `u32` | `num_sections` | Number of entries in the section table. |
| `40` | `8` | `u64` | `table_offset` | Byte offset of section table (MUST equal `128`). |
| `48` | `8` | `u64` | `table_length` | Byte length of section table (MUST equal `48 * num_sections`). |
| `56` | `4` | `u32` | `header_crc32c` | CRC32C of header bytes `[0..56)` (with `[56..128)` excluded). |
| `60` | `68` | `[u8; 68]` | `reserved` | Zero-filled (`0x00`). |

## 4. Section Table Entry (48 bytes each, starting at `table_offset`)

| Offset | Size | Type | Field | Meaning |
| ---: | ---: | :--- | :--- | :--- |
| `0` | `4` | `u32` | `type` | Section type ID (`1..=14`, `32..=39` reserved; unknown types ignored by reader). |
| `4` | `4` | `u32` | `flags` | Section-specific flags (`0` unless specified). |
| `8` | `8` | `u64` | `offset` | Byte offset of section data (`offset % 64 == 0`, `offset >= table_offset + table_length`). |
| `16` | `8` | `u64` | `length` | Exact byte length of section payload (unpadded). |
| `24` | `4` | `u32` | `crc32c` | CRC32C of section payload bytes `[offset .. offset + length)`. |
| `28` | `4` | `u32` | `reserved` | Zero-filled (`0x00`). |
| `32` | `8` | `u64` | `count` | Section-specific primary item count (defined per section below). |
| `40` | `8` | `u64` | `aux` | Section-specific auxiliary value (defined per section below). |

## 5. Footer (32 bytes, at `file_len - 32`)

| Offset | Size | Type | Field | Meaning |
| ---: | ---: | :--- | :--- | :--- |
| `0` | `8` | `[u8; 8]` | `magic` | `"KRSEGEND"` (`4B 52 53 45 47 45 4E 44`) |
| `8` | `8` | `u64` | `total_length` | Total file length in bytes (MUST equal actual file/buffer length). |
| `16` | `4` | `u32` | `file_crc32c` | CRC32C of all bytes `[0 .. file_len - 32)` before the footer. |
| `20` | `4` | `u32` | `footer_crc32c` | CRC32C of footer bytes `[0 .. 20)` (`magic`, `total_length`, `file_crc32c`). |
| `24` | `8` | `[u8; 8]` | `reserved` | Zero-filled (`0x00`). |

## 6. Section Payloads (`1`–`14`)

Let `n = header.num_chunks`.

### Type `1`: `DOC_IDS` (required)
- `count = n`, `aux = 0`.
- Payload: `offsets: [u64; n + 1]` (cumulative byte offsets into `pool`, `offsets[0] == 0`, non-decreasing, `offsets[n] == pool_len`), followed immediately by `pool: [u8; pool_len]` containing valid UTF-8 external IDs (non-empty, no ASCII/Unicode whitespace).

### Type `2`: `TEXTS` (required)
- `count = n`, `aux = 0`.
- Payload: `offsets: [u64; n + 1]` followed by `pool: [u8; pool_len]` of valid UTF-8 chunk texts.

### Type `3`: `TITLES` (optional)
- `count = n`, `aux = 0`.
- Payload: same layout as `TEXTS` (`offsets: [u64; n + 1]` + UTF-8 `pool`). Empty title for chunk `i` has `offsets[i] == offsets[i + 1]`.

### Type `4`: `DOC_LEN` (optional in raw-only segments, written by `SegmentBuilder`)
- `count = n`, `aux = 0`.
- Payload: `[u32; n]` token counts per chunk.

### Type `5`: `DICT` (WP2 lexical index)
- `count = term_count`, `aux = table_size` (power of 2, `table_size >= max(1, 2 * term_count)` so load factor `<= 0.5`).
- Payload:
  - `term_count: u32` (`+0`, 4 B)
  - `table_size: u32` (`+4`, 4 B, power of 2)
  - `hash_seed: u64` (`+8`, 8 B)
  - `slots: [u32; table_size]` (`+16`, `0` = empty, otherwise `term_id + 1`). Linear probing: `idx = (hash + probe) & (table_size - 1)`.
- **Hash function (`fmix64(fnv1a64)`):**
  ```text
  h = 0xcbf29ce484222325 ^ hash_seed
  for byte b in term_bytes:
      h = (h ^ b) * 0x100000001b3   (mod 2^64)
  h ^= h >> 33
  h *= 0xff51afd7ed558ccd           (mod 2^64)
  h ^= h >> 33
  h *= 0xc4ceb9fe1a85ec53           (mod 2^64)
  h ^= h >> 33
  ```

### Type `6`: `TERM_META` (WP2 lexical index)
- `count = term_count`, `aux = pool_len`.
- Payload: `entries: [TermMetaEntry; term_count]` (24 bytes each) followed by `term_pool: [u8; pool_len]` (UTF-8).
  - `TermMetaEntry`: `df: u32` (`+0`), `postings_offset: u64` (`+4`), `postings_len: u32` (`+12`), `skip_count: u32` (`+16`), `term_offset: u32` (`+20`), `term_len: u16` (`+24`), `reserved: u16` (`+26`) — **28 bytes**? Wait: to keep alignment clean without unaligned u64, let's fix `TermMetaEntry` at **24 bytes**: `postings_offset: u64` (`+0`), `df: u32` (`+8`), `postings_len: u32` (`+12`), `skip_count: u32` (`+16`), `term_offset: u32` (`+20`, with `term_len` derived or `u16`/`u16`) — or **32 bytes**: `postings_offset: u64` (`+0`), `df: u32` (`+8`), `postings_len: u32` (`+12`), `skip_count: u32` (`+16`), `term_offset: u32` (`+20`), `term_len: u16` (`+24`), `reserved: u16` (`+26`) -> 28 bytes padded to 32 bytes (`reserved2: u32` at `+28`). Using **32 bytes** keeps every `TermMetaEntry` 8-byte aligned!

### Type `7`: `POSTINGS` (WP2 lexical index)
- `count = term_count`, `aux = 0`.
- Per term (at `TERM_META.postings_offset`, length `postings_len`):
  - `skip_entries: [SkipEntry; skip_count]` (12 bytes each): `last_doc_id: u32` (`+0`), `block_offset: u32` (`+4`, relative to end of skip table), `block_max_tf_norm: f32` (`+8`).
  - `blocks`: each block has up to `128` chunks (last block may have `1 <= m <= 128` chunks):
    - `doc_width: u8` (`0..=32`)
    - `packed_deltas`: `ceil(m * doc_width / 8)` bytes (first doc delta is from `0` for block 0, or from `prev_block.last_doc_id + 1`? Delta from `prev_doc_id` with initial `prev = 0` for first entry = `doc_id`, and subsequent entries `doc_id[j] - doc_id[j-1] - 1` or `doc_id[j] - doc_id[j-1]`: we use `delta = doc_id[j] - prev` where `prev = 0` before doc 0, and `doc_id[j] - doc_id[j-1]` for `j > 0`, so `prefix_sum` restores exact `doc_id`s).
    - `tf_width: u8` (`0..=32`)
    - `packed_tf_minus_1`: `ceil(m * tf_width / 8)` bytes (stores `tf - 1`, since `tf >= 1`).

### Type `8`: `VEC_I8` (optional)
- `count = n` (rows), `aux = d` (unpadded dimension).
- Payload:
  - 64-byte sub-header:
    - `+0`: `d: u32`
    - `+4`: `padded_dim: u32` (`((d + 63) / 64) * 64`)
    - `+8`: `rows: u64` (MUST equal `n`)
    - `+16`: `reserved: [u8; 48]` (zeros)
  - `scales: [f32; n]` (starting at `+64`)
  - `vectors: [i8; n * padded_dim]` (starting at `+64 + 4 * n`, row-major, zero-padded in `[d .. padded_dim)`). Every component MUST be in `-127..=127` (`-128` is forbidden).
- **Quantization rule:** For input vector `x[0..d]`:
  - `max_abs = max_i |x[i]|`.
  - If `max_abs == 0.0` (or `!is_finite`), `scale = 1.0` and all `q[i] = 0`.
  - Otherwise `scale = max_abs / 127.0`, and `q[i] = clamp(round_half_away_from_zero(x[i] / scale), -127, 127)`.

### Type `9`: `VEC_BIN` (optional; present whenever `VEC_I8` is present)
- `count = n`, `aux = row_stride_bytes` (`ceil((padded_dim / 8) / 16) * 16`, i.e., `padded_dim / 8` rounded up to a multiple of `16`).
- Payload: `[u8; n * row_stride_bytes]`.
- **Bit order:** LSB first. Component `i` (`0 <= i < d`) maps to byte `i / 8`, bit `i % 8` (`1 << (i % 8)`), set to `1` iff `x[i] > 0.0`. Unused bits in `[d .. row_stride_bytes * 8)` are `0`.

### Type `10`: `TOMBSTONES` (optional)
- `count = deleted_count` (popcount), `aux = n` (total chunks).
- Payload: Roaring-style compressed bitmap (Section 7) over chunk IDs `0..n`, or if empty, `num_containers = 0` (4 bytes).

### Type `11`: `PERMS` (optional)
- `count = num_groups`, `aux = has_public` (`1` if public bitmap present, `0` otherwise).
- Payload:
  - `num_groups: u32` (`+0`), `has_public: u32` (`+4`, `0` or `1`)
  - `group_entries: [GroupEntry; num_groups]` (16 bytes each, sorted ascending by `group_id`):
    - `group_id: u64` (`+0`)
    - `bitmap_offset: u32` (`+8`, byte offset relative to start of `PERMS` payload)
    - `bitmap_len: u32` (`+12`, byte length of serialized bitmap)
  - If `has_public == 1`: `public_offset: u32`, `public_len: u32` (8 bytes immediately after `group_entries`), followed by the serialized Roaring-style bitmaps.

### Type `12`: `COLUMNS` (optional)
- `count = num_columns`, `aux = 0`.
- Column types: `1 = i64`, `2 = f64`, `3 = bool` (1 bit per chunk, LSB first, `ceil(n / 8)` bytes), `4 = categorical` (`dict_count: u32`, `dict_offsets: [u32; dict_count + 1]`, `dict_utf8_pool`, `codes: [u32; n]`; code `u32::MAX` denotes null/missing if needed, otherwise `0..dict_count`).
- Payload:
  - `num_columns: u32` (`+0`), `reserved: u32` (`+4`, `0`)
  - `col_entries: [ColEntry; num_columns]` (24 bytes each, sorted ascending by column name):
    - `col_type: u8` (`+0`, `1..=4`), `reserved: [u8; 3]` (`+1`), `name_len: u32` (`+4`), `name_offset: u64` (`+8`, relative to `COLUMNS` payload), `data_offset: u64` (`+16`, relative to `COLUMNS` payload), `data_len: u64` (`+24`, wait: let's make `ColEntry` **32 bytes**: `col_type: u8`, `reserved: [u8; 3]`, `name_len: u32`, `name_offset: u64`, `data_offset: u64`, `data_len: u64`).
  - Followed by column names (UTF-8) and column data payloads at their declared offsets.

### Type `13`: `SEG_META` (optional in raw-only segments, written by `SegmentBuilder`)
- `count = 1`, `aux = 0`.
- Payload (fixed fields + length-prefixed UTF-8 strings):
  - `+0`: `k1: f32` (default `1.2`)
  - `+4`: `b: f32` (default `0.75`)
  - `+8`: `total_tokens: u64`
  - `+16`: `avg_dl: f64`
  - `+24`: `dimension: u32`
  - `+28`: `analyzer_id_len: u16`
  - `+30`: `analyzer_ver_len: u16`
  - `+32`: `model_name_len: u16`
  - `+34`: `model_rev_len: u16`
  - `+36`: `analyzer_id: [u8; analyzer_id_len]`
  - followed by `analyzer_ver`, `model_name`, `model_rev` (all valid UTF-8).

### Type `14`: `VEC_F32` (optional, written only when `write_f32_copy = true`)
- `count = n`, `aux = d`.
- Payload: `[f32; n * d]` row-major unpadded IEEE-754 little-endian floats.

### Type `32`: `SEC_HNSW` (optional ANN graph, sets header `minor >= 1`)
- `count = n`, `aux = m`.
- Payload:
  - `m: u32`, `m0: u32`, `ef_construction: u32`, `max_level: u32`, `n: u32`, `entry_point_plus_1: u32` (`0` = `None`, `id + 1` = `Some(id)`).
  - `node_levels: [u8; n]`.
  - When `entry_point_plus_1 != 0`, for each level `0..=max_level`: `offsets: [u32; n + 1]`, `nbrs_len: u32`, `neighbors: [u32; nbrs_len]`.

### Type `33`: `SEC_MULTI_VEC` (optional per-document token vectors, sets header `minor = 2`)
- `count = total_tokens` (`u64`), `aux = d` (`u64`, unpadded token embedding dimension).
- `header.minor` MUST be `>= 2` when type `33` is present; readers reject type `33` if `header.minor < 2`.
- Payload (little-endian, overflow-checked):
  - **64-byte sub-header** (`+0..+64`):
    - `+0`: `version: u16` (`1`)
    - `+2`: `reserved0: u16` (`0`)
    - `+4`: `d: u32` (`> 0`)
    - `+8`: `padded_dim: u32` (`((d + 63) / 64) * 64`, `>= d`, multiple of 64)
    - `+12`: `max_tokens_per_doc: u32` (`> 0`)
    - `+16`: `num_chunks: u32` (MUST equal `header.num_chunks`)
    - `+20`: `reserved1: u32` (`0`)
    - `+24`: `total_tokens: u64` (MUST equal `section.count` and `doc_offsets[num_chunks]`)
    - `+32`: `reserved2: [u8; 32]` (all `0x00`)
  - **`doc_offsets: [u64; num_chunks + 1]`**: `doc_offsets[0] == 0`, non-decreasing, `doc_offsets[i + 1] - doc_offsets[i] <= max_tokens_per_doc`, `doc_offsets[num_chunks] == total_tokens`. Empty documents have `doc_offsets[i] == doc_offsets[i + 1]`.
  - **`scales: [f32; total_tokens]`**: every scale MUST be finite and strictly positive (`scale.is_finite() && scale > 0.0`).
  - **`vectors: [i8; total_tokens * padded_dim]`**: row-major signed `int8` in `[-127, 127]` (`-128` forbidden); padding components `[d .. padded_dim)` MUST be `0`.
  - Exact byte length MUST equal `64 + (num_chunks + 1) * 8 + total_tokens * 4 + total_tokens * padded_dim`.

## 7. Roaring-Style Compressed Bitmap Serialization

Used by `TOMBSTONES` (10) and `PERMS` (11):
- `num_containers: u32` (`+0`), sorted strictly ascending by `high_key: u16` (`doc_id >> 16`).
- Container header table (`8` bytes per container):
  - `high_key: u16` (`+0`)
  - `container_type: u8` (`+2`: `1` = Array, `2` = Bitmap)
  - `reserved: u8` (`+3`, `0`)
  - `cardinality_minus_1: u16` (`+4`, actual cardinality is `cardinality_minus_1 + 1`, so `1..=65536` fits in `u16`)
  - `reserved2: u16` (`+6`, `0`)
- Container payloads (concatenated in header order):
  - **Array container (`type = 1`):** `cardinality <= 4096`; `[u16; cardinality]` sorted strictly ascending low 16-bit values.
  - **Bitmap container (`type = 2`):** `cardinality > 4096`; `[u64; 1024]` (`8192` bytes), bit `low % 64` of word `low / 64` (LSB first).

## 8. Reader Validation & Error List

`Segment::open` / `Segment::from_bytes` MUST validate with overflow-safe arithmetic (`checked_add`, `checked_mul`) and NEVER panic or read out of bounds.

| Error Variant | Trigger Condition |
| :--- | :--- |
| `Io` | OS file read/open/fsync/rename failure |
| `TooSmall` | File/buffer `< 160` bytes (`128` header + `32` footer) |
| `BadMagic` | Header magic `!= "KRSEG\0\0\0"` or footer magic `!= "KRSEGEND"` |
| `UnsupportedVersion` | `major == 0` or `major > 1` |
| `HeaderCorrupt` | `header_crc32c` mismatch, `table_offset != 128`, `table_length != 48 * num_sections`, or `table_offset + table_length > file_len - 32` |
| `FooterCorrupt` | `footer_crc32c` mismatch or `total_length != file_len` |
| `FileCrcMismatch` | `verify_full()` detects `file_crc32c` mismatch over `[0 .. file_len - 32)` |
| `SectionTableInvalid` | Unaligned `offset % 64 != 0`, non-ascending `type`, duplicate `type`, `offset + length` overflow or `> file_len - 32`, or overlapping sections |
| `SectionCrcMismatch` | `verify_full()` or section check detects `section.crc32c` mismatch |
| `MissingSection` | Required section (`DOC_IDS` or `TEXTS`) missing when accessed or opened |
| `SectionMalformed` | Section payload length, sub-header, UTF-8, offsets monotonicity, bitmap container ordering/cardinality, or `i8` range (`-128`) invalid |
| `InvalidInput` | Writer input invalid (e.g., empty/whitespace external ID, duplicate external ID, vector dimension mismatch, `NaN`/`Inf` in vector) |

## Ambiguities resolved

1. **Header CRC coverage**: `header_crc32c` at offset `56` covers bytes `[0..56)` so the reserved tail `[60..128)` remains zero and excluded from the CRC.
2. **TermMetaEntry size**: Fixed at `32` bytes (`postings_offset: u64`, `df: u32`, `postings_len: u32`, `skip_count: u32`, `term_offset: u32`, `term_len: u16`, `reserved: u16`, `reserved2: u32`) for 8-byte alignment.
3. **`VEC_I8` zero vector**: When `max(|x|) == 0`, `scale = 1.0` and all quantized components are `0`.
4. **Roaring container cardinality**: Stored as `cardinality_minus_1: u16` so a full 65,536-element bitmap container fits in `u16` without overflow.
5. **COLUMNS `ColEntry` size**: Fixed at `32` bytes (`col_type: u8`, `reserved: [u8; 3]`, `name_len: u32`, `name_offset: u64`, `data_offset: u64`, `data_len: u64`) for 8-byte alignment.
6. **PERMS `public` bitmap pointer**: When `aux == 1`, an 8-byte `(public_offset: u32, public_len: u32)` immediately follows `group_entries`.
7. **Postings delta base**: First entry in block 0 encodes `doc_id[0] - 0`; subsequent entries (including across block boundaries) encode `doc_id[j] - doc_id[j-1]` so `prefix_sum` restores exact `doc_id`s.
