# KeyRAG Kernel Library Specification (`kr_kernels`)

Status: Accepted (Phase 1 WP1a). Implements [phase1-design.md](phase1-design.md) §5 and [SPEC.md](../SPEC.md) §5.1 (`KR-K01`–`KR-K07`).

## 1. General Rules

- **Language & Flags:** C11, compiled with `-Wall -Wextra -Werror -ffp-contract=off`.
- **No allocation, no mutable globals after init:** Kernels MUST NOT call `malloc`/`calloc`/`free` and MUST NOT mutate global state after `kr_kernels_init()`.
- **ISA dispatch:** `kr_kernels_init()` detects CPU features once using `__builtin_cpu_supports("avx2")` (and `"sse4.2"` for CRC32C). Setting `KR_FORCE_ISA=scalar` forces scalar `_ref` implementations for every kernel; `KR_FORCE_ISA=avx2` selects AVX2 when supported (or fails/falls back per test env).
- **Float determinism:** Compiled with `-ffp-contract=off` (no FMA contraction) so `_ref` and `_avx2` produce **bit-identical** results on fused dense scans (`score = (float)dot * (qscale * row_scale)`) and stay within `<= 1e-6 * sum(|a[i] * b[i]|)` on `kr_f32_dot`.
- **Int8 range rule:** Quantized vector components MUST be in `-127..=127`; `-128` is forbidden. Because `|-127| + |-127|` never overflows `i8` and `2 * 127 * 127 = 32258 <= 32767` (`INT16_MAX`), AVX2 `vpaddsw` / `_mm256_maddubs_epi16` + `_mm256_madd_epi16` using the abs+sign trick is **exact** with zero 16-bit lane saturation.

## 2. Initialization & Inspection API

```c
typedef enum {
    KR_ISA_SCALAR = 0,
    KR_ISA_AVX2   = 1
} kr_isa_t;

void kr_kernels_init(void);
kr_isa_t kr_kernels_active_isa(void);
int kr_kernels_has_avx2(void);
int kr_kernels_has_sse42(void);
```

## 3. Dense & Quantization Kernels

### `kr_i8_dot_batch`
```c
void kr_i8_dot_batch(
    const int8_t * restrict query,
    const int8_t * restrict rows,
    size_t n_rows,
    size_t padded_dim,
    int32_t * restrict out_dots
);
```
- `padded_dim` MUST be a multiple of `64`. `rows` is row-major `[n_rows][padded_dim]`.
- Computes `out_dots[r] = sum_{j=0}^{padded_dim-1} (int32_t)query[j] * (int32_t)rows[r * padded_dim + j]`.
- AVX2 path unrolls `padded_dim == 384`, supports any multiple of `64`, and issues `_mm_prefetch` on upcoming rows.

### `kr_i8_score_topk` (Fused Scan + Filter + Top-k)
```c
size_t kr_i8_score_topk(
    const int8_t * restrict query,
    float qscale,
    const int8_t * restrict rows,
    const float * restrict row_scales,
    size_t n_rows,
    size_t padded_dim,
    const uint64_t * restrict allowed_bitset, /* NULL = all rows allowed */
    size_t k,
    uint32_t * restrict out_ids,
    float * restrict out_scores
);
```
- Scans `r = 0 .. n_rows - 1` in ascending order. If `allowed_bitset != NULL` and bit `r` (`(allowed_bitset[r >> 6] >> (r & 63)) & 1`) is `0`, row `r` is skipped.
- Computes `dot = i8_dot(query, rows[r], padded_dim)` and `score = (float)dot * (qscale * row_scales[r])` (exact order, `-ffp-contract=off`).
- **Top-k tie-break rule:** Best `k` by `score` descending, ties broken by smaller `id`. Because rows are scanned in ascending `id` order, a candidate enters a full min-heap of size `k` **only** when `score > heap_min_score` (strictly greater).
- Returns `out_count = min(k, allowed_count)`, with `out_ids[0..out_count]` and `out_scores[0..out_count]` sorted by `score` descending, then `id` ascending.

### `kr_i8_score_rows` (Gather Rescore)
```c
void kr_i8_score_rows(
    const int8_t * restrict query,
    float qscale,
    const int8_t * restrict rows,
    const float * restrict row_scales,
    size_t padded_dim,
    const uint32_t * restrict row_ids,
    size_t n_ids,
    float * restrict out_scores
);
```
- For `i = 0 .. n_ids - 1`, sets `r = row_ids[i]`, computes `dot = i8_dot(query, rows[r], padded_dim)` and `out_scores[i] = (float)dot * (qscale * row_scales[r])` (exact order, `-ffp-contract=off`, bit-identical to `kr_i8_score_topk`).
- AVX2 path issues `_mm_prefetch` on upcoming gathered rows `row_ids[i + 4]` and `row_scales[row_ids[i + 4]]`.

### `kr_hamming_batch` & `kr_hamming_scan_topk`
```c
void kr_hamming_batch(
    const uint8_t * restrict query_bits,
    const uint8_t * restrict rows_bits,
    size_t n_rows,
    size_t row_stride_bytes,
    uint32_t * restrict out_dists
);

size_t kr_hamming_scan_topk(
    const uint8_t * restrict query_bits,
    const uint8_t * restrict rows_bits,
    size_t n_rows,
    size_t row_stride_bytes,
    const uint64_t * restrict allowed_bitset, /* NULL = all rows allowed */
    size_t k,
    uint32_t * restrict out_ids,
    uint32_t * restrict out_dists
);
```
- `row_stride_bytes` is a multiple of `16` (typically `ceil(padded_dim / 8 / 16) * 16`).
- `out_dists[r] = popcount(query_bits XOR rows_bits[r])`.
- `kr_hamming_scan_topk`: smaller distance wins, ties broken by smaller `id` (candidate enters full max-heap only when `dist < heap_max_dist`). Results sorted by `dist` ascending, then `id` ascending.

### `kr_f32_dot`
```c
float kr_f32_dot(const float * restrict a, const float * restrict b, size_t len);
```
- Returns `sum_{i=0}^{len-1} a[i] * b[i]` (`0.0f` when `len == 0`).

### `kr_quantize_i8` & `kr_sign_bits`
```c
float kr_quantize_i8(
    const float * restrict src,
    size_t dim,
    size_t padded_dim,
    int8_t * restrict dst
);

void kr_sign_bits(
    const float * restrict src,
    size_t dim,
    size_t row_stride_bytes,
    uint8_t * restrict dst
);
```
- `kr_quantize_i8`: `max_abs = max_{i < dim} |src[i]|`. If `max_abs == 0.0f`, returns `1.0f` and zeroes `dst[0..padded_dim]`. Else `scale = max_abs / 127.0f`, `dst[i] = clamp(round_half_away_from_zero(src[i] / scale), -127, 127)` for `i < dim`, and `0` for `dim <= i < padded_dim`. Returns `scale`.
- `kr_sign_bits`: zeroes `dst[0..row_stride_bytes]`, then for `i < dim`, sets bit `i % 8` of `dst[i / 8]` (LSB first) if `src[i] > 0.0f`.

## 4. Lexical, Top-k, Bitmap & CRC32C Kernels

### `kr_bitunpack128` & `kr_prefix_sum`
```c
void kr_bitunpack128(
    const uint8_t * restrict src,
    uint8_t width, /* 0..=32 */
    size_t count,  /* 0..=128 */
    uint32_t * restrict out
);

void kr_prefix_sum(uint32_t * restrict buf, size_t count, uint32_t initial);
```
- `kr_bitunpack128`: unpacks `count` `width`-bit little-endian unsigned integers packed contiguously LSB-first (`width == 0` outputs all zeros).
- `kr_prefix_sum`: `acc = initial; for i in 0..count { acc += buf[i]; buf[i] = acc; }`.

### `kr_bm25_accumulate`
```c
void kr_bm25_accumulate(
    const uint32_t * restrict doc_ids,
    const uint32_t * restrict tfs,
    const uint32_t * restrict doc_lens,
    size_t count,
    float w,  /* idf * (k1 + 1.0f) */
    float c0, /* k1 * (1.0f - b) */
    float c1, /* k1 * b / avgdl */
    float * restrict out_scores
);
```
- Computes `out_scores[i] += w * (float)tfs[i] / ((float)tfs[i] + c0 + c1 * (float)doc_lens[doc_ids[i]])`.

### `kr_topk_threshold_filter` & `kr_topk_merge`
```c
size_t kr_topk_threshold_filter(
    const uint32_t * restrict ids,
    const float * restrict scores,
    size_t count,
    float threshold,
    uint32_t * restrict out_ids,
    float * restrict out_scores
);

size_t kr_topk_merge(
    const uint32_t * restrict ids_a,
    const float * restrict scores_a,
    size_t count_a,
    const uint32_t * restrict ids_b,
    const float * restrict scores_b,
    size_t count_b,
    size_t k,
    uint32_t * restrict out_ids,
    float * restrict out_scores
);
```
- `kr_topk_threshold_filter`: writes entries with `scores[i] > threshold` into `out_ids`/`out_scores` in input order; returns count written.
- `kr_topk_merge`: merges two sorted `(score desc, id asc)` lists into top `k` (`out_ids` / `out_scores`), deduplicating equal `id`s by keeping the higher score (or first seen if equal); returns `out_count <= k`.

### Dense Bitset Operations
```c
void kr_bitmap_and(uint64_t * restrict dst, const uint64_t * restrict a, const uint64_t * restrict b, size_t n_words);
void kr_bitmap_or(uint64_t * restrict dst, const uint64_t * restrict a, const uint64_t * restrict b, size_t n_words);
void kr_bitmap_andnot(uint64_t * restrict dst, const uint64_t * restrict a, const uint64_t * restrict b, size_t n_words);
uint64_t kr_bitmap_popcount(const uint64_t * restrict a, size_t n_words);
size_t kr_bitmap_iterate(const uint64_t * restrict a, size_t n_words, uint32_t * restrict out_ids, size_t max_ids);
```
- `kr_bitmap_andnot`: `dst[i] = a[i] & ~b[i]`.
- `kr_bitmap_iterate`: extracts up to `max_ids` set bit indices in ascending order (`word_idx * 64 + ctz(word)`), returns count written.

### `kr_crc32c`
```c
uint32_t kr_crc32c(uint32_t init_crc, const uint8_t * data, size_t len);
```
- Castagnoli CRC-32C (`init = 0xFFFFFFFF` for fresh computation, or pass running `crc` for streaming). `kr_crc32c(0, "123456789", 9) == 0xE3069283` (note: implementation applies `~init_crc` on entry and `~crc` on exit so `init_crc = 0` starts a fresh CRC32C).

## Ambiguities resolved

1. **`kr_crc32c` `init_crc` convention**: Caller passes `0` for a fresh buffer (`kr_crc32c(0, buf, len)`), or the previous return value for incremental chunks; internally the function starts from `~init_crc` and returns `~crc`.
2. **`kr_f32_dot` / `kr_bm25_accumulate` `-ffp-contract=off`**: Both `_ref` and `_avx2` compile with `-ffp-contract=off` so no FMA instruction fusion changes rounding behavior.
3. **`kr_quantize_i8` zero vector**: Returns `1.0f` and zeroes `dst[0..padded_dim]`.
4. **`kr_topk_merge` duplicate IDs**: Deduplicates by `id` keeping the higher score.
