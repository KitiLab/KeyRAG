#include "kr_kernels_internal.h"
#include <immintrin.h>
#include <math.h>

/*
 * Saturation argument for i8 dot product:
 * Every input component is constrained to [-127, 127] (-128 is forbidden).
 * With abs_q = |q| in [0, 127] and signed_r = sign(q) * r in [-127, 127],
 * each pairwise sum in _mm256_maddubs_epi16 has magnitude at most
 * 2 * 127 * 127 = 32258 <= 32767 (INT16_MAX), so 16-bit signed saturation
 * never occurs.
 */
static inline int32_t hsum_epi32_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

static inline int32_t i8_dot_one_avx2(const int8_t * restrict q, const int8_t * restrict r, size_t padded_dim) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();

    if (padded_dim == 384) {
        for (size_t j = 0; j < 384; j += 64) {
            __m256i q0 = _mm256_loadu_si256((const __m256i *)(const void *)(q + j));
            __m256i r0 = _mm256_loadu_si256((const __m256i *)(const void *)(r + j));
            __m256i aq0 = _mm256_sign_epi8(q0, q0);
            __m256i sr0 = _mm256_sign_epi8(r0, q0);
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(aq0, sr0), ones));

            __m256i q1 = _mm256_loadu_si256((const __m256i *)(const void *)(q + j + 32));
            __m256i r1 = _mm256_loadu_si256((const __m256i *)(const void *)(r + j + 32));
            __m256i aq1 = _mm256_sign_epi8(q1, q1);
            __m256i sr1 = _mm256_sign_epi8(r1, q1);
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(aq1, sr1), ones));
        }
        return hsum_epi32_avx2(_mm256_add_epi32(acc0, acc1));
    }

    for (size_t j = 0; j + 64 <= padded_dim; j += 64) {
        __m256i q0 = _mm256_loadu_si256((const __m256i *)(const void *)(q + j));
        __m256i r0 = _mm256_loadu_si256((const __m256i *)(const void *)(r + j));
        __m256i aq0 = _mm256_sign_epi8(q0, q0);
        __m256i sr0 = _mm256_sign_epi8(r0, q0);
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(aq0, sr0), ones));

        __m256i q1 = _mm256_loadu_si256((const __m256i *)(const void *)(q + j + 32));
        __m256i r1 = _mm256_loadu_si256((const __m256i *)(const void *)(r + j + 32));
        __m256i aq1 = _mm256_sign_epi8(q1, q1);
        __m256i sr1 = _mm256_sign_epi8(r1, q1);
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(aq1, sr1), ones));
    }
    return hsum_epi32_avx2(_mm256_add_epi32(acc0, acc1));
}

void kr_i8_dot_batch_avx2(
    const int8_t * restrict query,
    const int8_t * restrict rows,
    size_t n_rows,
    size_t padded_dim,
    int32_t * restrict out_dots
) {
    for (size_t r = 0; r < n_rows; r++) {
        if (r + 4 < n_rows) {
            _mm_prefetch((const char *)(rows + (r + 4) * padded_dim), _MM_HINT_T0);
        }
        out_dots[r] = i8_dot_one_avx2(query, rows + r * padded_dim, padded_dim);
    }
}

static inline int score_worse_avx2(float sa, uint32_t ia, float sb, uint32_t ib) {
    return (sa < sb) || (sa == sb && ia > ib);
}

static inline void score_sift_down_avx2(uint32_t *ids, float *scores, size_t n, size_t i) {
    for (;;) {
        size_t left = 2 * i + 1;
        if (left >= n) break;
        size_t best = left;
        size_t right = left + 1;
        if (right < n && score_worse_avx2(scores[right], ids[right], scores[left], ids[left])) best = right;
        if (!score_worse_avx2(scores[best], ids[best], scores[i], ids[i])) break;
        uint32_t tid = ids[i]; ids[i] = ids[best]; ids[best] = tid;
        float tsc = scores[i]; scores[i] = scores[best]; scores[best] = tsc;
        i = best;
    }
}

static inline void score_sift_up_avx2(uint32_t *ids, float *scores, size_t i) {
    while (i > 0) {
        size_t p = (i - 1) / 2;
        if (!score_worse_avx2(scores[i], ids[i], scores[p], ids[p])) break;
        uint32_t tid = ids[i]; ids[i] = ids[p]; ids[p] = tid;
        float tsc = scores[i]; scores[i] = scores[p]; scores[p] = tsc;
        i = p;
    }
}

size_t kr_i8_score_topk_avx2(
    const int8_t * restrict query,
    float qscale,
    const int8_t * restrict rows,
    const float * restrict row_scales,
    size_t n_rows,
    size_t padded_dim,
    const uint64_t * restrict allowed_bitset,
    size_t k,
    uint32_t * restrict out_ids,
    float * restrict out_scores
) {
    if (k == 0 || n_rows == 0) return 0;
    size_t count = 0;
    for (size_t r = 0; r < n_rows; r++) {
        if (r + 4 < n_rows) {
            _mm_prefetch((const char *)(rows + (r + 4) * padded_dim), _MM_HINT_T0);
        }
        if (allowed_bitset != NULL) {
            if (((allowed_bitset[r >> 6] >> (r & 63)) & 1ULL) == 0ULL) continue;
        }
        int32_t dot = i8_dot_one_avx2(query, rows + r * padded_dim, padded_dim);
        float score = (float)dot * (qscale * row_scales[r]);
        if (count < k) {
            out_ids[count] = (uint32_t)r;
            out_scores[count] = score;
            score_sift_up_avx2(out_ids, out_scores, count);
            count++;
        } else if (score > out_scores[0]) {
            out_ids[0] = (uint32_t)r;
            out_scores[0] = score;
            score_sift_down_avx2(out_ids, out_scores, count, 0);
        }
    }
    for (size_t end = count; end > 1; end--) {
        uint32_t tid = out_ids[0]; out_ids[0] = out_ids[end - 1]; out_ids[end - 1] = tid;
        float tsc = out_scores[0]; out_scores[0] = out_scores[end - 1]; out_scores[end - 1] = tsc;
        score_sift_down_avx2(out_ids, out_scores, end - 1, 0);
    }
    return count;
}

static inline uint32_t hamming_row_avx2(const uint8_t * restrict a, const uint8_t * restrict b, size_t n_bytes) {
    const __m256i lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4
    );
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    __m256i acc = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 32 <= n_bytes; i += 32) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(const void *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(const void *)(b + i));
        __m256i x = _mm256_xor_si256(va, vb);
        __m256i lo = _mm256_and_si256(x, low_mask);
        __m256i hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), low_mask);
        __m256i cnt = _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi));
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(cnt, _mm256_setzero_si256()));
    }
    uint64_t total = (uint64_t)_mm256_extract_epi64(acc, 0) + (uint64_t)_mm256_extract_epi64(acc, 1) +
                     (uint64_t)_mm256_extract_epi64(acc, 2) + (uint64_t)_mm256_extract_epi64(acc, 3);
    for (; i < n_bytes; i++) {
        total += (uint64_t)__builtin_popcount((unsigned)(a[i] ^ b[i]));
    }
    return (uint32_t)total;
}

void kr_hamming_batch_avx2(
    const uint8_t * restrict query_bits,
    const uint8_t * restrict rows_bits,
    size_t n_rows,
    size_t row_stride_bytes,
    uint32_t * restrict out_dists
) {
    for (size_t r = 0; r < n_rows; r++) {
        if (r + 4 < n_rows) {
            _mm_prefetch((const char *)(rows_bits + (r + 4) * row_stride_bytes), _MM_HINT_T0);
        }
        out_dists[r] = hamming_row_avx2(query_bits, rows_bits + r * row_stride_bytes, row_stride_bytes);
    }
}

static inline int dist_worse_avx2(uint32_t da, uint32_t ia, uint32_t db, uint32_t ib) {
    return (da > db) || (da == db && ia > ib);
}

static inline void dist_sift_down_avx2(uint32_t *ids, uint32_t *dists, size_t n, size_t i) {
    for (;;) {
        size_t left = 2 * i + 1;
        if (left >= n) break;
        size_t best = left;
        size_t right = left + 1;
        if (right < n && dist_worse_avx2(dists[right], ids[right], dists[left], ids[left])) best = right;
        if (!dist_worse_avx2(dists[best], ids[best], dists[i], ids[i])) break;
        uint32_t tid = ids[i]; ids[i] = ids[best]; ids[best] = tid;
        uint32_t td = dists[i]; dists[i] = dists[best]; dists[best] = td;
        i = best;
    }
}

static inline void dist_sift_up_avx2(uint32_t *ids, uint32_t *dists, size_t i) {
    while (i > 0) {
        size_t p = (i - 1) / 2;
        if (!dist_worse_avx2(dists[i], ids[i], dists[p], ids[p])) break;
        uint32_t tid = ids[i]; ids[i] = ids[p]; ids[p] = tid;
        uint32_t td = dists[i]; dists[i] = dists[p]; dists[p] = td;
        i = p;
    }
}

size_t kr_hamming_scan_topk_avx2(
    const uint8_t * restrict query_bits,
    const uint8_t * restrict rows_bits,
    size_t n_rows,
    size_t row_stride_bytes,
    const uint64_t * restrict allowed_bitset,
    size_t k,
    uint32_t * restrict out_ids,
    uint32_t * restrict out_dists
) {
    if (k == 0 || n_rows == 0) return 0;
    size_t count = 0;
    for (size_t r = 0; r < n_rows; r++) {
        if (r + 4 < n_rows) {
            _mm_prefetch((const char *)(rows_bits + (r + 4) * row_stride_bytes), _MM_HINT_T0);
        }
        if (allowed_bitset != NULL) {
            if (((allowed_bitset[r >> 6] >> (r & 63)) & 1ULL) == 0ULL) continue;
        }
        uint32_t d = hamming_row_avx2(query_bits, rows_bits + r * row_stride_bytes, row_stride_bytes);
        if (count < k) {
            out_ids[count] = (uint32_t)r;
            out_dists[count] = d;
            dist_sift_up_avx2(out_ids, out_dists, count);
            count++;
        } else if (d < out_dists[0]) {
            out_ids[0] = (uint32_t)r;
            out_dists[0] = d;
            dist_sift_down_avx2(out_ids, out_dists, count, 0);
        }
    }
    for (size_t end = count; end > 1; end--) {
        uint32_t tid = out_ids[0]; out_ids[0] = out_ids[end - 1]; out_ids[end - 1] = tid;
        uint32_t td = out_dists[0]; out_dists[0] = out_dists[end - 1]; out_dists[end - 1] = td;
        dist_sift_down_avx2(out_ids, out_dists, end - 1, 0);
    }
    return count;
}

float kr_f32_dot_avx2(const float * restrict a, const float * restrict b, size_t len) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= len; i += 16) {
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8)));
    }
    for (; i + 8 <= len; i += 8) {
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
    __m256 sum = _mm256_add_ps(acc0, acc1);
    __m128 lo = _mm256_castps256_ps128(sum);
    __m128 hi = _mm256_extractf128_ps(sum, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float res = _mm_cvtss_f32(s);
    for (; i < len; i++) res += a[i] * b[i];
    return res;
}

float kr_quantize_i8_avx2(
    const float * restrict src,
    size_t dim,
    size_t padded_dim,
    int8_t * restrict dst
) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 vmax = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        __m256 v = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src + i));
        vmax = _mm256_max_ps(vmax, v);
    }
    __m128 mlo = _mm256_castps256_ps128(vmax);
    __m128 mhi = _mm256_extractf128_ps(vmax, 1);
    __m128 mm = _mm_max_ps(mlo, mhi);
    mm = _mm_max_ps(mm, _mm_shuffle_ps(mm, mm, 0x4E));
    mm = _mm_max_ps(mm, _mm_shuffle_ps(mm, mm, 0xB1));
    float max_abs = _mm_cvtss_f32(mm);
    for (; i < dim; i++) {
        float v = fabsf(src[i]);
        if (v > max_abs) max_abs = v;
    }
    if (max_abs == 0.0f || !isfinite(max_abs)) {
        for (size_t j = 0; j < padded_dim; j++) dst[j] = 0;
        return 1.0f;
    }
    float scale = max_abs / 127.0f;
    float inv_scale = 1.0f / scale;
    const __m256 vinv = _mm256_set1_ps(inv_scale);
    const __m256 vhalf_m = _mm256_set1_ps(0.49999997f);
    const __m256 vmax_q = _mm256_set1_ps(127.0f);
    const __m256 vmin_q = _mm256_set1_ps(-127.0f);
    i = 0;
    for (; i + 8 <= dim; i += 8) {
        __m256 x = _mm256_mul_ps(_mm256_loadu_ps(src + i), vinv);
        __m256 sgn = _mm256_and_ps(x, sign_mask);
        __m256 adj = _mm256_or_ps(vhalf_m, sgn);
        __m256 rounded = _mm256_round_ps(_mm256_add_ps(x, adj), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
        rounded = _mm256_min_ps(_mm256_max_ps(rounded, vmin_q), vmax_q);
        __m256i qi = _mm256_cvttps_epi32(rounded);
        int32_t tmp[8];
        _mm256_storeu_si256((__m256i *)(void *)tmp, qi);
        for (int k = 0; k < 8; k++) dst[i + (size_t)k] = (int8_t)tmp[k];
    }
    for (; i < dim; i++) {
        float q = roundf(src[i] * inv_scale);
        if (q > 127.0f) q = 127.0f;
        if (q < -127.0f) q = -127.0f;
        dst[i] = (int8_t)q;
    }
    for (size_t j = dim; j < padded_dim; j++) dst[j] = 0;
    return scale;
}

void kr_sign_bits_avx2(
    const float * restrict src,
    size_t dim,
    size_t row_stride_bytes,
    uint8_t * restrict dst
) {
    for (size_t i = 0; i < row_stride_bytes; i++) dst[i] = 0;
    const __m256 zero = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        __m256 v = _mm256_loadu_ps(src + i);
        int mask = _mm256_movemask_ps(_mm256_cmp_ps(v, zero, _CMP_GT_OQ));
        dst[i >> 3] = (uint8_t)mask;
    }
    for (; i < dim; i++) {
        if (src[i] > 0.0f) dst[i >> 3] |= (uint8_t)(1U << (i & 7U));
    }
}
