#include "kr_kernels_internal.h"
#include <immintrin.h>

void kr_bitunpack128_avx2(
    const uint8_t * restrict src,
    uint8_t width,
    size_t count,
    uint32_t * restrict out
) {
    if (count == 0) return;
    if (width == 0) {
        size_t i = 0;
        __m256i z = _mm256_setzero_si256();
        for (; i + 8 <= count; i += 8) _mm256_storeu_si256((__m256i *)(void *)(out + i), z);
        for (; i < count; i++) out[i] = 0;
        return;
    }
    if (width == 32) {
        size_t i = 0;
        for (; i + 8 <= count; i += 8) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(src + i * 4));
            _mm256_storeu_si256((__m256i *)(void *)(out + i), v);
        }
        for (; i < count; i++) {
            uint32_t w = (uint32_t)src[i * 4] | ((uint32_t)src[i * 4 + 1] << 8) |
                         ((uint32_t)src[i * 4 + 2] << 16) | ((uint32_t)src[i * 4 + 3] << 24);
            out[i] = w;
        }
        return;
    }
    kr_bitunpack128_ref(src, width, count, out);
}

void kr_prefix_sum_avx2(uint32_t * restrict buf, size_t count, uint32_t initial) {
    uint32_t carry = initial;
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i));
        v = _mm256_add_epi32(v, _mm256_slli_si256(v, 4));
        v = _mm256_add_epi32(v, _mm256_slli_si256(v, 8));
        __m256i lo_last = _mm256_permute2x128_si256(v, v, 0x00);
        lo_last = _mm256_shuffle_epi32(lo_last, 0xFF);
        __m256i hi_mask = _mm256_setr_epi32(0, 0, 0, 0, -1, -1, -1, -1);
        v = _mm256_add_epi32(v, _mm256_and_si256(lo_last, hi_mask));
        v = _mm256_add_epi32(v, _mm256_set1_epi32((int32_t)carry));
        _mm256_storeu_si256((__m256i *)(void *)(buf + i), v);
        carry = buf[i + 7];
    }
    for (; i < count; i++) {
        carry += buf[i];
        buf[i] = carry;
    }
}

void kr_bm25_accumulate_avx2(
    const uint32_t * restrict doc_ids,
    const uint32_t * restrict tfs,
    const uint32_t * restrict doc_lens,
    size_t count,
    float w,
    float c0,
    float c1,
    float * restrict out_scores
) {
    const __m256 vw = _mm256_set1_ps(w);
    const __m256 vc0 = _mm256_set1_ps(c0);
    const __m256 vc1 = _mm256_set1_ps(c1);
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        __m256i v_ids = _mm256_loadu_si256((const __m256i *)(const void *)(doc_ids + i));
        __m256i v_tfs = _mm256_loadu_si256((const __m256i *)(const void *)(tfs + i));
        __m256i v_dls = _mm256_i32gather_epi32((const int *)(const void *)doc_lens, v_ids, 4);
        __m256 tf = _mm256_cvtepi32_ps(v_tfs);
        __m256 dl = _mm256_cvtepi32_ps(v_dls);
        __m256 num = _mm256_mul_ps(vw, tf);
        __m256 den = _mm256_add_ps(_mm256_add_ps(tf, vc0), _mm256_mul_ps(vc1, dl));
        __m256 cur = _mm256_loadu_ps(out_scores + i);
        _mm256_storeu_ps(out_scores + i, _mm256_add_ps(cur, _mm256_div_ps(num, den)));
    }
    for (; i < count; i++) {
        float tf = (float)tfs[i];
        float dl = (float)doc_lens[doc_ids[i]];
        out_scores[i] += w * tf / (tf + c0 + c1 * dl);
    }
}

size_t kr_topk_threshold_filter_avx2(
    const uint32_t * restrict ids,
    const float * restrict scores,
    size_t count,
    float threshold,
    uint32_t * restrict out_ids,
    float * restrict out_scores
) {
    const __m256 vthresh = _mm256_set1_ps(threshold);
    size_t out = 0;
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        __m256 vs = _mm256_loadu_ps(scores + i);
        int mask = _mm256_movemask_ps(_mm256_cmp_ps(vs, vthresh, _CMP_GT_OQ));
        while (mask != 0) {
            int bit = __builtin_ctz((unsigned)mask);
            out_ids[out] = ids[i + (size_t)bit];
            out_scores[out] = scores[i + (size_t)bit];
            out++;
            mask &= mask - 1;
        }
    }
    for (; i < count; i++) {
        if (scores[i] > threshold) {
            out_ids[out] = ids[i];
            out_scores[out] = scores[i];
            out++;
        }
    }
    return out;
}

size_t kr_topk_merge_avx2(
    const uint32_t * restrict ids_a,
    const float * restrict scores_a,
    size_t count_a,
    const uint32_t * restrict ids_b,
    const float * restrict scores_b,
    size_t count_b,
    size_t k,
    uint32_t * restrict out_ids,
    float * restrict out_scores
) {
    return kr_topk_merge_ref(ids_a, scores_a, count_a, ids_b, scores_b, count_b, k, out_ids, out_scores);
}
