#include "../src/kr_kernels_internal.h"

void kr_bitunpack128_ref(
    const uint8_t * restrict src,
    uint8_t width,
    size_t count,
    uint32_t * restrict out
) {
    if (count == 0) return;
    if (width == 0) {
        for (size_t i = 0; i < count; i++) out[i] = 0;
        return;
    }
    uint64_t mask = (width == 32) ? 0xFFFFFFFFULL : ((1ULL << width) - 1ULL);
    size_t bit_pos = 0;
    for (size_t i = 0; i < count; i++) {
        size_t byte_idx = bit_pos >> 3;
        unsigned shift = (unsigned)(bit_pos & 7U);
        size_t bytes_needed = (shift + width + 7U) >> 3;
        uint64_t word = 0;
        for (size_t b = 0; b < bytes_needed; b++) {
            word |= (uint64_t)src[byte_idx + b] << (8U * b);
        }
        out[i] = (uint32_t)((word >> shift) & mask);
        bit_pos += width;
    }
}

void kr_prefix_sum_ref(uint32_t * restrict buf, size_t count, uint32_t initial) {
    uint32_t acc = initial;
    for (size_t i = 0; i < count; i++) {
        acc += buf[i];
        buf[i] = acc;
    }
}

void kr_bm25_accumulate_ref(
    const uint32_t * restrict doc_ids,
    const uint32_t * restrict tfs,
    const uint32_t * restrict doc_lens,
    size_t count,
    float w,
    float c0,
    float c1,
    float * restrict out_scores
) {
    for (size_t i = 0; i < count; i++) {
        float tf = (float)tfs[i];
        float dl = (float)doc_lens[doc_ids[i]];
        out_scores[i] += w * tf / (tf + c0 + c1 * dl);
    }
}

size_t kr_topk_threshold_filter_ref(
    const uint32_t * restrict ids,
    const float * restrict scores,
    size_t count,
    float threshold,
    uint32_t * restrict out_ids,
    float * restrict out_scores
) {
    size_t out = 0;
    for (size_t i = 0; i < count; i++) {
        if (scores[i] > threshold) {
            out_ids[out] = ids[i];
            out_scores[out] = scores[i];
            out++;
        }
    }
    return out;
}

static inline int id_seen(const uint32_t *ids, size_t n, uint32_t id) {
    for (size_t i = 0; i < n; i++) {
        if (ids[i] == id) return 1;
    }
    return 0;
}

size_t kr_topk_merge_ref(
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
    size_t ia = 0, ib = 0, out = 0;
    while (out < k && (ia < count_a || ib < count_b)) {
        int pick_a;
        if (ib >= count_b) {
            pick_a = 1;
        } else if (ia >= count_a) {
            pick_a = 0;
        } else if (scores_a[ia] > scores_b[ib]) {
            pick_a = 1;
        } else if (scores_a[ia] < scores_b[ib]) {
            pick_a = 0;
        } else {
            pick_a = (ids_a[ia] <= ids_b[ib]);
        }
        uint32_t cid = pick_a ? ids_a[ia] : ids_b[ib];
        float csc = pick_a ? scores_a[ia] : scores_b[ib];
        if (pick_a) ia++; else ib++;
        if (!id_seen(out_ids, out, cid)) {
            out_ids[out] = cid;
            out_scores[out] = csc;
            out++;
        }
    }
    return out;
}
