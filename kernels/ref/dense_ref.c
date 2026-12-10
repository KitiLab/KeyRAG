#include "../src/kr_kernels_internal.h"
#include <float.h>
#include <math.h>

static inline int score_worse(float sa, uint32_t ia, float sb, uint32_t ib) {
    return (sa < sb) || (sa == sb && ia > ib);
}

static inline void score_sift_down(uint32_t *ids, float *scores, size_t n, size_t i) {
    for (;;) {
        size_t left = 2 * i + 1;
        if (left >= n) break;
        size_t best = left;
        size_t right = left + 1;
        if (right < n && score_worse(scores[right], ids[right], scores[left], ids[left])) {
            best = right;
        }
        if (!score_worse(scores[best], ids[best], scores[i], ids[i])) break;
        uint32_t tid = ids[i]; ids[i] = ids[best]; ids[best] = tid;
        float tsc = scores[i]; scores[i] = scores[best]; scores[best] = tsc;
        i = best;
    }
}

static inline void score_sift_up(uint32_t *ids, float *scores, size_t i) {
    while (i > 0) {
        size_t p = (i - 1) / 2;
        if (!score_worse(scores[i], ids[i], scores[p], ids[p])) break;
        uint32_t tid = ids[i]; ids[i] = ids[p]; ids[p] = tid;
        float tsc = scores[i]; scores[i] = scores[p]; scores[p] = tsc;
        i = p;
    }
}

static inline int dist_worse(uint32_t da, uint32_t ia, uint32_t db, uint32_t ib) {
    return (da > db) || (da == db && ia > ib);
}

static inline void dist_sift_down(uint32_t *ids, uint32_t *dists, size_t n, size_t i) {
    for (;;) {
        size_t left = 2 * i + 1;
        if (left >= n) break;
        size_t best = left;
        size_t right = left + 1;
        if (right < n && dist_worse(dists[right], ids[right], dists[left], ids[left])) {
            best = right;
        }
        if (!dist_worse(dists[best], ids[best], dists[i], ids[i])) break;
        uint32_t tid = ids[i]; ids[i] = ids[best]; ids[best] = tid;
        uint32_t td = dists[i]; dists[i] = dists[best]; dists[best] = td;
        i = best;
    }
}

static inline void dist_sift_up(uint32_t *ids, uint32_t *dists, size_t i) {
    while (i > 0) {
        size_t p = (i - 1) / 2;
        if (!dist_worse(dists[i], ids[i], dists[p], ids[p])) break;
        uint32_t tid = ids[i]; ids[i] = ids[p]; ids[p] = tid;
        uint32_t td = dists[i]; dists[i] = dists[p]; dists[p] = td;
        i = p;
    }
}

void kr_i8_dot_batch_ref(
    const int8_t * restrict query,
    const int8_t * restrict rows,
    size_t n_rows,
    size_t padded_dim,
    int32_t * restrict out_dots
) {
    for (size_t r = 0; r < n_rows; r++) {
        const int8_t *row = rows + r * padded_dim;
        int32_t acc = 0;
        for (size_t j = 0; j < padded_dim; j++) {
            acc += (int32_t)query[j] * (int32_t)row[j];
        }
        out_dots[r] = acc;
    }
}

size_t kr_i8_score_topk_ref(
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
        if (allowed_bitset != NULL) {
            if (((allowed_bitset[r >> 6] >> (r & 63)) & 1ULL) == 0ULL) continue;
        }
        const int8_t *row = rows + r * padded_dim;
        int32_t dot = 0;
        for (size_t j = 0; j < padded_dim; j++) {
            dot += (int32_t)query[j] * (int32_t)row[j];
        }
        float score = (float)dot * (qscale * row_scales[r]);
        if (count < k) {
            out_ids[count] = (uint32_t)r;
            out_scores[count] = score;
            score_sift_up(out_ids, out_scores, count);
            count++;
        } else if (score > out_scores[0]) {
            out_ids[0] = (uint32_t)r;
            out_scores[0] = score;
            score_sift_down(out_ids, out_scores, count, 0);
        }
    }
    for (size_t end = count; end > 1; end--) {
        uint32_t tid = out_ids[0]; out_ids[0] = out_ids[end - 1]; out_ids[end - 1] = tid;
        float tsc = out_scores[0]; out_scores[0] = out_scores[end - 1]; out_scores[end - 1] = tsc;
        score_sift_down(out_ids, out_scores, end - 1, 0);
    }
    return count;
}

void kr_i8_score_rows_ref(
    const int8_t * restrict query,
    float qscale,
    const int8_t * restrict rows,
    const float * restrict row_scales,
    size_t padded_dim,
    const uint32_t * restrict row_ids,
    size_t n_ids,
    float * restrict out_scores
) {
    for (size_t i = 0; i < n_ids; i++) {
        size_t r = (size_t)row_ids[i];
        const int8_t *row = rows + r * padded_dim;
        int32_t dot = 0;
        for (size_t j = 0; j < padded_dim; j++) {
            dot += (int32_t)query[j] * (int32_t)row[j];
        }
        out_scores[i] = (float)dot * (qscale * row_scales[r]);
    }
}

static inline uint32_t popcnt_u64_sw(uint64_t x) {
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (uint32_t)((x * 0x0101010101010101ULL) >> 56);
}

static inline uint32_t hamming_row_ref(const uint8_t * restrict a, const uint8_t * restrict b, size_t n_bytes) {
    uint32_t d = 0;
    size_t i = 0;
    for (; i + 8 <= n_bytes; i += 8) {
        uint64_t va = 0, vb = 0;
        for (size_t k = 0; k < 8; k++) {
            va |= (uint64_t)a[i + k] << (8 * k);
            vb |= (uint64_t)b[i + k] << (8 * k);
        }
        d += popcnt_u64_sw(va ^ vb);
    }
    for (; i < n_bytes; i++) {
        uint8_t x = (uint8_t)(a[i] ^ b[i]);
        d += popcnt_u64_sw((uint64_t)x);
    }
    return d;
}

void kr_hamming_batch_ref(
    const uint8_t * restrict query_bits,
    const uint8_t * restrict rows_bits,
    size_t n_rows,
    size_t row_stride_bytes,
    uint32_t * restrict out_dists
) {
    for (size_t r = 0; r < n_rows; r++) {
        out_dists[r] = hamming_row_ref(query_bits, rows_bits + r * row_stride_bytes, row_stride_bytes);
    }
}

size_t kr_hamming_scan_topk_ref(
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
        if (allowed_bitset != NULL) {
            if (((allowed_bitset[r >> 6] >> (r & 63)) & 1ULL) == 0ULL) continue;
        }
        uint32_t d = hamming_row_ref(query_bits, rows_bits + r * row_stride_bytes, row_stride_bytes);
        if (count < k) {
            out_ids[count] = (uint32_t)r;
            out_dists[count] = d;
            dist_sift_up(out_ids, out_dists, count);
            count++;
        } else if (d < out_dists[0]) {
            out_ids[0] = (uint32_t)r;
            out_dists[0] = d;
            dist_sift_down(out_ids, out_dists, count, 0);
        }
    }
    for (size_t end = count; end > 1; end--) {
        uint32_t tid = out_ids[0]; out_ids[0] = out_ids[end - 1]; out_ids[end - 1] = tid;
        uint32_t td = out_dists[0]; out_dists[0] = out_dists[end - 1]; out_dists[end - 1] = td;
        dist_sift_down(out_ids, out_dists, end - 1, 0);
    }
    return count;
}

float kr_f32_dot_ref(const float * restrict a, const float * restrict b, size_t len) {
    float acc = 0.0f;
    for (size_t i = 0; i < len; i++) {
        acc += a[i] * b[i];
    }
    return acc;
}

float kr_quantize_i8_ref(
    const float * restrict src,
    size_t dim,
    size_t padded_dim,
    int8_t * restrict dst
) {
    float max_abs = 0.0f;
    for (size_t i = 0; i < dim; i++) {
        float v = fabsf(src[i]);
        if (v > max_abs) max_abs = v;
    }
    if (max_abs == 0.0f || !isfinite(max_abs)) {
        for (size_t i = 0; i < padded_dim; i++) dst[i] = 0;
        return 1.0f;
    }
    float scale = max_abs / 127.0f;
    float inv_scale = 1.0f / scale;
    for (size_t i = 0; i < dim; i++) {
        float q = roundf(src[i] * inv_scale);
        if (q > 127.0f) q = 127.0f;
        if (q < -127.0f) q = -127.0f;
        dst[i] = (int8_t)q;
    }
    for (size_t i = dim; i < padded_dim; i++) dst[i] = 0;
    return scale;
}

void kr_sign_bits_ref(
    const float * restrict src,
    size_t dim,
    size_t row_stride_bytes,
    uint8_t * restrict dst
) {
    for (size_t i = 0; i < row_stride_bytes; i++) dst[i] = 0;
    for (size_t i = 0; i < dim; i++) {
        if (src[i] > 0.0f) {
            dst[i >> 3] |= (uint8_t)(1U << (i & 7U));
        }
    }
}

float kr_i8_maxsim_ref(
    const int8_t * restrict q_vecs,
    const float * restrict q_scales,
    size_t n_q,
    const int8_t * restrict d_vecs,
    const float * restrict d_scales,
    size_t n_d,
    size_t padded_dim
) {
    if (n_q == 0 || n_d == 0 || padded_dim == 0 || padded_dim > KR_MAXSIM_MAX_DIM) {
        return 0.0f;
    }
    double total = 0.0;
    for (size_t qi = 0; qi < n_q; qi++) {
        const int8_t *q = q_vecs + qi * padded_dim;
        double qsc = (double)q_scales[qi];
        double best = -INFINITY;
        for (size_t dj = 0; dj < n_d; dj++) {
            const int8_t *d = d_vecs + dj * padded_dim;
            int32_t dot = 0;
            for (size_t k = 0; k < padded_dim; k++) {
                dot += (int32_t)q[k] * (int32_t)d[k];
            }
            double sim = (double)dot * (qsc * (double)d_scales[dj]);
            if (sim > best) {
                best = sim;
            }
        }
        total += best;
    }
    if (total > (double)FLT_MAX) return FLT_MAX;
    if (total < -(double)FLT_MAX) return -FLT_MAX;
    return (float)total;
}
