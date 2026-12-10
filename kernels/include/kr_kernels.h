#ifndef KR_KERNELS_H
#define KR_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    KR_ISA_SCALAR = 0,
    KR_ISA_AVX2   = 1
} kr_isa_t;

void kr_kernels_init(void);
kr_isa_t kr_kernels_active_isa(void);
int kr_kernels_has_avx2(void);
int kr_kernels_has_sse42(void);

void kr_i8_dot_batch(
    const int8_t * restrict query,
    const int8_t * restrict rows,
    size_t n_rows,
    size_t padded_dim,
    int32_t * restrict out_dots
);

size_t kr_i8_score_topk(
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
);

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
    const uint64_t * restrict allowed_bitset,
    size_t k,
    uint32_t * restrict out_ids,
    uint32_t * restrict out_dists
);

float kr_f32_dot(const float * restrict a, const float * restrict b, size_t len);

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

void kr_bitunpack128(
    const uint8_t * restrict src,
    uint8_t width,
    size_t count,
    uint32_t * restrict out
);

void kr_prefix_sum(uint32_t * restrict buf, size_t count, uint32_t initial);

void kr_bm25_accumulate(
    const uint32_t * restrict doc_ids,
    const uint32_t * restrict tfs,
    const uint32_t * restrict doc_lens,
    size_t count,
    float w,
    float c0,
    float c1,
    float * restrict out_scores
);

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

void kr_bitmap_and(uint64_t * restrict dst, const uint64_t * restrict a, const uint64_t * restrict b, size_t n_words);
void kr_bitmap_or(uint64_t * restrict dst, const uint64_t * restrict a, const uint64_t * restrict b, size_t n_words);
void kr_bitmap_andnot(uint64_t * restrict dst, const uint64_t * restrict a, const uint64_t * restrict b, size_t n_words);
uint64_t kr_bitmap_popcount(const uint64_t * restrict a, size_t n_words);
size_t kr_bitmap_iterate(const uint64_t * restrict a, size_t n_words, uint32_t * restrict out_ids, size_t max_ids);

uint32_t kr_crc32c(uint32_t init_crc, const uint8_t * data, size_t len);

/* Tensor runtime kernels (KR-M01) */
void kr_f32_matmul(const float * restrict a, const float * restrict b, float * restrict c, size_t m, size_t n, size_t k);
void kr_f32_matmul_nt(const float * restrict a, const float * restrict b_t, float * restrict c, size_t m, size_t n, size_t k);
void kr_i8_matmul_i32(const int8_t * restrict a, const int8_t * restrict b_t, int32_t * restrict c, size_t m, size_t n, size_t k);
void kr_i8_matmul_q(const int8_t * restrict a, const float * restrict a_scales, const int8_t * restrict b_t, const float * restrict b_scales, const float * restrict bias, float * restrict c, size_t m, size_t n, size_t k);
void kr_quantize_i8_rows(const float * restrict src, size_t rows, size_t dim, int8_t * restrict dst, float * restrict out_scales);
void kr_f32_layernorm(const float * x, const float * restrict gamma, const float * restrict beta, float * out, size_t rows, size_t dim, float eps);
void kr_f32_softmax(const float * x, float * out, size_t rows, size_t cols);
void kr_f32_gelu(const float * x, float * out, size_t len);
void kr_f32_sdpa(const float * restrict q, const float * restrict k, const float * restrict v, const float * restrict attn_mask, size_t mask_stride, float * restrict out, float * restrict scratch, size_t seq_q, size_t seq_k, size_t head_dim, float scale);

/* Multi-vector MaxSim kernel (Brief 201 / Brief 205-A)
 * Contract:
 *   - q_vecs and d_vecs elements MUST be in [-127, 127] (-128 forbidden).
 *   - padded_dim MUST be <= KR_MAXSIM_MAX_DIM (133120) so int32_t dot-product
 *     accumulators never overflow (133120 * 127 * 127 = 2,147,092,480 <= INT32_MAX).
 *   - q_scales and d_scales MUST be finite and strictly positive (> 0.0f).
 *   - Intermediate scale products are evaluated in double and the final sum
 *     is clamped to [-FLT_MAX, FLT_MAX] so finite scales never yield NaN or Inf.
 */
#define KR_MAXSIM_MAX_DIM 133120U

float kr_i8_maxsim(
    const int8_t * restrict q_vecs,
    const float * restrict q_scales,
    size_t n_q,
    const int8_t * restrict d_vecs,
    const float * restrict d_scales,
    size_t n_d,
    size_t padded_dim
);

#ifdef __cplusplus
}
#endif

#endif /* KR_KERNELS_H */
