#ifndef KR_KERNELS_INTERNAL_H
#define KR_KERNELS_INTERNAL_H

#include "kr_kernels.h"

/* Scalar reference implementations */
void kr_i8_dot_batch_ref(const int8_t * restrict query, const int8_t * restrict rows, size_t n_rows, size_t padded_dim, int32_t * restrict out_dots);
size_t kr_i8_score_topk_ref(const int8_t * restrict query, float qscale, const int8_t * restrict rows, const float * restrict row_scales, size_t n_rows, size_t padded_dim, const uint64_t * restrict allowed_bitset, size_t k, uint32_t * restrict out_ids, float * restrict out_scores);
void kr_i8_score_rows_ref(const int8_t * restrict query, float qscale, const int8_t * restrict rows, const float * restrict row_scales, size_t padded_dim, const uint32_t * restrict row_ids, size_t n_ids, float * restrict out_scores);
void kr_hamming_batch_ref(const uint8_t * restrict query_bits, const uint8_t * restrict rows_bits, size_t n_rows, size_t row_stride_bytes, uint32_t * restrict out_dists);
size_t kr_hamming_scan_topk_ref(const uint8_t * restrict query_bits, const uint8_t * restrict rows_bits, size_t n_rows, size_t row_stride_bytes, const uint64_t * restrict allowed_bitset, size_t k, uint32_t * restrict out_ids, uint32_t * restrict out_dists);
float kr_f32_dot_ref(const float * restrict a, const float * restrict b, size_t len);
float kr_quantize_i8_ref(const float * restrict src, size_t dim, size_t padded_dim, int8_t * restrict dst);
void kr_sign_bits_ref(const float * restrict src, size_t dim, size_t row_stride_bytes, uint8_t * restrict dst);

void kr_bitunpack128_ref(const uint8_t * restrict src, uint8_t width, size_t count, uint32_t * restrict out);
void kr_prefix_sum_ref(uint32_t * restrict buf, size_t count, uint32_t initial);
void kr_bm25_accumulate_ref(const uint32_t * restrict doc_ids, const uint32_t * restrict tfs, const uint32_t * restrict doc_lens, size_t count, float w, float c0, float c1, float * restrict out_scores);
size_t kr_topk_threshold_filter_ref(const uint32_t * restrict ids, const float * restrict scores, size_t count, float threshold, uint32_t * restrict out_ids, float * restrict out_scores);
size_t kr_topk_merge_ref(const uint32_t * restrict ids_a, const float * restrict scores_a, size_t count_a, const uint32_t * restrict ids_b, const float * restrict scores_b, size_t count_b, size_t k, uint32_t * restrict out_ids, float * restrict out_scores);

void kr_bitmap_and_ref(uint64_t * restrict dst, const uint64_t * restrict a, const uint64_t * restrict b, size_t n_words);
void kr_bitmap_or_ref(uint64_t * restrict dst, const uint64_t * restrict a, const uint64_t * restrict b, size_t n_words);
void kr_bitmap_andnot_ref(uint64_t * restrict dst, const uint64_t * restrict a, const uint64_t * restrict b, size_t n_words);
uint64_t kr_bitmap_popcount_ref(const uint64_t * restrict a, size_t n_words);
size_t kr_bitmap_iterate_ref(const uint64_t * restrict a, size_t n_words, uint32_t * restrict out_ids, size_t max_ids);
uint32_t kr_crc32c_ref(uint32_t init_crc, const uint8_t * data, size_t len);

/* AVX2 / SSE4.2 implementations */
void kr_i8_dot_batch_avx2(const int8_t * restrict query, const int8_t * restrict rows, size_t n_rows, size_t padded_dim, int32_t * restrict out_dots);
size_t kr_i8_score_topk_avx2(const int8_t * restrict query, float qscale, const int8_t * restrict rows, const float * restrict row_scales, size_t n_rows, size_t padded_dim, const uint64_t * restrict allowed_bitset, size_t k, uint32_t * restrict out_ids, float * restrict out_scores);
void kr_i8_score_rows_avx2(const int8_t * restrict query, float qscale, const int8_t * restrict rows, const float * restrict row_scales, size_t padded_dim, const uint32_t * restrict row_ids, size_t n_ids, float * restrict out_scores);
void kr_hamming_batch_avx2(const uint8_t * restrict query_bits, const uint8_t * restrict rows_bits, size_t n_rows, size_t row_stride_bytes, uint32_t * restrict out_dists);
size_t kr_hamming_scan_topk_avx2(const uint8_t * restrict query_bits, const uint8_t * restrict rows_bits, size_t n_rows, size_t row_stride_bytes, const uint64_t * restrict allowed_bitset, size_t k, uint32_t * restrict out_ids, uint32_t * restrict out_dists);
float kr_f32_dot_avx2(const float * restrict a, const float * restrict b, size_t len);
float kr_quantize_i8_avx2(const float * restrict src, size_t dim, size_t padded_dim, int8_t * restrict dst);
void kr_sign_bits_avx2(const float * restrict src, size_t dim, size_t row_stride_bytes, uint8_t * restrict dst);

void kr_bitunpack128_avx2(const uint8_t * restrict src, uint8_t width, size_t count, uint32_t * restrict out);
void kr_prefix_sum_avx2(uint32_t * restrict buf, size_t count, uint32_t initial);
void kr_bm25_accumulate_avx2(const uint32_t * restrict doc_ids, const uint32_t * restrict tfs, const uint32_t * restrict doc_lens, size_t count, float w, float c0, float c1, float * restrict out_scores);
size_t kr_topk_threshold_filter_avx2(const uint32_t * restrict ids, const float * restrict scores, size_t count, float threshold, uint32_t * restrict out_ids, float * restrict out_scores);
size_t kr_topk_merge_avx2(const uint32_t * restrict ids_a, const float * restrict scores_a, size_t count_a, const uint32_t * restrict ids_b, const float * restrict scores_b, size_t count_b, size_t k, uint32_t * restrict out_ids, float * restrict out_scores);

void kr_bitmap_and_avx2(uint64_t * restrict dst, const uint64_t * restrict a, const uint64_t * restrict b, size_t n_words);
void kr_bitmap_or_avx2(uint64_t * restrict dst, const uint64_t * restrict a, const uint64_t * restrict b, size_t n_words);
void kr_bitmap_andnot_avx2(uint64_t * restrict dst, const uint64_t * restrict a, const uint64_t * restrict b, size_t n_words);
uint64_t kr_bitmap_popcount_avx2(const uint64_t * restrict a, size_t n_words);
size_t kr_bitmap_iterate_avx2(const uint64_t * restrict a, size_t n_words, uint32_t * restrict out_ids, size_t max_ids);
uint32_t kr_crc32c_sse42(uint32_t init_crc, const uint8_t * data, size_t len);

/* Tensor runtime scalar & AVX2 (KR-M01) */
void kr_f32_matmul_ref(const float * restrict a, const float * restrict b, float * restrict c, size_t m, size_t n, size_t k);
void kr_f32_matmul_nt_ref(const float * restrict a, const float * restrict b_t, float * restrict c, size_t m, size_t n, size_t k);
void kr_i8_matmul_i32_ref(const int8_t * restrict a, const int8_t * restrict b_t, int32_t * restrict c, size_t m, size_t n, size_t k);
void kr_i8_matmul_q_ref(const int8_t * restrict a, const float * restrict a_scales, const int8_t * restrict b_t, const float * restrict b_scales, const float * restrict bias, float * restrict c, size_t m, size_t n, size_t k);
void kr_quantize_i8_rows_ref(const float * restrict src, size_t rows, size_t dim, int8_t * restrict dst, float * restrict out_scales);
void kr_f32_layernorm_ref(const float * x, const float * restrict gamma, const float * restrict beta, float * out, size_t rows, size_t dim, float eps);
void kr_f32_softmax_ref(const float * x, float * out, size_t rows, size_t cols);
void kr_f32_gelu_ref(const float * x, float * out, size_t len);
void kr_f32_sdpa_ref(const float * restrict q, const float * restrict k, const float * restrict v, const float * restrict attn_mask, size_t mask_stride, float * restrict out, float * restrict scratch, size_t seq_q, size_t seq_k, size_t head_dim, float scale);

void kr_f32_matmul_avx2(const float * restrict a, const float * restrict b, float * restrict c, size_t m, size_t n, size_t k);
void kr_f32_matmul_nt_avx2(const float * restrict a, const float * restrict b_t, float * restrict c, size_t m, size_t n, size_t k);
void kr_i8_matmul_i32_avx2(const int8_t * restrict a, const int8_t * restrict b_t, int32_t * restrict c, size_t m, size_t n, size_t k);
void kr_i8_matmul_q_avx2(const int8_t * restrict a, const float * restrict a_scales, const int8_t * restrict b_t, const float * restrict b_scales, const float * restrict bias, float * restrict c, size_t m, size_t n, size_t k);
void kr_quantize_i8_rows_avx2(const float * restrict src, size_t rows, size_t dim, int8_t * restrict dst, float * restrict out_scales);
void kr_f32_layernorm_avx2(const float * x, const float * restrict gamma, const float * restrict beta, float * out, size_t rows, size_t dim, float eps);
void kr_f32_softmax_avx2(const float * x, float * out, size_t rows, size_t cols);
void kr_f32_gelu_avx2(const float * x, float * out, size_t len);
void kr_f32_sdpa_avx2(const float * restrict q, const float * restrict k, const float * restrict v, const float * restrict attn_mask, size_t mask_stride, float * restrict out, float * restrict scratch, size_t seq_q, size_t seq_k, size_t head_dim, float scale);

float kr_i8_maxsim_ref(const int8_t * restrict q_vecs, const float * restrict q_scales, size_t n_q, const int8_t * restrict d_vecs, const float * restrict d_scales, size_t n_d, size_t padded_dim);
float kr_i8_maxsim_avx2(const int8_t * restrict q_vecs, const float * restrict q_scales, size_t n_q, const int8_t * restrict d_vecs, const float * restrict d_scales, size_t n_d, size_t padded_dim);

#endif /* KR_KERNELS_INTERNAL_H */
