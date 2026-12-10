#include "kr_kernels_internal.h"
#include <stdlib.h>
#include <string.h>
#if defined(__APPLE__) && defined(__x86_64__)
#include <cpuid.h>

static void kr_detect_x86_features(int *has_avx2, int *has_sse42) {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    *has_avx2 = 0;
    *has_sse42 = 0;
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        *has_sse42 = (ecx & bit_SSE4_2) ? 1 : 0;
        int has_osxsave = (ecx & bit_OSXSAVE) ? 1 : 0;
        int has_avx = (ecx & bit_AVX) ? 1 : 0;
        int has_fma = (ecx & bit_FMA) ? 1 : 0;
        if (has_osxsave && has_avx && has_fma) {
            unsigned int xcr0_lo = 0, xcr0_hi = 0;
            __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
            if ((xcr0_lo & 0x6) == 0x6) {
                unsigned int eax7 = 0, ebx7 = 0, ecx7 = 0, edx7 = 0;
                if (__get_cpuid_count(7, 0, &eax7, &ebx7, &ecx7, &edx7)) {
                    if ((ebx7 & bit_AVX2) && (ebx7 & bit_BMI2)) {
                        *has_avx2 = 1;
                    }
                }
            }
        }
    }
}
#endif

static kr_isa_t g_active_isa = KR_ISA_SCALAR;
static int g_has_avx2 = 0;
static int g_has_sse42 = 0;

static void (*fn_i8_dot_batch)(const int8_t * restrict, const int8_t * restrict, size_t, size_t, int32_t * restrict) = kr_i8_dot_batch_ref;
static size_t (*fn_i8_score_topk)(const int8_t * restrict, float, const int8_t * restrict, const float * restrict, size_t, size_t, const uint64_t * restrict, size_t, uint32_t * restrict, float * restrict) = kr_i8_score_topk_ref;
static void (*fn_i8_score_rows)(const int8_t * restrict, float, const int8_t * restrict, const float * restrict, size_t, const uint32_t * restrict, size_t, float * restrict) = kr_i8_score_rows_ref;
static void (*fn_hamming_batch)(const uint8_t * restrict, const uint8_t * restrict, size_t, size_t, uint32_t * restrict) = kr_hamming_batch_ref;
static size_t (*fn_hamming_scan_topk)(const uint8_t * restrict, const uint8_t * restrict, size_t, size_t, const uint64_t * restrict, size_t, uint32_t * restrict, uint32_t * restrict) = kr_hamming_scan_topk_ref;
static float (*fn_f32_dot)(const float * restrict, const float * restrict, size_t) = kr_f32_dot_ref;
static float (*fn_quantize_i8)(const float * restrict, size_t, size_t, int8_t * restrict) = kr_quantize_i8_ref;
static void (*fn_sign_bits)(const float * restrict, size_t, size_t, uint8_t * restrict) = kr_sign_bits_ref;
static void (*fn_bitunpack128)(const uint8_t * restrict, uint8_t, size_t, uint32_t * restrict) = kr_bitunpack128_ref;
static void (*fn_prefix_sum)(uint32_t * restrict, size_t, uint32_t) = kr_prefix_sum_ref;
static void (*fn_bm25_accumulate)(const uint32_t * restrict, const uint32_t * restrict, const uint32_t * restrict, size_t, float, float, float, float * restrict) = kr_bm25_accumulate_ref;
static size_t (*fn_topk_threshold_filter)(const uint32_t * restrict, const float * restrict, size_t, float, uint32_t * restrict, float * restrict) = kr_topk_threshold_filter_ref;
static size_t (*fn_topk_merge)(const uint32_t * restrict, const float * restrict, size_t, const uint32_t * restrict, const float * restrict, size_t, size_t, uint32_t * restrict, float * restrict) = kr_topk_merge_ref;
static void (*fn_bitmap_and)(uint64_t * restrict, const uint64_t * restrict, const uint64_t * restrict, size_t) = kr_bitmap_and_ref;
static void (*fn_bitmap_or)(uint64_t * restrict, const uint64_t * restrict, const uint64_t * restrict, size_t) = kr_bitmap_or_ref;
static void (*fn_bitmap_andnot)(uint64_t * restrict, const uint64_t * restrict, const uint64_t * restrict, size_t) = kr_bitmap_andnot_ref;
static uint64_t (*fn_bitmap_popcount)(const uint64_t * restrict, size_t) = kr_bitmap_popcount_ref;
static size_t (*fn_bitmap_iterate)(const uint64_t * restrict, size_t, uint32_t * restrict, size_t) = kr_bitmap_iterate_ref;
static uint32_t (*fn_crc32c)(uint32_t, const uint8_t *, size_t) = kr_crc32c_ref;
static void (*fn_f32_matmul)(const float * restrict, const float * restrict, float * restrict, size_t, size_t, size_t) = kr_f32_matmul_ref;
static void (*fn_f32_matmul_nt)(const float * restrict, const float * restrict, float * restrict, size_t, size_t, size_t) = kr_f32_matmul_nt_ref;
static void (*fn_i8_matmul_i32)(const int8_t * restrict, const int8_t * restrict, int32_t * restrict, size_t, size_t, size_t) = kr_i8_matmul_i32_ref;
static void (*fn_i8_matmul_q)(const int8_t * restrict, const float * restrict, const int8_t * restrict, const float * restrict, const float * restrict, float * restrict, size_t, size_t, size_t) = kr_i8_matmul_q_ref;
static void (*fn_quantize_i8_rows)(const float * restrict, size_t, size_t, int8_t * restrict, float * restrict) = kr_quantize_i8_rows_ref;
static void (*fn_f32_layernorm)(const float *, const float * restrict, const float * restrict, float *, size_t, size_t, float) = kr_f32_layernorm_ref;
static void (*fn_f32_softmax)(const float *, float *, size_t, size_t) = kr_f32_softmax_ref;
static void (*fn_f32_gelu)(const float *, float *, size_t) = kr_f32_gelu_ref;
static void (*fn_f32_sdpa)(const float * restrict, const float * restrict, const float * restrict, const float * restrict, size_t, float * restrict, float * restrict, size_t, size_t, size_t, float) = kr_f32_sdpa_ref;
static float (*fn_i8_maxsim)(const int8_t * restrict, const float * restrict, size_t, const int8_t * restrict, const float * restrict, size_t, size_t) = kr_i8_maxsim_ref;

void kr_kernels_init(void) {
#if defined(__APPLE__) && defined(__x86_64__)
    kr_detect_x86_features(&g_has_avx2, &g_has_sse42);
#else
    __builtin_cpu_init();
    g_has_avx2 = __builtin_cpu_supports("avx2") ? 1 : 0;
    g_has_sse42 = __builtin_cpu_supports("sse4.2") ? 1 : 0;
#endif

    const char *force = getenv("KR_FORCE_ISA");
    int use_avx2 = g_has_avx2;
    int use_sse42 = g_has_sse42;

    if (force != NULL && strcmp(force, "scalar") == 0) {
        use_avx2 = 0;
        use_sse42 = 0;
    } else if (force != NULL && strcmp(force, "avx2") == 0 && g_has_avx2) {
        use_avx2 = 1;
    }

    if (use_avx2) {
        g_active_isa = KR_ISA_AVX2;
        fn_i8_dot_batch = kr_i8_dot_batch_avx2;
        fn_i8_score_topk = kr_i8_score_topk_avx2;
        fn_i8_score_rows = kr_i8_score_rows_avx2;
        fn_hamming_batch = kr_hamming_batch_avx2;
        fn_hamming_scan_topk = kr_hamming_scan_topk_avx2;
        fn_f32_dot = kr_f32_dot_avx2;
        fn_quantize_i8 = kr_quantize_i8_avx2;
        fn_sign_bits = kr_sign_bits_avx2;
        fn_bitunpack128 = kr_bitunpack128_avx2;
        fn_prefix_sum = kr_prefix_sum_avx2;
        fn_bm25_accumulate = kr_bm25_accumulate_avx2;
        fn_topk_threshold_filter = kr_topk_threshold_filter_avx2;
        fn_topk_merge = kr_topk_merge_avx2;
        fn_bitmap_and = kr_bitmap_and_avx2;
        fn_bitmap_or = kr_bitmap_or_avx2;
        fn_bitmap_andnot = kr_bitmap_andnot_avx2;
        fn_bitmap_popcount = kr_bitmap_popcount_avx2;
        fn_bitmap_iterate = kr_bitmap_iterate_avx2;
        fn_f32_matmul = kr_f32_matmul_avx2;
        fn_f32_matmul_nt = kr_f32_matmul_nt_avx2;
        fn_i8_matmul_i32 = kr_i8_matmul_i32_avx2;
        fn_i8_matmul_q = kr_i8_matmul_q_avx2;
        fn_quantize_i8_rows = kr_quantize_i8_rows_avx2;
        fn_f32_layernorm = kr_f32_layernorm_avx2;
        fn_f32_softmax = kr_f32_softmax_avx2;
        fn_f32_gelu = kr_f32_gelu_avx2;
        fn_f32_sdpa = kr_f32_sdpa_avx2;
        fn_i8_maxsim = kr_i8_maxsim_avx2;
    } else {
        g_active_isa = KR_ISA_SCALAR;
        fn_i8_dot_batch = kr_i8_dot_batch_ref;
        fn_i8_score_topk = kr_i8_score_topk_ref;
        fn_i8_score_rows = kr_i8_score_rows_ref;
        fn_hamming_batch = kr_hamming_batch_ref;
        fn_hamming_scan_topk = kr_hamming_scan_topk_ref;
        fn_f32_dot = kr_f32_dot_ref;
        fn_quantize_i8 = kr_quantize_i8_ref;
        fn_sign_bits = kr_sign_bits_ref;
        fn_bitunpack128 = kr_bitunpack128_ref;
        fn_prefix_sum = kr_prefix_sum_ref;
        fn_bm25_accumulate = kr_bm25_accumulate_ref;
        fn_topk_threshold_filter = kr_topk_threshold_filter_ref;
        fn_topk_merge = kr_topk_merge_ref;
        fn_bitmap_and = kr_bitmap_and_ref;
        fn_bitmap_or = kr_bitmap_or_ref;
        fn_bitmap_andnot = kr_bitmap_andnot_ref;
        fn_bitmap_popcount = kr_bitmap_popcount_ref;
        fn_bitmap_iterate = kr_bitmap_iterate_ref;
        fn_f32_matmul = kr_f32_matmul_ref;
        fn_f32_matmul_nt = kr_f32_matmul_nt_ref;
        fn_i8_matmul_i32 = kr_i8_matmul_i32_ref;
        fn_i8_matmul_q = kr_i8_matmul_q_ref;
        fn_quantize_i8_rows = kr_quantize_i8_rows_ref;
        fn_f32_layernorm = kr_f32_layernorm_ref;
        fn_f32_softmax = kr_f32_softmax_ref;
        fn_f32_gelu = kr_f32_gelu_ref;
        fn_f32_sdpa = kr_f32_sdpa_ref;
        fn_i8_maxsim = kr_i8_maxsim_ref;
    }
    fn_crc32c = use_sse42 ? kr_crc32c_sse42 : kr_crc32c_ref;
}

kr_isa_t kr_kernels_active_isa(void) { return g_active_isa; }
int kr_kernels_has_avx2(void) { return g_has_avx2; }
int kr_kernels_has_sse42(void) { return g_has_sse42; }

void kr_i8_dot_batch(const int8_t * restrict q, const int8_t * restrict rows, size_t n_rows, size_t padded_dim, int32_t * restrict out) {
    fn_i8_dot_batch(q, rows, n_rows, padded_dim, out);
}
size_t kr_i8_score_topk(const int8_t * restrict q, float qscale, const int8_t * restrict rows, const float * restrict row_scales, size_t n_rows, size_t padded_dim, const uint64_t * restrict allowed, size_t k, uint32_t * restrict out_ids, float * restrict out_scores) {
    return fn_i8_score_topk(q, qscale, rows, row_scales, n_rows, padded_dim, allowed, k, out_ids, out_scores);
}
void kr_i8_score_rows(const int8_t * restrict q, float qscale, const int8_t * restrict rows, const float * restrict row_scales, size_t padded_dim, const uint32_t * restrict row_ids, size_t n_ids, float * restrict out_scores) {
    fn_i8_score_rows(q, qscale, rows, row_scales, padded_dim, row_ids, n_ids, out_scores);
}
void kr_hamming_batch(const uint8_t * restrict qb, const uint8_t * restrict rb, size_t n_rows, size_t stride, uint32_t * restrict out) {
    fn_hamming_batch(qb, rb, n_rows, stride, out);
}
size_t kr_hamming_scan_topk(const uint8_t * restrict qb, const uint8_t * restrict rb, size_t n_rows, size_t stride, const uint64_t * restrict allowed, size_t k, uint32_t * restrict out_ids, uint32_t * restrict out_dists) {
    return fn_hamming_scan_topk(qb, rb, n_rows, stride, allowed, k, out_ids, out_dists);
}
float kr_f32_dot(const float * restrict a, const float * restrict b, size_t len) { return fn_f32_dot(a, b, len); }
float kr_quantize_i8(const float * restrict src, size_t dim, size_t padded_dim, int8_t * restrict dst) { return fn_quantize_i8(src, dim, padded_dim, dst); }
void kr_sign_bits(const float * restrict src, size_t dim, size_t stride, uint8_t * restrict dst) { fn_sign_bits(src, dim, stride, dst); }
void kr_bitunpack128(const uint8_t * restrict src, uint8_t width, size_t count, uint32_t * restrict out) { fn_bitunpack128(src, width, count, out); }
void kr_prefix_sum(uint32_t * restrict buf, size_t count, uint32_t initial) { fn_prefix_sum(buf, count, initial); }
void kr_bm25_accumulate(const uint32_t * restrict doc_ids, const uint32_t * restrict tfs, const uint32_t * restrict doc_lens, size_t count, float w, float c0, float c1, float * restrict out_scores) {
    fn_bm25_accumulate(doc_ids, tfs, doc_lens, count, w, c0, c1, out_scores);
}
size_t kr_topk_threshold_filter(const uint32_t * restrict ids, const float * restrict scores, size_t count, float threshold, uint32_t * restrict out_ids, float * restrict out_scores) {
    return fn_topk_threshold_filter(ids, scores, count, threshold, out_ids, out_scores);
}
size_t kr_topk_merge(const uint32_t * restrict ids_a, const float * restrict scores_a, size_t count_a, const uint32_t * restrict ids_b, const float * restrict scores_b, size_t count_b, size_t k, uint32_t * restrict out_ids, float * restrict out_scores) {
    return fn_topk_merge(ids_a, scores_a, count_a, ids_b, scores_b, count_b, k, out_ids, out_scores);
}
void kr_bitmap_and(uint64_t * restrict dst, const uint64_t * restrict a, const uint64_t * restrict b, size_t n_words) { fn_bitmap_and(dst, a, b, n_words); }
void kr_bitmap_or(uint64_t * restrict dst, const uint64_t * restrict a, const uint64_t * restrict b, size_t n_words) { fn_bitmap_or(dst, a, b, n_words); }
void kr_bitmap_andnot(uint64_t * restrict dst, const uint64_t * restrict a, const uint64_t * restrict b, size_t n_words) { fn_bitmap_andnot(dst, a, b, n_words); }
uint64_t kr_bitmap_popcount(const uint64_t * restrict a, size_t n_words) { return fn_bitmap_popcount(a, n_words); }
size_t kr_bitmap_iterate(const uint64_t * restrict a, size_t n_words, uint32_t * restrict out_ids, size_t max_ids) { return fn_bitmap_iterate(a, n_words, out_ids, max_ids); }
uint32_t kr_crc32c(uint32_t init_crc, const uint8_t * data, size_t len) { return fn_crc32c(init_crc, data, len); }
void kr_f32_matmul(const float * restrict a, const float * restrict b, float * restrict c, size_t m, size_t n, size_t k) { fn_f32_matmul(a, b, c, m, n, k); }
void kr_f32_matmul_nt(const float * restrict a, const float * restrict b_t, float * restrict c, size_t m, size_t n, size_t k) { fn_f32_matmul_nt(a, b_t, c, m, n, k); }
void kr_i8_matmul_i32(const int8_t * restrict a, const int8_t * restrict b_t, int32_t * restrict c, size_t m, size_t n, size_t k) { fn_i8_matmul_i32(a, b_t, c, m, n, k); }
void kr_i8_matmul_q(const int8_t * restrict a, const float * restrict a_scales, const int8_t * restrict b_t, const float * restrict b_scales, const float * restrict bias, float * restrict c, size_t m, size_t n, size_t k) { fn_i8_matmul_q(a, a_scales, b_t, b_scales, bias, c, m, n, k); }
void kr_quantize_i8_rows(const float * restrict src, size_t rows, size_t dim, int8_t * restrict dst, float * restrict out_scales) { fn_quantize_i8_rows(src, rows, dim, dst, out_scales); }
void kr_f32_layernorm(const float * x, const float * restrict gamma, const float * restrict beta, float * out, size_t rows, size_t dim, float eps) { fn_f32_layernorm(x, gamma, beta, out, rows, dim, eps); }
void kr_f32_softmax(const float * x, float * out, size_t rows, size_t cols) { fn_f32_softmax(x, out, rows, cols); }
void kr_f32_gelu(const float * x, float * out, size_t len) { fn_f32_gelu(x, out, len); }
void kr_f32_sdpa(const float * restrict q, const float * restrict k, const float * restrict v, const float * restrict attn_mask, size_t mask_stride, float * restrict out, float * restrict scratch, size_t seq_q, size_t seq_k, size_t head_dim, float scale) { fn_f32_sdpa(q, k, v, attn_mask, mask_stride, out, scratch, seq_q, seq_k, head_dim, scale); }
float kr_i8_maxsim(const int8_t * restrict q_vecs, const float * restrict q_scales, size_t n_q, const int8_t * restrict d_vecs, const float * restrict d_scales, size_t n_d, size_t padded_dim) {
    return fn_i8_maxsim(q_vecs, q_scales, n_q, d_vecs, d_scales, n_d, padded_dim);
}
