#define _POSIX_C_SOURCE 200809L
#include "../include/kr_kernels.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t rdtsc_now(void) {
    unsigned hi, lo;
    __asm__ __volatile__("rdtsc" : "=a"(lo), "=d"(hi));
    return ((uint64_t)hi << 32) | lo;
}

static void print_row(const char *kernel, size_t ws_bytes, double gb_s, double cyc_elem, int first) {
    if (!first) printf(",\n");
    printf("    {\"kernel\": \"%s\", \"working_set_bytes\": %zu, \"gb_per_s\": %.3f, \"cycles_per_elem\": %.3f}",
           kernel, ws_bytes, gb_s, cyc_elem);
}

int main(void) {
    kr_kernels_init();
    static const size_t ws_sizes[] = {
        16ULL * 1024, 32ULL * 1024, 128ULL * 1024, 256ULL * 1024,
        1024ULL * 1024, 4ULL * 1024 * 1024, 8ULL * 1024 * 1024,
        32ULL * 1024 * 1024, 128ULL * 1024 * 1024, 512ULL * 1024 * 1024
    };
    const size_t n_ws = sizeof(ws_sizes) / sizeof(ws_sizes[0]);
    const size_t max_ws = ws_sizes[n_ws - 1];

    uint8_t *buf_a = (uint8_t *)malloc(max_ws + 4096);
    uint8_t *buf_b = (uint8_t *)malloc(max_ws + 4096);
    uint8_t *buf_c = (uint8_t *)malloc(max_ws + 4096);
    if (!buf_a || !buf_b || !buf_c) return 1;
    for (size_t i = 0; i < max_ws; i += 64) {
        buf_a[i] = (uint8_t)((i * 7U) % 127U);
        buf_b[i] = (uint8_t)((i * 13U) % 127U);
        buf_c[i] = 0;
    }

    int8_t query_i8[384];
    float query_f32[384];
    for (int i = 0; i < 384; i++) {
        query_i8[i] = (int8_t)((i % 127) - 63);
        query_f32[i] = (float)(i - 192) * 0.01f;
    }
    uint32_t out_ids[100];
    float out_scores[100];
    uint32_t out_dists[100];

    printf("{\n  \"isa\": \"%s\",\n  \"results\": [\n",
           kr_kernels_active_isa() == KR_ISA_AVX2 ? "avx2" : "scalar");
    int first = 1;

    for (size_t w = 0; w < n_ws; w++) {
        size_t ws = ws_sizes[w];
        size_t n_rows = ws / 384;
        if (n_rows < 16) n_rows = 16;
        size_t reps = (ws <= 256 * 1024) ? 2000 : (ws <= 8 * 1024 * 1024) ? 100 : (ws <= 128 * 1024 * 1024) ? 10 : 3;
        int32_t *dots = (int32_t *)buf_c;
        float *rscales = (float *)buf_b;

        /* i8_dot_batch */
        kr_i8_dot_batch(query_i8, (const int8_t *)buf_a, n_rows, 384, dots);
        uint64_t t0 = now_ns(), c0 = rdtsc_now();
        for (size_t r = 0; r < reps; r++) kr_i8_dot_batch(query_i8, (const int8_t *)buf_a, n_rows, 384, dots);
        uint64_t dt = now_ns() - t0, dc = rdtsc_now() - c0;
        double bytes = (double)n_rows * 384.0 * (double)reps;
        print_row("i8_dot_batch", ws, bytes / (double)dt, (double)dc / bytes, first);
        first = 0;

        /* i8_score_topk */
        for (size_t r = 0; r < n_rows; r++) rscales[r] = 0.01f;
        kr_i8_score_topk(query_i8, 0.01f, (const int8_t *)buf_a, rscales, n_rows, 384, NULL, 100, out_ids, out_scores);
        t0 = now_ns(); c0 = rdtsc_now();
        for (size_t r = 0; r < reps; r++) kr_i8_score_topk(query_i8, 0.01f, (const int8_t *)buf_a, rscales, n_rows, 384, NULL, 100, out_ids, out_scores);
        dt = now_ns() - t0; dc = rdtsc_now() - c0;
        print_row("i8_score_topk", ws, bytes / (double)dt, (double)dc / bytes, 0);

        /* i8_score_rows (gather n_gather rows across working set) */
        size_t n_gather = n_rows < 1024 ? n_rows : 1024;
        uint32_t g_ids[1024];
        float g_scores[1024];
        for (size_t i = 0; i < n_gather; i++) g_ids[i] = (uint32_t)((i * 37U) % n_rows);
        kr_i8_score_rows(query_i8, 0.01f, (const int8_t *)buf_a, rscales, 384, g_ids, n_gather, g_scores);
        t0 = now_ns(); c0 = rdtsc_now();
        for (size_t r = 0; r < reps; r++) kr_i8_score_rows(query_i8, 0.01f, (const int8_t *)buf_a, rscales, 384, g_ids, n_gather, g_scores);
        dt = now_ns() - t0; dc = rdtsc_now() - c0;
        double gbytes = (double)n_gather * 384.0 * (double)reps;
        print_row("i8_score_rows", ws, gbytes / (double)dt, (double)dc / gbytes, 0);

        /* hamming_batch (48 B / row -> stride 48) */
        size_t h_rows = ws / 48;
        kr_hamming_batch((const uint8_t *)query_i8, buf_a, h_rows, 48, (uint32_t *)buf_c);
        t0 = now_ns(); c0 = rdtsc_now();
        for (size_t r = 0; r < reps; r++) kr_hamming_batch((const uint8_t *)query_i8, buf_a, h_rows, 48, (uint32_t *)buf_c);
        dt = now_ns() - t0; dc = rdtsc_now() - c0;
        double hbytes = (double)h_rows * 48.0 * (double)reps;
        print_row("hamming_batch", ws, hbytes / (double)dt, (double)dc / hbytes, 0);

        /* hamming_scan_topk */
        kr_hamming_scan_topk((const uint8_t *)query_i8, buf_a, h_rows, 48, NULL, 100, out_ids, out_dists);
        t0 = now_ns(); c0 = rdtsc_now();
        for (size_t r = 0; r < reps; r++) kr_hamming_scan_topk((const uint8_t *)query_i8, buf_a, h_rows, 48, NULL, 100, out_ids, out_dists);
        dt = now_ns() - t0; dc = rdtsc_now() - c0;
        print_row("hamming_scan_topk", ws, hbytes / (double)dt, (double)dc / hbytes, 0);

        /* f32_dot */
        size_t nf = ws / sizeof(float);
        volatile float sink = 0.0f;
        sink += kr_f32_dot((const float *)buf_a, (const float *)buf_b, nf);
        t0 = now_ns(); c0 = rdtsc_now();
        for (size_t r = 0; r < reps; r++) sink += kr_f32_dot((const float *)buf_a, (const float *)buf_b, nf);
        dt = now_ns() - t0; dc = rdtsc_now() - c0;
        double fbytes = (double)nf * sizeof(float) * 2.0 * (double)reps;
        print_row("f32_dot", ws, fbytes / (double)dt, (double)dc / ((double)nf * (double)reps), 0);

        /* bitmap_and & bitmap_popcount */
        size_t nw = ws / sizeof(uint64_t);
        kr_bitmap_and((uint64_t *)buf_c, (const uint64_t *)buf_a, (const uint64_t *)buf_b, nw);
        t0 = now_ns(); c0 = rdtsc_now();
        for (size_t r = 0; r < reps; r++) kr_bitmap_and((uint64_t *)buf_c, (const uint64_t *)buf_a, (const uint64_t *)buf_b, nw);
        dt = now_ns() - t0; dc = rdtsc_now() - c0;
        double bbytes = (double)nw * sizeof(uint64_t) * 3.0 * (double)reps;
        print_row("bitmap_and", ws, bbytes / (double)dt, (double)dc / ((double)nw * (double)reps), 0);

        volatile uint64_t psink = kr_bitmap_popcount((const uint64_t *)buf_a, nw);
        t0 = now_ns(); c0 = rdtsc_now();
        for (size_t r = 0; r < reps; r++) psink += kr_bitmap_popcount((const uint64_t *)buf_a, nw);
        dt = now_ns() - t0; dc = rdtsc_now() - c0;
        double pbytes = (double)nw * sizeof(uint64_t) * (double)reps;
        print_row("bitmap_popcount", ws, pbytes / (double)dt, (double)dc / ((double)nw * (double)reps), 0);

        /* crc32c */
        volatile uint32_t csink = kr_crc32c(0, buf_a, ws);
        t0 = now_ns(); c0 = rdtsc_now();
        for (size_t r = 0; r < reps; r++) csink ^= kr_crc32c(0, buf_a, ws);
        dt = now_ns() - t0; dc = rdtsc_now() - c0;
        double cbytes = (double)ws * (double)reps;
        print_row("crc32c", ws, cbytes / (double)dt, (double)dc / cbytes, 0);
        (void)sink; (void)psink; (void)csink;
    }

    /* Fixed-size lexical / quantize / topk kernels */
    {
        uint32_t out_u32[128];
        uint32_t ids[128], dls[128], tfs[128];
        float sc[128], f_out[128];
        uint32_t i_out[128];
        for (int i = 0; i < 128; i++) { ids[i] = (uint32_t)i; dls[i] = 100; tfs[i] = 3; sc[i] = (float)(128 - i); }
        size_t reps = 50000;
        uint64_t t0 = now_ns(), c0 = rdtsc_now();
        for (size_t r = 0; r < reps; r++) kr_bitunpack128(buf_a, 9, 128, out_u32);
        uint64_t dt = now_ns() - t0, dc = rdtsc_now() - c0;
        print_row("bitunpack128_w9", 128 * 4, (128.0 * 4.0 * reps) / (double)dt, (double)dc / (128.0 * reps), 0);

        t0 = now_ns(); c0 = rdtsc_now();
        for (size_t r = 0; r < reps; r++) kr_prefix_sum(out_u32, 128, 0);
        dt = now_ns() - t0; dc = rdtsc_now() - c0;
        print_row("prefix_sum_128", 128 * 4, (128.0 * 4.0 * reps) / (double)dt, (double)dc / (128.0 * reps), 0);

        t0 = now_ns(); c0 = rdtsc_now();
        for (size_t r = 0; r < reps; r++) kr_bm25_accumulate(ids, tfs, dls, 128, 2.2f, 0.3f, 0.01f, sc);
        dt = now_ns() - t0; dc = rdtsc_now() - c0;
        print_row("bm25_accumulate_128", 128 * 16, (128.0 * 16.0 * reps) / (double)dt, (double)dc / (128.0 * reps), 0);

        t0 = now_ns(); c0 = rdtsc_now();
        for (size_t r = 0; r < reps; r++) kr_quantize_i8(query_f32, 384, 384, (int8_t *)buf_c);
        dt = now_ns() - t0; dc = rdtsc_now() - c0;
        print_row("quantize_i8_384", 384 * 4, (384.0 * 4.0 * reps) / (double)dt, (double)dc / (384.0 * reps), 0);

        t0 = now_ns(); c0 = rdtsc_now();
        for (size_t r = 0; r < reps; r++) kr_sign_bits(query_f32, 384, 48, buf_c);
        dt = now_ns() - t0; dc = rdtsc_now() - c0;
        print_row("sign_bits_384", 384 * 4, (384.0 * 4.0 * reps) / (double)dt, (double)dc / (384.0 * reps), 0);

        volatile size_t fs = 0;
        t0 = now_ns(); c0 = rdtsc_now();
        for (size_t r = 0; r < reps; r++) fs += kr_topk_threshold_filter(ids, sc, 128, 64.0f, i_out, f_out);
        dt = now_ns() - t0; dc = rdtsc_now() - c0;
        print_row("topk_threshold_filter_128", 128 * 8, (128.0 * 8.0 * reps) / (double)dt, (double)dc / (128.0 * reps), 0);
        (void)fs;
    }

    /* Tensor runtime microbenchmarks (KR-M01) */
    {
        size_t m = 16, n = 384, k = 384;
        float *a_f = (float *)malloc(m * k * sizeof(float));
        float *b_f = (float *)malloc(n * k * sizeof(float));
        float *c_f = (float *)malloc(m * n * sizeof(float));
        int8_t *a_i8 = (int8_t *)malloc(m * k);
        int8_t *b_i8 = (int8_t *)malloc(n * k);
        float *a_sc = (float *)malloc(m * sizeof(float));
        float *b_sc = (float *)malloc(n * sizeof(float));
        for (size_t i = 0; i < m * k; i++) { a_f[i] = 0.1f; a_i8[i] = (int8_t)((i % 120) - 60); }
        for (size_t i = 0; i < n * k; i++) { b_f[i] = 0.1f; b_i8[i] = (int8_t)((i % 120) - 60); }
        for (size_t i = 0; i < m; i++) a_sc[i] = 0.01f;
        for (size_t i = 0; i < n; i++) b_sc[i] = 0.01f;

        size_t treps = 200;
        kr_f32_matmul_nt(a_f, b_f, c_f, m, n, k);
        uint64_t t0 = now_ns(), c0 = rdtsc_now();
        for (size_t r = 0; r < treps; r++) kr_f32_matmul_nt(a_f, b_f, c_f, m, n, k);
        uint64_t dt = now_ns() - t0, dc = rdtsc_now() - c0;
        double fbytes = (double)(m * k + n * k + m * n) * sizeof(float) * (double)treps;
        print_row("f32_matmul_nt_16x384", (m * k + n * k) * sizeof(float), fbytes / (double)dt, (double)dc / ((double)m * n * k * treps), 0);

        kr_i8_matmul_q(a_i8, a_sc, b_i8, b_sc, NULL, c_f, m, n, k);
        t0 = now_ns(); c0 = rdtsc_now();
        for (size_t r = 0; r < treps; r++) kr_i8_matmul_q(a_i8, a_sc, b_i8, b_sc, NULL, c_f, m, n, k);
        dt = now_ns() - t0; dc = rdtsc_now() - c0;
        double ibytes = (double)(m * k + n * k) * (double)treps;
        print_row("i8_matmul_q_16x384", m * k + n * k, ibytes / (double)dt, (double)dc / ((double)m * n * k * treps), 0);

        t0 = now_ns(); c0 = rdtsc_now();
        for (size_t r = 0; r < treps * 10; r++) kr_f32_layernorm(a_f, b_sc, NULL, c_f, m, k, 1e-12f);
        dt = now_ns() - t0; dc = rdtsc_now() - c0;
        print_row("f32_layernorm_16x384", m * k * sizeof(float), (double)(m * k * sizeof(float) * 2 * treps * 10) / (double)dt, (double)dc / ((double)m * k * treps * 10), 0);

        t0 = now_ns(); c0 = rdtsc_now();
        for (size_t r = 0; r < treps * 10; r++) kr_f32_softmax(a_f, c_f, m, k);
        dt = now_ns() - t0; dc = rdtsc_now() - c0;
        print_row("f32_softmax_16x384", m * k * sizeof(float), (double)(m * k * sizeof(float) * 2 * treps * 10) / (double)dt, (double)dc / ((double)m * k * treps * 10), 0);

        t0 = now_ns(); c0 = rdtsc_now();
        for (size_t r = 0; r < treps * 10; r++) kr_f32_gelu(a_f, c_f, m * k);
        dt = now_ns() - t0; dc = rdtsc_now() - c0;
        print_row("f32_gelu_16x384", m * k * sizeof(float), (double)(m * k * sizeof(float) * 2 * treps * 10) / (double)dt, (double)dc / ((double)m * k * treps * 10), 0);

        free(a_f); free(b_f); free(c_f);
        free(a_i8); free(b_i8); free(a_sc); free(b_sc);
    }

    printf("\n  ]\n}\n");
    free(buf_a); free(buf_b); free(buf_c);
    return 0;
}
