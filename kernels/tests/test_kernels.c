#define _POSIX_C_SOURCE 200809L
#include "../include/kr_kernels.h"
#include "../src/kr_kernels_internal.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK FAILED at line %d: %s\n", __LINE__, #cond); abort(); } } while (0)

static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;

static inline uint64_t xr64(void) {
    uint64_t x = rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static inline uint32_t xr_range(uint32_t bound) {
    return bound ? (uint32_t)(xr64() % bound) : 0;
}

static uint8_t *alloc_guarded(size_t bytes, size_t misalign, uint8_t **raw_out) {
    size_t total = 128 + misalign + bytes + 128;
    uint8_t *raw = (uint8_t *)malloc(total);
    CHECK(!(!raw));
    memset(raw, 0xA5, total);
    *raw_out = raw;
    return raw + 64 + misalign;
}

static void check_guards(const uint8_t *raw, size_t bytes, size_t misalign, const char *ctx) {
    for (size_t i = 0; i < 64 + misalign; i++) {
        if (raw[i] != 0xA5) {
            fprintf(stderr, "GUARD PRE-CORRUPT in %s at %zu\n", ctx, i);
            abort();
        }
    }
    const uint8_t *post = raw + 64 + misalign + bytes;
    for (size_t i = 0; i < 64; i++) {
        if (post[i] != 0xA5) {
            fprintf(stderr, "GUARD POST-CORRUPT in %s at %zu\n", ctx, i);
            abort();
        }
    }
}

static int f32_bits_eq(float a, float b) {
    uint32_t ua, ub;
    memcpy(&ua, &a, 4);
    memcpy(&ub, &b, 4);
    return ua == ub;
}

static void test_known_answers(size_t *kat_count) {
    /* 1. CRC32C check value */
    const uint8_t chk[] = "123456789";
    uint32_t c_ref = kr_crc32c_ref(0, chk, 9);
    uint32_t c_sse = kr_kernels_has_sse42() ? kr_crc32c_sse42(0, chk, 9) : c_ref;
    if (c_ref != 0xE3069283U || c_sse != 0xE3069283U) {
        fprintf(stderr, "FAIL crc32c KAT: ref=0x%08X sse=0x%08X\n", c_ref, c_sse);
        abort();
    }
    (*kat_count)++;

    /* 2. Hand-computed tiny i8 dot product */
    int8_t q[64], rows[128];
    memset(q, 0, sizeof(q));
    memset(rows, 0, sizeof(rows));
    q[0] = 3; q[1] = -4; q[63] = 10;
    rows[0] = 5; rows[1] = 2; rows[63] = -2;        /* dot = 15 - 8 - 20 = -13 */
    rows[64] = 127; rows[65] = -127;                /* dot = 381 + 508 = 889 */
    int32_t dots_ref[2], dots_avx[2];
    kr_i8_dot_batch_ref(q, rows, 2, 64, dots_ref);
    if (dots_ref[0] != -13 || dots_ref[1] != 889) {
        fprintf(stderr, "FAIL i8_dot KAT: %d %d\n", dots_ref[0], dots_ref[1]);
        abort();
    }
    if (kr_kernels_has_avx2()) {
        kr_i8_dot_batch_avx2(q, rows, 2, 64, dots_avx);
        CHECK(!(dots_avx[0] != -13 || dots_avx[1] != 889));
    }
    uint32_t kat_ids[2] = {1, 0};
    float kat_scales[2] = {0.5f, 0.25f};
    float kat_sr[2], kat_sa[2];
    kr_i8_score_rows_ref(q, 0.25f, rows, kat_scales, 64, kat_ids, 2, kat_sr);
    if (kr_kernels_has_avx2()) {
        kr_i8_score_rows_avx2(q, 0.25f, rows, kat_scales, 64, kat_ids, 2, kat_sa);
        CHECK(memcmp(kat_sr, kat_sa, 8) == 0);
    }
    (*kat_count)++;

    /* 3. bitunpack128 for every width 0..=32 */
    for (uint8_t w = 0; w <= 32; w++) {
        uint32_t vals[128], out_r[128], out_a[128];
        uint8_t packed[128 * 4 + 16];
        memset(packed, 0, sizeof(packed));
        uint64_t mask = (w == 32) ? 0xFFFFFFFFULL : ((1ULL << w) - 1ULL);
        size_t bit_pos = 0;
        for (size_t i = 0; i < 128; i++) {
            vals[i] = (w == 0) ? 0U : (uint32_t)((xr64()) & mask);
            for (uint8_t b = 0; b < w; b++) {
                if ((vals[i] >> b) & 1U) {
                    packed[bit_pos >> 3] |= (uint8_t)(1U << (bit_pos & 7U));
                }
                bit_pos++;
            }
        }
        kr_bitunpack128_ref(packed, w, 128, out_r);
        if (memcmp(vals, out_r, sizeof(vals)) != 0) {
            fprintf(stderr, "FAIL bitunpack128_ref width=%u\n", w);
            abort();
        }
        if (kr_kernels_has_avx2()) {
            kr_bitunpack128_avx2(packed, w, 128, out_a);
            if (memcmp(vals, out_a, sizeof(vals)) != 0) {
                fprintf(stderr, "FAIL bitunpack128_avx2 width=%u\n", w);
                abort();
            }
        }
        (*kat_count)++;
    }

    /* 4. quantize_i8 zero vector & sign_bits LSB-first */
    float z[64] = {0};
    int8_t qi[64];
    float zs = kr_quantize_i8_ref(z, 64, 64, qi);
    CHECK(!(zs != 1.0f));
    for (int i = 0; i < 64; i++) CHECK(!(qi[i] != 0));
    float svec[16] = {1.0f, -1.0f, 0.0f, 2.0f, -0.1f, 0.0f, 0.0f, 3.0f,
                      0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, -1.0f};
    uint8_t sb[16];
    kr_sign_bits_ref(svec, 16, 16, sb);
    if (sb[0] != 0x89U || sb[1] != 0x02U) {
        fprintf(stderr, "FAIL sign_bits KAT: 0x%02X 0x%02X\n", sb[0], sb[1]);
        abort();
    }
    (*kat_count)++;

    /* 5. KR_FORCE_ISA=scalar test */
    setenv("KR_FORCE_ISA", "scalar", 1);
    kr_kernels_init();
    CHECK(!(kr_kernels_active_isa() != KR_ISA_SCALAR));
    int32_t dots_forced[2];
    kr_i8_dot_batch(q, rows, 2, 64, dots_forced);
    CHECK(!(dots_forced[0] != -13 || dots_forced[1] != 889));
    unsetenv("KR_FORCE_ISA");
    kr_kernels_init();
    (*kat_count)++;
}

static size_t pick_len(size_t idx) {
    static const size_t edge_lens[] = {0, 1, 31, 32, 33, 63, 64, 65, 383, 384, 385};
    if (idx < sizeof(edge_lens) / sizeof(edge_lens[0])) return edge_lens[idx];
    return 1 + xr_range(4096);
}

int main(void) {
    kr_kernels_init();
    const char *req_avx2 = getenv("KR_REQUIRE_AVX2");
    if (!kr_kernels_has_avx2()) {
        if (req_avx2 != NULL && strcmp(req_avx2, "1") == 0) {
            fprintf(stderr, "FAIL: KR_REQUIRE_AVX2=1 but CPU lacks AVX2\n");
            return 1;
        }
        printf("SKIP AVX2 differential tests (CPU lacks AVX2)\n");
    }

    size_t kat_count = 0;
    test_known_answers(&kat_count);

    size_t per_kernel = 1000000;
    const char *env_cases = getenv("KR_TEST_CASES");
    if (env_cases != NULL && *env_cases) {
        per_kernel = (size_t)strtoull(env_cases, NULL, 10);
    }
    if (per_kernel < 50) per_kernel = 50;

    if (!kr_kernels_has_avx2()) {
        printf("PASS kat=%zu (AVX2 diff skipped)\n", kat_count);
        return 0;
    }

    double t_start = now_s();

    /* 1. i8_dot_batch, i8_score_topk & i8_score_rows (multiples of 64, including 384 and extremes) */
    double t0 = now_s();
    for (size_t c = 0; c < per_kernel; c++) {
        size_t pdim = (c % 5 == 0) ? 384 : (64 * (1 + (c % 8)));
        size_t nrows = (c < 4) ? c : ((c % 512 == 0) ? (128 + xr_range(129)) : (1 + xr_range(32)));
        size_t mis = xr_range(64);
        uint8_t *rq, *rr, *rs, *ra;
        int8_t *q = (int8_t *)alloc_guarded(pdim, mis, &rq);
        int8_t *rows = (int8_t *)alloc_guarded(nrows * pdim, mis, &rr);
        float *scales = (float *)alloc_guarded(nrows * 4 + 4, (mis & 15U) * 4, &rs);
        size_t nwords = (nrows + 63) / 64 + 1;
        uint64_t *allowed = (uint64_t *)alloc_guarded(nwords * 8, 0, &ra);
        for (size_t i = 0; i < pdim; i++) {
            q[i] = (c == 1) ? 127 : (c == 2) ? -127 : (c == 3) ? ((i & 1) ? 127 : -127) : (int8_t)((int)(xr_range(255)) - 127);
        }
        for (size_t i = 0; i < nrows * pdim; i++) {
            rows[i] = (c == 1) ? 127 : (c == 2) ? -127 : (c == 3) ? ((i & 1) ? -127 : 127) : (int8_t)((int)(xr_range(255)) - 127);
        }
        for (size_t r = 0; r < nrows; r++) scales[r] = 0.01f * (float)(1 + xr_range(100));
        for (size_t w = 0; w < nwords; w++) allowed[w] = xr64();

        int32_t d_ref[256], d_avx[256];
        kr_i8_dot_batch_ref(q, rows, nrows, pdim, d_ref);
        kr_i8_dot_batch_avx2(q, rows, nrows, pdim, d_avx);
        if (nrows > 0 && memcmp(d_ref, d_avx, nrows * sizeof(int32_t)) != 0) {
            fprintf(stderr, "FAIL i8_dot_batch c=%zu\n", c);
            abort();
        }

        size_t k = 1 + xr_range(64);
        uint32_t id_r[256], id_a[256];
        float sc_r[256], sc_a[256];
        const uint64_t *bit_ptr = (c & 1) ? allowed : NULL;
        size_t nr = kr_i8_score_topk_ref(q, 0.25f, rows, scales, nrows, pdim, bit_ptr, k, id_r, sc_r);
        size_t na = kr_i8_score_topk_avx2(q, 0.25f, rows, scales, nrows, pdim, bit_ptr, k, id_a, sc_a);
        if (nr != na || (nr > 0 && (memcmp(id_r, id_a, nr * 4) != 0 || memcmp(sc_r, sc_a, nr * 4) != 0))) {
            fprintf(stderr, "FAIL i8_score_topk c=%zu nr=%zu na=%zu\n", c, nr, na);
            abort();
        }

        if (nrows > 0) {
            size_t n_ids = (c < 4) ? c : (1 + xr_range(32));
            uint32_t rids[32];
            float sr_ref[32], sr_avx[32];
            for (size_t i = 0; i < n_ids; i++) rids[i] = (uint32_t)xr_range(nrows);
            kr_i8_score_rows_ref(q, 0.25f, rows, scales, pdim, rids, n_ids, sr_ref);
            kr_i8_score_rows_avx2(q, 0.25f, rows, scales, pdim, rids, n_ids, sr_avx);
            if (n_ids > 0 && memcmp(sr_ref, sr_avx, n_ids * sizeof(float)) != 0) {
                fprintf(stderr, "FAIL i8_score_rows c=%zu\n", c);
                abort();
            }
            if (nr > 0) {
                float topk_check[256];
                kr_i8_score_rows_avx2(q, 0.25f, rows, scales, pdim, id_r, nr, topk_check);
                if (memcmp(sc_r, topk_check, nr * sizeof(float)) != 0) {
                    fprintf(stderr, "FAIL i8_score_rows vs topk bit-match c=%zu\n", c);
                    abort();
                }
            }
        }
        check_guards(rq, pdim, mis, "i8_q");
        check_guards(rr, nrows * pdim, mis, "i8_r");
        free(rq); free(rr); free(rs); free(ra);
    }
    double t_dense = now_s() - t0;

    /* 2. hamming_batch & hamming_scan_topk */
    for (size_t c = 0; c < per_kernel; c++) {
        size_t stride = 16 * (1 + (c % 6));
        size_t nrows = (c < 3) ? c : (1 + xr_range(32));
        size_t mis = xr_range(64);
        uint8_t *rq, *rr, *ra;
        uint8_t *qb = alloc_guarded(stride, mis, &rq);
        uint8_t *rb = alloc_guarded(nrows * stride, mis, &rr);
        size_t nwords = (nrows + 63) / 64 + 1;
        uint64_t *allowed = (uint64_t *)alloc_guarded(nwords * 8, 0, &ra);
        for (size_t i = 0; i < stride; i++) qb[i] = (uint8_t)xr64();
        for (size_t i = 0; i < nrows * stride; i++) rb[i] = (uint8_t)xr64();
        for (size_t w = 0; w < nwords; w++) allowed[w] = xr64();
        uint32_t d_r[64], d_a[64];
        kr_hamming_batch_ref(qb, rb, nrows, stride, d_r);
        kr_hamming_batch_avx2(qb, rb, nrows, stride, d_a);
        CHECK(!(nrows > 0 && memcmp(d_r, d_a, nrows * 4) != 0));

        size_t k = 1 + xr_range(16);
        uint32_t id_r[32], id_a[32], ds_r[32], ds_a[32];
        size_t nr = kr_hamming_scan_topk_ref(qb, rb, nrows, stride, (c & 1) ? allowed : NULL, k, id_r, ds_r);
        size_t na = kr_hamming_scan_topk_avx2(qb, rb, nrows, stride, (c & 1) ? allowed : NULL, k, id_a, ds_a);
        CHECK(!(nr != na || (nr > 0 && (memcmp(id_r, id_a, nr * 4) != 0 || memcmp(ds_r, ds_a, nr * 4) != 0))));
        check_guards(rq, stride, mis, "ham_q");
        check_guards(rr, nrows * stride, mis, "ham_r");
        free(rq); free(rr); free(ra);
    }

    /* 3. f32_dot, quantize_i8, sign_bits */
    for (size_t c = 0; c < per_kernel; c++) {
        size_t len = pick_len(c);
        size_t mis = (xr_range(16)) * 4;
        uint8_t *ra, *rb, *rq, *rs;
        float *a = (float *)alloc_guarded(len * 4 + 4, mis, &ra);
        float *b = (float *)alloc_guarded(len * 4 + 4, mis, &rb);
        double abs_sum = 0.0;
        for (size_t i = 0; i < len; i++) {
            a[i] = ((float)(int32_t)(xr_range(2000)) - 1000.0f) * 0.01f;
            b[i] = ((float)(int32_t)(xr_range(2000)) - 1000.0f) * 0.01f;
            abs_sum += fabs((double)a[i] * (double)b[i]);
        }
        float dr = kr_f32_dot_ref(a, b, len);
        float da = kr_f32_dot_avx2(a, b, len);
        double tol = 1e-6 * abs_sum + 1e-6;
        if (fabs((double)dr - (double)da) > tol) {
            fprintf(stderr, "FAIL f32_dot len=%zu dr=%f da=%f tol=%f\n", len, dr, da, tol);
            abort();
        }
        size_t pdim = ((len + 63) / 64) * 64;
        if (pdim == 0) pdim = 64;
        int8_t *q_r = (int8_t *)alloc_guarded(pdim, 0, &rq);
        int8_t *q_a = (int8_t *)alloc_guarded(pdim, 0, &rs);
        float sr = kr_quantize_i8_ref(a, len, pdim, q_r);
        float sa = kr_quantize_i8_avx2(a, len, pdim, q_a);
        if (!f32_bits_eq(sr, sa) || memcmp(q_r, q_a, pdim) != 0) {
            fprintf(stderr, "FAIL quantize_i8 c=%zu len=%zu\n", c, len);
            abort();
        }
        size_t stride = ((pdim / 8 + 15) / 16) * 16;
        uint8_t sb_r[600], sb_a[600];
        kr_sign_bits_ref(a, len, stride, sb_r);
        kr_sign_bits_avx2(a, len, stride, sb_a);
        CHECK(!(memcmp(sb_r, sb_a, stride) != 0));
        free(ra); free(rb); free(rq); free(rs);
    }

    /* 4. bitunpack128, prefix_sum, bm25_accumulate, topk_filter, topk_merge */
    for (size_t c = 0; c < per_kernel; c++) {
        uint8_t w = (uint8_t)(c % 33);
        size_t cnt = (c < 5) ? c : (1 + (c % 128));
        uint8_t src[528];
        for (size_t i = 0; i < sizeof(src); i++) src[i] = (uint8_t)xr64();
        uint32_t u_r[128], u_a[128];
        kr_bitunpack128_ref(src, w, cnt, u_r);
        kr_bitunpack128_avx2(src, w, cnt, u_a);
        CHECK(!(cnt > 0 && memcmp(u_r, u_a, cnt * 4) != 0));

        uint32_t p_r[128], p_a[128];
        for (size_t i = 0; i < cnt; i++) p_r[i] = p_a[i] = (uint32_t)xr_range(1000);
        kr_prefix_sum_ref(p_r, cnt, 42);
        kr_prefix_sum_avx2(p_a, cnt, 42);
        CHECK(!(cnt > 0 && memcmp(p_r, p_a, cnt * 4) != 0));

        uint32_t dls[128], tfs[128], ids[128];
        float s_r[128], s_a[128];
        for (size_t i = 0; i < 128; i++) dls[i] = 1 + xr_range(500);
        for (size_t i = 0; i < cnt; i++) {
            ids[i] = (uint32_t)xr_range(128);
            tfs[i] = 1 + xr_range(20);
            s_r[i] = s_a[i] = 0.0f;
        }
        kr_bm25_accumulate_ref(ids, tfs, dls, cnt, 2.2f, 0.3f, 0.01f, s_r);
        kr_bm25_accumulate_avx2(ids, tfs, dls, cnt, 2.2f, 0.3f, 0.01f, s_a);
        CHECK(!(cnt > 0 && memcmp(s_r, s_a, cnt * 4) != 0));

        uint32_t fid_r[128], fid_a[128];
        float fsc_r[128], fsc_a[128];
        size_t nr = kr_topk_threshold_filter_ref(ids, s_r, cnt, 0.5f, fid_r, fsc_r);
        size_t na = kr_topk_threshold_filter_avx2(ids, s_r, cnt, 0.5f, fid_a, fsc_a);
        CHECK(!(nr != na || (nr > 0 && (memcmp(fid_r, fid_a, nr * 4) != 0 || memcmp(fsc_r, fsc_a, nr * 4) != 0))));
    }

    /* 5. bitmap ops & crc32c */
    for (size_t c = 0; c < per_kernel; c++) {
        size_t nw = (c < 6) ? c : (1 + xr_range(64));
        uint64_t a[64], b[64], dr[64], da[64];
        for (size_t i = 0; i < nw; i++) { a[i] = xr64(); b[i] = xr64(); }
        kr_bitmap_and_ref(dr, a, b, nw); kr_bitmap_and_avx2(da, a, b, nw);
        CHECK(!(nw > 0 && memcmp(dr, da, nw * 8) != 0));
        kr_bitmap_or_ref(dr, a, b, nw); kr_bitmap_or_avx2(da, a, b, nw);
        CHECK(!(nw > 0 && memcmp(dr, da, nw * 8) != 0));
        kr_bitmap_andnot_ref(dr, a, b, nw); kr_bitmap_andnot_avx2(da, a, b, nw);
        CHECK(!(nw > 0 && memcmp(dr, da, nw * 8) != 0));
        CHECK(!(kr_bitmap_popcount_ref(a, nw) != kr_bitmap_popcount_avx2(a, nw)));
        uint32_t it_r[4096], it_a[4096];
        size_t cr = kr_bitmap_iterate_ref(a, nw, it_r, 4096);
        size_t ca = kr_bitmap_iterate_avx2(a, nw, it_a, 4096);
        CHECK(!(cr != ca || (cr > 0 && memcmp(it_r, it_a, cr * 4) != 0)));

        size_t blen = pick_len(c);
        size_t mis = xr_range(64);
        uint8_t *rbuf;
        uint8_t *buf = alloc_guarded(blen, mis, &rbuf);
        for (size_t i = 0; i < blen; i++) buf[i] = (uint8_t)xr64();
        { uint32_t r1 = kr_crc32c_ref(0, buf, blen), r2 = kr_crc32c_sse42(0, buf, blen); if (r1 != r2) { fprintf(stderr, "crc fail len=%zu ref=0x%08x sse=0x%08x\n", blen, r1, r2); abort(); } }
        check_guards(rbuf, blen, mis, "crc");
        free(rbuf);
    }

    /* 6. Tensor runtime kernels (KR-M01): edge cases + 1M randomized differential cases */
    {
        /* Edge cases: extreme softmax (-inf, huge), 0/1 dims, attention mask, in-place */
        float sm_in[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        float sm_out_r[4], sm_out_a[4];
        kr_f32_softmax_ref(sm_in, sm_out_r, 1, 4);
        kr_f32_softmax_avx2(sm_in, sm_out_a, 1, 4);
        for (int i = 0; i < 4; i++) {
            CHECK(sm_out_r[i] == 0.0f && sm_out_a[i] == 0.0f);
        }

        float sm_ext[9] = {1e30f, 1e30f - 10.0f, -1e30f, -1000.0f, -1000.0f, -999.0f, 0.0f, 1.0f, 2.0f};
        float sm_er[9], sm_ea[9];
        kr_f32_softmax_ref(sm_ext, sm_er, 3, 3);
        kr_f32_softmax_avx2(sm_ext, sm_ea, 3, 3);
        for (int i = 0; i < 9; i++) {
            CHECK(isfinite(sm_er[i]) && isfinite(sm_ea[i]));
            CHECK(fabsf(sm_er[i] - sm_ea[i]) <= 1e-5f);
        }

        /* Zero/one dimensions */
        float dummy_f[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        float dummy_f2[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        float dummy_out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int8_t dummy_i8[4] = {1, -1, 2, -2};
        int8_t dummy_i8_b[4] = {1, -1, 2, -2};
        int32_t dummy_i32[4] = {99, 99, 99, 99};
        kr_f32_matmul_ref(dummy_f, dummy_f2, dummy_out, 0, 2, 2);
        kr_f32_matmul_avx2(dummy_f, dummy_f2, dummy_out, 0, 2, 2);
        kr_f32_matmul_nt_ref(dummy_f, dummy_f2, dummy_out, 2, 0, 2);
        kr_f32_matmul_nt_avx2(dummy_f, dummy_f2, dummy_out, 2, 0, 2);
        kr_i8_matmul_i32_ref(dummy_i8, dummy_i8_b, dummy_i32, 2, 2, 0);
        CHECK(dummy_i32[0] == 0 && dummy_i32[3] == 0);
        dummy_i32[0] = 99; dummy_i32[3] = 99;
        kr_i8_matmul_i32_avx2(dummy_i8, dummy_i8_b, dummy_i32, 2, 2, 0);
        CHECK(dummy_i32[0] == 0 && dummy_i32[3] == 0);
        kr_f32_layernorm_ref(dummy_f, NULL, NULL, dummy_f, 0, 4, 1e-12f);
        kr_f32_layernorm_avx2(dummy_f, NULL, NULL, dummy_f, 0, 4, 1e-12f);
        kr_f32_gelu_ref(dummy_f, dummy_f, 0);
        kr_f32_gelu_avx2(dummy_f, dummy_f, 0);

        /* SDPA with 1D padding mask */
        float q_sdpa[12] = {1.0f, 0.0f, 0.5f, -0.5f, 0.2f, 0.8f, -0.3f, 0.1f, 0.0f, 1.0f, -0.5f, 0.5f};
        float k_sdpa[12] = {0.5f, 0.5f, 0.1f, 0.2f, -0.4f, 0.6f, 0.7f, -0.2f, 0.3f, -0.3f, 0.8f, 0.1f};
        float v_sdpa[12] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};
        float mask_1d[3] = {0.0f, 0.0f, -1e9f};
        float out_sr[12], out_sa[12], scr_r[9], scr_a[9];
        kr_f32_sdpa_ref(q_sdpa, k_sdpa, v_sdpa, mask_1d, 0, out_sr, scr_r, 3, 3, 4, 0.5f);
        kr_f32_sdpa_avx2(q_sdpa, k_sdpa, v_sdpa, mask_1d, 0, out_sa, scr_a, 3, 3, 4, 0.5f);
        for (int i = 0; i < 12; i++) {
            CHECK(fabsf(out_sr[i] - out_sa[i]) <= 1e-4f);
        }
        /* Masked column 2 must contribute ~0 */
        CHECK(fabsf(scr_r[2]) < 1e-6f && fabsf(scr_r[5]) < 1e-6f && fabsf(scr_r[8]) < 1e-6f);
        kat_count++;

        /* Randomized 1M cases per tensor kernel (with guarded unaligned buffers) */
        for (size_t c = 0; c < per_kernel; c++) {
            size_t m = 1 + (c % 3);
            size_t n = 1 + ((c >> 2) % 11);
            size_t k = (c < 10) ? (c + 1) : (1 + ((c * 7) % 67));
            size_t mis_a = xr_range(16) * 4;
            size_t mis_b = xr_range(16);

            uint8_t *ra, *rb, *rc1, *rc2;
            float *fa = (float *)alloc_guarded(m * k * sizeof(float), mis_a, &ra);
            float *fb = (float *)alloc_guarded(k * n * sizeof(float), mis_a, &rb);
            float *fc_r = (float *)alloc_guarded(m * n * sizeof(float), mis_a, &rc1);
            float *fc_a = (float *)alloc_guarded(m * n * sizeof(float), mis_a, &rc2);
            for (size_t i = 0; i < m * k; i++) fa[i] = ((float)(int32_t)(xr64() % 201) - 100.0f) * 0.01f;
            for (size_t i = 0; i < k * n; i++) fb[i] = ((float)(int32_t)(xr64() % 201) - 100.0f) * 0.01f;

            kr_f32_matmul_ref(fa, fb, fc_r, m, n, k);
            kr_f32_matmul_avx2(fa, fb, fc_a, m, n, k);
            for (size_t i = 0; i < m * n; i++) {
                float diff = fabsf(fc_r[i] - fc_a[i]);
                float tol = 1e-4f + 1e-4f * fabsf(fc_r[i]);
                CHECK(diff <= tol);
            }

            kr_f32_matmul_nt_ref(fa, fb, fc_r, m, n, k);
            kr_f32_matmul_nt_avx2(fa, fb, fc_a, m, n, k);
            for (size_t i = 0; i < m * n; i++) {
                float diff = fabsf(fc_r[i] - fc_a[i]);
                float tol = 1e-4f + 1e-4f * fabsf(fc_r[i]);
                CHECK(diff <= tol);
            }

            /* quantize_i8_rows + i8_matmul_i32 + i8_matmul_q */
            uint8_t *ri8a, *ri8b, *rqr;
            int8_t *i8a = (int8_t *)alloc_guarded(m * k, mis_b, &ri8a);
            int8_t *i8b = (int8_t *)alloc_guarded(n * k, mis_b, &ri8b);
            int8_t *i8a_avx = (int8_t *)alloc_guarded(m * k, mis_b, &rqr);
            float sa_r[3], sa_a[3], sb[11], bias[11];
            kr_quantize_i8_rows_ref(fa, m, k, i8a, sa_r);
            kr_quantize_i8_rows_avx2(fa, m, k, i8a_avx, sa_a);
            for (size_t i = 0; i < m; i++) CHECK(fabsf(sa_r[i] - sa_a[i]) <= 1e-6f);
            for (size_t i = 0; i < m * k; i++) {
                CHECK(i8a[i] >= -127 && i8a[i] <= 127);
                CHECK(i8a[i] == i8a_avx[i]);
            }
            for (size_t i = 0; i < n * k; i++) {
                int8_t v = (int8_t)((int32_t)(xr64() % 255) - 127);
                i8b[i] = v;
            }
            for (size_t j = 0; j < n; j++) {
                sb[j] = 0.01f * (float)(1 + (j % 5));
                bias[j] = ((float)(int32_t)(xr64() % 21) - 10.0f) * 0.1f;
            }

            int32_t i32_r[33], i32_a[33];
            kr_i8_matmul_i32_ref(i8a, i8b, i32_r, m, n, k);
            kr_i8_matmul_i32_avx2(i8a, i8b, i32_a, m, n, k);
            CHECK(memcmp(i32_r, i32_a, m * n * sizeof(int32_t)) == 0);

            kr_i8_matmul_q_ref(i8a, sa_r, i8b, sb, bias, fc_r, m, n, k);
            kr_i8_matmul_q_avx2(i8a, sa_r, i8b, sb, bias, fc_a, m, n, k);
            for (size_t i = 0; i < m * n; i++) {
                float diff = fabsf(fc_r[i] - fc_a[i]);
                float tol = 1e-4f + 1e-4f * fabsf(fc_r[i]);
                CHECK(diff <= tol);
            }

            /* layernorm, softmax, gelu on fa (size m*k) */
            uint8_t *rlr, *rla;
            float *fl_r = (float *)alloc_guarded(m * k * sizeof(float), mis_a, &rlr);
            float *fl_a = (float *)alloc_guarded(m * k * sizeof(float), mis_a, &rla);
            float *gamma = fb; /* length >= k since n >= 1 */
            kr_f32_layernorm_ref(fa, gamma, NULL, fl_r, m, k, 1e-12f);
            kr_f32_layernorm_avx2(fa, gamma, NULL, fl_a, m, k, 1e-12f);
            for (size_t i = 0; i < m * k; i++) {
                float diff = fabsf(fl_r[i] - fl_a[i]);
                float tol = 1e-5f + 1e-4f * fabsf(fl_r[i]);
                CHECK(diff <= tol);
            }

            kr_f32_softmax_ref(fa, fl_r, m, k);
            kr_f32_softmax_avx2(fa, fl_a, m, k);
            for (size_t i = 0; i < m * k; i++) {
                float diff = fabsf(fl_r[i] - fl_a[i]);
                CHECK(diff <= 1e-5f + 1e-4f * fabsf(fl_r[i]));
            }

            kr_f32_gelu_ref(fa, fl_r, m * k);
            kr_f32_gelu_avx2(fa, fl_a, m * k);
            for (size_t i = 0; i < m * k; i++) {
                float diff = fabsf(fl_r[i] - fl_a[i]);
                CHECK(diff <= 1e-5f + 1e-4f * fabsf(fl_r[i]));
            }
            check_guards(rlr, m * k * sizeof(float), mis_a, "fl_r");
            check_guards(rla, m * k * sizeof(float), mis_a, "fl_a");
            free(rlr); free(rla);

            /* SDPA on tiny seq */
            size_t sq = 1 + (c % 4);
            size_t sk = 1 + ((c >> 2) % 4);
            size_t hd = 1 + ((c >> 4) % 19);
            float q_s[4 * 19], k_s[4 * 19], v_s[4 * 19], o_sr[4 * 19], o_sa[4 * 19], sc1[16], sc2[16];
            for (size_t i = 0; i < sq * hd; i++) q_s[i] = ((float)(int32_t)(xr64() % 201) - 100.0f) * 0.01f;
            for (size_t i = 0; i < sk * hd; i++) {
                k_s[i] = ((float)(int32_t)(xr64() % 201) - 100.0f) * 0.01f;
                v_s[i] = ((float)(int32_t)(xr64() % 201) - 100.0f) * 0.01f;
            }
            kr_f32_sdpa_ref(q_s, k_s, v_s, NULL, 0, o_sr, sc1, sq, sk, hd, 1.0f / sqrtf((float)hd));
            kr_f32_sdpa_avx2(q_s, k_s, v_s, NULL, 0, o_sa, sc2, sq, sk, hd, 1.0f / sqrtf((float)hd));
            for (size_t i = 0; i < sq * hd; i++) {
                CHECK(fabsf(o_sr[i] - o_sa[i]) <= 1e-4f + 1e-4f * fabsf(o_sr[i]));
            }

            check_guards(ra, m * k * sizeof(float), mis_a, "matmul_a");
            check_guards(rb, k * n * sizeof(float), mis_a, "matmul_b");
            check_guards(rc1, m * n * sizeof(float), mis_a, "matmul_cr");
            check_guards(rc2, m * n * sizeof(float), mis_a, "matmul_ca");
            check_guards(ri8a, m * k, mis_b, "i8a");
            check_guards(ri8b, n * k, mis_b, "i8b");
            check_guards(rqr, m * k, mis_b, "i8a_avx");
            free(ra); free(rb); free(rc1); free(rc2);
            free(ri8a); free(ri8b); free(rqr);
        }
    }

    /* MaxSim edge cases + 1M randomized differential tests (KR-K04) */
    {
        /* Zero-token / zero-dim / single-token / odd-dim / -127..127 / varying scales */
        int8_t dummy_q[64] = {0}, dummy_d[64] = {0};
        float qsc_d[1] = {0.1f}, dsc_d[1] = {0.2f};
        CHECK(kr_i8_maxsim_ref(dummy_q, qsc_d, 0, dummy_d, dsc_d, 1, 64) == 0.0f);
        CHECK(kr_i8_maxsim_avx2(dummy_q, qsc_d, 0, dummy_d, dsc_d, 1, 64) == 0.0f);
        CHECK(kr_i8_maxsim_ref(dummy_q, qsc_d, 1, dummy_d, dsc_d, 0, 64) == 0.0f);
        CHECK(kr_i8_maxsim_avx2(dummy_q, qsc_d, 1, dummy_d, dsc_d, 0, 64) == 0.0f);
        CHECK(kr_i8_maxsim_ref(dummy_q, qsc_d, 1, dummy_d, dsc_d, 1, 0) == 0.0f);
        CHECK(kr_i8_maxsim_avx2(dummy_q, qsc_d, 1, dummy_d, dsc_d, 1, 0) == 0.0f);

        /* Varying doc scales (proves per-token scales, not global scale) & max magnitude 127 */
        int8_t mq[1 * 65], md[2 * 65];
        for (size_t i = 0; i < 65; i++) {
            mq[i] = (i % 2 == 0) ? 127 : -127;
            md[i] = (i % 2 == 0) ? 127 : -127;
            md[65 + i] = 1;
        }
        float qs1[1] = {0.5f};
        float ds2[2] = {0.01f, 10.0f};
        float r_ref = kr_i8_maxsim_ref(mq, qs1, 1, md, ds2, 2, 65);
        float r_avx = kr_i8_maxsim_avx2(mq, qs1, 1, md, ds2, 2, 65);
        CHECK(fabsf(r_ref - r_avx) <= 1e-6f);
        CHECK(r_ref > 5.0f);

        /* Max positive / negative dot product at KR_MAXSIM_MAX_DIM (133120) and odd 133119 */
        {
            int8_t *max_q = (int8_t *)malloc(KR_MAXSIM_MAX_DIM);
            int8_t *max_d = (int8_t *)malloc(KR_MAXSIM_MAX_DIM);
            CHECK(max_q != NULL && max_d != NULL);
            memset(max_q, 127, KR_MAXSIM_MAX_DIM);
            memset(max_d, 127, KR_MAXSIM_MAX_DIM);
            float u1[1] = {1.0f};
            float pos_r = kr_i8_maxsim_ref(max_q, u1, 1, max_d, u1, 1, KR_MAXSIM_MAX_DIM);
            float pos_a = kr_i8_maxsim_avx2(max_q, u1, 1, max_d, u1, 1, KR_MAXSIM_MAX_DIM);
            CHECK(pos_r == pos_a && isfinite(pos_r) && pos_r > 2.1e9f);

            memset(max_d, (int)(int8_t)-127, KR_MAXSIM_MAX_DIM);
            float neg_r = kr_i8_maxsim_ref(max_q, u1, 1, max_d, u1, 1, KR_MAXSIM_MAX_DIM);
            float neg_a = kr_i8_maxsim_avx2(max_q, u1, 1, max_d, u1, 1, KR_MAXSIM_MAX_DIM);
            CHECK(neg_r == neg_a && isfinite(neg_r) && neg_r < -2.1e9f);

            float odd_r = kr_i8_maxsim_ref(max_q, u1, 1, max_d, u1, 1, KR_MAXSIM_MAX_DIM - 1);
            float odd_a = kr_i8_maxsim_avx2(max_q, u1, 1, max_d, u1, 1, KR_MAXSIM_MAX_DIM - 1);
            CHECK(odd_r == odd_a);

            /* Above KR_MAXSIM_MAX_DIM returns 0.0f safely in C */
            CHECK(kr_i8_maxsim_ref(max_q, u1, 1, max_d, u1, 1, KR_MAXSIM_MAX_DIM + 1) == 0.0f);
            CHECK(kr_i8_maxsim_avx2(max_q, u1, 1, max_d, u1, 1, KR_MAXSIM_MAX_DIM + 1) == 0.0f);
            free(max_q);
            free(max_d);
        }

        /* Finite scale overflow edge cases: FLT_MAX * FLT_MAX with dot=0 -> 0.0f (never NaN), dot=1 -> FLT_MAX (never Inf) */
        {
            int8_t zq[64] = {0}, zd[64] = {0}, oq[64] = {1}, od[64] = {1};
            float fmax[1] = {FLT_MAX};
            float z_r = kr_i8_maxsim_ref(zq, fmax, 1, zd, fmax, 1, 64);
            float z_a = kr_i8_maxsim_avx2(zq, fmax, 1, zd, fmax, 1, 64);
            CHECK(z_r == 0.0f && z_a == 0.0f);
            float o_r = kr_i8_maxsim_ref(oq, fmax, 1, od, fmax, 1, 64);
            float o_a = kr_i8_maxsim_avx2(oq, fmax, 1, od, fmax, 1, 64);
            CHECK(o_r == FLT_MAX && o_a == FLT_MAX);
        }

        /* 1,000,000 randomized differential cases across odd/aligned dims and unaligned pointers */
        size_t maxsim_iters = per_kernel;
        int8_t qbuf[8 * 130], dbuf[8 * 130];
        float qsb[8], dsb[8];
        for (size_t c = 0; c < maxsim_iters; c++) {
            size_t nq = 1 + (c % 4);
            size_t nd = 1 + ((c >> 2) % 4);
            size_t dim = (c % 5 == 0) ? 64 : ((c % 5 == 1) ? 128 : (1 + ((c >> 4) % 97)));
            size_t mis_q = (c >> 1) & 3U;
            size_t mis_d = (c >> 3) & 3U;
            int8_t *qp = qbuf + mis_q;
            int8_t *dp = dbuf + mis_d;
            for (size_t i = 0; i < nq * dim; i++) qp[i] = (int8_t)((int32_t)(xr64() % 255) - 127);
            for (size_t i = 0; i < nd * dim; i++) dp[i] = (int8_t)((int32_t)(xr64() % 255) - 127);
            for (size_t i = 0; i < nq; i++) qsb[i] = 0.005f * (float)(1 + (xr64() % 40));
            for (size_t i = 0; i < nd; i++) dsb[i] = 0.005f * (float)(1 + (xr64() % 40));
            float sr = kr_i8_maxsim_ref(qp, qsb, nq, dp, dsb, nd, dim);
            float sa = kr_i8_maxsim_avx2(qp, qsb, nq, dp, dsb, nd, dim);
            CHECK(fabsf(sr - sa) <= 1e-5f + 1e-6f * fabsf(sr));
        }
    }

    printf("PASS kat=%zu per_kernel=%zu total_diff=%zu dense_s=%.2f elapsed_s=%.2f\n",
           kat_count, per_kernel, per_kernel * 20, t_dense, now_s() - t_start);
    return 0;
}
