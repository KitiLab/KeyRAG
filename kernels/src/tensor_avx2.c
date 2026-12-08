#include "kr_kernels_internal.h"
#include <immintrin.h>
#include <math.h>
#include <string.h>

static inline float hsum_ps_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    s = _mm_add_ss(s, shuf);
    return _mm_cvtss_f32(s);
}

static inline int32_t hsum_epi32_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

/* Fast AVX2 exp(x) using range reduction x = k*ln(2) + r, degree-5 polynomial. */
static inline __m256 exp256_ps(__m256 x) {
    const __m256 exp_hi = _mm256_set1_ps(88.3762626647949f);
    const __m256 exp_lo = _mm256_set1_ps(-88.3762626647949f);
    const __m256 log2ef = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 one = _mm256_set1_ps(1.0f);

    const __m256 p0 = _mm256_set1_ps(1.9875691500e-4f);
    const __m256 p1 = _mm256_set1_ps(1.3981999507e-3f);
    const __m256 p2 = _mm256_set1_ps(8.3334519073e-3f);
    const __m256 p3 = _mm256_set1_ps(4.1665795894e-2f);
    const __m256 p4 = _mm256_set1_ps(1.6666665459e-1f);
    const __m256 p5 = _mm256_set1_ps(5.0000001201e-1f);

    __m256 underflow = _mm256_cmp_ps(x, exp_lo, _CMP_LT_OQ);
    x = _mm256_min_ps(x, exp_hi);
    x = _mm256_max_ps(x, exp_lo);

    __m256 fx = _mm256_fmadd_ps(x, log2ef, half);
    fx = _mm256_floor_ps(fx);

    __m256 tmp = _mm256_mul_ps(fx, ln2_hi);
    __m256 z = _mm256_mul_ps(fx, ln2_lo);
    x = _mm256_sub_ps(x, tmp);
    x = _mm256_sub_ps(x, z);

    __m256 z2 = _mm256_mul_ps(x, x);
    __m256 y = _mm256_fmadd_ps(p0, x, p1);
    y = _mm256_fmadd_ps(y, x, p2);
    y = _mm256_fmadd_ps(y, x, p3);
    y = _mm256_fmadd_ps(y, x, p4);
    y = _mm256_fmadd_ps(y, x, p5);
    y = _mm256_fmadd_ps(y, z2, x);
    y = _mm256_add_ps(y, one);

    __m256i emm0 = _mm256_cvttps_epi32(fx);
    emm0 = _mm256_add_epi32(emm0, _mm256_set1_epi32(0x7f));
    emm0 = _mm256_slli_epi32(emm0, 23);
    __m256 pow2n = _mm256_castsi256_ps(emm0);
    __m256 res = _mm256_mul_ps(y, pow2n);
    return _mm256_andnot_ps(underflow, res);
}

void kr_f32_matmul_avx2(
    const float * restrict a,
    const float * restrict b,
    float * restrict c,
    size_t m,
    size_t n,
    size_t k
) {
    if (m == 0 || n == 0) return;
    if (k == 0) {
        memset(c, 0, m * n * sizeof(float));
        return;
    }
    for (size_t i = 0; i < m; i++) {
        const float *ai = a + i * k;
        float *ci = c + i * n;
        memset(ci, 0, n * sizeof(float));
        for (size_t p = 0; p < k; p++) {
            __m256 va = _mm256_set1_ps(ai[p]);
            float sa = ai[p];
            const float *bp = b + p * n;
            size_t j = 0;
            for (; j + 8 <= n; j += 8) {
                __m256 vc = _mm256_loadu_ps(ci + j);
                __m256 vb = _mm256_loadu_ps(bp + j);
                vc = _mm256_fmadd_ps(va, vb, vc);
                _mm256_storeu_ps(ci + j, vc);
            }
            for (; j < n; j++) {
                ci[j] += sa * bp[j];
            }
        }
    }
}

void kr_f32_matmul_nt_avx2(
    const float * restrict a,
    const float * restrict b_t,
    float * restrict c,
    size_t m,
    size_t n,
    size_t k
) {
    if (m == 0 || n == 0) return;
    if (k == 0) {
        memset(c, 0, m * n * sizeof(float));
        return;
    }
    for (size_t i = 0; i < m; i++) {
        const float *ai = a + i * k;
        float *ci = c + i * n;
        for (size_t j = 0; j < n; j++) {
            const float *bj = b_t + j * k;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            size_t p = 0;
            for (; p + 16 <= k; p += 16) {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ai + p), _mm256_loadu_ps(bj + p), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(ai + p + 8), _mm256_loadu_ps(bj + p + 8), acc1);
            }
            for (; p + 8 <= k; p += 8) {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ai + p), _mm256_loadu_ps(bj + p), acc0);
            }
            float sum = hsum_ps_avx2(_mm256_add_ps(acc0, acc1));
            for (; p < k; p++) {
                sum += ai[p] * bj[p];
            }
            ci[j] = sum;
        }
    }
}

static inline int32_t i8_dot_any_avx2(const int8_t * restrict a, const int8_t * restrict b, size_t k) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    size_t p = 0;
    for (; p + 64 <= k; p += 64) {
        __m256i a0 = _mm256_loadu_si256((const __m256i *)(const void *)(a + p));
        __m256i b0 = _mm256_loadu_si256((const __m256i *)(const void *)(b + p));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(a0, a0), _mm256_sign_epi8(b0, a0)), ones));

        __m256i a1 = _mm256_loadu_si256((const __m256i *)(const void *)(a + p + 32));
        __m256i b1 = _mm256_loadu_si256((const __m256i *)(const void *)(b + p + 32));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(a1, a1), _mm256_sign_epi8(b1, a1)), ones));
    }
    for (; p + 32 <= k; p += 32) {
        __m256i a0 = _mm256_loadu_si256((const __m256i *)(const void *)(a + p));
        __m256i b0 = _mm256_loadu_si256((const __m256i *)(const void *)(b + p));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(a0, a0), _mm256_sign_epi8(b0, a0)), ones));
    }
    int32_t sum = hsum_epi32_avx2(_mm256_add_epi32(acc0, acc1));
    for (; p < k; p++) {
        sum += (int32_t)a[p] * (int32_t)b[p];
    }
    return sum;
}

void kr_i8_matmul_i32_avx2(
    const int8_t * restrict a,
    const int8_t * restrict b_t,
    int32_t * restrict c,
    size_t m,
    size_t n,
    size_t k
) {
    if (m == 0 || n == 0) return;
    if (k == 0) {
        memset(c, 0, m * n * sizeof(int32_t));
        return;
    }
    for (size_t i = 0; i < m; i++) {
        const int8_t *ai = a + i * k;
        int32_t *ci = c + i * n;
        for (size_t j = 0; j < n; j++) {
            if (j + 4 < n) {
                _mm_prefetch((const char *)(b_t + (j + 4) * k), _MM_HINT_T0);
            }
            ci[j] = i8_dot_any_avx2(ai, b_t + j * k, k);
        }
    }
}

void kr_i8_matmul_q_avx2(
    const int8_t * restrict a,
    const float * restrict a_scales,
    const int8_t * restrict b_t,
    const float * restrict b_scales,
    const float * restrict bias,
    float * restrict c,
    size_t m,
    size_t n,
    size_t k
) {
    if (m == 0 || n == 0) return;
    for (size_t i = 0; i < m; i++) {
        const int8_t *ai = a + i * k;
        float as = a_scales[i];
        float *ci = c + i * n;
        for (size_t j = 0; j < n; j++) {
            if (j + 4 < n) {
                _mm_prefetch((const char *)(b_t + (j + 4) * k), _MM_HINT_T0);
            }
            int32_t acc = (k > 0) ? i8_dot_any_avx2(ai, b_t + j * k, k) : 0;
            float val = (float)acc * (as * b_scales[j]);
            if (bias != NULL) {
                val += bias[j];
            }
            ci[j] = val;
        }
    }
}

void kr_quantize_i8_rows_avx2(
    const float * restrict src,
    size_t rows,
    size_t dim,
    int8_t * restrict dst,
    float * restrict out_scales
) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 clamp_hi = _mm256_set1_ps(127.0f);
    const __m256 clamp_lo = _mm256_set1_ps(-127.0f);
    for (size_t r = 0; r < rows; r++) {
        const float *s = src + r * dim;
        int8_t *d = dst + r * dim;
        __m256 vmax = _mm256_setzero_ps();
        size_t j = 0;
        for (; j + 8 <= dim; j += 8) {
            __m256 v = _mm256_loadu_ps(s + j);
            vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, v));
        }
        __m128 v128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        v128 = _mm_max_ps(v128, _mm_shuffle_ps(v128, v128, 0x4E));
        v128 = _mm_max_ps(v128, _mm_shuffle_ps(v128, v128, 0xB1));
        float max_abs = _mm_cvtss_f32(v128);
        for (; j < dim; j++) {
            float av = fabsf(s[j]);
            if (av > max_abs) max_abs = av;
        }
        if (max_abs == 0.0f || !isfinite(max_abs)) {
            out_scales[r] = 1.0f;
            if (dim > 0) memset(d, 0, dim);
            continue;
        }
        float scale = max_abs / 127.0f;
        float inv = 1.0f / scale;
        __m256 vinv = _mm256_set1_ps(inv);
        j = 0;
        for (; j + 8 <= dim; j += 8) {
            __m256 v = _mm256_mul_ps(_mm256_loadu_ps(s + j), vinv);
            v = _mm256_round_ps(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            v = _mm256_min_ps(_mm256_max_ps(v, clamp_lo), clamp_hi);
            __m256i vi = _mm256_cvtps_epi32(v);
            int32_t tmp[8];
            _mm256_storeu_si256((__m256i *)(void *)tmp, vi);
            for (int t = 0; t < 8; t++) {
                d[j + (size_t)t] = (int8_t)tmp[t];
            }
        }
        for (; j < dim; j++) {
            float scaled = roundf(s[j] * inv);
            if (scaled > 127.0f) scaled = 127.0f;
            if (scaled < -127.0f) scaled = -127.0f;
            d[j] = (int8_t)scaled;
        }
        out_scales[r] = scale;
    }
}

void kr_f32_layernorm_avx2(
    const float * restrict x,
    const float * restrict gamma,
    const float * restrict beta,
    float * restrict out,
    size_t rows,
    size_t dim,
    float eps
) {
    if (rows == 0 || dim == 0) return;
    float inv_dim = 1.0f / (float)dim;
    for (size_t r = 0; r < rows; r++) {
        const float *xr = x + r * dim;
        float *orow = out + r * dim;
        __m256 vsum = _mm256_setzero_ps();
        size_t j = 0;
        for (; j + 8 <= dim; j += 8) {
            vsum = _mm256_add_ps(vsum, _mm256_loadu_ps(xr + j));
        }
        float sum = hsum_ps_avx2(vsum);
        for (; j < dim; j++) {
            sum += xr[j];
        }
        float mean = sum * inv_dim;
        __m256 vmean = _mm256_set1_ps(mean);
        __m256 vvar = _mm256_setzero_ps();
        j = 0;
        for (; j + 8 <= dim; j += 8) {
            __m256 d = _mm256_sub_ps(_mm256_loadu_ps(xr + j), vmean);
            vvar = _mm256_fmadd_ps(d, d, vvar);
        }
        float var_sum = hsum_ps_avx2(vvar);
        for (; j < dim; j++) {
            float d = xr[j] - mean;
            var_sum += d * d;
        }
        float inv_std = 1.0f / sqrtf(var_sum * inv_dim + eps);
        __m256 vinv = _mm256_set1_ps(inv_std);
        j = 0;
        for (; j + 8 <= dim; j += 8) {
            __m256 norm = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xr + j), vmean), vinv);
            if (gamma != NULL) norm = _mm256_mul_ps(norm, _mm256_loadu_ps(gamma + j));
            if (beta != NULL) norm = _mm256_add_ps(norm, _mm256_loadu_ps(beta + j));
            _mm256_storeu_ps(orow + j, norm);
        }
        for (; j < dim; j++) {
            float norm = (xr[j] - mean) * inv_std;
            if (gamma != NULL) norm *= gamma[j];
            if (beta != NULL) norm += beta[j];
            orow[j] = norm;
        }
    }
}

void kr_f32_softmax_avx2(
    const float * restrict x,
    float * restrict out,
    size_t rows,
    size_t cols
) {
    if (rows == 0 || cols == 0) return;
    for (size_t r = 0; r < rows; r++) {
        const float *xr = x + r * cols;
        float *orow = out + r * cols;
        float max_val = xr[0];
        if (cols >= 8) {
            __m256 vmax = _mm256_set1_ps(max_val);
            size_t j = 0;
            for (; j + 8 <= cols; j += 8) {
                vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(xr + j));
            }
            __m128 v128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
            v128 = _mm_max_ps(v128, _mm_shuffle_ps(v128, v128, 0x4E));
            v128 = _mm_max_ps(v128, _mm_shuffle_ps(v128, v128, 0xB1));
            max_val = _mm_cvtss_f32(v128);
            for (; j < cols; j++) {
                if (xr[j] > max_val) max_val = xr[j];
            }
        } else {
            for (size_t j = 1; j < cols; j++) {
                if (xr[j] > max_val) max_val = xr[j];
            }
        }
        if (!isfinite(max_val) && max_val < 0.0f) {
            memset(orow, 0, cols * sizeof(float));
            continue;
        }
        __m256 vmax = _mm256_set1_ps(max_val);
        __m256 vsum = _mm256_setzero_ps();
        size_t j = 0;
        for (; j + 8 <= cols; j += 8) {
            __m256 e = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(xr + j), vmax));
            _mm256_storeu_ps(orow + j, e);
            vsum = _mm256_add_ps(vsum, e);
        }
        float sum = hsum_ps_avx2(vsum);
        for (; j < cols; j++) {
            float diff = xr[j] - max_val;
            float e = (diff < -88.3762626647949f) ? 0.0f : expf(diff);
            orow[j] = e;
            sum += e;
        }
        float inv_sum = (sum > 0.0f && isfinite(sum)) ? (1.0f / sum) : 0.0f;
        __m256 vinv = _mm256_set1_ps(inv_sum);
        j = 0;
        for (; j + 8 <= cols; j += 8) {
            _mm256_storeu_ps(orow + j, _mm256_mul_ps(_mm256_loadu_ps(orow + j), vinv));
        }
        for (; j < cols; j++) {
            orow[j] *= inv_sum;
        }
    }
}

void kr_f32_gelu_avx2(
    const float * restrict x,
    float * restrict out,
    size_t len
) {
    /* Abramowitz & Stegun 7.1.26 erf approximation for |x|/sqrt(2) */
    const __m256 inv_sqrt2 = _mm256_set1_ps(0.70710678118654752440f);
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 p = _mm256_set1_ps(0.3275911f);
    const __m256 a1 = _mm256_set1_ps(0.254829592f);
    const __m256 a2 = _mm256_set1_ps(-0.284496736f);
    const __m256 a3 = _mm256_set1_ps(1.421413741f);
    const __m256 a4 = _mm256_set1_ps(-1.453152027f);
    const __m256 a5 = _mm256_set1_ps(1.061405429f);

    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 z = _mm256_mul_ps(vx, inv_sqrt2);
        __m256 sign = _mm256_and_ps(z, sign_mask);
        __m256 az = _mm256_andnot_ps(sign_mask, z);
        __m256 t = _mm256_div_ps(one, _mm256_fmadd_ps(p, az, one));
        __m256 poly = _mm256_fmadd_ps(a5, t, a4);
        poly = _mm256_fmadd_ps(poly, t, a3);
        poly = _mm256_fmadd_ps(poly, t, a2);
        poly = _mm256_fmadd_ps(poly, t, a1);
        poly = _mm256_mul_ps(poly, t);
        __m256 neg_z2 = _mm256_sub_ps(_mm256_setzero_ps(), _mm256_mul_ps(az, az));
        __m256 erf_abs = _mm256_sub_ps(one, _mm256_mul_ps(poly, exp256_ps(neg_z2)));
        __m256 erf_z = _mm256_or_ps(erf_abs, sign);
        __m256 res = _mm256_mul_ps(_mm256_mul_ps(half, vx), _mm256_add_ps(one, erf_z));
        _mm256_storeu_ps(out + i, res);
    }
    const float s_inv_sqrt2 = 0.70710678118654752440f;
    for (; i < len; i++) {
        float v = x[i];
        out[i] = 0.5f * v * (1.0f + erff(v * s_inv_sqrt2));
    }
}

void kr_f32_sdpa_avx2(
    const float * restrict q,
    const float * restrict k,
    const float * restrict v,
    const float * restrict attn_mask,
    size_t mask_stride,
    float * restrict out,
    float * restrict scratch,
    size_t seq_q,
    size_t seq_k,
    size_t head_dim,
    float scale
) {
    if (seq_q == 0 || head_dim == 0) return;
    if (seq_k == 0) {
        memset(out, 0, seq_q * head_dim * sizeof(float));
        return;
    }
    kr_f32_matmul_nt_avx2(q, k, scratch, seq_q, seq_k, head_dim);
    __m256 vscale = _mm256_set1_ps(scale);
    for (size_t i = 0; i < seq_q; i++) {
        float *row = scratch + i * seq_k;
        size_t j = 0;
        if (attn_mask != NULL) {
            const float *mrow = attn_mask + i * mask_stride;
            for (; j + 8 <= seq_k; j += 8) {
                __m256 s = _mm256_fmadd_ps(_mm256_loadu_ps(row + j), vscale, _mm256_loadu_ps(mrow + j));
                _mm256_storeu_ps(row + j, s);
            }
            for (; j < seq_k; j++) {
                row[j] = row[j] * scale + mrow[j];
            }
        } else {
            for (; j + 8 <= seq_k; j += 8) {
                _mm256_storeu_ps(row + j, _mm256_mul_ps(_mm256_loadu_ps(row + j), vscale));
            }
            for (; j < seq_k; j++) {
                row[j] *= scale;
            }
        }
    }
    kr_f32_softmax_avx2(scratch, scratch, seq_q, seq_k);
    kr_f32_matmul_avx2(scratch, v, out, seq_q, head_dim, seq_k);
}
