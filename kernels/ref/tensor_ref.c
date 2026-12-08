#include "../src/kr_kernels_internal.h"
#include <math.h>
#include <string.h>

void kr_f32_matmul_ref(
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
        for (size_t j = 0; j < n; j++) {
            float acc = 0.0f;
            for (size_t p = 0; p < k; p++) {
                acc += ai[p] * b[p * n + j];
            }
            ci[j] = acc;
        }
    }
}

void kr_f32_matmul_nt_ref(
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
            float acc = 0.0f;
            for (size_t p = 0; p < k; p++) {
                acc += ai[p] * bj[p];
            }
            ci[j] = acc;
        }
    }
}

void kr_i8_matmul_i32_ref(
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
            const int8_t *bj = b_t + j * k;
            int32_t acc = 0;
            for (size_t p = 0; p < k; p++) {
                acc += (int32_t)ai[p] * (int32_t)bj[p];
            }
            ci[j] = acc;
        }
    }
}

void kr_i8_matmul_q_ref(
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
            const int8_t *bj = b_t + j * k;
            int32_t acc = 0;
            for (size_t p = 0; p < k; p++) {
                acc += (int32_t)ai[p] * (int32_t)bj[p];
            }
            float val = (float)acc * (as * b_scales[j]);
            if (bias != NULL) {
                val += bias[j];
            }
            ci[j] = val;
        }
    }
}

void kr_quantize_i8_rows_ref(
    const float * restrict src,
    size_t rows,
    size_t dim,
    int8_t * restrict dst,
    float * restrict out_scales
) {
    for (size_t r = 0; r < rows; r++) {
        const float *s = src + r * dim;
        int8_t *d = dst + r * dim;
        float max_abs = 0.0f;
        for (size_t j = 0; j < dim; j++) {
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
        for (size_t j = 0; j < dim; j++) {
            float scaled = roundf(s[j] * inv);
            if (scaled > 127.0f) scaled = 127.0f;
            if (scaled < -127.0f) scaled = -127.0f;
            d[j] = (int8_t)scaled;
        }
        out_scales[r] = scale;
    }
}

void kr_f32_layernorm_ref(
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
        float sum = 0.0f;
        for (size_t j = 0; j < dim; j++) {
            sum += xr[j];
        }
        float mean = sum * inv_dim;
        float var_sum = 0.0f;
        for (size_t j = 0; j < dim; j++) {
            float d = xr[j] - mean;
            var_sum += d * d;
        }
        float inv_std = 1.0f / sqrtf(var_sum * inv_dim + eps);
        for (size_t j = 0; j < dim; j++) {
            float norm = (xr[j] - mean) * inv_std;
            if (gamma != NULL) norm *= gamma[j];
            if (beta != NULL) norm += beta[j];
            orow[j] = norm;
        }
    }
}

void kr_f32_softmax_ref(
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
        for (size_t j = 1; j < cols; j++) {
            if (xr[j] > max_val) max_val = xr[j];
        }
        if (!isfinite(max_val) && max_val < 0.0f) {
            memset(orow, 0, cols * sizeof(float));
            continue;
        }
        float sum = 0.0f;
        for (size_t j = 0; j < cols; j++) {
            float diff = xr[j] - max_val;
            float e = (diff < -88.3762626647949f) ? 0.0f : expf(diff);
            orow[j] = e;
            sum += e;
        }
        float inv_sum = (sum > 0.0f && isfinite(sum)) ? (1.0f / sum) : 0.0f;
        for (size_t j = 0; j < cols; j++) {
            orow[j] *= inv_sum;
        }
    }
}

void kr_f32_gelu_ref(
    const float * restrict x,
    float * restrict out,
    size_t len
) {
    const float inv_sqrt2 = 0.70710678118654752440f;
    for (size_t i = 0; i < len; i++) {
        float v = x[i];
        out[i] = 0.5f * v * (1.0f + erff(v * inv_sqrt2));
    }
}

void kr_f32_sdpa_ref(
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
    kr_f32_matmul_nt_ref(q, k, scratch, seq_q, seq_k, head_dim);
    for (size_t i = 0; i < seq_q; i++) {
        float *row = scratch + i * seq_k;
        if (attn_mask != NULL) {
            const float *mrow = attn_mask + i * mask_stride;
            for (size_t j = 0; j < seq_k; j++) {
                row[j] = row[j] * scale + mrow[j];
            }
        } else {
            for (size_t j = 0; j < seq_k; j++) {
                row[j] *= scale;
            }
        }
    }
    kr_f32_softmax_ref(scratch, scratch, seq_q, seq_k);
    kr_f32_matmul_ref(scratch, v, out, seq_q, head_dim, seq_k);
}
