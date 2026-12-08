# KeyRAG Native Tensor Runtime Specification (KR-M01)

**Status:** Accepted for Phase 2 WP-A (Brief 202)  
**Implements:** `SPEC.md` §5.5 (`KR-M01`), §5.1 (`KR-K01`, `KR-K03`–`KR-K07`), `specs/phase2-design.md` §4

## 1. Overview and Placement

- C11 scalar reference implementations live in `kernels/ref/tensor_ref.c`.
- C11 AVX2/FMA implementations live in `kernels/src/tensor_avx2.c`.
- Public C declarations live in `kernels/include/kr_kernels.h`; internal `_ref`/`_avx2` symbols live in `kernels/src/kr_kernels_internal.h` and are dispatched via `kernels/src/dispatch.c`.
- Safe Rust wrappers live in `crates/kr-kernels/src/lib.rs` (with pure-Rust `#[cfg(miri)]` fallbacks).
- No heap allocations inside any kernel. No mutable globals after `kr_kernels_init()`. No VNNI or AVX-512 assumptions.
- `KR_FORCE_ISA=scalar|avx2` selects the active path at `kr_kernels_init()`.

## 2. Data Layouts and Quantization Rules

- All matrices and vectors are row-major and contiguous (`stride = leading_dim`), with no required pointer alignment (unaligned loads/stores are always safe).
- **Symmetric `int8` quantization:**
  - Values are strictly restricted to `[-127, 127]`. **`-128` is forbidden.**
  - For a row `x[0..dim]`, `max_abs = max_j |x[j]|`. If `max_abs == 0.0` or `!isfinite(max_abs)`, `scale = 1.0f` and all quantized values are `0`. Otherwise `scale = max_abs / 127.0f`, `inv_scale = 1.0f / scale`, and `q[j] = clamp((int)roundf(x[j] * inv_scale), -127, 127)`.
  - Weight matrices `B_t[N, K]` use per-output-channel `f32` scales `b_scales[N]`.
  - Activation matrices `A[M, K]` use per-row `f32` scales `a_scales[M]`.
  - `i32` accumulation uses `int32_t` without 16-bit saturation: on AVX2 without VNNI, `_mm256_sign_epi8` + `_mm256_maddubs_epi16` + `_mm256_madd_epi16(x, 1)` is safe because `|a| <= 127` and `|b| <= 127` implies each pairwise sum has magnitude `<= 2 * 127 * 127 = 32258 <= 32767` (`INT16_MAX`).
  - Dequantization and bias addition are explicit:
    `C[i, j] = (float)acc_i32 * (a_scales[i] * b_scales[j]) + (bias ? bias[j] : 0.0f)`.

## 3. C11 Kernel Interfaces

### 3.1 `f32` Matrix Multiplication

```c
void kr_f32_matmul(
    const float * restrict a,
    const float * restrict b,
    float * restrict c,
    size_t m,
    size_t n,
    size_t k
);
```
Computes `C[m, n] = A[m, k] * B[k, n]`. If `m == 0 || n == 0`, returns immediately. If `k == 0`, zeros `C[0..m*n]`.

```c
void kr_f32_matmul_nt(
    const float * restrict a,
    const float * restrict b_t,
    float * restrict c,
    size_t m,
    size_t n,
    size_t k
);
```
Computes `C[m, n] = A[m, k] * B_t[n, k]^T`. Used for linear layers (`Y = X * W^T`) and `Q * K^T`. If `m == 0 || n == 0`, returns immediately. If `k == 0`, zeros `C[0..m*n]`.

### 3.2 `int8` Matrix Multiplication and Row Quantization

```c
void kr_i8_matmul_i32(
    const int8_t * restrict a,
    const int8_t * restrict b_t,
    int32_t * restrict c,
    size_t m,
    size_t n,
    size_t k
);
```
Computes exact `int32_t` dot products `C[m, n] = A[m, k] * B_t[n, k]^T`. If `m == 0 || n == 0`, returns immediately. If `k == 0`, zeros `C[0..m*n]`.

```c
void kr_i8_matmul_q(
    const int8_t * restrict a,
    const float * restrict a_scales,
    const int8_t * restrict b_t,
    const float * restrict b_scales,
    const float * restrict bias,
    float * restrict c,
    size_t m,
    size_t n,
    size_t k
);
```
Computes `C[i, j] = (float)(sum_p a[i, p] * b_t[j, p]) * (a_scales[i] * b_scales[j]) + (bias ? bias[j] : 0.0f)`.

```c
void kr_quantize_i8_rows(
    const float * restrict src,
    size_t rows,
    size_t dim,
    int8_t * restrict dst,
    float * restrict out_scales
);
```
Quantizes each row `src[r * dim .. (r + 1) * dim]` into `dst[r * dim .. (r + 1) * dim]` in `[-127, 127]` and writes its scale to `out_scales[r]`.

### 3.3 Layer Normalization

```c
void kr_f32_layernorm(
    const float * restrict x,
    const float * restrict gamma,
    const float * restrict beta,
    float * restrict out,
    size_t rows,
    size_t dim,
    float eps
);
```
For each row `r in 0..rows`:
- `mean = (1 / dim) * sum_j x[r, j]`
- `var = (1 / dim) * sum_j (x[r, j] - mean)^2`
- `inv_std = 1.0f / sqrtf(var + eps)`
- `out[r, j] = (x[r, j] - mean) * inv_std * (gamma ? gamma[j] : 1.0f) + (beta ? beta[j] : 0.0f)`
- If `rows == 0 || dim == 0`, returns immediately. In-place (`out == x`) is supported.

### 3.4 Numerically Stable Softmax

```c
void kr_f32_softmax(
    const float * restrict x,
    float * restrict out,
    size_t rows,
    size_t cols
);
```
For each row `r in 0..rows`:
- `max_val = max_j x[r, j]`.
- If `!isfinite(max_val)` and `max_val < 0.0f` (e.g., all `-INFINITY` masked), writes `0.0f` to all `out[r, 0..cols]`.
- Otherwise computes `e_j = exp(x[r, j] - max_val)` (clamped below `-88.376f` to `0.0f`), `sum = sum_j e_j`, and `out[r, j] = (sum > 0.0f) ? (e_j / sum) : 0.0f`.
- If `rows == 0 || cols == 0`, returns immediately. In-place (`out == x`) is supported.

### 3.5 GELU

```c
void kr_f32_gelu(
    const float * restrict x,
    float * restrict out,
    size_t len
);
```
Computes exact-form GELU: `0.5f * x * (1.0f + erf(x * M_SQRT1_2))`.
- Scalar reference uses `erff(x * 0.70710678118654752440f)`.
- AVX2 uses Abramowitz & Stegun 7.1.26 rational `erf` approximation (`|err| <= 1.5e-7`) with polynomial `exp(-t^2)`.
- If `len == 0`, returns immediately. In-place (`out == x`) is supported.

### 3.6 Scaled Dot-Product Attention (SDPA)

```c
void kr_f32_sdpa(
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
);
```
- `Q[seq_q, head_dim]`, `K[seq_k, head_dim]`, `V[seq_k, head_dim]`, `out[seq_q, head_dim]`.
- `scratch` must hold at least `seq_q * seq_k` `f32` elements (caller-owned, zero heap allocation).
- Computes `scores = (Q * K^T) * scale`.
- If `attn_mask != NULL`: adds `attn_mask[i * mask_stride + j]` to `scores[i, j]` (`mask_stride == 0` broadcasts a 1D `[seq_k]` mask across all query positions; `mask_stride == seq_k` applies a 2D `[seq_q, seq_k]` mask).
- Applies `kr_f32_softmax(scores, scores, seq_q, seq_k)`.
- Computes `out = scores * V` via `kr_f32_matmul`.
- If `seq_q == 0 || head_dim == 0`, returns immediately. If `seq_k == 0`, zeros `out`.

## 4. Tolerances and Verification

| Kernel | Scalar vs AVX2 Tolerance |
| :--- | :--- |
| `kr_i8_matmul_i32` | Bit-exact (`0` difference) |
| `kr_quantize_i8_rows` | Bit-exact (`i8` values), `1e-6` scale |
| `kr_i8_matmul_q` | `atol = 1e-4`, `rtol = 1e-4` |
| `kr_f32_matmul`, `kr_f32_matmul_nt` | `atol = 1e-4`, `rtol = 1e-4` |
| `kr_f32_layernorm` | `atol = 1e-5`, `rtol = 1e-4` |
| `kr_f32_softmax` | `atol = 1e-5`, `rtol = 1e-4` |
| `kr_f32_gelu` | `atol = 1e-5`, `rtol = 1e-4` |
| `kr_f32_sdpa` | `atol = 1e-4`, `rtol = 1e-4` |

Every optimized kernel is tested with:
- At least 1,000,000 randomized test elements/cases (`KR-K04`) across odd dimensions, tails, unaligned pointers, zero/one dimensions, and extreme values.
- Guard-byte over-read/over-write checks under ASan and UBSan (`gcc` and `clang` with `-Werror`).
- Rust safe wrapper tests and `miri` coverage.
