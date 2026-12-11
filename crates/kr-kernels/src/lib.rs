#![deny(unsafe_op_in_unsafe_fn)]
//! Safe Rust wrappers for the C11 `kr_kernels` library.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KernelError {
    InvalidLength(&'static str),
    InvalidAlignmentOrDimension(&'static str),
    BufferTooSmall(&'static str),
}

impl fmt::Display for KernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLength(msg) => write!(f, "invalid length: {msg}"),
            Self::InvalidAlignmentOrDimension(msg) => write!(f, "invalid dimension: {msg}"),
            Self::BufferTooSmall(msg) => write!(f, "buffer too small: {msg}"),
        }
    }
}

impl std::error::Error for KernelError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Isa {
    Scalar = 0,
    Avx2 = 1,
}

#[inline]
pub fn cast_u8_to_i8(bytes: &[u8]) -> &[i8] {
    // SAFETY: u8 and i8 have identical size (1 byte) and alignment (1 byte), and all bit patterns are valid.
    unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<i8>(), bytes.len()) }
}

#[cfg(not(miri))]
mod ffi {
    use std::sync::Once;

    static INIT: Once = Once::new();

    pub(crate) fn ensure_init() {
        INIT.call_once(|| {
            // SAFETY: kr_kernels_init initializes the global dispatch table once before any kernel call.
            unsafe { kr_kernels_init() };
        });
    }

    extern "C" {
        pub fn kr_kernels_init();
        pub fn kr_kernels_active_isa() -> i32;
        pub fn kr_i8_dot_batch(
            query: *const i8,
            rows: *const i8,
            n_rows: usize,
            padded_dim: usize,
            out_dots: *mut i32,
        );
        pub fn kr_i8_score_topk(
            query: *const i8,
            qscale: f32,
            rows: *const i8,
            row_scales: *const f32,
            n_rows: usize,
            padded_dim: usize,
            allowed_bitset: *const u64,
            k: usize,
            out_ids: *mut u32,
            out_scores: *mut f32,
        ) -> usize;
        pub fn kr_i8_score_rows(
            query: *const i8,
            qscale: f32,
            rows: *const i8,
            row_scales: *const f32,
            padded_dim: usize,
            row_ids: *const u32,
            n_ids: usize,
            out_scores: *mut f32,
        );
        pub fn kr_hamming_batch(
            query_bits: *const u8,
            rows_bits: *const u8,
            n_rows: usize,
            row_stride_bytes: usize,
            out_dists: *mut u32,
        );
        pub fn kr_hamming_scan_topk(
            query_bits: *const u8,
            rows_bits: *const u8,
            n_rows: usize,
            row_stride_bytes: usize,
            allowed_bitset: *const u64,
            k: usize,
            out_ids: *mut u32,
            out_dists: *mut u32,
        ) -> usize;
        pub fn kr_f32_dot(a: *const f32, b: *const f32, len: usize) -> f32;
        pub fn kr_quantize_i8(src: *const f32, dim: usize, padded_dim: usize, dst: *mut i8) -> f32;
        pub fn kr_sign_bits(src: *const f32, dim: usize, row_stride_bytes: usize, dst: *mut u8);
        pub fn kr_bitunpack128(src: *const u8, width: u8, count: usize, out: *mut u32);
        pub fn kr_prefix_sum(buf: *mut u32, count: usize, initial: u32);
        pub fn kr_bm25_accumulate(
            doc_ids: *const u32,
            tfs: *const u32,
            doc_lens: *const u32,
            count: usize,
            w: f32,
            c0: f32,
            c1: f32,
            out_scores: *mut f32,
        );
        pub fn kr_topk_threshold_filter(
            ids: *const u32,
            scores: *const f32,
            count: usize,
            threshold: f32,
            out_ids: *mut u32,
            out_scores: *mut f32,
        ) -> usize;
        pub fn kr_topk_merge(
            ids_a: *const u32,
            scores_a: *const f32,
            count_a: usize,
            ids_b: *const u32,
            scores_b: *const f32,
            count_b: usize,
            k: usize,
            out_ids: *mut u32,
            out_scores: *mut f32,
        ) -> usize;
        pub fn kr_bitmap_and(dst: *mut u64, a: *const u64, b: *const u64, n_words: usize);
        pub fn kr_bitmap_or(dst: *mut u64, a: *const u64, b: *const u64, n_words: usize);
        pub fn kr_bitmap_andnot(dst: *mut u64, a: *const u64, b: *const u64, n_words: usize);
        pub fn kr_bitmap_popcount(a: *const u64, n_words: usize) -> u64;
        pub fn kr_bitmap_iterate(
            a: *const u64,
            n_words: usize,
            out_ids: *mut u32,
            max_ids: usize,
        ) -> usize;
        pub fn kr_crc32c(init_crc: u32, data: *const u8, len: usize) -> u32;
        pub fn kr_f32_matmul(
            a: *const f32,
            b: *const f32,
            c: *mut f32,
            m: usize,
            n: usize,
            k: usize,
        );
        pub fn kr_f32_matmul_nt(
            a: *const f32,
            b_t: *const f32,
            c: *mut f32,
            m: usize,
            n: usize,
            k: usize,
        );
        pub fn kr_i8_matmul_i32(
            a: *const i8,
            b_t: *const i8,
            c: *mut i32,
            m: usize,
            n: usize,
            k: usize,
        );
        pub fn kr_i8_matmul_q(
            a: *const i8,
            a_scales: *const f32,
            b_t: *const i8,
            b_scales: *const f32,
            bias: *const f32,
            c: *mut f32,
            m: usize,
            n: usize,
            k: usize,
        );
        pub fn kr_quantize_i8_rows(
            src: *const f32,
            rows: usize,
            dim: usize,
            dst: *mut i8,
            out_scales: *mut f32,
        );
        pub fn kr_f32_layernorm(
            x: *const f32,
            gamma: *const f32,
            beta: *const f32,
            out: *mut f32,
            rows: usize,
            dim: usize,
            eps: f32,
        );
        pub fn kr_f32_softmax(x: *const f32, out: *mut f32, rows: usize, cols: usize);
        pub fn kr_f32_gelu(x: *const f32, out: *mut f32, len: usize);
        pub fn kr_f32_sdpa(
            q: *const f32,
            k: *const f32,
            v: *const f32,
            attn_mask: *const f32,
            mask_stride: usize,
            out: *mut f32,
            scratch: *mut f32,
            seq_q: usize,
            seq_k: usize,
            head_dim: usize,
            scale: f32,
        );
        pub fn kr_i8_maxsim(
            q_vecs: *const i8,
            q_scales: *const f32,
            n_q: usize,
            d_vecs: *const i8,
            d_scales: *const f32,
            n_d: usize,
            padded_dim: usize,
        ) -> f32;
    }
}

pub fn active_isa() -> Isa {
    #[cfg(not(miri))]
    {
        ffi::ensure_init();
        // SAFETY: kr_kernels_active_isa reads the initialized dispatch state.
        if unsafe { ffi::kr_kernels_active_isa() } == 1 {
            Isa::Avx2
        } else {
            Isa::Scalar
        }
    }
    #[cfg(miri)]
    {
        Isa::Scalar
    }
}

pub fn quantize_i8(src: &[f32], padded_dim: usize, dst: &mut [i8]) -> Result<f32, KernelError> {
    if padded_dim == 0 || !padded_dim.is_multiple_of(64) || padded_dim < src.len() {
        return Err(KernelError::InvalidAlignmentOrDimension(
            "padded_dim must be non-zero multiple of 64 >= dim",
        ));
    }
    if dst.len() < padded_dim {
        return Err(KernelError::BufferTooSmall("dst smaller than padded_dim"));
    }
    #[cfg(not(miri))]
    {
        ffi::ensure_init();
        // SAFETY: src has src.len() floats and dst has >= padded_dim bytes.
        Ok(unsafe { ffi::kr_quantize_i8(src.as_ptr(), src.len(), padded_dim, dst.as_mut_ptr()) })
    }
    #[cfg(miri)]
    {
        let mut max_abs = 0.0f32;
        for &v in src {
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
        }
        if max_abs == 0.0 || !max_abs.is_finite() {
            dst[..padded_dim].fill(0);
            return Ok(1.0);
        }
        let scale = max_abs / 127.0;
        let inv = 1.0 / scale;
        for (i, &v) in src.iter().enumerate() {
            dst[i] = (v * inv).round().clamp(-127.0, 127.0) as i8;
        }
        dst[src.len()..padded_dim].fill(0);
        Ok(scale)
    }
}

pub fn sign_bits(src: &[f32], row_stride_bytes: usize, dst: &mut [u8]) -> Result<(), KernelError> {
    let needed = src.len().div_ceil(8);
    if row_stride_bytes < needed {
        return Err(KernelError::BufferTooSmall(
            "row_stride_bytes too small for dim",
        ));
    }
    if dst.len() < row_stride_bytes {
        return Err(KernelError::BufferTooSmall(
            "dst smaller than row_stride_bytes",
        ));
    }
    #[cfg(not(miri))]
    {
        ffi::ensure_init();
        // SAFETY: src has src.len() floats and dst has >= row_stride_bytes bytes.
        unsafe { ffi::kr_sign_bits(src.as_ptr(), src.len(), row_stride_bytes, dst.as_mut_ptr()) };
        Ok(())
    }
    #[cfg(miri)]
    {
        dst[..row_stride_bytes].fill(0);
        for (i, &v) in src.iter().enumerate() {
            if v > 0.0 {
                dst[i >> 3] |= 1u8 << (i & 7);
            }
        }
        Ok(())
    }
}

#[cfg(not(miri))]
pub fn i8_dot_batch(
    query: &[i8],
    rows: &[i8],
    n_rows: usize,
    padded_dim: usize,
    out_dots: &mut [i32],
) -> Result<(), KernelError> {
    if padded_dim == 0 || !padded_dim.is_multiple_of(64) || query.len() < padded_dim {
        return Err(KernelError::InvalidAlignmentOrDimension(
            "invalid padded_dim or query length",
        ));
    }
    let expected = n_rows
        .checked_mul(padded_dim)
        .ok_or(KernelError::InvalidLength("rows overflow"))?;
    if rows.len() < expected || out_dots.len() < n_rows {
        return Err(KernelError::BufferTooSmall("rows or out_dots too small"));
    }
    ffi::ensure_init();
    // SAFETY: all slice bounds are verified above.
    unsafe {
        ffi::kr_i8_dot_batch(
            query.as_ptr(),
            rows.as_ptr(),
            n_rows,
            padded_dim,
            out_dots.as_mut_ptr(),
        )
    };
    Ok(())
}

#[cfg(not(miri))]
#[allow(clippy::too_many_arguments)]
pub fn i8_score_topk(
    query: &[i8],
    qscale: f32,
    rows: &[i8],
    row_scales: &[f32],
    n_rows: usize,
    padded_dim: usize,
    allowed_bitset: Option<&[u64]>,
    k: usize,
    out_ids: &mut [u32],
    out_scores: &mut [f32],
) -> Result<usize, KernelError> {
    if padded_dim == 0 || !padded_dim.is_multiple_of(64) || query.len() < padded_dim {
        return Err(KernelError::InvalidAlignmentOrDimension(
            "invalid padded_dim or query",
        ));
    }
    let expected = n_rows
        .checked_mul(padded_dim)
        .ok_or(KernelError::InvalidLength("rows overflow"))?;
    if rows.len() < expected
        || row_scales.len() < n_rows
        || out_ids.len() < k
        || out_scores.len() < k
    {
        return Err(KernelError::BufferTooSmall(
            "input or output slice too small",
        ));
    }
    let bit_ptr = match allowed_bitset {
        Some(bs) => {
            if bs.len() < n_rows.div_ceil(64) {
                return Err(KernelError::BufferTooSmall("allowed_bitset too small"));
            }
            bs.as_ptr()
        }
        None => std::ptr::null(),
    };
    ffi::ensure_init();
    // SAFETY: all slice bounds (including allowed_bitset) are verified above.
    Ok(unsafe {
        ffi::kr_i8_score_topk(
            query.as_ptr(),
            qscale,
            rows.as_ptr(),
            row_scales.as_ptr(),
            n_rows,
            padded_dim,
            bit_ptr,
            k,
            out_ids.as_mut_ptr(),
            out_scores.as_mut_ptr(),
        )
    })
}

#[cfg(not(miri))]
pub fn i8_score_rows(
    query: &[i8],
    qscale: f32,
    rows: &[i8],
    row_scales: &[f32],
    padded_dim: usize,
    row_ids: &[u32],
    out_scores: &mut [f32],
) -> Result<(), KernelError> {
    if padded_dim == 0 || !padded_dim.is_multiple_of(64) || query.len() < padded_dim {
        return Err(KernelError::InvalidAlignmentOrDimension(
            "invalid padded_dim or query",
        ));
    }
    if out_scores.len() < row_ids.len() {
        return Err(KernelError::BufferTooSmall("out_scores too small"));
    }
    for &id in row_ids {
        let idx = id as usize;
        let end = idx
            .checked_add(1)
            .and_then(|v| v.checked_mul(padded_dim))
            .ok_or(KernelError::InvalidLength("row id overflow"))?;
        if idx >= row_scales.len() || end > rows.len() {
            return Err(KernelError::BufferTooSmall("row_id out of bounds"));
        }
    }
    ffi::ensure_init();
    // SAFETY: padded_dim, query, out_scores, and every row_id in row_ids are bounds-checked above.
    unsafe {
        ffi::kr_i8_score_rows(
            query.as_ptr(),
            qscale,
            rows.as_ptr(),
            row_scales.as_ptr(),
            padded_dim,
            row_ids.as_ptr(),
            row_ids.len(),
            out_scores.as_mut_ptr(),
        );
    }
    Ok(())
}

#[cfg(not(miri))]
pub fn hamming_batch(
    query_bits: &[u8],
    rows_bits: &[u8],
    n_rows: usize,
    row_stride_bytes: usize,
    out_dists: &mut [u32],
) -> Result<(), KernelError> {
    if row_stride_bytes == 0 || query_bits.len() < row_stride_bytes {
        return Err(KernelError::InvalidAlignmentOrDimension(
            "invalid row_stride_bytes",
        ));
    }
    let expected = n_rows
        .checked_mul(row_stride_bytes)
        .ok_or(KernelError::InvalidLength("rows overflow"))?;
    if rows_bits.len() < expected || out_dists.len() < n_rows {
        return Err(KernelError::BufferTooSmall(
            "rows_bits or out_dists too small",
        ));
    }
    ffi::ensure_init();
    // SAFETY: all slice bounds are verified above.
    unsafe {
        ffi::kr_hamming_batch(
            query_bits.as_ptr(),
            rows_bits.as_ptr(),
            n_rows,
            row_stride_bytes,
            out_dists.as_mut_ptr(),
        )
    };
    Ok(())
}

#[cfg(not(miri))]
#[allow(clippy::too_many_arguments)]
pub fn hamming_scan_topk(
    query_bits: &[u8],
    rows_bits: &[u8],
    n_rows: usize,
    row_stride_bytes: usize,
    allowed_bitset: Option<&[u64]>,
    k: usize,
    out_ids: &mut [u32],
    out_dists: &mut [u32],
) -> Result<usize, KernelError> {
    if row_stride_bytes == 0 || query_bits.len() < row_stride_bytes {
        return Err(KernelError::InvalidAlignmentOrDimension(
            "invalid row_stride_bytes",
        ));
    }
    let expected = n_rows
        .checked_mul(row_stride_bytes)
        .ok_or(KernelError::InvalidLength("rows overflow"))?;
    if rows_bits.len() < expected || out_ids.len() < k || out_dists.len() < k {
        return Err(KernelError::BufferTooSmall(
            "input or output slice too small",
        ));
    }
    let bit_ptr = match allowed_bitset {
        Some(bs) => {
            if bs.len() < n_rows.div_ceil(64) {
                return Err(KernelError::BufferTooSmall("allowed_bitset too small"));
            }
            bs.as_ptr()
        }
        None => std::ptr::null(),
    };
    ffi::ensure_init();
    // SAFETY: all slice bounds are verified above.
    Ok(unsafe {
        ffi::kr_hamming_scan_topk(
            query_bits.as_ptr(),
            rows_bits.as_ptr(),
            n_rows,
            row_stride_bytes,
            bit_ptr,
            k,
            out_ids.as_mut_ptr(),
            out_dists.as_mut_ptr(),
        )
    })
}

#[cfg(not(miri))]
pub fn f32_dot(a: &[f32], b: &[f32]) -> Result<f32, KernelError> {
    if a.len() != b.len() {
        return Err(KernelError::InvalidLength("a and b length mismatch"));
    }
    ffi::ensure_init();
    // SAFETY: a and b have equal length.
    Ok(unsafe { ffi::kr_f32_dot(a.as_ptr(), b.as_ptr(), a.len()) })
}

#[cfg(not(miri))]
pub fn bitunpack128(
    src: &[u8],
    width: u8,
    count: usize,
    out: &mut [u32],
) -> Result<(), KernelError> {
    if width > 32 || count > 128 {
        return Err(KernelError::InvalidAlignmentOrDimension(
            "width must be <= 32 and count <= 128",
        ));
    }
    let needed_bytes = (count * usize::from(width)).div_ceil(8);
    if src.len() < needed_bytes || out.len() < count {
        return Err(KernelError::BufferTooSmall("src or out buffer too small"));
    }
    ffi::ensure_init();
    // SAFETY: src has >= ceil(count * width / 8) bytes and out has >= count u32s.
    unsafe { ffi::kr_bitunpack128(src.as_ptr(), width, count, out.as_mut_ptr()) };
    Ok(())
}

#[cfg(not(miri))]
pub fn prefix_sum(buf: &mut [u32], initial: u32) {
    ffi::ensure_init();
    // SAFETY: buf is valid for buf.len() u32 elements.
    unsafe { ffi::kr_prefix_sum(buf.as_mut_ptr(), buf.len(), initial) };
}

#[cfg(not(miri))]
#[allow(clippy::too_many_arguments)]
pub fn bm25_accumulate(
    doc_ids: &[u32],
    tfs: &[u32],
    doc_lens: &[u32],
    w: f32,
    c0: f32,
    c1: f32,
    out_scores: &mut [f32],
) -> Result<(), KernelError> {
    if doc_ids.len() != tfs.len() || out_scores.len() < doc_ids.len() {
        return Err(KernelError::InvalidLength(
            "doc_ids, tfs, and out_scores length mismatch",
        ));
    }
    for &id in doc_ids {
        if (id as usize) >= doc_lens.len() {
            return Err(KernelError::BufferTooSmall("doc_id out of doc_lens bounds"));
        }
    }
    ffi::ensure_init();
    // SAFETY: all doc_ids were checked against doc_lens.len() and slice lengths match.
    unsafe {
        ffi::kr_bm25_accumulate(
            doc_ids.as_ptr(),
            tfs.as_ptr(),
            doc_lens.as_ptr(),
            doc_ids.len(),
            w,
            c0,
            c1,
            out_scores.as_mut_ptr(),
        )
    };
    Ok(())
}

#[cfg(not(miri))]
pub fn topk_threshold_filter(
    ids: &[u32],
    scores: &[f32],
    threshold: f32,
    out_ids: &mut [u32],
    out_scores: &mut [f32],
) -> Result<usize, KernelError> {
    if ids.len() != scores.len() || out_ids.len() < ids.len() || out_scores.len() < ids.len() {
        return Err(KernelError::BufferTooSmall("slice length mismatch"));
    }
    ffi::ensure_init();
    // SAFETY: input and output slice lengths are verified above.
    Ok(unsafe {
        ffi::kr_topk_threshold_filter(
            ids.as_ptr(),
            scores.as_ptr(),
            ids.len(),
            threshold,
            out_ids.as_mut_ptr(),
            out_scores.as_mut_ptr(),
        )
    })
}

#[cfg(not(miri))]
#[allow(clippy::too_many_arguments)]
pub fn topk_merge(
    ids_a: &[u32],
    scores_a: &[f32],
    ids_b: &[u32],
    scores_b: &[f32],
    k: usize,
    out_ids: &mut [u32],
    out_scores: &mut [f32],
) -> Result<usize, KernelError> {
    if ids_a.len() != scores_a.len()
        || ids_b.len() != scores_b.len()
        || out_ids.len() < k
        || out_scores.len() < k
    {
        return Err(KernelError::BufferTooSmall("slice length mismatch"));
    }
    ffi::ensure_init();
    // SAFETY: input and output slice lengths are verified above.
    Ok(unsafe {
        ffi::kr_topk_merge(
            ids_a.as_ptr(),
            scores_a.as_ptr(),
            ids_a.len(),
            ids_b.as_ptr(),
            scores_b.as_ptr(),
            ids_b.len(),
            k,
            out_ids.as_mut_ptr(),
            out_scores.as_mut_ptr(),
        )
    })
}

#[cfg(not(miri))]
pub fn bitmap_and(dst: &mut [u64], a: &[u64], b: &[u64]) -> Result<(), KernelError> {
    if dst.len() != a.len() || a.len() != b.len() {
        return Err(KernelError::InvalidLength("bitmap word lengths must match"));
    }
    ffi::ensure_init();
    // SAFETY: dst, a, b have equal length.
    unsafe { ffi::kr_bitmap_and(dst.as_mut_ptr(), a.as_ptr(), b.as_ptr(), dst.len()) };
    Ok(())
}

#[cfg(not(miri))]
pub fn bitmap_or(dst: &mut [u64], a: &[u64], b: &[u64]) -> Result<(), KernelError> {
    if dst.len() != a.len() || a.len() != b.len() {
        return Err(KernelError::InvalidLength("bitmap word lengths must match"));
    }
    ffi::ensure_init();
    // SAFETY: dst, a, b have equal length.
    unsafe { ffi::kr_bitmap_or(dst.as_mut_ptr(), a.as_ptr(), b.as_ptr(), dst.len()) };
    Ok(())
}

#[cfg(not(miri))]
pub fn bitmap_andnot(dst: &mut [u64], a: &[u64], b: &[u64]) -> Result<(), KernelError> {
    if dst.len() != a.len() || a.len() != b.len() {
        return Err(KernelError::InvalidLength("bitmap word lengths must match"));
    }
    ffi::ensure_init();
    // SAFETY: dst, a, b have equal length.
    unsafe { ffi::kr_bitmap_andnot(dst.as_mut_ptr(), a.as_ptr(), b.as_ptr(), dst.len()) };
    Ok(())
}

#[cfg(not(miri))]
pub fn bitmap_popcount(a: &[u64]) -> u64 {
    ffi::ensure_init();
    // SAFETY: a is valid for a.len() words.
    unsafe { ffi::kr_bitmap_popcount(a.as_ptr(), a.len()) }
}

#[cfg(not(miri))]
pub fn bitmap_iterate(a: &[u64], out_ids: &mut [u32]) -> usize {
    ffi::ensure_init();
    // SAFETY: a and out_ids are valid for their lengths.
    unsafe { ffi::kr_bitmap_iterate(a.as_ptr(), a.len(), out_ids.as_mut_ptr(), out_ids.len()) }
}

#[cfg(not(miri))]
pub fn crc32c(init_crc: u32, data: &[u8]) -> u32 {
    ffi::ensure_init();
    // SAFETY: data is valid for data.len() bytes.
    unsafe { ffi::kr_crc32c(init_crc, data.as_ptr(), data.len()) }
}

/// Thread-scoped allocation-counting `GlobalAlloc` wrapper over `std::alloc::System` for tests.
#[cfg(feature = "alloc-counter")]
pub struct CountingAlloc;

#[cfg(feature = "alloc-counter")]
thread_local! {
    static COUNTING_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
#[cfg(feature = "alloc-counter")]
static ALLOC_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(feature = "alloc-counter")]
impl CountingAlloc {
    /// Enable or disable counting on the current thread.
    pub fn set_counting_thread(enabled: bool) {
        COUNTING_THREAD.with(|c| c.set(enabled));
    }

    /// Reset the global allocation counter to zero.
    pub fn reset() {
        ALLOC_COUNT.store(0, std::sync::atomic::Ordering::SeqCst);
    }

    /// Read the current global allocation count.
    pub fn count() -> usize {
        ALLOC_COUNT.load(std::sync::atomic::Ordering::SeqCst)
    }
}

#[cfg(feature = "alloc-counter")]
// SAFETY: Delegates directly to `std::alloc::System` while incrementing an atomic counter.
unsafe impl std::alloc::GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        if COUNTING_THREAD.try_with(|c| c.get()).unwrap_or(false) {
            ALLOC_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        // SAFETY: Caller upholds `GlobalAlloc::alloc` contract; forwarded to `System`.
        unsafe { std::alloc::System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        // SAFETY: Caller upholds `GlobalAlloc::dealloc` contract; forwarded to `System`.
        unsafe { std::alloc::System.dealloc(ptr, layout) }
    }
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;

    #[test]
    fn test_crc32c_and_isa() {
        let _ = active_isa();
        assert_eq!(crc32c(0, b"123456789"), 0xE3069283);
    }

    #[test]
    fn test_quantize_and_i8_dot() {
        let v = vec![1.0f32; 64];
        let mut q = vec![0i8; 64];
        let sc = quantize_i8(&v, 64, &mut q).unwrap();
        assert!(sc > 0.0);
        let mut dots = vec![0i32; 1];
        i8_dot_batch(&q, &q, 1, 64, &mut dots).unwrap();
        assert_eq!(dots[0], 64 * 127 * 127);

        let mut bits = vec![0u8; 16];
        sign_bits(&v, 16, &mut bits).unwrap();
        assert_eq!(bits[0], 0xFF);

        let mut row_scores = vec![0.0f32; 1];
        i8_score_rows(&q, sc, &q, &[sc], 64, &[0], &mut row_scores).unwrap();
        assert_eq!(row_scores[0], (dots[0] as f32) * (sc * sc));
        assert!(i8_score_rows(&q, sc, &q, &[sc], 64, &[1], &mut row_scores).is_err());
    }

    #[test]
    fn test_bounds_errors_no_ub() {
        let mut q = vec![0i8; 63];
        assert!(quantize_i8(&[1.0; 64], 64, &mut q).is_err());
        let mut dots = vec![0i32; 1];
        assert!(i8_dot_batch(&q, &q, 1, 64, &mut dots).is_err());
        assert!(f32_dot(&[1.0, 2.0], &[1.0]).is_err());
        assert!(bm25_accumulate(&[5], &[1], &[10], 1.0, 0.3, 0.01, &mut [0.0]).is_err());
    }

    #[test]
    fn test_lexical_and_bitmap_wrappers() {
        let mut ids = [0u32; 4];
        let mut scores = [0.0f32; 4];
        let n = topk_merge(
            &[1, 2],
            &[2.0, 1.0],
            &[2, 3],
            &[2.0, 0.5],
            4,
            &mut ids,
            &mut scores,
        )
        .unwrap();
        assert_eq!(&ids[..n], &[1, 2, 3]);

        let a = [0b1011u64];
        let b = [0b1101u64];
        let mut dst = [0u64];
        bitmap_and(&mut dst, &a, &b).unwrap();
        assert_eq!(dst[0], 0b1001);
        assert_eq!(bitmap_popcount(&dst), 2);
        let mut out = [0u32; 4];
        assert_eq!(bitmap_iterate(&dst, &mut out), 2);
        assert_eq!(&out[..2], &[0, 3]);
    }

    #[test]
    fn test_tensor_wrappers() {
        let a = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0];
        let mut c = [0.0f32; 4];
        f32_matmul(&a, &b, &mut c, 2, 2, 3).unwrap();
        assert!((c[0] - 4.0).abs() < 1e-5 && (c[1] - 5.0).abs() < 1e-5);
        assert!((c[2] - 10.0).abs() < 1e-5 && (c[3] - 11.0).abs() < 1e-5);

        let b_t = [1.0f32, 0.0, 1.0, 0.0, 1.0, 1.0];
        f32_matmul_nt(&a, &b_t, &mut c, 2, 2, 3).unwrap();
        assert!((c[0] - 4.0).abs() < 1e-5 && (c[1] - 5.0).abs() < 1e-5);

        let mut qa = [0i8; 6];
        let mut sa = [0.0f32; 2];
        quantize_i8_rows(&a, 2, 3, &mut qa, &mut sa).unwrap();
        let qb = [10i8, 20, -10, 0, 5, 5];
        let sb = [0.1f32, 0.2f32];
        let bias = [0.5f32, -0.5f32];
        let mut qi32 = [0i32; 4];
        i8_matmul_i32(&qa, &qb, &mut qi32, 2, 2, 3).unwrap();
        i8_matmul_q(&qa, &sa, &qb, &sb, Some(&bias), &mut c, 2, 2, 3).unwrap();
        assert!((c[0] - (qi32[0] as f32 * sa[0] * sb[0] + bias[0])).abs() < 1e-5);

        let mut ln_out = [0.0f32; 6];
        f32_layernorm(&a, None, None, &mut ln_out, 2, 3, 1e-12).unwrap();
        assert!((ln_out[0] + 1.2247449).abs() < 1e-4);

        let mut sm = [1.0f32, 2.0, 3.0];
        f32_softmax_inplace(&mut sm, 1, 3).unwrap();
        assert!((sm.iter().sum::<f32>() - 1.0).abs() < 1e-5);

        let mut g = [0.0f32, 1.0, -1.0];
        f32_gelu_inplace(&mut g);
        assert!(g[0].abs() < 1e-6 && (g[1] - 0.8413447).abs() < 1e-4);

        let q = [1.0f32, 0.0, 0.0, 1.0];
        let k = [1.0f32, 0.0, 0.0, 1.0];
        let v = [1.0f32, 2.0, 3.0, 4.0];
        let mask = [0.0f32, -1e9];
        let mut out = [0.0f32; 4];
        let mut scr = [0.0f32; 4];
        f32_sdpa(
            &q,
            &k,
            &v,
            Some((&mask, 0)),
            &mut out,
            &mut scr,
            2,
            2,
            2,
            0.5,
        )
        .unwrap();
        assert!((out[0] - 1.0).abs() < 1e-4 && (out[1] - 2.0).abs() < 1e-4);

        assert!(f32_matmul(&a[..5], &b, &mut c, 2, 2, 3).is_err());
        assert!(i8_matmul_q(&qa, &sa[..1], &qb, &sb, None, &mut c, 2, 2, 3).is_err());
    }
}

pub fn f32_matmul(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) -> Result<(), KernelError> {
    let mk = m
        .checked_mul(k)
        .ok_or(KernelError::InvalidLength("m*k overflow"))?;
    let kn = k
        .checked_mul(n)
        .ok_or(KernelError::InvalidLength("k*n overflow"))?;
    let mn = m
        .checked_mul(n)
        .ok_or(KernelError::InvalidLength("m*n overflow"))?;
    if a.len() < mk || b.len() < kn || c.len() < mn {
        return Err(KernelError::BufferTooSmall("matmul buffer too small"));
    }
    #[cfg(not(miri))]
    {
        ffi::ensure_init();
        // SAFETY: Slice lengths were checked against m*k, k*n, and m*n above.
        unsafe { ffi::kr_f32_matmul(a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), m, n, k) };
    }
    #[cfg(miri)]
    {
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for p in 0..k {
                    acc += a[i * k + p] * b[p * n + j];
                }
                c[i * n + j] = acc;
            }
        }
    }
    Ok(())
}

pub fn f32_matmul_nt(
    a: &[f32],
    b_t: &[f32],
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) -> Result<(), KernelError> {
    let mk = m
        .checked_mul(k)
        .ok_or(KernelError::InvalidLength("m*k overflow"))?;
    let nk = n
        .checked_mul(k)
        .ok_or(KernelError::InvalidLength("n*k overflow"))?;
    let mn = m
        .checked_mul(n)
        .ok_or(KernelError::InvalidLength("m*n overflow"))?;
    if a.len() < mk || b_t.len() < nk || c.len() < mn {
        return Err(KernelError::BufferTooSmall("matmul_nt buffer too small"));
    }
    #[cfg(not(miri))]
    {
        ffi::ensure_init();
        // SAFETY: Slice lengths were checked against m*k, n*k, and m*n above.
        unsafe { ffi::kr_f32_matmul_nt(a.as_ptr(), b_t.as_ptr(), c.as_mut_ptr(), m, n, k) };
    }
    #[cfg(miri)]
    {
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for p in 0..k {
                    acc += a[i * k + p] * b_t[j * k + p];
                }
                c[i * n + j] = acc;
            }
        }
    }
    Ok(())
}

pub fn i8_matmul_i32(
    a: &[i8],
    b_t: &[i8],
    c: &mut [i32],
    m: usize,
    n: usize,
    k: usize,
) -> Result<(), KernelError> {
    let mk = m
        .checked_mul(k)
        .ok_or(KernelError::InvalidLength("m*k overflow"))?;
    let nk = n
        .checked_mul(k)
        .ok_or(KernelError::InvalidLength("n*k overflow"))?;
    let mn = m
        .checked_mul(n)
        .ok_or(KernelError::InvalidLength("m*n overflow"))?;
    if a.len() < mk || b_t.len() < nk || c.len() < mn {
        return Err(KernelError::BufferTooSmall(
            "i8_matmul_i32 buffer too small",
        ));
    }
    #[cfg(not(miri))]
    {
        ffi::ensure_init();
        // SAFETY: Slice lengths were checked against m*k, n*k, and m*n above.
        unsafe { ffi::kr_i8_matmul_i32(a.as_ptr(), b_t.as_ptr(), c.as_mut_ptr(), m, n, k) };
    }
    #[cfg(miri)]
    {
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0i32;
                for p in 0..k {
                    acc += (a[i * k + p] as i32) * (b_t[j * k + p] as i32);
                }
                c[i * n + j] = acc;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn i8_matmul_q(
    a: &[i8],
    a_scales: &[f32],
    b_t: &[i8],
    b_scales: &[f32],
    bias: Option<&[f32]>,
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) -> Result<(), KernelError> {
    let mk = m
        .checked_mul(k)
        .ok_or(KernelError::InvalidLength("m*k overflow"))?;
    let nk = n
        .checked_mul(k)
        .ok_or(KernelError::InvalidLength("n*k overflow"))?;
    let mn = m
        .checked_mul(n)
        .ok_or(KernelError::InvalidLength("m*n overflow"))?;
    if a.len() < mk || a_scales.len() < m || b_t.len() < nk || b_scales.len() < n || c.len() < mn {
        return Err(KernelError::BufferTooSmall("i8_matmul_q buffer too small"));
    }
    if let Some(b) = bias {
        if b.len() < n {
            return Err(KernelError::BufferTooSmall("bias smaller than n"));
        }
    }
    #[cfg(not(miri))]
    {
        ffi::ensure_init();
        let bias_ptr = bias.map_or(std::ptr::null(), |b| b.as_ptr());
        // SAFETY: All matrix, scale, and optional bias slice lengths were checked above.
        unsafe {
            ffi::kr_i8_matmul_q(
                a.as_ptr(),
                a_scales.as_ptr(),
                b_t.as_ptr(),
                b_scales.as_ptr(),
                bias_ptr,
                c.as_mut_ptr(),
                m,
                n,
                k,
            )
        };
    }
    #[cfg(miri)]
    {
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0i32;
                for p in 0..k {
                    acc += (a[i * k + p] as i32) * (b_t[j * k + p] as i32);
                }
                c[i * n + j] =
                    (acc as f32) * (a_scales[i] * b_scales[j]) + bias.map_or(0.0, |b| b[j]);
            }
        }
    }
    Ok(())
}

pub fn quantize_i8_rows(
    src: &[f32],
    rows: usize,
    dim: usize,
    dst: &mut [i8],
    out_scales: &mut [f32],
) -> Result<(), KernelError> {
    let total = rows
        .checked_mul(dim)
        .ok_or(KernelError::InvalidLength("rows*dim overflow"))?;
    if src.len() < total || dst.len() < total || out_scales.len() < rows {
        return Err(KernelError::BufferTooSmall(
            "quantize_i8_rows buffer too small",
        ));
    }
    #[cfg(not(miri))]
    {
        ffi::ensure_init();
        // SAFETY: Slice lengths were checked against rows*dim and rows above.
        unsafe {
            ffi::kr_quantize_i8_rows(
                src.as_ptr(),
                rows,
                dim,
                dst.as_mut_ptr(),
                out_scales.as_mut_ptr(),
            )
        };
    }
    #[cfg(miri)]
    {
        for r in 0..rows {
            let s = &src[r * dim..(r + 1) * dim];
            let d = &mut dst[r * dim..(r + 1) * dim];
            let max_abs = s.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            if max_abs == 0.0 || !max_abs.is_finite() {
                out_scales[r] = 1.0;
                d.fill(0);
            } else {
                let scale = max_abs / 127.0;
                let inv = 1.0 / scale;
                for (i, &v) in s.iter().enumerate() {
                    d[i] = (v * inv).round().clamp(-127.0, 127.0) as i8;
                }
                out_scales[r] = scale;
            }
        }
    }
    Ok(())
}

pub fn f32_layernorm(
    x: &[f32],
    gamma: Option<&[f32]>,
    beta: Option<&[f32]>,
    out: &mut [f32],
    rows: usize,
    dim: usize,
    eps: f32,
) -> Result<(), KernelError> {
    let total = rows
        .checked_mul(dim)
        .ok_or(KernelError::InvalidLength("rows*dim overflow"))?;
    if x.len() < total || out.len() < total {
        return Err(KernelError::BufferTooSmall("layernorm buffer too small"));
    }
    if let Some(g) = gamma {
        if g.len() < dim {
            return Err(KernelError::BufferTooSmall("gamma smaller than dim"));
        }
    }
    if let Some(b) = beta {
        if b.len() < dim {
            return Err(KernelError::BufferTooSmall("beta smaller than dim"));
        }
    }
    #[cfg(not(miri))]
    {
        ffi::ensure_init();
        let gp = gamma.map_or(std::ptr::null(), |g| g.as_ptr());
        let bp = beta.map_or(std::ptr::null(), |b| b.as_ptr());
        // SAFETY: x, out, and optional gamma/beta lengths were checked above.
        unsafe { ffi::kr_f32_layernorm(x.as_ptr(), gp, bp, out.as_mut_ptr(), rows, dim, eps) };
    }
    #[cfg(miri)]
    {
        if rows > 0 && dim > 0 {
            let inv_dim = 1.0 / (dim as f32);
            for r in 0..rows {
                let xr = &x[r * dim..(r + 1) * dim];
                let orow = &mut out[r * dim..(r + 1) * dim];
                let mean = xr.iter().sum::<f32>() * inv_dim;
                let var = xr.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() * inv_dim;
                let inv_std = 1.0 / (var + eps).sqrt();
                for j in 0..dim {
                    let mut v = (xr[j] - mean) * inv_std;
                    if let Some(g) = gamma {
                        v *= g[j];
                    }
                    if let Some(b) = beta {
                        v += b[j];
                    }
                    orow[j] = v;
                }
            }
        }
    }
    Ok(())
}

pub fn f32_softmax(
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
) -> Result<(), KernelError> {
    let total = rows
        .checked_mul(cols)
        .ok_or(KernelError::InvalidLength("rows*cols overflow"))?;
    if x.len() < total || out.len() < total {
        return Err(KernelError::BufferTooSmall("softmax buffer too small"));
    }
    #[cfg(not(miri))]
    {
        ffi::ensure_init();
        // SAFETY: x and out lengths were checked against rows*cols above.
        unsafe { ffi::kr_f32_softmax(x.as_ptr(), out.as_mut_ptr(), rows, cols) };
    }
    #[cfg(miri)]
    {
        for r in 0..rows {
            if cols == 0 {
                break;
            }
            let xr = &x[r * cols..(r + 1) * cols];
            let orow = &mut out[r * cols..(r + 1) * cols];
            let max_v = xr.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            if !max_v.is_finite() && max_v < 0.0 {
                orow.fill(0.0);
                continue;
            }
            let mut sum = 0.0f32;
            for j in 0..cols {
                let d = xr[j] - max_v;
                let e = if d < -88.37626 { 0.0 } else { d.exp() };
                orow[j] = e;
                sum += e;
            }
            let inv = if sum > 0.0 && sum.is_finite() {
                1.0 / sum
            } else {
                0.0
            };
            for v in orow.iter_mut() {
                *v *= inv;
            }
        }
    }
    Ok(())
}

pub fn f32_softmax_inplace(buf: &mut [f32], rows: usize, cols: usize) -> Result<(), KernelError> {
    let total = rows
        .checked_mul(cols)
        .ok_or(KernelError::InvalidLength("rows*cols overflow"))?;
    if buf.len() < total {
        return Err(KernelError::BufferTooSmall(
            "softmax_inplace buffer too small",
        ));
    }
    #[cfg(not(miri))]
    {
        ffi::ensure_init();
        // SAFETY: kr_f32_softmax explicitly supports in-place (out == x) and length was checked.
        unsafe { ffi::kr_f32_softmax(buf.as_ptr(), buf.as_mut_ptr(), rows, cols) };
    }
    #[cfg(miri)]
    {
        for r in 0..rows {
            if cols == 0 {
                break;
            }
            let row = &mut buf[r * cols..(r + 1) * cols];
            let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            if !max_v.is_finite() && max_v < 0.0 {
                row.fill(0.0);
                continue;
            }
            let mut sum = 0.0f32;
            for v in row.iter_mut() {
                let d = *v - max_v;
                let e = if d < -88.37626 { 0.0 } else { d.exp() };
                *v = e;
                sum += e;
            }
            let inv = if sum > 0.0 && sum.is_finite() {
                1.0 / sum
            } else {
                0.0
            };
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
    }
    Ok(())
}

pub fn f32_gelu(x: &[f32], out: &mut [f32]) -> Result<(), KernelError> {
    if out.len() < x.len() {
        return Err(KernelError::BufferTooSmall("gelu out smaller than x"));
    }
    #[cfg(not(miri))]
    {
        ffi::ensure_init();
        // SAFETY: out.len() >= x.len() checked above.
        unsafe { ffi::kr_f32_gelu(x.as_ptr(), out.as_mut_ptr(), x.len()) };
    }
    #[cfg(miri)]
    {
        for (i, &v) in x.iter().enumerate() {
            let z = v * 0.707_106_77_f32;
            let az = z.abs();
            let t = 1.0 / (1.0 + 0.327_591_1 * az);
            let poly = ((((1.061_405_4 * t - 1.453_152) * t + 1.421_413_7) * t - 0.284_496_75) * t
                + 0.254_829_6)
                * t;
            let erf_abs = 1.0 - poly * (-az * az).exp();
            let erf_z = if z < 0.0 { -erf_abs } else { erf_abs };
            out[i] = 0.5 * v * (1.0 + erf_z);
        }
    }
    Ok(())
}

pub fn f32_gelu_inplace(buf: &mut [f32]) {
    #[cfg(not(miri))]
    {
        ffi::ensure_init();
        // SAFETY: kr_f32_gelu explicitly supports in-place (out == x) over buf.len().
        unsafe { ffi::kr_f32_gelu(buf.as_ptr(), buf.as_mut_ptr(), buf.len()) };
    }
    #[cfg(miri)]
    {
        for v in buf.iter_mut() {
            let x = *v;
            let z = x * 0.707_106_77_f32;
            let az = z.abs();
            let t = 1.0 / (1.0 + 0.327_591_1 * az);
            let poly = ((((1.061_405_4 * t - 1.453_152) * t + 1.421_413_7) * t - 0.284_496_75) * t
                + 0.254_829_6)
                * t;
            let erf_abs = 1.0 - poly * (-az * az).exp();
            let erf_z = if z < 0.0 { -erf_abs } else { erf_abs };
            *v = 0.5 * x * (1.0 + erf_z);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn f32_sdpa(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    attn_mask: Option<(&[f32], usize)>,
    out: &mut [f32],
    scratch: &mut [f32],
    seq_q: usize,
    seq_k: usize,
    head_dim: usize,
    scale: f32,
) -> Result<(), KernelError> {
    let q_len = seq_q
        .checked_mul(head_dim)
        .ok_or(KernelError::InvalidLength("seq_q*hd overflow"))?;
    let k_len = seq_k
        .checked_mul(head_dim)
        .ok_or(KernelError::InvalidLength("seq_k*hd overflow"))?;
    let s_len = seq_q
        .checked_mul(seq_k)
        .ok_or(KernelError::InvalidLength("seq_q*seq_k overflow"))?;
    if q.len() < q_len
        || k.len() < k_len
        || v.len() < k_len
        || out.len() < q_len
        || scratch.len() < s_len
    {
        return Err(KernelError::BufferTooSmall("sdpa buffer too small"));
    }
    let (mask_ptr, mask_stride) = if let Some((m, stride)) = attn_mask {
        let needed = if seq_q == 0 || seq_k == 0 {
            0
        } else {
            (seq_q - 1)
                .checked_mul(stride)
                .and_then(|x| x.checked_add(seq_k))
                .ok_or(KernelError::InvalidLength("mask stride overflow"))?
        };
        if m.len() < needed {
            return Err(KernelError::BufferTooSmall("attn_mask too small"));
        }
        (m.as_ptr(), stride)
    } else {
        (std::ptr::null(), 0)
    };
    #[cfg(not(miri))]
    {
        ffi::ensure_init();
        // SAFETY: All tensor, mask, out, and scratch lengths were checked above.
        unsafe {
            ffi::kr_f32_sdpa(
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                mask_ptr,
                mask_stride,
                out.as_mut_ptr(),
                scratch.as_mut_ptr(),
                seq_q,
                seq_k,
                head_dim,
                scale,
            )
        };
    }
    #[cfg(miri)]
    {
        let _ = (mask_ptr, mask_stride);
        if seq_q > 0 && head_dim > 0 {
            if seq_k == 0 {
                out[..q_len].fill(0.0);
                return Ok(());
            }
            f32_matmul_nt(q, k, scratch, seq_q, seq_k, head_dim)?;
            for i in 0..seq_q {
                for j in 0..seq_k {
                    let mval = attn_mask.map_or(0.0, |(m, st)| m[i * st + j]);
                    scratch[i * seq_k + j] = scratch[i * seq_k + j] * scale + mval;
                }
            }
            f32_softmax_inplace(scratch, seq_q, seq_k)?;
            f32_matmul(scratch, v, out, seq_q, head_dim, seq_k)?;
        }
    }
    Ok(())
}

/// Maximum supported MaxSim dimension (`133120`, largest multiple of 64 where
/// `133120 * 127 * 127 = 2,147,092,480 <= i32::MAX`).
pub const MAX_MAXSIM_DIM: usize = 133_120;

/// Scalar reference MaxSim over quantized int8 token vectors (`[-127, 127]`) with per-token f32 scales.
pub fn i8_maxsim_scalar_ref(
    q_vecs: &[i8],
    q_scales: &[f32],
    n_q: usize,
    d_vecs: &[i8],
    d_scales: &[f32],
    n_d: usize,
    padded_dim: usize,
) -> Result<f32, KernelError> {
    if padded_dim > MAX_MAXSIM_DIM {
        return Err(KernelError::InvalidLength(
            "padded_dim exceeds MAX_MAXSIM_DIM (133120)",
        ));
    }
    if n_q == 0 || n_d == 0 || padded_dim == 0 {
        return Ok(0.0);
    }
    let q_need = n_q
        .checked_mul(padded_dim)
        .ok_or(KernelError::InvalidLength("q_vecs overflow"))?;
    let d_need = n_d
        .checked_mul(padded_dim)
        .ok_or(KernelError::InvalidLength("d_vecs overflow"))?;
    if q_vecs.len() < q_need
        || q_scales.len() < n_q
        || d_vecs.len() < d_need
        || d_scales.len() < n_d
    {
        return Err(KernelError::BufferTooSmall("maxsim input slice too small"));
    }
    if q_vecs[..q_need].contains(&i8::MIN) || d_vecs[..d_need].contains(&i8::MIN) {
        return Err(KernelError::InvalidLength(
            "int8 -128 is forbidden in maxsim",
        ));
    }
    if q_scales[..n_q].iter().any(|&s| !s.is_finite() || s <= 0.0)
        || d_scales[..n_d].iter().any(|&s| !s.is_finite() || s <= 0.0)
    {
        return Err(KernelError::InvalidLength("invalid maxsim scale"));
    }

    let mut total = 0.0f64;
    for qi in 0..n_q {
        let q = &q_vecs[qi * padded_dim..(qi + 1) * padded_dim];
        let qsc = f64::from(q_scales[qi]);
        let mut best = f64::NEG_INFINITY;
        for dj in 0..n_d {
            let d = &d_vecs[dj * padded_dim..(dj + 1) * padded_dim];
            let mut dot = 0i32;
            for k in 0..padded_dim {
                dot += i32::from(q[k]) * i32::from(d[k]);
            }
            let sim = f64::from(dot) * (qsc * f64::from(d_scales[dj]));
            if sim > best {
                best = sim;
            }
        }
        total += best;
    }
    Ok(total.clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32)
}

/// Computes `MaxSim(Q, D) = sum_i max_j dot(q_i, d_j)` with runtime ISA dispatch (AVX2/scalar).
pub fn i8_maxsim(
    q_vecs: &[i8],
    q_scales: &[f32],
    n_q: usize,
    d_vecs: &[i8],
    d_scales: &[f32],
    n_d: usize,
    padded_dim: usize,
) -> Result<f32, KernelError> {
    if padded_dim > MAX_MAXSIM_DIM {
        return Err(KernelError::InvalidLength(
            "padded_dim exceeds MAX_MAXSIM_DIM (133120)",
        ));
    }
    if n_q == 0 || n_d == 0 || padded_dim == 0 {
        return Ok(0.0);
    }
    let q_need = n_q
        .checked_mul(padded_dim)
        .ok_or(KernelError::InvalidLength("q_vecs overflow"))?;
    let d_need = n_d
        .checked_mul(padded_dim)
        .ok_or(KernelError::InvalidLength("d_vecs overflow"))?;
    if q_vecs.len() < q_need
        || q_scales.len() < n_q
        || d_vecs.len() < d_need
        || d_scales.len() < n_d
    {
        return Err(KernelError::BufferTooSmall("maxsim input slice too small"));
    }
    if q_vecs[..q_need].contains(&i8::MIN) || d_vecs[..d_need].contains(&i8::MIN) {
        return Err(KernelError::InvalidLength(
            "int8 -128 is forbidden in maxsim",
        ));
    }
    if q_scales[..n_q].iter().any(|&s| !s.is_finite() || s <= 0.0)
        || d_scales[..n_d].iter().any(|&s| !s.is_finite() || s <= 0.0)
    {
        return Err(KernelError::InvalidLength("invalid maxsim scale"));
    }

    #[cfg(not(miri))]
    {
        ffi::ensure_init();
        // SAFETY: All slice bounds (q_need, n_q, d_need, n_d) and [-127, 127] range are validated above.
        Ok(unsafe {
            ffi::kr_i8_maxsim(
                q_vecs.as_ptr(),
                q_scales.as_ptr(),
                n_q,
                d_vecs.as_ptr(),
                d_scales.as_ptr(),
                n_d,
                padded_dim,
            )
        })
    }
    #[cfg(miri)]
    {
        i8_maxsim_scalar_ref(q_vecs, q_scales, n_q, d_vecs, d_scales, n_d, padded_dim)
    }
}

/// Zero-copy `i8_maxsim` accepting raw `&[u8]` document token bytes (as stored in section 33).
pub fn i8_maxsim_bytes(
    q_vecs: &[i8],
    q_scales: &[f32],
    n_q: usize,
    d_vecs_u8: &[u8],
    d_scales: &[f32],
    n_d: usize,
    padded_dim: usize,
) -> Result<f32, KernelError> {
    if n_q == 0 || n_d == 0 || padded_dim == 0 {
        return Ok(0.0);
    }
    let d_need = n_d
        .checked_mul(padded_dim)
        .ok_or(KernelError::InvalidLength("d_vecs overflow"))?;
    if d_vecs_u8.len() < d_need {
        return Err(KernelError::BufferTooSmall("d_vecs_u8 too small"));
    }
    // SAFETY: u8 and i8 have identical size (1) and alignment (1); i8_maxsim validates [-127, 127] range.
    let d_vecs_i8 =
        unsafe { std::slice::from_raw_parts(d_vecs_u8.as_ptr() as *const i8, d_vecs_u8.len()) };
    i8_maxsim(q_vecs, q_scales, n_q, d_vecs_i8, d_scales, n_d, padded_dim)
}

#[cfg(test)]
mod maxsim_tests {
    use super::*;

    #[test]
    fn test_maxsim_edge_cases_and_parity() {
        assert_eq!(i8_maxsim(&[], &[], 0, &[1], &[1.0], 1, 64).unwrap(), 0.0);
        assert_eq!(i8_maxsim(&[1], &[1.0], 1, &[], &[], 0, 64).unwrap(), 0.0);
        assert_eq!(i8_maxsim(&[1], &[1.0], 1, &[1], &[1.0], 1, 0).unwrap(), 0.0);

        // -128 forbidden
        assert!(i8_maxsim(&[-128], &[1.0], 1, &[1], &[1.0], 1, 1).is_err());
        assert!(i8_maxsim(&[1], &[1.0], 1, &[-128], &[1.0], 1, 1).is_err());
        // Invalid scales rejected
        assert!(i8_maxsim(&[1], &[0.0], 1, &[1], &[1.0], 1, 1).is_err());
        assert!(i8_maxsim(&[1], &[f32::NAN], 1, &[1], &[1.0], 1, 1).is_err());

        // Differential parity vs scalar reference across odd & padded dims + varying scales
        let q: Vec<i8> = (0..3 * 65)
            .map(|i| ((i * 17) % 255) as i8)
            .map(|x| if x == -128 { 0 } else { x })
            .collect();
        let d: Vec<i8> = (0..5 * 65)
            .map(|i| ((i * 31) % 255) as i8)
            .map(|x| if x == -128 { 0 } else { x })
            .collect();
        let qs = [0.05f32, 0.2, 0.7];
        let ds = [0.01f32, 0.3, 0.9, 0.02, 0.5];
        let got = i8_maxsim(&q, &qs, 3, &d, &ds, 5, 65).unwrap();
        let exp = i8_maxsim_scalar_ref(&q, &qs, 3, &d, &ds, 5, 65).unwrap();
        assert!((got - exp).abs() <= 1e-5, "got={got} exp={exp}");

        let d_u8: Vec<u8> = d.iter().map(|&x| x as u8).collect();
        let got_b = i8_maxsim_bytes(&q, &qs, 3, &d_u8, &ds, 5, 65).unwrap();
        assert!((got_b - exp).abs() <= 1e-5);

        // Enforce MAX_MAXSIM_DIM (133120) boundary & finite scale overflow clamping
        assert!(i8_maxsim(&[], &[], 0, &[], &[], 0, MAX_MAXSIM_DIM + 1).is_err());
        assert!(i8_maxsim_scalar_ref(&[], &[], 0, &[], &[], 0, MAX_MAXSIM_DIM + 1).is_err());
        let z = vec![0i8; 64];
        assert_eq!(
            i8_maxsim(&z, &[f32::MAX], 1, &z, &[f32::MAX], 1, 64).unwrap(),
            0.0
        );
        let ones = vec![1i8; 64];
        assert_eq!(
            i8_maxsim(&ones, &[f32::MAX], 1, &ones, &[f32::MAX], 1, 64).unwrap(),
            f32::MAX
        );
        #[cfg(not(miri))]
        {
            let max_q = vec![127i8; MAX_MAXSIM_DIM];
            let max_d = vec![127i8; MAX_MAXSIM_DIM];
            let neg_d = vec![-127i8; MAX_MAXSIM_DIM];
            assert_eq!(
                i8_maxsim(&max_q, &[1.0], 1, &max_d, &[1.0], 1, MAX_MAXSIM_DIM).unwrap(),
                i8_maxsim_scalar_ref(&max_q, &[1.0], 1, &max_d, &[1.0], 1, MAX_MAXSIM_DIM).unwrap()
            );
            assert_eq!(
                i8_maxsim(&max_q, &[1.0], 1, &neg_d, &[1.0], 1, MAX_MAXSIM_DIM).unwrap(),
                i8_maxsim_scalar_ref(&max_q, &[1.0], 1, &neg_d, &[1.0], 1, MAX_MAXSIM_DIM).unwrap()
            );
        }
    }
}
