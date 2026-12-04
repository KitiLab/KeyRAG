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
}
