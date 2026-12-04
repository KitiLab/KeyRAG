//! Stable C ABI (`keyrag.h`) for KeyRAG Phase 1.

use std::ffi::{c_char, CStr};
use std::path::Path;
use std::slice;

use kr_engine::lifecycle::{verify_dir, AddDoc, IndexHandle, LifecycleConfig};
use kr_engine::{QueryError, QueryHit, QueryScratch, QuerySpec, SearchMode};
use kr_format::FormatError;

pub const KR_ABI_VERSION_MAJOR: u32 = 0;
pub const KR_ABI_VERSION_MINOR: u32 = 1;
pub const KR_ABI_VERSION_PATCH: u32 = 0;

/// Opaque index handle owned by C callers until `kr_close`.
pub struct KrIndex {
    inner: IndexHandle,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KrStatus {
    Ok = 0,
    Null = 1,
    InvalidArg = 2,
    Io = 3,
    Corrupt = 4,
    NotFound = 5,
    BufferTooSmall = 6,
    Locked = 7,
    Internal = 255,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KrHit {
    pub external_id: [c_char; 256],
    pub score: f32,
    pub lexical_rank: u32,
    pub dense_rank: u32,
    pub local_id: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct KrStats {
    pub generation: u64,
    pub num_chunks: u64,
    pub num_live: u64,
    pub num_segments: u32,
    pub dimension: u32,
    pub buffer_len: u32,
}

fn map_format_err(e: FormatError) -> KrStatus {
    match e {
        FormatError::Io(ioe) => match ioe.kind() {
            std::io::ErrorKind::NotFound => KrStatus::NotFound,
            std::io::ErrorKind::WouldBlock => KrStatus::Locked,
            _ => KrStatus::Io,
        },
        FormatError::InvalidInput(_) => KrStatus::InvalidArg,
        _ => KrStatus::Corrupt,
    }
}

unsafe fn cstr_to_str<'a>(p: *const c_char) -> Result<&'a str, KrStatus> {
    if p.is_null() {
        return Err(KrStatus::Null);
    }
    // SAFETY: Caller guarantees non-null valid NUL-terminated C string pointer.
    unsafe { CStr::from_ptr(p) }
        .to_str()
        .map_err(|_| KrStatus::InvalidArg)
}

#[no_mangle]
pub extern "C" fn kr_open(
    dir: *const c_char,
    dimension: u32,
    open_mode: i32,
    out_handle: *mut *mut KrIndex,
) -> KrStatus {
    if out_handle.is_null() {
        return KrStatus::Null;
    }
    // SAFETY: Non-null C string validated by `cstr_to_str`.
    let Ok(dir_str) = (unsafe { cstr_to_str(dir) }) else {
        return KrStatus::InvalidArg;
    };
    let cfg = LifecycleConfig {
        dimension: if dimension == 0 {
            384
        } else {
            dimension as usize
        },
        open_mode: open_mode != 0,
        ..Default::default()
    };
    match IndexHandle::open_or_create(Path::new(dir_str), cfg) {
        Ok(inner) => {
            let boxed = Box::new(KrIndex { inner });
            // SAFETY: Caller guarantees valid writable `out_handle` pointer.
            unsafe {
                *out_handle = Box::into_raw(boxed);
            }
            KrStatus::Ok
        }
        Err(e) => map_format_err(e),
    }
}

#[no_mangle]
pub extern "C" fn kr_close(handle: *mut KrIndex) {
    if !handle.is_null() {
        // SAFETY: `handle` was allocated by `Box::into_raw` in `kr_open` and not yet freed.
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}

#[no_mangle]
pub extern "C" fn kr_add(
    handle: *mut KrIndex,
    external_id: *const c_char,
    title: *const c_char,
    text: *const c_char,
    vector: *const f32,
    vector_len: u32,
) -> KrStatus {
    if handle.is_null() {
        return KrStatus::Null;
    }
    // SAFETY: `handle` is non-null and valid for the duration of this call.
    let idx = unsafe { &*handle };
    // SAFETY: Caller provides valid NUL-terminated strings for non-null pointers.
    let Ok(eid) = (unsafe { cstr_to_str(external_id) }) else {
        return KrStatus::InvalidArg;
    };
    // SAFETY: Caller provides valid NUL-terminated C string for `text`.
    let Ok(body) = (unsafe { cstr_to_str(text) }) else {
        return KrStatus::InvalidArg;
    };
    let title_opt = if title.is_null() {
        None
    } else {
        // SAFETY: Non-null C string validated.
        match unsafe { cstr_to_str(title) } {
            Ok(s) => Some(s.to_string()),
            Err(e) => return e,
        }
    };
    let vec_opt = if vector.is_null() {
        if vector_len != 0 {
            return KrStatus::Null;
        }
        None
    } else {
        // SAFETY: Caller guarantees `vector` points to `vector_len` readable f32 elements.
        let sl = unsafe { slice::from_raw_parts(vector, vector_len as usize) };
        Some(sl.to_vec())
    };
    let doc = AddDoc {
        external_id: eid.to_string(),
        title: title_opt,
        text: body.to_string(),
        vector: vec_opt,
        group_ids: Vec::new(),
        is_public: true,
        columns: Vec::new(),
    };
    match idx.inner.add(doc) {
        Ok(()) => KrStatus::Ok,
        Err(e) => map_format_err(e),
    }
}

#[no_mangle]
pub extern "C" fn kr_delete(handle: *mut KrIndex, external_id: *const c_char) -> KrStatus {
    if handle.is_null() {
        return KrStatus::Null;
    }
    // SAFETY: Non-null `handle` valid during call.
    let idx = unsafe { &*handle };
    // SAFETY: Non-null C string validated.
    let Ok(eid) = (unsafe { cstr_to_str(external_id) }) else {
        return KrStatus::InvalidArg;
    };
    match idx.inner.delete(eid) {
        Ok(()) => KrStatus::Ok,
        Err(e) => map_format_err(e),
    }
}

#[no_mangle]
pub extern "C" fn kr_flush(handle: *mut KrIndex) -> KrStatus {
    if handle.is_null() {
        return KrStatus::Null;
    }
    // SAFETY: Non-null `handle` valid during call.
    let idx = unsafe { &*handle };
    match idx.inner.flush() {
        Ok(()) => KrStatus::Ok,
        Err(e) => map_format_err(e),
    }
}

#[no_mangle]
pub extern "C" fn kr_query(
    handle: *const KrIndex,
    text: *const c_char,
    vector: *const f32,
    vector_len: u32,
    k: u32,
    mode: u32,
    out_hits: *mut KrHit,
    out_cap: u32,
    out_len: *mut u32,
) -> KrStatus {
    if handle.is_null() || out_len.is_null() || (out_cap > 0 && out_hits.is_null()) {
        return KrStatus::Null;
    }
    // SAFETY: Non-null `handle` valid during call.
    let idx = unsafe { &*handle };
    let qtext = if text.is_null() {
        ""
    } else {
        // SAFETY: Non-null C string validated.
        match unsafe { cstr_to_str(text) } {
            Ok(s) => s,
            Err(e) => return e,
        }
    };
    let qvec = if vector.is_null() {
        if vector_len != 0 {
            return KrStatus::Null;
        }
        None
    } else {
        // SAFETY: Caller guarantees `vector` points to `vector_len` readable floats.
        Some(unsafe { slice::from_raw_parts(vector, vector_len as usize) })
    };
    let smode = match mode {
        0 => SearchMode::Hybrid,
        1 => SearchMode::Lexical,
        2 => SearchMode::Dense,
        _ => return KrStatus::InvalidArg,
    };

    let snap = idx.inner.snapshot_arc();
    let mut scratch = QueryScratch::for_engine(&snap);
    let cap = out_cap as usize;
    let mut hits = vec![QueryHit::with_capacity(64); cap.max(k as usize)];
    let spec = QuerySpec {
        text: qtext,
        query_vector: qvec,
        principal: None,
        k: k as usize,
        mode: smode,
        ..Default::default()
    };
    let n = match snap.query(&spec, &mut scratch, &mut hits) {
        Ok(n) => n,
        Err(QueryError::BufferTooSmall { .. }) => return KrStatus::BufferTooSmall,
        Err(_) => return KrStatus::InvalidArg,
    };
    if n > cap {
        // SAFETY: `out_len` is non-null writable pointer.
        unsafe {
            *out_len = n as u32;
        }
        return KrStatus::BufferTooSmall;
    }
    // SAFETY: Caller guarantees `out_hits` is writable for `out_cap` `KrHit` items.
    let dst = unsafe { slice::from_raw_parts_mut(out_hits, cap) };
    for (slot, hit) in dst.iter_mut().zip(hits[..n].iter()) {
        let mut eid_buf = [0 as c_char; 256];
        let src_bytes = hit.external_id.as_bytes();
        let copy_len = src_bytes.len().min(255);
        for (d, &b) in eid_buf[..copy_len]
            .iter_mut()
            .zip(src_bytes[..copy_len].iter())
        {
            *d = b as c_char;
        }
        *slot = KrHit {
            external_id: eid_buf,
            score: hit.score,
            lexical_rank: hit.lexical_rank,
            dense_rank: hit.dense_rank,
            local_id: hit.local_id,
        };
    }
    // SAFETY: `out_len` is non-null writable pointer.
    unsafe {
        *out_len = n as u32;
    }
    KrStatus::Ok
}

#[no_mangle]
pub extern "C" fn kr_stats(handle: *const KrIndex, out_stats: *mut KrStats) -> KrStatus {
    if handle.is_null() || out_stats.is_null() {
        return KrStatus::Null;
    }
    // SAFETY: Non-null `handle` valid during call.
    let idx = unsafe { &*handle };
    match idx.inner.stats() {
        Ok(s) => {
            // SAFETY: Non-null writable `out_stats`.
            unsafe {
                *out_stats = KrStats {
                    generation: s.generation,
                    num_chunks: s.num_chunks,
                    num_live: s.num_live,
                    num_segments: s.num_segments as u32,
                    dimension: s.dimension as u32,
                    buffer_len: s.buffer_len as u32,
                };
            }
            KrStatus::Ok
        }
        Err(e) => map_format_err(e),
    }
}

#[no_mangle]
pub extern "C" fn kr_trace_dump(
    out_buf: *mut c_char,
    out_cap: u32,
    out_len: *mut u32,
) -> KrStatus {
    if out_len.is_null() || (out_cap > 0 && out_buf.is_null()) {
        return KrStatus::Null;
    }
    let msg = b"{\"status\":\"ok\"}\0";
    let need = (msg.len() - 1) as u32;
    // SAFETY: `out_len` is non-null writable pointer.
    unsafe {
        *out_len = need;
    }
    if (out_cap as usize) < msg.len() {
        return KrStatus::BufferTooSmall;
    }
    // SAFETY: Caller guarantees `out_buf` has `out_cap >= msg.len()` writable bytes.
    let dst = unsafe { slice::from_raw_parts_mut(out_buf, out_cap as usize) };
    for (d, &b) in dst[..msg.len()].iter_mut().zip(msg.iter()) {
        *d = b as c_char;
    }
    KrStatus::Ok
}

#[no_mangle]
pub extern "C" fn kr_version(major: *mut u32, minor: *mut u32, patch: *mut u32) {
    if !major.is_null() {
        // SAFETY: Non-null writable pointer.
        unsafe {
            *major = KR_ABI_VERSION_MAJOR;
        }
    }
    if !minor.is_null() {
        // SAFETY: Non-null writable pointer.
        unsafe {
            *minor = KR_ABI_VERSION_MINOR;
        }
    }
    if !patch.is_null() {
        // SAFETY: Non-null writable pointer.
        unsafe {
            *patch = KR_ABI_VERSION_PATCH;
        }
    }
}

#[no_mangle]
pub extern "C" fn kr_verify_index(dir: *const c_char, out_stats: *mut KrStats) -> KrStatus {
    // SAFETY: Non-null C string validated.
    let Ok(dir_str) = (unsafe { cstr_to_str(dir) }) else {
        return KrStatus::InvalidArg;
    };
    match verify_dir(Path::new(dir_str)) {
        Ok(rep) => {
            if !out_stats.is_null() {
                // SAFETY: Non-null writable `out_stats`.
                unsafe {
                    *out_stats = KrStats {
                        generation: rep.generation,
                        num_chunks: rep.total_chunks,
                        num_live: rep.live_docs,
                        num_segments: rep.segments_checked as u32,
                        dimension: 0,
                        buffer_len: 0,
                    };
                }
            }
            KrStatus::Ok
        }
        Err(e) => map_format_err(e),
    }
}
