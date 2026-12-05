//! Stable C ABI (keyrag.h) for KeyRAG Phase 1.
//!
//! # Contract
//!
//! Every symbol exported from this crate follows the same rules:
//!
//! - The entry point returns a `KrStatus`. Nothing unwinds across the ABI
//!   boundary: each `extern "C"` function runs its body inside
//!   `catch_unwind` and maps a panic onto `KrStatus::Internal`.
//! - Pointers and lengths are validated before they are dereferenced.
//! - Output buffers belong to the caller. When a buffer cannot hold the
//!   result, the required size is written to the length out-parameter and
//!   `KrStatus::BufferTooSmall` is returned; no partial output is produced.
//! - Queries read an immutable index snapshot, so several threads may run
//!   `kr_query` on the same handle at the same time.
//! - Optional per-hit values use a documented sentinel rather than a second
//!   out-parameter; see `KR_RANK_NONE`.
//!
//! The header is written by hand and is the normative description of this
//! crate. `scripts/ci/check-abi.sh` compares the two and fails the build when
//! they drift apart.

#![deny(unsafe_op_in_unsafe_fn)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

use std::ffi::{c_char, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::slice;
use std::sync::Mutex;

use kr_engine::lifecycle::{verify_dir, AddDoc, IndexHandle, LifecycleConfig};
use kr_engine::{QueryError, QueryHit, QueryScratch, QuerySpec, SearchMode, TraceEvent};
use kr_format::FormatError;
use kr_ingest::json::{to_json_string, JsonValue};

/// Major ABI version. Bumped on an incompatible change.
pub const KR_ABI_VERSION_MAJOR: u32 = 0;
/// Minor ABI version. Bumped when functions are added.
pub const KR_ABI_VERSION_MINOR: u32 = 3;
/// Patch ABI version. Bumped for backwards-compatible fixes.
pub const KR_ABI_VERSION_PATCH: u32 = 0;

/// Sentinel stored in an optional rank field when the retriever that would
/// fill it did not contribute a candidate for that hit.
///
/// The engine uses `0` internally for "no rank"; the C ABI cannot use `0`
/// because the C side must be able to tell "rank 0" from "no rank" without
/// reading the query mode, so the value is remapped onto this sentinel.
pub const KR_RANK_NONE: u32 = 0xFFFF_FFFF;

/// Largest `k` the engine accepts.
const KR_MAX_K: u32 = 100;

/// Longest external id the ABI can carry, excluding the NUL terminator.
const KR_MAX_ID_BYTES: usize = 255;

/// Status code returned by every function of the ABI.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KrStatus {
    /// The call succeeded.
    Ok = 0,
    /// A required pointer was null.
    Null = 1,
    /// An argument was out of range or malformed.
    InvalidArg = 2,
    /// An I/O error occurred.
    Io = 3,
    /// The index on disk is corrupt.
    Corrupt = 4,
    /// The requested object does not exist.
    NotFound = 5,
    /// The caller-owned buffer is too small; the required size was written out.
    BufferTooSmall = 6,
    /// The index directory is locked by another writer.
    Locked = 7,
    /// The index is restricted and the query carried no principal.
    PrincipalRequired = 8,
    /// An internal error occurred, including a caught panic.
    Internal = 255,
}

/// One result row returned by `kr_query`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KrHit {
    /// NUL-terminated external id, truncated at a character boundary.
    pub external_id: [c_char; 256],
    /// Fused score of the hit.
    pub score: f32,
    /// Lexical rank, or `KR_RANK_NONE` when the hit has no lexical rank.
    pub lexical_rank: u32,
    /// Dense rank, or `KR_RANK_NONE` when the hit has no dense rank.
    pub dense_rank: u32,
    /// Identifier of the hit inside its segment.
    pub local_id: u32,
}

/// Aggregate counters describing an index.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct KrStats {
    /// Monotonic generation counter.
    pub generation: u64,
    /// Number of chunks, live and deleted.
    pub num_chunks: u64,
    /// Number of live documents.
    pub num_live: u64,
    /// Number of segments on disk.
    pub num_segments: u32,
    /// Embedding dimension of the index.
    pub dimension: u32,
    /// Number of documents still in the write buffer.
    pub buffer_len: u32,
}

/// Opaque index handle owned by the C caller until `kr_close`.
pub struct KrIndex {
    inner: IndexHandle,
    /// Trace of the most recent query, served by `kr_trace_dump`.
    last_trace: Mutex<Vec<TraceEvent>>,
}

/// Runs `f` and turns a panic into `KrStatus::Internal`.
///
/// `AssertUnwindSafe` is used deliberately: the closure only touches memory
/// the C caller owns for the duration of the call, and the panic is caught
/// before it can cross the ABI boundary.
fn guard<F: FnOnce() -> KrStatus>(f: F) -> KrStatus {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(status) => status,
        Err(_) => KrStatus::Internal,
    }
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

/// Copies a NUL-terminated C string into an owned `String`.
///
/// # Safety
///
/// `p` must be null or point to a valid NUL-terminated string that stays
/// alive for the duration of the call.
unsafe fn cstr_to_owned(p: *const c_char) -> Result<String, KrStatus> {
    if p.is_null() {
        return Err(KrStatus::Null);
    }
    // SAFETY: the caller guarantees `p` is a valid NUL-terminated C string.
    let bytes = unsafe { CStr::from_ptr(p) }.to_bytes();
    match std::str::from_utf8(bytes) {
        Ok(s) => Ok(s.to_owned()),
        Err(_) => Err(KrStatus::InvalidArg),
    }
}

/// Copies an optional query vector into an owned buffer.
///
/// # Safety
///
/// `vector` must be null or point to `vector_len` readable `f32` values.
unsafe fn vector_to_owned(
    vector: *const f32,
    vector_len: u32,
) -> Result<Option<Vec<f32>>, KrStatus> {
    if vector.is_null() {
        return if vector_len == 0 {
            Ok(None)
        } else {
            Err(KrStatus::Null)
        };
    }
    if vector_len == 0 {
        return Err(KrStatus::InvalidArg);
    }
    // SAFETY: the caller guarantees `vector` points to `vector_len` readable f32 values.
    let values = unsafe { slice::from_raw_parts(vector, vector_len as usize) };
    Ok(Some(values.to_vec()))
}

/// Copies an optional array of group or principal ids.
///
/// A null pointer with a zero count means "absent" (`None`); a non-null
/// pointer with a zero count means the empty principal (`Some([])`), which
/// sees only public chunks.
///
/// # Safety
///
/// `ids` must be null or point to `len` readable `u32` values.
unsafe fn ids_to_owned(ids: *const u32, len: u32) -> Result<Option<Vec<u64>>, KrStatus> {
    if ids.is_null() {
        return if len == 0 {
            Ok(None)
        } else {
            Err(KrStatus::Null)
        };
    }
    // SAFETY: the caller guarantees `ids` points to `len` readable u32 values.
    let values = unsafe { slice::from_raw_parts(ids, len as usize) };
    Ok(Some(values.iter().map(|&id| u64::from(id)).collect()))
}

/// Renders an external id into the fixed-size buffer of a `KrHit`.
///
/// Ids longer than the buffer are truncated at a character boundary so the
/// C side never sees a split UTF-8 sequence.
fn fixed_id(id: &str) -> [c_char; 256] {
    let mut buf = [0 as c_char; 256];
    let mut end = id.len().min(KR_MAX_ID_BYTES);
    while end > 0 && !id.is_char_boundary(end) {
        end -= 1;
    }
    if let (Some(dst), Some(src)) = (buf.get_mut(..end), id.as_bytes().get(..end)) {
        for (d, &b) in dst.iter_mut().zip(src.iter()) {
            *d = b as c_char;
        }
    }
    buf
}

/// Maps the engine's internal "no rank" marker onto the ABI sentinel.
fn rank_or_none(rank: u32) -> u32 {
    if rank == 0 {
        KR_RANK_NONE
    } else {
        rank
    }
}

/// Human-readable name of a trace stage.
fn stage_name(stage: u16) -> &'static str {
    match stage {
        0 => "query_start",
        1 => "allowed_set",
        2 => "analyze",
        3 => "lexical",
        4 => "dense",
        5 => "fusion",
        6 => "pack",
        _ => "unknown",
    }
}

/// Serializes a trace into the JSON document served by `kr_trace_dump`.
fn trace_to_json(events: &[TraceEvent]) -> String {
    let mut list = JsonValue::array();
    for ev in events {
        let mut item = JsonValue::object();
        item.insert("stage", JsonValue::number(f64::from(ev.stage)));
        item.insert("stage_name", JsonValue::string(stage_name(ev.stage)));
        item.insert("a", JsonValue::number(f64::from(ev.a)));
        item.insert("b", JsonValue::number(f64::from(ev.b)));
        item.insert("t_ns", JsonValue::number(ev.timestamp_ns as f64));
        list.push(item);
    }
    let mut root = JsonValue::object();
    root.insert("count", JsonValue::number(events.len() as f64));
    root.insert("events", list);
    to_json_string(&root)
}

/// Returns the message of a status code. The returned string is static and
/// must not be freed by the caller.
fn error_text(status: i32) -> &'static CStr {
    match status {
        0 => c"ok",
        1 => c"null pointer",
        2 => c"invalid argument",
        3 => c"i/o error",
        4 => c"corrupt index",
        5 => c"not found",
        6 => c"buffer too small",
        7 => c"index is locked",
        8 => c"principal required",
        255 => c"internal error",
        _ => c"unknown error",
    }
}

/// Opens or creates an index directory.
///
/// `access_mode` is zero for a restricted index (a principal is required on
/// every query) and non-zero for an open index. The mode of an existing index
/// is read from its manifest; the argument only chooses the mode of a newly
/// created index.
///
/// # Safety
///
/// The `dir` pointer must be null or a valid NUL-terminated C string, and
/// `out_handle` must be a valid pointer to a writable `KrIndex *`.
#[no_mangle]
pub unsafe extern "C" fn kr_open(
    dir: *const c_char,
    dimension: u32,
    access_mode: i32,
    out_handle: *mut *mut KrIndex,
) -> KrStatus {
    guard(|| {
        if out_handle.is_null() {
            return KrStatus::Null;
        }
        // SAFETY: the caller guarantees `dir` is a valid pointer for this call.
        let dir_str = match unsafe { cstr_to_owned(dir) } {
            Ok(s) => s,
            Err(e) => return e,
        };
        let restricted = access_mode == 0;
        let cfg = LifecycleConfig {
            dimension: if dimension == 0 {
                384
            } else {
                dimension as usize
            },
            open_mode: !restricted,
            restricted,
            ..Default::default()
        };
        match IndexHandle::open_or_create(Path::new(&dir_str), cfg) {
            Ok(inner) => {
                let boxed = Box::new(KrIndex {
                    inner,
                    last_trace: Mutex::new(Vec::new()),
                });
                // SAFETY: the caller guarantees `out_handle` is a valid writable pointer.
                unsafe {
                    *out_handle = Box::into_raw(boxed);
                }
                KrStatus::Ok
            }
            Err(e) => map_format_err(e),
        }
    })
}

/// Releases an index handle. The handle must not be used afterwards.
///
/// # Safety
///
/// The `handle` pointer must be null or a handle returned by `kr_open` that has
/// not been closed yet.
#[no_mangle]
pub unsafe extern "C" fn kr_close(handle: *mut KrIndex) -> KrStatus {
    guard(|| {
        if handle.is_null() {
            return KrStatus::Null;
        }
        // SAFETY: `handle` was produced by `Box::into_raw` in `kr_open` and is freed exactly once.
        drop(unsafe { Box::from_raw(handle) });
        KrStatus::Ok
    })
}

/// Adds a document to the index.
///
/// `groups` is null or an array of `group_count` group ids. A document with no
/// groups is public. Grouped documents require a restricted index.
///
/// # Safety
///
/// The `handle` must be a live handle. `external_id` and `text` must be valid
/// NUL-terminated C strings, `title` must be null or a valid NUL-terminated C
/// string, `vector` must be null or point to `vector_len` readable `f32`
/// values, and `groups` must be null or point to `group_count` readable `u32`
/// values.
#[no_mangle]
pub unsafe extern "C" fn kr_add(
    handle: *mut KrIndex,
    external_id: *const c_char,
    title: *const c_char,
    text: *const c_char,
    vector: *const f32,
    vector_len: u32,
    groups: *const u32,
    group_count: u32,
) -> KrStatus {
    guard(|| {
        if handle.is_null() {
            return KrStatus::Null;
        }
        // SAFETY: the caller guarantees `handle` is a live handle for this call.
        let idx = unsafe { &*handle };
        // SAFETY: the caller guarantees the string pointers are valid for this call.
        let eid = match unsafe { cstr_to_owned(external_id) } {
            Ok(s) => s,
            Err(e) => return e,
        };
        // SAFETY: the caller guarantees the string pointers are valid for this call.
        let title_opt = if title.is_null() {
            None
        } else {
            match unsafe { cstr_to_owned(title) } {
                Ok(s) => Some(s),
                Err(e) => return e,
            }
        };
        // SAFETY: the caller guarantees the string pointers are valid for this call.
        let body = match unsafe { cstr_to_owned(text) } {
            Ok(s) => s,
            Err(e) => return e,
        };
        // SAFETY: the caller guarantees `vector` is valid for this call.
        let vec_opt = match unsafe { vector_to_owned(vector, vector_len) } {
            Ok(v) => v,
            Err(e) => return e,
        };
        // SAFETY: the caller guarantees `groups` is valid for this call.
        let group_ids = match unsafe { ids_to_owned(groups, group_count) } {
            Ok(v) => v.unwrap_or_default(),
            Err(e) => return e,
        };
        let is_public = group_ids.is_empty();
        let doc = AddDoc {
            external_id: eid,
            title: title_opt,
            text: body,
            vector: vec_opt,
            group_ids,
            is_public,
            columns: Vec::new(),
        };
        match idx.inner.add(doc) {
            Ok(()) => KrStatus::Ok,
            Err(e) => map_format_err(e),
        }
    })
}

/// Deletes a document by external id.
///
/// # Safety
///
/// The `handle` must be a live handle and `external_id` a valid NUL-terminated
/// C string.
#[no_mangle]
pub unsafe extern "C" fn kr_delete(handle: *mut KrIndex, external_id: *const c_char) -> KrStatus {
    guard(|| {
        if handle.is_null() {
            return KrStatus::Null;
        }
        // SAFETY: the caller guarantees `handle` is a live handle for this call.
        let idx = unsafe { &*handle };
        // SAFETY: the caller guarantees `external_id` is valid for this call.
        let eid = match unsafe { cstr_to_owned(external_id) } {
            Ok(s) => s,
            Err(e) => return e,
        };
        match idx.inner.delete(&eid) {
            Ok(()) => KrStatus::Ok,
            Err(e) => map_format_err(e),
        }
    })
}

/// Rebuilds the in-memory buffer segment and republishes the reader snapshot
/// without writing to disk.
///
/// # Safety
///
/// The `handle` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn kr_refresh(handle: *mut KrIndex) -> KrStatus {
    guard(|| {
        if handle.is_null() {
            return KrStatus::Null;
        }
        // SAFETY: the caller guarantees `handle` is a live handle for this call.
        let idx = unsafe { &*handle };
        match idx.inner.refresh() {
            Ok(()) => KrStatus::Ok,
            Err(e) => map_format_err(e),
        }
    })
}

/// Flushes the write buffer to a new segment and commits it to disk.
///
/// # Safety
///
/// The `handle` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn kr_flush(handle: *mut KrIndex) -> KrStatus {
    guard(|| {
        if handle.is_null() {
            return KrStatus::Null;
        }
        // SAFETY: the caller guarantees `handle` is a live handle for this call.
        let idx = unsafe { &*handle };
        match idx.inner.flush() {
            Ok(()) => KrStatus::Ok,
            Err(e) => map_format_err(e),
        }
    })
}

/// Runs a query.
///
/// `mode` is 0 for hybrid, 1 for lexical and 2 for dense. `principal` is null
/// or an array of `principal_count` group ids; a null pointer means "no
/// principal". A non-null pointer with a zero count is the empty principal,
/// which sees only public chunks. On a restricted index a principal is
/// required. The hits are written into the caller-owned `out_hits` buffer;
/// when `out_cap` is too small the required number of hits is written to
/// `out_len` and `KrStatus::BufferTooSmall` is returned.
///
/// # Safety
///
/// The `handle` must be a live handle. `text` must be null or a valid
/// NUL-terminated C string, `vector` must be null or point to `vector_len`
/// readable `f32` values, `principal` must be null or point to
/// `principal_count` readable `u32` values, `out_len` must be writable, and
/// `out_hits` must be null or writable for `out_cap` `KrHit` values.
#[no_mangle]
pub unsafe extern "C" fn kr_query(
    handle: *const KrIndex,
    text: *const c_char,
    vector: *const f32,
    vector_len: u32,
    k: u32,
    mode: u32,
    principal: *const u32,
    principal_count: u32,
    out_hits: *mut KrHit,
    out_cap: u32,
    out_len: *mut u32,
) -> KrStatus {
    guard(|| {
        if handle.is_null() || out_len.is_null() {
            return KrStatus::Null;
        }
        if out_cap > 0 && out_hits.is_null() {
            return KrStatus::Null;
        }
        if k == 0 || k > KR_MAX_K {
            return KrStatus::InvalidArg;
        }
        // SAFETY: the caller guarantees `handle` is a live handle for this call.
        let idx = unsafe { &*handle };
        // SAFETY: the caller guarantees `text` is valid for this call.
        let qtext = if text.is_null() {
            String::new()
        } else {
            match unsafe { cstr_to_owned(text) } {
                Ok(s) => s,
                Err(e) => return e,
            }
        };
        // SAFETY: the caller guarantees `vector` is valid for this call.
        let qvec = match unsafe { vector_to_owned(vector, vector_len) } {
            Ok(v) => v,
            Err(e) => return e,
        };
        // SAFETY: the caller guarantees `principal` is valid for this call.
        let principal_ids = match unsafe { ids_to_owned(principal, principal_count) } {
            Ok(v) => v,
            Err(e) => return e,
        };
        let smode = match mode {
            0 => SearchMode::Hybrid,
            1 => SearchMode::Lexical,
            2 => SearchMode::Dense,
            _ => return KrStatus::InvalidArg,
        };

        let cap = out_cap as usize;
        let snap = idx.inner.snapshot_arc();
        let mut scratch = QueryScratch::for_engine(&snap);
        // The engine never returns more than `k` hits, so `k` slots are
        // enough and the allocation cannot be driven by `out_cap`.
        let mut hits: Vec<QueryHit> = (0..k as usize)
            .map(|_| QueryHit::with_capacity(64))
            .collect();
        let spec = QuerySpec {
            text: &qtext,
            query_vector: qvec.as_deref(),
            principal: principal_ids.as_deref(),
            k: k as usize,
            mode: smode,
            ..Default::default()
        };
        let n = match snap.query(&spec, &mut scratch, &mut hits) {
            Ok(n) => n,
            Err(QueryError::BufferTooSmall { required }) => {
                // SAFETY: the caller guarantees `out_len` is a valid writable pointer.
                unsafe {
                    *out_len = required as u32;
                }
                return KrStatus::BufferTooSmall;
            }
            Err(QueryError::MissingPrincipal) => return KrStatus::PrincipalRequired,
            Err(_) => return KrStatus::InvalidArg,
        };

        {
            let mut events = Vec::new();
            scratch.trace.recent(&mut events);
            if let Ok(mut slot) = idx.last_trace.lock() {
                *slot = events;
            }
        }

        if n > cap {
            // SAFETY: the caller guarantees `out_len` is a valid writable pointer.
            unsafe {
                *out_len = n as u32;
            }
            return KrStatus::BufferTooSmall;
        }
        // SAFETY: the caller guarantees `out_hits` is writable for `out_cap` hits.
        let dst = unsafe { slice::from_raw_parts_mut(out_hits, cap) };
        for (slot, hit) in dst.iter_mut().zip(hits.iter().take(n)) {
            *slot = KrHit {
                external_id: fixed_id(&hit.external_id),
                score: hit.score,
                lexical_rank: rank_or_none(hit.lexical_rank),
                dense_rank: rank_or_none(hit.dense_rank),
                local_id: hit.local_id,
            };
        }
        // SAFETY: the caller guarantees `out_len` is a valid writable pointer.
        unsafe {
            *out_len = n as u32;
        }
        KrStatus::Ok
    })
}

/// Writes aggregate counters about an index into a caller-owned struct.
///
/// # Safety
///
/// The `handle` must be a live handle and `out_stats` a valid writable pointer.
#[no_mangle]
pub unsafe extern "C" fn kr_stats(handle: *const KrIndex, out_stats: *mut KrStats) -> KrStatus {
    guard(|| {
        if handle.is_null() || out_stats.is_null() {
            return KrStatus::Null;
        }
        // SAFETY: the caller guarantees `handle` is a live handle for this call.
        let idx = unsafe { &*handle };
        match idx.inner.stats() {
            Ok(s) => {
                // SAFETY: the caller guarantees `out_stats` is a valid writable pointer.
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
    })
}

/// Writes the trace of the most recent query as a NUL-terminated JSON
/// document into a caller-owned buffer.
///
/// `out_len` receives the number of bytes required, including the NUL
/// terminator. When `out_cap` is smaller the buffer is left untouched and
/// `KrStatus::BufferTooSmall` is returned.
///
/// # Safety
///
/// The `handle` must be a live handle, `out_len` must be writable, and `out_buf`
/// must be null or writable for `out_cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn kr_trace_dump(
    handle: *const KrIndex,
    out_buf: *mut c_char,
    out_cap: u32,
    out_len: *mut u32,
) -> KrStatus {
    guard(|| {
        if handle.is_null() || out_len.is_null() {
            return KrStatus::Null;
        }
        if out_cap > 0 && out_buf.is_null() {
            return KrStatus::Null;
        }
        // SAFETY: the caller guarantees `handle` is a live handle for this call.
        let idx = unsafe { &*handle };
        let events = match idx.last_trace.lock() {
            Ok(slot) => slot.clone(),
            Err(_) => return KrStatus::Internal,
        };
        let payload = trace_to_json(&events);
        let required = payload.len() as u32 + 1;
        // SAFETY: the caller guarantees `out_len` is a valid writable pointer.
        unsafe {
            *out_len = required;
        }
        if out_cap < required {
            return KrStatus::BufferTooSmall;
        }
        // SAFETY: the caller guarantees `out_buf` is writable for `out_cap` bytes.
        let dst = unsafe { slice::from_raw_parts_mut(out_buf, out_cap as usize) };
        for (d, &b) in dst.iter_mut().zip(payload.as_bytes().iter()) {
            *d = b as c_char;
        }
        if let Some(last) = dst.get_mut(payload.len()) {
            *last = 0;
        }
        KrStatus::Ok
    })
}

/// Writes the ABI version triple. All three pointers must be non-null.
///
/// # Safety
///
/// All three out-pointers must be writable `u32` locations.
#[no_mangle]
pub unsafe extern "C" fn kr_version(major: *mut u32, minor: *mut u32, patch: *mut u32) -> KrStatus {
    guard(|| {
        if major.is_null() || minor.is_null() || patch.is_null() {
            return KrStatus::Null;
        }
        // SAFETY: the caller guarantees the three out-pointers are writable.
        unsafe {
            *major = KR_ABI_VERSION_MAJOR;
            *minor = KR_ABI_VERSION_MINOR;
            *patch = KR_ABI_VERSION_PATCH;
        }
        KrStatus::Ok
    })
}

/// Verifies an index directory on disk and reports its counters.
///
/// # Safety
///
/// The `dir` pointer must be null or a valid NUL-terminated C string, and
/// `out_stats` must be null or a valid writable pointer.
#[no_mangle]
pub unsafe extern "C" fn kr_verify_index(dir: *const c_char, out_stats: *mut KrStats) -> KrStatus {
    guard(|| {
        // SAFETY: the caller guarantees `dir` is valid for this call.
        let dir_str = match unsafe { cstr_to_owned(dir) } {
            Ok(s) => s,
            Err(e) => return e,
        };
        match verify_dir(Path::new(&dir_str)) {
            Ok(rep) => {
                if !out_stats.is_null() {
                    // SAFETY: the caller guarantees `out_stats` is a valid writable pointer.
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
    })
}

/// Returns the message of a status code. The string is static and must not be
/// freed by the caller.
#[no_mangle]
pub extern "C" fn kr_error_string(status: i32) -> *const c_char {
    match catch_unwind(AssertUnwindSafe(|| error_text(status).as_ptr())) {
        Ok(ptr) => ptr,
        Err(_) => c"internal error".as_ptr(),
    }
}
