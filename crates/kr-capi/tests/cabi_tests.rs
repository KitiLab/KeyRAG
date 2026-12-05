//! Rust-side tests for the C ABI of kr-capi.
//!
//! The tests exercise the ABI the way a C caller does: through raw pointers,
//! with caller-owned output buffers and explicit error codes.

use std::ffi::{c_char, CStr};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use kr_capi::{
    kr_add, kr_close, kr_delete, kr_error_string, kr_flush, kr_open, kr_query, kr_refresh,
    kr_stats, kr_trace_dump, kr_verify_index, kr_version, KrHit, KrIndex, KrStats, KrStatus,
    KR_ABI_VERSION_MAJOR, KR_ABI_VERSION_MINOR, KR_ABI_VERSION_PATCH, KR_RANK_NONE,
};

/// Counts the scratch directories handed out, so that two tests of the same
/// process never share one.
static SCRATCH_COUNTER: AtomicUsize = AtomicUsize::new(0);

/// Creates a scratch directory for one test.
fn scratch(name: &str) -> PathBuf {
    let counter = SCRATCH_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut p = std::env::temp_dir();
    p.push(format!(
        "kr-capi-test-{}-{name}-{counter}",
        std::process::id()
    ));
    fs::create_dir_all(&p).expect("scratch directory must be creatable");
    p
}

/// Reads a NUL-terminated external id out of a hit.
fn id_of(hit: &KrHit) -> String {
    let bytes: &[c_char] = &hit.external_id;
    let end = bytes.iter().position(|&c| c == 0).unwrap_or(bytes.len());
    let raw: Vec<u8> = bytes
        .get(..end)
        .unwrap_or(&[])
        .iter()
        .map(|&c| c as u8)
        .collect();
    String::from_utf8(raw).expect("external id must be valid UTF-8")
}

/// Builds a NUL-terminated C string for the ABI.
fn cstr(s: &str) -> std::ffi::CString {
    std::ffi::CString::new(s).expect("test strings must not contain a NUL byte")
}

#[cfg(not(miri))]
#[test]
fn header_version_constants_match_rust() {
    let header = fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("include/keyrag.h"),
    )
    .expect("the header must be readable");
    for (name, value) in [
        ("MAJOR", KR_ABI_VERSION_MAJOR),
        ("MINOR", KR_ABI_VERSION_MINOR),
        ("PATCH", KR_ABI_VERSION_PATCH),
    ] {
        let needle = format!("#define KR_ABI_VERSION_{} {}", name, value);
        assert!(
            header.contains(&needle),
            "the header must define {}",
            needle
        );
    }
    assert!(header.contains("#define KR_RANK_NONE 0xFFFFFFFFu"));
}

#[test]
fn version_is_reported_through_out_parameters() {
    // SAFETY: the three out-parameters point at live local variables.
    unsafe {
        let (mut major, mut minor, mut patch) = (0u32, 0u32, 0u32);
        assert_eq!(kr_version(&mut major, &mut minor, &mut patch), KrStatus::Ok);
        assert_eq!(major, KR_ABI_VERSION_MAJOR);
        assert_eq!(minor, KR_ABI_VERSION_MINOR);
        assert_eq!(patch, KR_ABI_VERSION_PATCH);
    }
}

#[test]
fn error_string_covers_every_status() {
    for (code, expected) in [
        (0, "ok"),
        (1, "null pointer"),
        (2, "invalid argument"),
        (3, "i/o error"),
        (4, "corrupt index"),
        (5, "not found"),
        (6, "buffer too small"),
        (7, "index is locked"),
        (8, "principal required"),
        (255, "internal error"),
    ] {
        // SAFETY: the function only reads an integer and returns a static string.
        let ptr = kr_error_string(code);
        assert!(!ptr.is_null(), "status {} must have a message", code);
        // SAFETY: the ABI documents the returned pointer as a static C string.
        let text = unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned();
        assert_eq!(text, expected);
    }
    // SAFETY: the function only reads an integer and returns a static string.
    let ptr = kr_error_string(42);
    // SAFETY: the ABI documents the returned pointer as a static C string.
    let text = unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned();
    assert_eq!(text, "unknown error");
}

#[test]
fn null_pointers_are_rejected() {
    // SAFETY: every pointer passed here is null, which the ABI validates
    // before dereferencing; no memory is touched.
    unsafe {
        assert_eq!(
            kr_open(std::ptr::null(), 4, 1, std::ptr::null_mut()),
            KrStatus::Null
        );
        let mut handle: *mut KrIndex = std::ptr::null_mut();
        assert_eq!(
            kr_open(cstr("x").as_ptr(), 4, 1, std::ptr::null_mut()),
            KrStatus::Null
        );
        assert_eq!(kr_close(std::ptr::null_mut()), KrStatus::Null);
        assert_eq!(
            kr_add(
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                0
            ),
            KrStatus::Null
        );
        assert_eq!(
            kr_delete(std::ptr::null_mut(), std::ptr::null()),
            KrStatus::Null
        );
        assert_eq!(kr_refresh(std::ptr::null_mut()), KrStatus::Null);
        assert_eq!(kr_flush(std::ptr::null_mut()), KrStatus::Null);
        let mut len = 0u32;
        assert_eq!(
            kr_query(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                10,
                0,
                std::ptr::null(),
                0,
                std::ptr::null_mut(),
                0,
                &mut len
            ),
            KrStatus::Null
        );
        let mut stats = KrStats::default();
        assert_eq!(kr_stats(std::ptr::null(), &mut stats), KrStatus::Null);
        assert_eq!(
            kr_trace_dump(std::ptr::null(), std::ptr::null_mut(), 0, &mut len),
            KrStatus::Null
        );
        assert_eq!(
            kr_version(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut()
            ),
            KrStatus::Null
        );
        assert_eq!(
            kr_verify_index(std::ptr::null(), std::ptr::null_mut()),
            KrStatus::Null
        );
        let _ = &mut handle;
    }
}

#[cfg(not(miri))]
#[cfg(not(miri))]
#[test]
fn index_round_trip_through_the_abi() {
    let dir = scratch("roundtrip");
    let c_dir = cstr(dir.to_str().expect("utf-8 path"));
    let doc_id = cstr("doc-1");
    let title = cstr("Title One");
    let body = cstr("rust c abi integration");
    let vector = [1.0f32, 0.0, 0.0, 0.0];

    // SAFETY: every pointer passed to the ABI points at a live local value
    // that outlives the call, and the handle is closed exactly once.
    unsafe {
        let mut handle: *mut KrIndex = std::ptr::null_mut();
        assert_eq!(kr_open(c_dir.as_ptr(), 4, 1, &mut handle), KrStatus::Ok);
        assert!(!handle.is_null());

        assert_eq!(
            kr_add(
                handle,
                doc_id.as_ptr(),
                title.as_ptr(),
                body.as_ptr(),
                vector.as_ptr(),
                vector.len() as u32,
                std::ptr::null(),
                0
            ),
            KrStatus::Ok
        );
        let other = cstr("doc-2");
        let other_body = cstr("unrelated content");
        let other_vector = [0.0f32, 1.0, 0.0, 0.0];
        assert_eq!(
            kr_add(
                handle,
                other.as_ptr(),
                std::ptr::null(),
                other_body.as_ptr(),
                other_vector.as_ptr(),
                other_vector.len() as u32,
                std::ptr::null(),
                0
            ),
            KrStatus::Ok
        );

        assert_eq!(kr_flush(handle), KrStatus::Ok);

        let mut stats = KrStats::default();
        assert_eq!(kr_stats(handle, &mut stats), KrStatus::Ok);
        assert_eq!(stats.num_live, 2);
        assert_eq!(stats.dimension, 4);

        let query_text = cstr("integration");
        let mut hits = [KrHit {
            external_id: [0; 256],
            score: 0.0,
            lexical_rank: 0,
            dense_rank: 0,
            local_id: 0,
        }; 8];
        let mut len = 0u32;
        assert_eq!(
            kr_query(
                handle,
                query_text.as_ptr(),
                vector.as_ptr(),
                vector.len() as u32,
                5,
                0,
                std::ptr::null(),
                0,
                hits.as_mut_ptr(),
                hits.len() as u32,
                &mut len
            ),
            KrStatus::Ok
        );
        assert!(len >= 1);
        assert_eq!(id_of(&hits[0]), "doc-1");

        assert_eq!(kr_delete(handle, other.as_ptr()), KrStatus::Ok);
        assert_eq!(kr_flush(handle), KrStatus::Ok);
        assert_eq!(kr_stats(handle, &mut stats), KrStatus::Ok);
        assert_eq!(stats.num_live, 1);

        let mut verify = KrStats::default();
        assert_eq!(kr_verify_index(c_dir.as_ptr(), &mut verify), KrStatus::Ok);
        assert_eq!(verify.num_live, 1);

        assert_eq!(kr_close(handle), KrStatus::Ok);
    }
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(not(miri))]
#[cfg(not(miri))]
#[test]
fn query_reports_the_required_size_when_the_buffer_is_small() {
    let dir = scratch("smallbuf");
    let c_dir = cstr(dir.to_str().expect("utf-8 path"));

    // SAFETY: every pointer passed to the ABI points at a live local value
    // that outlives the call, and the handle is closed exactly once.
    unsafe {
        let mut handle: *mut KrIndex = std::ptr::null_mut();
        assert_eq!(kr_open(c_dir.as_ptr(), 4, 1, &mut handle), KrStatus::Ok);

        for i in 0..4 {
            let id = cstr(&format!("doc-{}", i));
            let body = cstr("integration text");
            let vector = [1.0f32, 0.0, 0.0, 0.0];
            assert_eq!(
                kr_add(
                    handle,
                    id.as_ptr(),
                    std::ptr::null(),
                    body.as_ptr(),
                    vector.as_ptr(),
                    vector.len() as u32,
                    std::ptr::null(),
                    0
                ),
                KrStatus::Ok
            );
        }
        assert_eq!(kr_flush(handle), KrStatus::Ok);

        let query_text = cstr("integration");
        let mut hits = [KrHit {
            external_id: [0; 256],
            score: 0.0,
            lexical_rank: 0,
            dense_rank: 0,
            local_id: 0,
        }; 1];
        let mut len = 0u32;
        assert_eq!(
            kr_query(
                handle,
                query_text.as_ptr(),
                std::ptr::null(),
                0,
                10,
                0,
                std::ptr::null(),
                0,
                hits.as_mut_ptr(),
                1,
                &mut len
            ),
            KrStatus::BufferTooSmall
        );
        assert!(len > 1, "the required size must be reported, got {}", len);

        let mut len = 0u32;
        assert_eq!(
            kr_query(
                handle,
                query_text.as_ptr(),
                std::ptr::null(),
                0,
                10,
                0,
                std::ptr::null(),
                0,
                std::ptr::null_mut(),
                0,
                &mut len
            ),
            KrStatus::BufferTooSmall
        );
        assert_eq!(len, 4);

        assert_eq!(kr_close(handle), KrStatus::Ok);
    }
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(not(miri))]
#[cfg(not(miri))]
#[test]
fn optional_ranks_use_the_documented_sentinel() {
    let dir = scratch("sentinel");
    let c_dir = cstr(dir.to_str().expect("utf-8 path"));

    // SAFETY: every pointer passed to the ABI points at a live local value
    // that outlives the call, and the handle is closed exactly once.
    unsafe {
        let mut handle: *mut KrIndex = std::ptr::null_mut();
        assert_eq!(kr_open(c_dir.as_ptr(), 4, 1, &mut handle), KrStatus::Ok);

        let id = cstr("doc-1");
        let body = cstr("integration text");
        let vector = [1.0f32, 0.0, 0.0, 0.0];
        assert_eq!(
            kr_add(
                handle,
                id.as_ptr(),
                std::ptr::null(),
                body.as_ptr(),
                vector.as_ptr(),
                vector.len() as u32,
                std::ptr::null(),
                0
            ),
            KrStatus::Ok
        );
        assert_eq!(kr_flush(handle), KrStatus::Ok);

        let query_text = cstr("integration");
        let mut hits = [KrHit {
            external_id: [0; 256],
            score: 0.0,
            lexical_rank: 0,
            dense_rank: 0,
            local_id: 0,
        }; 4];

        // Lexical mode has no dense candidate, so the dense rank is the sentinel.
        let mut len = 0u32;
        assert_eq!(
            kr_query(
                handle,
                query_text.as_ptr(),
                std::ptr::null(),
                0,
                10,
                1,
                std::ptr::null(),
                0,
                hits.as_mut_ptr(),
                hits.len() as u32,
                &mut len
            ),
            KrStatus::Ok
        );
        assert!(len >= 1);
        assert!(hits[0].lexical_rank != KR_RANK_NONE);
        assert_eq!(hits[0].dense_rank, KR_RANK_NONE);

        // Dense mode has no lexical candidate, so the lexical rank is the sentinel.
        let mut len = 0u32;
        assert_eq!(
            kr_query(
                handle,
                std::ptr::null(),
                vector.as_ptr(),
                vector.len() as u32,
                10,
                2,
                std::ptr::null(),
                0,
                hits.as_mut_ptr(),
                hits.len() as u32,
                &mut len
            ),
            KrStatus::Ok
        );
        assert!(len >= 1);
        assert_eq!(hits[0].lexical_rank, KR_RANK_NONE);
        assert!(hits[0].dense_rank != KR_RANK_NONE);

        assert_eq!(kr_close(handle), KrStatus::Ok);
    }
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(not(miri))]
#[cfg(not(miri))]
#[test]
fn invalid_arguments_are_rejected() {
    let dir = scratch("invalid");
    let c_dir = cstr(dir.to_str().expect("utf-8 path"));

    // SAFETY: every pointer passed to the ABI points at a live local value
    // that outlives the call, and the handle is closed exactly once.
    unsafe {
        let mut handle: *mut KrIndex = std::ptr::null_mut();
        assert_eq!(kr_open(c_dir.as_ptr(), 4, 1, &mut handle), KrStatus::Ok);

        let mut len = 0u32;
        let mut hits = [KrHit {
            external_id: [0; 256],
            score: 0.0,
            lexical_rank: 0,
            dense_rank: 0,
            local_id: 0,
        }; 1];

        // k = 0 and k > 100 are rejected.
        assert_eq!(
            kr_query(
                handle,
                std::ptr::null(),
                std::ptr::null(),
                0,
                0,
                0,
                std::ptr::null(),
                0,
                hits.as_mut_ptr(),
                1,
                &mut len
            ),
            KrStatus::InvalidArg
        );
        assert_eq!(
            kr_query(
                handle,
                std::ptr::null(),
                std::ptr::null(),
                0,
                101,
                0,
                std::ptr::null(),
                0,
                hits.as_mut_ptr(),
                1,
                &mut len
            ),
            KrStatus::InvalidArg
        );
        // An unknown mode is rejected.
        assert_eq!(
            kr_query(
                handle,
                std::ptr::null(),
                std::ptr::null(),
                0,
                10,
                7,
                std::ptr::null(),
                0,
                hits.as_mut_ptr(),
                1,
                &mut len
            ),
            KrStatus::InvalidArg
        );
        // A null vector with a non-zero length is rejected.
        assert_eq!(
            kr_query(
                handle,
                std::ptr::null(),
                std::ptr::null(),
                4,
                10,
                0,
                std::ptr::null(),
                0,
                hits.as_mut_ptr(),
                1,
                &mut len
            ),
            KrStatus::Null
        );

        let vector = [1.0f32, 0.0, 0.0, 0.0];
        // A non-null vector with a zero length is rejected.
        assert_eq!(
            kr_query(
                handle,
                std::ptr::null(),
                vector.as_ptr(),
                0,
                10,
                0,
                std::ptr::null(),
                0,
                hits.as_mut_ptr(),
                1,
                &mut len
            ),
            KrStatus::InvalidArg
        );

        assert_eq!(kr_close(handle), KrStatus::Ok);
    }
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(not(miri))]
#[cfg(not(miri))]
#[test]
fn refresh_republishes_the_snapshot() {
    let dir = scratch("refresh");
    let c_dir = cstr(dir.to_str().expect("utf-8 path"));

    // SAFETY: every pointer passed to the ABI points at a live local value
    // that outlives the call, and the handle is closed exactly once.
    unsafe {
        let mut handle: *mut KrIndex = std::ptr::null_mut();
        assert_eq!(kr_open(c_dir.as_ptr(), 4, 1, &mut handle), KrStatus::Ok);

        let id = cstr("doc-1");
        let body = cstr("integration text");
        let vector = [1.0f32, 0.0, 0.0, 0.0];
        assert_eq!(
            kr_add(
                handle,
                id.as_ptr(),
                std::ptr::null(),
                body.as_ptr(),
                vector.as_ptr(),
                vector.len() as u32,
                std::ptr::null(),
                0
            ),
            KrStatus::Ok
        );
        assert_eq!(kr_refresh(handle), KrStatus::Ok);

        let query_text = cstr("integration");
        let mut hits = [KrHit {
            external_id: [0; 256],
            score: 0.0,
            lexical_rank: 0,
            dense_rank: 0,
            local_id: 0,
        }; 4];
        let mut len = 0u32;
        assert_eq!(
            kr_query(
                handle,
                query_text.as_ptr(),
                std::ptr::null(),
                0,
                10,
                0,
                std::ptr::null(),
                0,
                hits.as_mut_ptr(),
                hits.len() as u32,
                &mut len
            ),
            KrStatus::Ok
        );
        assert!(
            len >= 1,
            "the refreshed snapshot must expose the new document"
        );

        assert_eq!(kr_close(handle), KrStatus::Ok);
    }
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(not(miri))]
#[cfg(not(miri))]
#[test]
fn trace_dump_reports_the_required_size_and_the_payload() {
    let dir = scratch("trace");
    let c_dir = cstr(dir.to_str().expect("utf-8 path"));

    // SAFETY: every pointer passed to the ABI points at a live local value
    // that outlives the call, and the handle is closed exactly once.
    unsafe {
        let mut handle: *mut KrIndex = std::ptr::null_mut();
        assert_eq!(kr_open(c_dir.as_ptr(), 4, 1, &mut handle), KrStatus::Ok);

        let id = cstr("doc-1");
        let body = cstr("integration text");
        let vector = [1.0f32, 0.0, 0.0, 0.0];
        assert_eq!(
            kr_add(
                handle,
                id.as_ptr(),
                std::ptr::null(),
                body.as_ptr(),
                vector.as_ptr(),
                vector.len() as u32,
                std::ptr::null(),
                0
            ),
            KrStatus::Ok
        );
        assert_eq!(kr_flush(handle), KrStatus::Ok);

        let query_text = cstr("integration");
        let mut hits = [KrHit {
            external_id: [0; 256],
            score: 0.0,
            lexical_rank: 0,
            dense_rank: 0,
            local_id: 0,
        }; 4];
        let mut len = 0u32;
        assert_eq!(
            kr_query(
                handle,
                query_text.as_ptr(),
                std::ptr::null(),
                0,
                10,
                0,
                std::ptr::null(),
                0,
                hits.as_mut_ptr(),
                hits.len() as u32,
                &mut len
            ),
            KrStatus::Ok
        );

        let mut required = 0u32;
        assert_eq!(
            kr_trace_dump(handle, std::ptr::null_mut(), 0, &mut required),
            KrStatus::BufferTooSmall
        );
        assert!(required > 0);

        let mut buf = vec![0 as c_char; required as usize];
        assert_eq!(
            kr_trace_dump(handle, buf.as_mut_ptr(), required, &mut len),
            KrStatus::Ok
        );
        assert_eq!(len, required);

        let bytes: Vec<u8> = buf.iter().map(|&c| c as u8).collect();
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.contains("\"events\""), "trace payload: {}", text);
        assert!(text.contains("\"count\""), "trace payload: {}", text);

        assert_eq!(kr_close(handle), KrStatus::Ok);
    }
    let _ = fs::remove_dir_all(&dir);
}

/// A handle shared between threads. The ABI documents concurrent queries on
/// one handle as safe.
struct SharedHandle(*mut KrIndex);
// SAFETY: the ABI validates every pointer it receives and only reads the
// immutable index snapshot during a query.
unsafe impl Send for SharedHandle {}
// SAFETY: see the Send implementation above.
unsafe impl Sync for SharedHandle {}

#[cfg(not(miri))]
#[cfg(not(miri))]
#[test]
fn concurrent_queries_share_one_handle() {
    let dir = scratch("threads");
    let c_dir = cstr(dir.to_str().expect("utf-8 path"));

    // SAFETY: every pointer passed to the ABI points at a live local value
    // that outlives the call.
    let handle = unsafe {
        let mut handle: *mut KrIndex = std::ptr::null_mut();
        assert_eq!(kr_open(c_dir.as_ptr(), 4, 1, &mut handle), KrStatus::Ok);

        for i in 0..8 {
            let id = cstr(&format!("doc-{}", i));
            let body = cstr("integration text");
            let vector = [1.0f32, 0.0, 0.0, 0.0];
            assert_eq!(
                kr_add(
                    handle,
                    id.as_ptr(),
                    std::ptr::null(),
                    body.as_ptr(),
                    vector.as_ptr(),
                    vector.len() as u32,
                    std::ptr::null(),
                    0
                ),
                KrStatus::Ok
            );
        }
        assert_eq!(kr_flush(handle), KrStatus::Ok);
        handle
    };

    let shared = SharedHandle(handle);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            let shared = &shared;
            scope.spawn(move || {
                let query_text = cstr("integration");
                for _ in 0..8 {
                    let mut hits = [KrHit {
                        external_id: [0; 256],
                        score: 0.0,
                        lexical_rank: 0,
                        dense_rank: 0,
                        local_id: 0,
                    }; 16];
                    let mut len = 0u32;
                    // SAFETY: the handle outlives the scope and the output
                    // buffers are live local variables.
                    let status = unsafe {
                        kr_query(
                            shared.0,
                            query_text.as_ptr(),
                            std::ptr::null(),
                            0,
                            10,
                            0,
                            std::ptr::null(),
                            0,
                            hits.as_mut_ptr(),
                            hits.len() as u32,
                            &mut len,
                        )
                    };
                    assert_eq!(status, KrStatus::Ok);
                    assert!(len >= 1);
                }
            });
        }
    });

    // SAFETY: the handle was opened above and is closed exactly once.
    unsafe {
        assert_eq!(kr_close(handle), KrStatus::Ok);
    }
    let _ = fs::remove_dir_all(&dir);
}
