//! Read-only memory-mapped file wrapper (`mmap` / `munmap` / `madvise`).
//! This file and `mmap_views.rs` are the ONLY files in `kr-format` permitted to contain `unsafe`.

use crate::error::FormatError;
use std::fs::File;
use std::ops::Deref;
use std::path::Path;

#[cfg(not(miri))]
mod os {
    use std::os::raw::{c_int, c_void};

    pub const PROT_READ: c_int = 1;
    pub const MAP_PRIVATE: c_int = 2;
    pub const MADV_SEQUENTIAL: c_int = 2;
    pub const MADV_WILLNEED: c_int = 3;
    pub const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

    extern "C" {
        pub fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, length: usize) -> c_int;
        pub fn madvise(addr: *mut c_void, length: usize, advice: c_int) -> c_int;
    }
}

pub struct Mmap {
    #[cfg(not(miri))]
    ptr: *mut std::os::raw::c_void,
    #[cfg(not(miri))]
    len: usize,
    #[cfg(miri)]
    data: Vec<u8>,
}

impl Mmap {
    pub fn open(path: &Path) -> Result<Self, FormatError> {
        let file = File::open(path)?;
        let len_u64 = file.metadata()?.len();
        let len = usize::try_from(len_u64)
            .map_err(|_| FormatError::SectionMalformed("file too large for usize"))?;
        if len == 0 {
            return Err(FormatError::TooSmall);
        }

        #[cfg(not(miri))]
        {
            use std::os::unix::io::AsRawFd;
            // SAFETY: Mapping an open read-only file descriptor for its exact byte length with PROT_READ | MAP_PRIVATE.
            let ptr = unsafe {
                os::mmap(
                    std::ptr::null_mut(),
                    len,
                    os::PROT_READ,
                    os::MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr == os::MAP_FAILED {
                return Err(FormatError::Io(std::io::Error::last_os_error()));
            }
            Ok(Self { ptr, len })
        }

        #[cfg(miri)]
        {
            use std::io::Read;
            let mut f = file;
            let mut data = Vec::with_capacity(len);
            f.read_to_end(&mut data)?;
            Ok(Self { data })
        }
    }

    pub fn advise_sequential(&self) {
        #[cfg(not(miri))]
        {
            // SAFETY: ptr..ptr+len is a valid live read-only mapping owned by self.
            unsafe {
                let _ = os::madvise(self.ptr, self.len, os::MADV_SEQUENTIAL);
            }
        }
    }

    pub fn advise_willneed(&self) {
        #[cfg(not(miri))]
        {
            // SAFETY: ptr..ptr+len is a valid live read-only mapping owned by self.
            unsafe {
                let _ = os::madvise(self.ptr, self.len, os::MADV_WILLNEED);
            }
        }
    }
}

impl Deref for Mmap {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        #[cfg(not(miri))]
        {
            // SAFETY: ptr is non-null, MAP_PRIVATE PROT_READ valid for len bytes for the lifetime of self.
            unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
        }
        #[cfg(miri)]
        {
            &self.data
        }
    }
}

#[cfg(not(miri))]
impl Drop for Mmap {
    fn drop(&mut self) {
        // SAFETY: ptr and len came directly from a successful mmap call and are unmapped exactly once on Drop.
        unsafe {
            let _ = os::munmap(self.ptr, self.len);
        }
    }
}

// SAFETY: Mmap is an immutable read-only private mapping (Deref only exposes &[u8]).
unsafe impl Send for Mmap {}
// SAFETY: Mmap is an immutable read-only private mapping (no interior mutability).
unsafe impl Sync for Mmap {}
