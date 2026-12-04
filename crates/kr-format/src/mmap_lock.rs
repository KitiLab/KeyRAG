//! Exclusive advisory file lock (`flock`) on `LOCK` for single-writer enforcement.
//! `mmap*.rs` files in `kr-format` are permitted to contain `unsafe`.

use crate::error::FormatError;
use std::fs::{File, OpenOptions};
use std::path::Path;

#[cfg(not(miri))]
mod os {
    use std::os::raw::c_int;

    pub const LOCK_EX: c_int = 2;
    pub const LOCK_NB: c_int = 4;
    pub const LOCK_UN: c_int = 8;

    extern "C" {
        pub fn flock(fd: c_int, operation: c_int) -> c_int;
    }
}

/// Exclusive advisory file lock held for the lifetime of a writer.
#[derive(Debug)]
pub struct DirLock {
    #[cfg(not(miri))]
    file: File,
    #[cfg(miri)]
    _file: File,
}

impl DirLock {
    /// Acquires an exclusive non-blocking lock on `path`, failing if another writer holds it.
    pub fn try_acquire(path: &Path) -> Result<Self, FormatError> {
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(path)?;
        #[cfg(not(miri))]
        {
            use std::os::unix::io::AsRawFd;
            // SAFETY: Valid open file descriptor with POSIX flock(LOCK_EX | LOCK_NB).
            let rc = unsafe { os::flock(file.as_raw_fd(), os::LOCK_EX | os::LOCK_NB) };
            if rc != 0 {
                return Err(FormatError::Io(std::io::Error::last_os_error()));
            }
            Ok(Self { file })
        }
        #[cfg(miri)]
        {
            Ok(Self { _file: file })
        }
    }
}

impl Drop for DirLock {
    fn drop(&mut self) {
        #[cfg(not(miri))]
        {
            use std::os::unix::io::AsRawFd;
            // SAFETY: Valid open file descriptor owned by self, releasing flock on drop.
            unsafe {
                let _ = os::flock(self.file.as_raw_fd(), os::LOCK_UN);
            }
        }
    }
}
