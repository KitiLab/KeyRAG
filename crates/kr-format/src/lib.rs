#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]
//! KeyRAG segment format (`KRSEG` v1) reader, writer, Roaring-style bitmaps, CRC32C, and mmap.

pub mod bitmap;
pub mod crc32c;
pub mod error;
pub mod mmap;
pub mod mmap_lock;
pub mod mmap_views;
pub mod reader;
pub mod writer;

pub use bitmap::RoaringBitmap;
pub use crc32c::crc32c;
pub use error::FormatError;
pub use mmap::Mmap;
pub use mmap_lock::DirLock;
pub use reader::{
    ColumnValue, MultiVecHeader, MultiVecView, RawSection, SectionEntry, SegMeta, Segment,
    SegmentHeader, VecI8Header, SEC_HNSW, SEC_MULTI_VEC,
};
pub use writer::{ChunkInput, SegmentBuilder};
