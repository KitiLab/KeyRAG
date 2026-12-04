//! Thin, safe facade over the KeyRAG engine.
//!
//! This crate is the supported Rust entry point for applications that embed
//! KeyRAG. It re-exports the engine API and nothing else: no new behaviour,
//! no wrapper types, no hidden state.
//!
//! # Guarantees
//!
//! - `#![forbid(unsafe_code)]`: the crate contains no unsafe code at all.
//! - No third-party dependencies. The only dependencies are the in-tree
//!   `kr-engine` and `kr-format` crates, which are re-exported here.
//! - The engine API is re-exported verbatim, so a type from this crate is the
//!   same type the engine uses.
//!
//! # Example
//!
//! ```no_run
//! use keyrag::{AddDoc, IndexHandle, LifecycleConfig};
//! use std::path::Path;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let index = IndexHandle::open_or_create(
//!     Path::new("/tmp/keyrag-example"),
//!     LifecycleConfig::default(),
//! )?;
//! index.add(AddDoc {
//!     external_id: "doc-1".to_string(),
//!     title: None,
//!     text: "hello world".to_string(),
//!     vector: None,
//!     group_ids: Vec::new(),
//!     is_public: true,
//!     columns: Vec::new(),
//! })?;
//! # Ok(())
//! # }
//! ```

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

pub use kr_engine::lifecycle::{
    verify_dir, AddDoc, IndexHandle, IndexStats, LifecycleConfig, VerifyReport,
};
pub use kr_engine::{
    Engine, Filter, QueryError, QueryHit, QueryScratch, QuerySpec, SearchMode, TraceEvent,
    TraceRing, TraceStage,
};
pub use kr_format::FormatError;
