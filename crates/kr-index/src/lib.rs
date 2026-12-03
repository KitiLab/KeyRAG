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

pub mod bm25;
pub mod lexical;

pub use bm25::{search_bm25, Bm25Hit, LexicalScratch};
pub use lexical::{IndexLexicalStats, LexicalBuilder, LexicalReader, PostingsIter, TermMeta};
