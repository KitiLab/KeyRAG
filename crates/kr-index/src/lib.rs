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
pub mod dense;
pub mod embedding_cache;
pub mod lexical;

pub use bm25::{search_bm25, Bm25Hit, LexicalScratch};
pub use dense::{
    quantize_query_i8, search_exact, search_prefilter, sign_bits_query, DenseHit, DenseScratch,
    DenseView, HnswIndex, IvfIndex,
};
pub use lexical::{IndexLexicalStats, LexicalBuilder, LexicalReader, PostingsIter, TermMeta};
