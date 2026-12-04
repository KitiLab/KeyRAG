#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]
//! Ingestion utilities: in-tree RFC 8259 JSON parser/writer and streaming JSONL reader.

pub mod json;

pub use json::{
    for_each_jsonl_line, parse_json, push_escaped_json_str, to_json_string, JsonError, JsonValue,
};
