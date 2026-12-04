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
    count_jsonl_lines, for_each_jsonl_line, for_each_jsonl_line_limited, parse_json,
    parse_json_limited, push_escaped_json_str, to_json_string, JsonError, JsonValue, JsonlError,
    DEFAULT_MAX_BYTES, DEFAULT_MAX_LINE_BYTES, MAX_DEPTH,
};
