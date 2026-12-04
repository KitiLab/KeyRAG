//! RFC 8259 conformance, limit, and robustness tests for the in-tree JSON module.
//!
//! Three contracts are asserted here:
//!   1. A conformance table of 60+ accepted and 60+ rejected documents.
//!   2. Explicit limits: nesting depth, input size, JSONL line size.
//!   3. Robustness: byte-accurate error offsets, round-trip stability, and a
//!      deterministic mutation fuzz that must never panic.

use kr_ingest::{
    count_jsonl_lines, for_each_jsonl_line, for_each_jsonl_line_limited, parse_json,
    parse_json_limited, push_escaped_json_str, to_json_string, JsonError, JsonValue, JsonlError,
    DEFAULT_MAX_BYTES, DEFAULT_MAX_LINE_BYTES, MAX_DEPTH,
};
use std::fs;
use std::path::PathBuf;

/// Documents the parser must accept.
const VALID_DOCS: &[&str] = &[
    // Scalars
    "null",
    "true",
    "false",
    "0",
    "-0",
    "1",
    "-1",
    "123456789012345",
    "-123456789012345",
    "3.141592653589793",
    "-0.5",
    "0.0",
    "1e5",
    "1E5",
    "1e+5",
    "1e-5",
    "1.5e-3",
    "2.2250738585072011e-308",
    "1.7976931348623157e308",
    // Strings
    "\"\"",
    "\"a\"",
    "\"hello world\"",
    "\"\\\"\\\\\\/\\b\\f\\n\\r\\t\"",
    "\"\\u0041\\u00e9\\u4e2d\"",
    "\"\\ud83d\\ude00\"",
    "\"tab\\there\"",
    // Arrays
    "[]",
    "[ ]",
    "[1]",
    "[1,2,3]",
    "[1, 2, 3]",
    "[true,false,null]",
    "[[]]",
    "[[[]]]",
    "[1,[2,[3,[4]]]]",
    "[\"a\",\"b\"]",
    "[{\"a\":1}]",
    "[null]",
    // Objects
    "{}",
    "{ }",
    "{\"a\":1}",
    "{\"a\":1,\"b\":2}",
    "{\"a\":1, \"b\":[2,3], \"c\":{\"d\":false}}",
    "{\"nested\":{\"deep\":{\"deeper\":{\"x\":1}}}}",
    "{\"a\":{\"b\":{\"c\":{\"d\":[1,2,3]}}}}",
    "{\"\":\"empty key\"}",
    "{\"a\":1,\"a\":2}",
    "{\"n\":null,\"t\":true,\"f\":false}",
    "{\"s\":\"str\",\"n\":1.5}",
    // Whitespace handling
    " \t\r\n null \t\r\n ",
    "\n\n[\n1\n]\n",
    "{\n\"a\"\n:\n1\n}",
    // Mixed and realistic
    "{\"id\":\"doc-1\",\"text\":\"hello\",\"embedding\":[0.1,0.2,0.3]}",
    "{\"id\":\"doc-2\",\"text\":\"hello\",\"embedding\":[0.1,0.2,0.3],\"meta\":{\"lang\":\"en\"}}",
    "{\"a\":1,\"b\":[1,2,{\"c\":3}],\"d\":{\"e\":[[]]}}",
    "{\"unicode\":\"\u{00e9}\u{4e2d}\u{1f600}\"}",
    "{\"escaped\":\"line1\\nline2\\ttab\"}",
    "[1,2,3,4,5,6,7,8,9,10]",
    "{\"long\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"}",
    "{\"deep\":[[[[[[[[[[1]]]]]]]]]]}",
    "{\"x\":-1.5e-10,\"y\":0}",
];

/// Documents the parser must reject.
const INVALID_DOCS: &[&str] = &[
    // Empty and truncated
    "",
    " ",
    "\n",
    "{",
    "[",
    "}",
    "]",
    "{\"a\"",
    "{\"a\":",
    "{\"a\":1",
    "[1,",
    "[1",
    // Trailing content
    "null null",
    "1 2",
    "{} {}",
    "[1]]",
    "{\"a\":1}}",
    "true false",
    // Bad literals
    "nul",
    "tru",
    "fals",
    "NULL",
    "True",
    "FALSE",
    "None",
    "undefined",
    "NaN",
    "Infinity",
    "-Infinity",
    // Bad numbers
    "01",
    "-01",
    "00",
    "+1",
    ".5",
    "5.",
    "1.",
    "1..2",
    "1e",
    "1e+",
    "e5",
    "-",
    "0x10",
    "0b1",
    "1_000",
    "1.2.3",
    "--1",
    "1e1e1",
    "0.",
    "+",
    "-.",
    ".e5",
    "1e999999",
    "-1e999999",
    // Bad strings
    "\"unterminated",
    "\"bad escape \\q\"",
    "\"bad \\u12\"",
    "\"bad \\uZZZZ\"",
    "\"lone surrogate \\ud800\"",
    "\"lone surrogate \\udfff\"",
    "\"raw newline\n\"",
    "\"raw tab\t\"",
    "'single quoted'",
    // Bad arrays
    "[1,]",
    "[,1]",
    "[1,,2]",
    "[1 2]",
    // Bad objects
    "{,}",
    "{\"a\":1,}",
    "{a:1}",
    "{'a':1}",
    "{\"a\" 1}",
    "{\"a\":1 \"b\":2}",
    "{\"a\":1,,\"b\":2}",
    "{\"a\"::1}",
    "{1:2}",
    // Comments and other non-JSON dialects
    "// comment",
    "{/*c*/}",
    "/*c*/{}",
    "# comment",
    "<?php ?>",
];

fn expect_err(input: &str) -> JsonError {
    match parse_json(input) {
        Ok(v) => panic!(
            "expected a parse error for {:?}, got {}",
            input,
            to_json_string(&v)
        ),
        Err(e) => e,
    }
}

#[test]
fn valid_table_holds_at_least_sixty_documents() {
    assert!(
        VALID_DOCS.len() >= 60,
        "need at least 60 valid documents, have {}",
        VALID_DOCS.len()
    );
}

#[test]
fn invalid_table_holds_at_least_sixty_documents() {
    assert!(
        INVALID_DOCS.len() >= 60,
        "need at least 60 invalid documents, have {}",
        INVALID_DOCS.len()
    );
}

#[test]
fn every_valid_document_parses_and_round_trips() {
    for (i, doc) in VALID_DOCS.iter().enumerate() {
        match parse_json(doc) {
            Ok(v) => {
                let text = to_json_string(&v);
                match parse_json(&text) {
                    Ok(reparsed) => assert_eq!(
                        reparsed, v,
                        "valid doc #{} {:?} changed across a round trip",
                        i, doc
                    ),
                    Err(e) => panic!(
                        "valid doc #{} {:?} did not round-trip: {} (rendered {:?})",
                        i, doc, e, text
                    ),
                }
            }
            Err(e) => panic!(
                "valid doc #{} {:?} was rejected at byte {}: {}",
                i, doc, e.offset, e.msg
            ),
        }
    }
}

#[test]
fn every_invalid_document_is_rejected() {
    for (i, doc) in INVALID_DOCS.iter().enumerate() {
        match parse_json(doc) {
            Ok(v) => panic!(
                "invalid doc #{} {:?} was accepted as {}",
                i,
                doc,
                to_json_string(&v)
            ),
            Err(e) => {
                assert!(
                    e.offset <= doc.len(),
                    "invalid doc #{} {:?} reported offset {} beyond its length {}",
                    i,
                    doc,
                    e.offset,
                    doc.len()
                );
                assert!(
                    !e.msg.is_empty(),
                    "invalid doc #{} {:?} gave no message",
                    i,
                    doc
                );
            }
        }
    }
}

fn nested(open: &str, close: &str, levels: usize) -> String {
    let mut s = String::with_capacity(levels * 2 + 2);
    for _ in 0..levels {
        s.push_str(open);
    }
    s.push('0');
    for _ in 0..levels {
        s.push_str(close);
    }
    s
}

fn nested_objects(levels: usize) -> String {
    let mut s = String::with_capacity(levels * 6 + 2);
    for _ in 0..levels {
        s.push_str("{\"a\":");
    }
    s.push('0');
    for _ in 0..levels {
        s.push('}');
    }
    s
}

#[test]
fn depth_limit_is_sixty_four() {
    assert_eq!(MAX_DEPTH, 64, "the documented depth limit must not drift");
}

#[test]
fn depth_limit_accepts_exactly_sixty_four_levels() {
    for doc in [nested("[", "]", MAX_DEPTH), nested_objects(MAX_DEPTH)] {
        if let Err(e) = parse_json(&doc) {
            panic!(
                "{} levels of nesting rejected at byte {}: {}",
                MAX_DEPTH, e.offset, e.msg
            );
        }
    }
}

#[test]
fn depth_limit_rejects_sixty_five_levels() {
    for doc in [
        nested("[", "]", MAX_DEPTH + 1),
        nested_objects(MAX_DEPTH + 1),
    ] {
        match parse_json(&doc) {
            Ok(v) => panic!(
                "{} levels of nesting was accepted as {}",
                MAX_DEPTH + 1,
                to_json_string(&v)
            ),
            Err(e) => assert_eq!(e.msg, "max nesting depth exceeded"),
        }
    }
}

#[test]
fn size_limit_is_enforced_before_parsing() {
    let doc = "{\"a\":1}";
    match parse_json_limited(doc, 5) {
        Ok(v) => panic!("oversized document accepted as {}", to_json_string(&v)),
        Err(e) => {
            assert_eq!(e.offset, 5);
            assert_eq!(e.msg, "input exceeds size limit");
        }
    }
    assert!(parse_json_limited(doc, doc.len()).is_ok());
    assert!(parse_json_limited(doc, usize::MAX).is_ok());
}

#[test]
fn default_limits_are_documented_values() {
    assert_eq!(DEFAULT_MAX_BYTES, 64 * 1024 * 1024);
    assert_eq!(DEFAULT_MAX_LINE_BYTES, 64 * 1024 * 1024);
}

#[test]
fn errors_carry_byte_positions() {
    let e = expect_err("[1, 2, x]");
    assert_eq!(e.offset, 7, "offset must point at the offending byte");
    assert_eq!(e.msg, "unexpected token");

    let e = expect_err("");
    assert_eq!(e.offset, 0);

    let e = expect_err("nul");
    assert_eq!(e.offset, 0);
    assert_eq!(e.msg, "invalid literal");

    let e = expect_err("{\"a\": 1, \"b\": }");
    assert_eq!(e.offset, 14, "offset must point at the closing brace");

    let e = expect_err("[1, 2, x]");
    assert_eq!(
        e.to_string(),
        format!("JSON error at byte {}: {}", e.offset, e.msg)
    );
}

#[test]
fn negative_zero_keeps_its_sign() {
    let v = match parse_json("-0") {
        Ok(v) => v,
        Err(e) => panic!("-0 must parse: {}", e),
    };
    match v {
        JsonValue::Number(x) => {
            assert_eq!(x, 0.0);
            assert!(x.is_sign_negative(), "-0 must keep the negative sign");
        }
        ref other => panic!("expected a number, got {:?}", other),
    }
    assert_eq!(to_json_string(&v), "-0");
    match parse_json(&to_json_string(&v)) {
        Ok(reparsed) => assert_eq!(reparsed, v),
        Err(e) => panic!("-0 did not round-trip: {}", e),
    }
}

#[test]
fn non_finite_numbers_serialize_as_null() {
    assert_eq!(to_json_string(&JsonValue::Number(f64::NAN)), "null");
    assert_eq!(to_json_string(&JsonValue::Number(f64::INFINITY)), "null");
    assert_eq!(
        to_json_string(&JsonValue::Number(f64::NEG_INFINITY)),
        "null"
    );
}

#[test]
fn strings_are_escaped_and_unescaped_symmetrically() {
    let v = JsonValue::String("quote\" back\\ tab\t ctrl\u{1} emoji\u{1f600}".into());
    let text = to_json_string(&v);
    assert!(text.contains("\\\""), "quote must be escaped");
    assert!(text.contains("\\\\"), "backslash must be escaped");
    assert!(
        text.contains("\\u0001"),
        "control character must be escaped"
    );
    match parse_json(&text) {
        Ok(reparsed) => assert_eq!(reparsed, v),
        Err(e) => panic!("escaped string did not round-trip: {}", e),
    }

    let mut out = String::new();
    push_escaped_json_str(&mut out, "a\"b");
    assert_eq!(out, "\"a\\\"b\"");
}

#[test]
fn value_builders_behave() {
    let mut obj = JsonValue::object();
    assert!(obj.insert("a", JsonValue::number(1.0)));
    assert!(obj.insert("b", JsonValue::string("two")));
    assert!(obj.insert("a", JsonValue::number(3.0)), "insert replaces");
    assert!(!JsonValue::array().insert("x", JsonValue::Null));

    let mut arr = JsonValue::array();
    assert!(arr.push(JsonValue::Bool(true)));
    assert!(!JsonValue::object().push(JsonValue::Null));

    assert_eq!(obj.get("a").and_then(JsonValue::as_i64), Some(3));
    assert_eq!(obj.get("missing"), None);
    assert_eq!(obj.as_object().map(|o| o.len()), Some(2));
    assert_eq!(arr.as_array().map(|a| a.len()), Some(1));
    assert_eq!(to_json_string(&obj), "{\"a\":3,\"b\":\"two\"}");
}

fn temp_file(name: &str, contents: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("kr-ingest-jsonl-{}-{}", std::process::id(), name));
    fs::write(&p, contents).expect("temp file must be writable");
    p
}

#[cfg(not(miri))]
#[test]
fn jsonl_reader_streams_documents_and_skips_blank_lines() {
    let path = temp_file("basic.jsonl", "{\"i\":0}\n\n{\"i\":1}\n\n");
    let mut seen: Vec<(usize, Option<i64>)> = Vec::new();
    let outcome = for_each_jsonl_line(&path, |idx, v| {
        seen.push((idx, v.get("i").and_then(JsonValue::as_i64)));
        Ok(())
    });
    assert!(outcome.is_ok(), "reading the file must succeed");
    assert_eq!(seen, vec![(0, Some(0)), (2, Some(1))]);
    match count_jsonl_lines(&path) {
        Ok(n) => assert_eq!(n, 2),
        Err(e) => panic!("counting lines failed: {}", e),
    }
    let _ = fs::remove_file(&path);
}

#[cfg(not(miri))]
#[test]
fn jsonl_line_size_limit_is_enforced() {
    let path = temp_file("long.jsonl", "{\"a\":\"0123456789\"}\n");
    match for_each_jsonl_line_limited(&path, 4, |_idx, _v| Ok(())) {
        Ok(()) => panic!("oversized line accepted"),
        Err(JsonlError::Json(e)) => assert_eq!(e.msg, "JSONL line exceeds size limit"),
        Err(other) => panic!("unexpected error: {}", other),
    }
    let _ = fs::remove_file(&path);
}

#[cfg(not(miri))]
#[test]
fn jsonl_reports_parse_errors_with_offsets() {
    let path = temp_file("bad.jsonl", "{\"a\":1}\nnot json\n");
    match for_each_jsonl_line(&path, |_idx, _v| Ok(())) {
        Ok(()) => panic!("invalid JSONL accepted"),
        Err(JsonlError::Json(e)) => assert_eq!(e.offset, 0),
        Err(other) => panic!("unexpected error: {}", other),
    }
    let _ = fs::remove_file(&path);
}

#[cfg(not(miri))]
#[test]
fn jsonl_missing_file_is_an_io_error() {
    let mut p = std::env::temp_dir();
    p.push("kr-ingest-jsonl-absent-file");
    match for_each_jsonl_line(&p, |_idx, _v| Ok(())) {
        Ok(()) => panic!("missing file accepted"),
        Err(JsonlError::Io(_)) => {}
        Err(other) => panic!("unexpected error: {}", other),
    }
}

/// Deterministic xorshift64 generator (xorshift64*).
struct Xr64(u64);

impl Xr64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % (n as u64)) as usize
    }
}

/// Bytes chosen to hit the parser's interesting paths.
const BYTE_POOL: &[u8] = b"{}[],:\"\\ \n\t-+.eE0a1tfnul";

fn interesting(rng: &mut Xr64) -> u8 {
    BYTE_POOL[rng.below(BYTE_POOL.len())]
}

fn mutate(rng: &mut Xr64, bytes: &mut Vec<u8>) {
    if bytes.is_empty() {
        bytes.push(b'{');
        return;
    }
    match rng.below(5) {
        0 => {
            let i = rng.below(bytes.len());
            bytes[i] = interesting(rng);
        }
        1 => {
            let i = rng.below(bytes.len());
            bytes.remove(i);
        }
        2 => {
            let i = rng.below(bytes.len() + 1);
            bytes.insert(i, interesting(rng));
        }
        3 => {
            let i = rng.below(bytes.len());
            let b = bytes[i];
            bytes.insert(i, b);
        }
        _ => {
            let i = rng.below(bytes.len());
            bytes.truncate(i);
        }
    }
}

const FUZZ_SEEDS: &[&str] = &[
    "{\"id\":\"doc-1\",\"text\":\"hello world\",\"embedding\":[0.1,0.2,0.3]}",
    "[1,2,3,[4,5,{\"k\":\"v\"}],null,true,false]",
    "\"a string with \\\"escapes\\\" and \\u00e9\"",
    "{\"nested\":{\"deep\":{\"deeper\":[{\"x\":-1.5e-10}]}}}",
    "123456789012345",
    "-0",
    "{\"\":[[],{},\"\"]}",
    "[\"\\ud83d\\ude00\",1e5,-3.5e-7]",
];

fn fuzz_iterations() -> usize {
    if let Ok(raw) = std::env::var("KR_JSON_FUZZ_ITERS") {
        if let Ok(n) = raw.parse::<usize>() {
            return n;
        }
    }
    if cfg!(miri) {
        return 200;
    }
    if std::env::var_os("CI").is_some() {
        return 20_000;
    }
    200_000
}

#[test]
fn mutation_fuzz_never_panics_and_preserves_round_trips() {
    let iterations = fuzz_iterations();
    let mut rng = Xr64(0x1234_5678_9ABC_DEF0);
    let mut accepted = 0usize;
    let mut rejected = 0usize;

    for _ in 0..iterations {
        let seed = FUZZ_SEEDS[rng.below(FUZZ_SEEDS.len())];
        let mut bytes = seed.as_bytes().to_vec();
        let rounds = 1 + rng.below(4);
        for _ in 0..rounds {
            mutate(&mut rng, &mut bytes);
        }
        let text = String::from_utf8(bytes).expect("mutations stay inside ASCII");

        match parse_json(&text) {
            Ok(v) => {
                accepted += 1;
                let rendered = to_json_string(&v);
                match parse_json(&rendered) {
                    Ok(reparsed) => assert_eq!(
                        reparsed, v,
                        "round trip changed the value of {:?} (rendered {:?})",
                        text, rendered
                    ),
                    Err(e) => panic!(
                        "accepted document {:?} did not round-trip: {} (rendered {:?})",
                        text, e, rendered
                    ),
                }
            }
            Err(e) => {
                rejected += 1;
                assert!(
                    e.offset <= text.len(),
                    "error offset {} exceeds the length {} of {:?}",
                    e.offset,
                    text.len(),
                    text
                );
                assert!(!e.msg.is_empty());
            }
        }
    }

    assert!(
        accepted > 0 && rejected > 0,
        "the fuzz must exercise both outcomes, got {} accepted and {} rejected",
        accepted,
        rejected
    );
}
