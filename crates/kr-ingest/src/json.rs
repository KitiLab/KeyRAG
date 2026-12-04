//! Zero-dependency RFC 8259 JSON parser, writer, and streaming JSONL reader.
//!
//! Deliberate limits, all documented rather than implicit:
//! - Strict RFC 8259 grammar: no comments, no trailing commas, no unquoted keys,
//!   no single quotes, no leading '+', no leading zeroes.
//! - UTF-8 only. The parser takes a &str, so invalid UTF-8 cannot reach it;
//!   a \uXXXX escape that does not denote a Unicode scalar value is rejected.
//! - Nesting depth is capped at MAX_DEPTH levels.
//! - Input size is capped by an explicit parameter (parse_json_limited).
//! - Numbers are parsed as f64. RFC 8259 allows arbitrary precision, so a
//!   literal outside the f64 range is rejected instead of silently becoming
//!   an infinity.

use std::fmt;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

/// Maximum nesting depth accepted by the parser (RFC 8259 leaves this open).
///
/// Depth counts nested arrays and objects: a bare scalar has depth 0, `[]` has
/// depth 1, and `[[]]` has depth 2. A document with exactly MAX_DEPTH levels
/// of nesting is accepted; MAX_DEPTH + 1 levels is rejected with
/// "max nesting depth exceeded".
pub const MAX_DEPTH: usize = 64;

/// Default input size limit in bytes applied by parse_json.
pub const DEFAULT_MAX_BYTES: usize = 64 * 1024 * 1024;

/// Maximum length in bytes of a single JSONL line accepted by the reader.
pub const DEFAULT_MAX_LINE_BYTES: usize = 64 * 1024 * 1024;

/// Dynamic JSON value (RFC 8259).
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// Builds an empty JSON object.
    pub fn object() -> Self {
        JsonValue::Object(Vec::new())
    }

    /// Builds an empty JSON array.
    pub fn array() -> Self {
        JsonValue::Array(Vec::new())
    }

    /// Builds a JSON string value.
    pub fn string(s: impl Into<String>) -> Self {
        JsonValue::String(s.into())
    }

    /// Builds a JSON number value.
    pub fn number(x: f64) -> Self {
        JsonValue::Number(x)
    }

    /// Inserts or replaces a key in an object value.
    /// Returns false if self is not an object.
    pub fn insert(&mut self, key: impl Into<String>, value: JsonValue) -> bool {
        let JsonValue::Object(pairs) = self else {
            return false;
        };
        let key = key.into();
        match pairs.iter_mut().find(|(k, _)| *k == key) {
            Some(slot) => slot.1 = value,
            None => pairs.push((key, value)),
        }
        true
    }

    /// Appends a value to an array value.
    /// Returns false if self is not an array.
    pub fn push(&mut self, value: JsonValue) -> bool {
        let JsonValue::Array(items) = self else {
            return false;
        };
        items.push(value);
        true
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(x) => Some(*x),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Number(x)
                if x.is_finite() && *x >= (i64::MIN as f64) && *x <= (i64::MAX as f64) =>
            {
                Some(*x as i64)
            }
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Number(x) if x.is_finite() && *x >= 0.0 && *x <= (u64::MAX as f64) => {
                Some(*x as u64)
            }
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&[(String, JsonValue)]> {
        match self {
            Self::Object(o) => Some(o.as_slice()),
            _ => None,
        }
    }

    /// Looks up a key in an object value. The last occurrence wins, matching the
    /// "duplicate names are discouraged but not forbidden" clause of RFC 8259.
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        self.as_object()
            .and_then(|pairs| pairs.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v))
    }
}

/// JSON parse error with the byte offset at which parsing stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonError {
    /// Byte offset into the input where the error was detected.
    pub offset: usize,
    /// Static, human-readable reason.
    pub msg: &'static str,
}

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "JSON error at byte {}: {}", self.offset, self.msg)
    }
}

impl std::error::Error for JsonError {}

/// Error returned by the JSONL helpers.
#[derive(Debug)]
pub enum JsonlError {
    /// Underlying I/O failure.
    Io(std::io::Error),
    /// A line was not valid JSON.
    Json(JsonError),
}

impl fmt::Display for JsonlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "JSONL I/O error: {e}"),
            Self::Json(e) => write!(f, "JSONL parse error: {e}"),
        }
    }
}

impl std::error::Error for JsonlError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::Json(e) => Some(e),
        }
    }
}

impl From<std::io::Error> for JsonlError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<JsonError> for JsonlError {
    fn from(e: JsonError) -> Self {
        Self::Json(e)
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn err(&self, msg: &'static str) -> JsonError {
        JsonError {
            offset: self.pos,
            msg,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        if depth > MAX_DEPTH {
            return Err(self.err("max nesting depth exceeded"));
        }
        self.skip_ws();
        let b = self.peek().ok_or_else(|| self.err("unexpected EOF"))?;
        match b {
            b'n' => self.parse_lit(b"null", JsonValue::Null),
            b't' => self.parse_lit(b"true", JsonValue::Bool(true)),
            b'f' => self.parse_lit(b"false", JsonValue::Bool(false)),
            b'"' => self.parse_string().map(JsonValue::String),
            b'[' => {
                if depth + 1 > MAX_DEPTH {
                    return Err(self.err("max nesting depth exceeded"));
                }
                self.parse_array(depth + 1)
            }
            b'{' => {
                if depth + 1 > MAX_DEPTH {
                    return Err(self.err("max nesting depth exceeded"));
                }
                self.parse_object(depth + 1)
            }
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(self.err("unexpected token")),
        }
    }

    fn parse_lit(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, JsonError> {
        let end = self.pos.checked_add(lit.len()).unwrap_or(self.pos);
        if self.bytes.get(self.pos..end) == Some(lit) {
            self.pos = end;
            Ok(val)
        } else {
            Err(self.err("invalid literal"))
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, JsonError> {
        let end = self.pos.checked_add(4).unwrap_or(self.pos);
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| self.err("truncated unicode escape"))?;
        let s = std::str::from_utf8(slice).map_err(|_| self.err("invalid unicode hex"))?;
        let val = u16::from_str_radix(s, 16).map_err(|_| self.err("invalid hex digit"))?;
        self.pos = end;
        Ok(val)
    }

    fn flush_chunk(&mut self, out: &mut String, chunk_start: usize) -> Result<(), JsonError> {
        let slice = self
            .bytes
            .get(chunk_start..self.pos)
            .ok_or_else(|| self.err("invalid utf-8"))?;
        match std::str::from_utf8(slice) {
            Ok(s) => {
                out.push_str(s);
                Ok(())
            }
            Err(_) => Err(self.err("invalid utf-8")),
        }
    }

    fn parse_string(&mut self) -> Result<String, JsonError> {
        if self.peek() != Some(b'"') {
            return Err(self.err("expected quote"));
        }
        self.pos += 1;
        let mut out = String::new();
        let mut chunk_start = self.pos;
        while let Some(b) = self.peek() {
            if b == b'"' {
                self.flush_chunk(&mut out, chunk_start)?;
                self.pos += 1;
                return Ok(out);
            }
            if b < 0x20 {
                return Err(self.err("unescaped control character"));
            }
            if b == b'\\' {
                self.flush_chunk(&mut out, chunk_start)?;
                self.pos += 1;
                let esc = self.peek().ok_or_else(|| self.err("truncated escape"))?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            let two = self.pos.saturating_add(2);
                            if self.bytes.get(self.pos..two) != Some(b"\\u") {
                                return Err(self.err("unpaired high surrogate"));
                            }
                            self.pos = two;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(self.err("invalid low surrogate"));
                            }
                            let cp = 0x10000
                                + ((u32::from(code) - 0xD800) << 10)
                                + (u32::from(low) - 0xDC00);
                            let ch =
                                char::from_u32(cp).ok_or_else(|| self.err("invalid codepoint"))?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(self.err("unpaired low surrogate"));
                        } else {
                            let ch = char::from_u32(u32::from(code))
                                .ok_or_else(|| self.err("invalid char"))?;
                            out.push(ch);
                        }
                    }
                    _ => return Err(self.err("invalid escape sequence")),
                }
                chunk_start = self.pos;
            } else {
                self.pos += 1;
            }
        }
        Err(self.err("unterminated string"))
    }

    fn parse_number(&mut self) -> Result<JsonValue, JsonError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(self.err("leading zero in number"));
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.err("invalid number")),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("expected digit after decimal point"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("expected digit in exponent"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let s = self
            .bytes
            .get(start..self.pos)
            .and_then(|b| std::str::from_utf8(b).ok())
            .ok_or_else(|| self.err("invalid number utf8"))?;
        let val: f64 = s.parse().map_err(|_| self.err("number parse failed"))?;
        if !val.is_finite() {
            return Err(self.err("non-finite number"));
        }
        Ok(JsonValue::Number(val))
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        self.pos += 1;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(self.err("expected comma or closing bracket")),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        self.pos += 1;
        self.skip_ws();
        let mut pairs = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(pairs));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(self.err("expected colon after object key"));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            pairs.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(pairs));
                }
                _ => return Err(self.err("expected comma or closing brace")),
            }
        }
    }
}

/// Parses an RFC 8259 JSON document with the default size limit.
///
/// Rejects trailing non-whitespace tokens.
pub fn parse_json(input: &str) -> Result<JsonValue, JsonError> {
    parse_json_limited(input, DEFAULT_MAX_BYTES)
}

/// Parses an RFC 8259 JSON document, rejecting inputs larger than max_bytes.
///
/// The size check happens before any parsing work, so an oversized document
/// costs a single length comparison.
pub fn parse_json_limited(input: &str, max_bytes: usize) -> Result<JsonValue, JsonError> {
    if input.len() > max_bytes {
        return Err(JsonError {
            offset: max_bytes,
            msg: "input exceeds size limit",
        });
    }
    let mut p = Parser::new(input);
    let v = p.parse_value(0)?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(p.err("trailing characters after JSON value"));
    }
    Ok(v)
}

/// Appends a quoted, RFC 8259 escaped JSON string into out.
pub fn push_escaped_json_str(out: &mut String, s: &str) {
    use std::fmt::Write;
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Serializes a value into compact RFC 8259 JSON text.
///
/// Round-trip stability is guaranteed for every value the parser accepts:
/// parse_json(to_json_string(v)) == v. Integers are written without a
/// fractional part, negative zero keeps its sign, and non-finite values
/// (which the parser cannot produce) are written as null.
pub fn to_json_string(val: &JsonValue) -> String {
    let mut out = String::new();
    write_json(val, &mut out);
    out
}

fn write_json(val: &JsonValue, out: &mut String) {
    use std::fmt::Write;
    match val {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(true) => out.push_str("true"),
        JsonValue::Bool(false) => out.push_str("false"),
        JsonValue::Number(x) => {
            if !x.is_finite() {
                out.push_str("null");
            } else if *x == 0.0 {
                if x.is_sign_negative() {
                    out.push_str("-0");
                } else {
                    out.push('0');
                }
            } else if x.fract() == 0.0 && x.abs() < 1e15 {
                let _ = write!(out, "{}", *x as i64);
            } else {
                let _ = write!(out, "{x}");
            }
        }
        JsonValue::String(s) => push_escaped_json_str(out, s),
        JsonValue::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_json(item, out);
            }
            out.push(']');
        }
        JsonValue::Object(pairs) => {
            out.push('{');
            for (i, (k, v)) in pairs.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                push_escaped_json_str(out, k);
                out.push(':');
                write_json(v, out);
            }
            out.push('}');
        }
    }
}

/// Streams a JSONL file line-by-line, skipping blank lines.
///
/// The callback receives the zero-based line index (counting blank lines) and
/// the parsed value. Returning an error aborts the iteration.
pub fn for_each_jsonl_line<F>(path: &Path, cb: F) -> Result<(), JsonlError>
where
    F: FnMut(usize, JsonValue) -> Result<(), std::io::Error>,
{
    for_each_jsonl_line_limited(path, DEFAULT_MAX_LINE_BYTES, cb)
}

/// Streams a JSONL file, rejecting any line longer than max_line_bytes.
pub fn for_each_jsonl_line_limited<F>(
    path: &Path,
    max_line_bytes: usize,
    mut cb: F,
) -> Result<(), JsonlError>
where
    F: FnMut(usize, JsonValue) -> Result<(), std::io::Error>,
{
    let f = File::open(path)?;
    let reader = BufReader::new(f);
    for (idx, line) in reader.lines().enumerate() {
        let line = line?;
        if line.len() > max_line_bytes {
            return Err(JsonlError::Json(JsonError {
                offset: max_line_bytes,
                msg: "JSONL line exceeds size limit",
            }));
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val = parse_json_limited(trimmed, max_line_bytes)?;
        cb(idx, val)?;
    }
    Ok(())
}

/// Counts the non-blank lines of a JSONL file without parsing them.
pub fn count_jsonl_lines(path: &Path) -> Result<usize, JsonlError> {
    let f = File::open(path)?;
    let reader = BufReader::new(f);
    let mut n = 0usize;
    for line in reader.lines() {
        let line = line?;
        if !line.trim().is_empty() {
            n += 1;
        }
    }
    Ok(n)
}
