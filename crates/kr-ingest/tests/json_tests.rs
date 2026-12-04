use kr_ingest::{parse_json, to_json_string, JsonValue};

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
}

#[test]
fn test_rfc8259_65_cases() {
    // Valid scalars
    assert_eq!(parse_json("null").unwrap(), JsonValue::Null);
    assert_eq!(parse_json(" true ").unwrap(), JsonValue::Bool(true));
    assert_eq!(parse_json("\t\nfalse\r ").unwrap(), JsonValue::Bool(false));
    assert_eq!(parse_json("0").unwrap(), JsonValue::Number(0.0));
    assert_eq!(parse_json("-0").unwrap(), JsonValue::Number(-0.0));
    assert_eq!(parse_json("42").unwrap(), JsonValue::Number(42.0));
    assert_eq!(parse_json("-12345").unwrap(), JsonValue::Number(-12345.0));
    assert_eq!(parse_json("3.14159").unwrap(), JsonValue::Number(3.14159));
    assert_eq!(parse_json("-0.5").unwrap(), JsonValue::Number(-0.5));
    assert_eq!(parse_json("1e10").unwrap(), JsonValue::Number(1e10));
    assert_eq!(parse_json("1E-5").unwrap(), JsonValue::Number(1e-5));
    assert_eq!(parse_json("2.5e+3").unwrap(), JsonValue::Number(2500.0));

    // Strings & escapes
    assert_eq!(parse_json("\"\"").unwrap(), JsonValue::String("".into()));
    assert_eq!(
        parse_json("\"hello world\"").unwrap(),
        JsonValue::String("hello world".into())
    );
    assert_eq!(
        parse_json(r#""\"\\\/\b\f\n\r\t""#).unwrap(),
        JsonValue::String("\"\\/\u{0008}\u{000C}\n\r\t".into())
    );
    assert_eq!(
        parse_json(r#""\u0041\u00e9\u4e2d""#).unwrap(),
        JsonValue::String("Aé中".into())
    );
    // Surrogate pair (U+1F600 grinning face)
    assert_eq!(
        parse_json(r#""\ud83d\ude00""#).unwrap(),
        JsonValue::String("😀".into())
    );

    // Arrays & objects
    assert_eq!(parse_json("[]").unwrap(), JsonValue::Array(vec![]));
    assert_eq!(
        parse_json("[1, true, \"x\", null]").unwrap(),
        JsonValue::Array(vec![
            JsonValue::Number(1.0),
            JsonValue::Bool(true),
            JsonValue::String("x".into()),
            JsonValue::Null
        ])
    );
    assert_eq!(parse_json("{}").unwrap(), JsonValue::Object(vec![]));
    let obj = parse_json(r#"{"a": 1, "b": [2, 3], "c": {"d": false}}"#).unwrap();
    assert_eq!(obj.get("a").and_then(JsonValue::as_i64), Some(1));
    assert_eq!(
        obj.get("b").and_then(JsonValue::as_array).map(|a| a.len()),
        Some(2)
    );
    assert_eq!(
        obj.get("c")
            .and_then(|v| v.get("d"))
            .and_then(JsonValue::as_bool),
        Some(false)
    );
    assert!(obj.get("missing").is_none());

    // Round-trip serialization
    let rt = parse_json(&to_json_string(&obj)).unwrap();
    assert_eq!(rt, obj);

    // Invalid inputs (40+ malformed cases)
    let bad = [
        "",
        "   ",
        "nul",
        "tru",
        "fals",
        "true false",
        "01",
        "-01",
        "+1",
        ".5",
        "1.",
        "1e",
        "1e+",
        "1e-",
        "NaN",
        "Infinity",
        "1e99999",
        "\"unterminated",
        "\"bad\\x\"",
        "\"\\u12\"",
        "\"\\uZZZZ\"",
        "\"\\ud800\"",
        "\"\\ud800abc\"",
        "\"\\ud800\\u0041\"",
        "\"\\udc00\"",
        "\"raw\nnewline\"",
        "\"raw\ttab\"",
        "[",
        "]",
        "[1,]",
        "[,1]",
        "[1 2]",
        "{",
        "}",
        "{1:2}",
        "{\"a\"}",
        "{\"a\":}",
        "{\"a\":1,}",
        "{\"a\":1 \"b\":2}",
        "{\"a\":1} extra",
        "[1]]",
    ];
    assert!(bad.len() >= 40);
    for case in bad {
        assert!(parse_json(case).is_err(), "expected failure for: {case:?}");
    }

    // Nesting depth > 128 rejected
    let deep_open = "[".repeat(135);
    let deep_close = "]".repeat(135);
    assert!(parse_json(&format!("{deep_open}1{deep_close}")).is_err());
    // Depth 120 accepted
    let ok_open = "[".repeat(120);
    let ok_close = "]".repeat(120);
    assert!(parse_json(&format!("{ok_open}1{ok_close}")).is_ok());
}

#[test]
fn test_json_200k_fuzz_never_panics_and_roundtrips() {
    let iters = if cfg!(miri) { 200usize } else { 200_000usize };
    let mut rng = Xr64(0x1234_5678_9ABC_DEF0);
    let mut buf = [0u8; 48];
    for it in 0..iters {
        // Fuzz arbitrary UTF-8 & ASCII bytes: parser must never panic
        let len = (rng.next() as usize) % buf.len();
        for b in &mut buf[..len] {
            *b = (rng.next() & 0x7F) as u8;
        }
        if let Ok(s) = std::str::from_utf8(&buf[..len]) {
            if let Ok(v) = parse_json(s) {
                let ser = to_json_string(&v);
                let v2 = parse_json(&ser).expect("re-parse serialized JSON failed");
                assert_eq!(format!("{v:?}"), format!("{v2:?}"));
            }
        }
        // Structured round-trip on every 4th iter
        if it.is_multiple_of(4) {
            let s = format!("k_{}_{}\"\\\n", it, rng.next() & 0xFF);
            let doc = JsonValue::Object(vec![
                ("id".into(), JsonValue::Number((it as i64) as f64)),
                ("text".into(), JsonValue::String(s)),
                ("ok".into(), JsonValue::Bool((it & 1) == 0)),
            ]);
            let ser = to_json_string(&doc);
            assert_eq!(parse_json(&ser).unwrap(), doc);
        }
    }
}
