//! Protocol and error-path tests for `keyrag adapter`.
//!
//! Skipped under Miri because the tests spawn the `keyrag` binary.

#![cfg(not(miri))]

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

use kr_ingest::json::JsonValue;

static SCRATCH_COUNTER: AtomicUsize = AtomicUsize::new(0);

fn scratch(name: &str) -> PathBuf {
    let counter = SCRATCH_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut dir = std::env::temp_dir();
    dir.push(format!(
        "kr-adapter-test-{}-{name}-{counter}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("scratch directory must be creatable");
    dir
}

fn drive_adapter(dir: &Path, lines: &[String]) -> Vec<JsonValue> {
    let mut child = Command::new(env!("CARGO_BIN_EXE_keyrag"))
        .arg("adapter")
        .current_dir(dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn keyrag adapter");
    {
        let stdin = child.stdin.as_mut().expect("stdin");
        for line in lines {
            writeln!(stdin, "{line}").expect("write stdin");
        }
    }
    let output = child.wait_with_output().expect("wait keyrag adapter");
    assert!(
        output.status.success(),
        "adapter exited with {:?}, stderr: {}",
        output.status.code(),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    stdout
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| kr_ingest::parse_json(l).expect("valid json response"))
        .collect()
}

#[test]
fn adapter_protocol_matches_cli_quality_on_tiny_corpus() {
    let dir = scratch("conformance");
    let corpus_path = dir.join("corpus.jsonl");
    let queries_path = dir.join("queries.jsonl");
    let scratch_dir = dir.join("scratch");
    let out_dir = dir.join("out");
    let cli_index = dir.join("cli_index");

    fs::write(
        &corpus_path,
        concat!(
            r#"{"_id":"d1","title":"Rust","text":"rust systems programming and memory safety"}"#,
            "\n",
            r#"{"_id":"d2","title":"Garden","text":"growing tomatoes in summer soil"}"#,
            "\n",
            r#"{"_id":"d3","title":"ABI","text":"c abi and rust ffi safety"}"#,
            "\n"
        ),
    )
    .unwrap();
    fs::write(
        &queries_path,
        concat!(
            r#"{"_id":"q1","text":"rust safety"}"#,
            "\n",
            r#"{"_id":"q2","text":"tomatoes"}"#,
            "\n"
        ),
    )
    .unwrap();

    // Run CLI path for reference ranking.
    let idx_out = Command::new(env!("CARGO_BIN_EXE_keyrag"))
        .args([
            "index",
            corpus_path.to_str().unwrap(),
            "--out",
            cli_index.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(idx_out.status.success());

    let q1_out = Command::new(env!("CARGO_BIN_EXE_keyrag"))
        .args([
            "query",
            "rust safety",
            "--index",
            cli_index.to_str().unwrap(),
            "--mode",
            "lexical",
            "--k",
            "3",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(q1_out.status.success());
    let q1_json = kr_ingest::parse_json(&String::from_utf8_lossy(&q1_out.stdout)).unwrap();
    let cli_q1_ids: Vec<String> = q1_json
        .get("hits")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|h| h.get("id").unwrap().as_str().unwrap().to_string())
        .collect();

    // Run adapter path.
    let msgs = vec![
        r#"{"id":1,"cmd":"hello","protocol":"kr-adapter/1"}"#.to_string(),
        format!(
            r#"{{"id":2,"cmd":"load_corpus","path":"{}"}}"#,
            corpus_path.display()
        ),
        format!(
            r#"{{"id":3,"cmd":"build","seed":1234,"scratch_dir":"{}","config":{{"mode":"lexical","vectors":"none"}}}}"#,
            scratch_dir.display()
        ),
        format!(
            r#"{{"id":4,"cmd":"query_batch","queries_path":"{}","k":3,"warmup_passes":1,"timed_passes":2,"out_dir":"{}"}}"#,
            queries_path.display(),
            out_dir.display()
        ),
        r#"{"id":5,"cmd":"shutdown"}"#.to_string(),
    ];

    let resps = drive_adapter(&dir, &msgs);
    assert_eq!(resps.len(), 5);
    for (i, r) in resps.iter().enumerate() {
        assert_eq!(r.get("ok").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(
            r.get("id").and_then(JsonValue::as_i64),
            Some((i + 1) as i64)
        );
    }
    assert_eq!(
        resps[0].get("protocol").and_then(JsonValue::as_str),
        Some("kr-adapter/1")
    );
    assert_eq!(
        resps[0].get("name").and_then(JsonValue::as_str),
        Some("keyrag")
    );
    assert_eq!(resps[1].get("docs").and_then(JsonValue::as_i64), Some(3));
    assert_eq!(
        resps[3].get("rank_stable").and_then(JsonValue::as_bool),
        Some(true)
    );

    let lat_bytes = fs::read(out_dir.join("latencies.u64le")).unwrap();
    assert_eq!(lat_bytes.len(), 2 * 2 * 8);

    let trec = fs::read_to_string(out_dir.join("run.trec")).unwrap();
    let adapter_q1_ids: Vec<String> = trec
        .lines()
        .filter(|l| l.starts_with("q1 "))
        .map(|l| l.split_whitespace().nth(2).unwrap().to_string())
        .collect();
    assert_eq!(adapter_q1_ids, cli_q1_ids);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn adapter_error_paths_return_clean_errors() {
    let dir = scratch("errors");
    let corpus_path = dir.join("corpus.jsonl");
    let empty_cache = dir.join("empty_cache");
    fs::create_dir_all(&empty_cache).unwrap();
    fs::write(
        &corpus_path,
        r#"{"_id":"d1","text":"hello"}"#.to_string() + "\n",
    )
    .unwrap();

    // 1. Unknown command
    let r1 = drive_adapter(&dir, &[r#"{"id":1,"cmd":"bogus"}"#.to_string()]);
    assert_eq!(r1.len(), 1);
    assert_eq!(r1[0].get("ok").and_then(JsonValue::as_bool), Some(false));
    assert!(r1[0]
        .get("error")
        .and_then(JsonValue::as_str)
        .unwrap()
        .contains("unknown command"));

    // 2. Bad config
    let r2 = drive_adapter(
        &dir,
        &[
            format!(
                r#"{{"id":1,"cmd":"load_corpus","path":"{}"}}"#,
                corpus_path.display()
            ),
            format!(
                r#"{{"id":2,"cmd":"build","seed":1,"scratch_dir":"{}","config":{{"mode":"invalid"}}}}"#,
                dir.join("s2").display()
            ),
        ],
    );
    assert_eq!(r2.len(), 2);
    assert_eq!(r2[1].get("ok").and_then(JsonValue::as_bool), Some(false));
    assert!(r2[1]
        .get("error")
        .and_then(JsonValue::as_str)
        .unwrap()
        .contains("unknown config.mode"));

    // 3. Missing vectors in bge-cache
    let r3 = drive_adapter(
        &dir,
        &[
            format!(
                r#"{{"id":1,"cmd":"load_corpus","path":"{}"}}"#,
                corpus_path.display()
            ),
            format!(
                r#"{{"id":2,"cmd":"build","seed":1,"scratch_dir":"{}","config":{{"mode":"hybrid","vectors":"bge-cache","cache_root":"{}"}}}}"#,
                dir.join("s3").display(),
                empty_cache.display()
            ),
        ],
    );
    assert_eq!(r3.len(), 2);
    assert_eq!(r3[1].get("ok").and_then(JsonValue::as_bool), Some(false));
    assert!(r3[1]
        .get("error")
        .and_then(JsonValue::as_str)
        .unwrap()
        .contains("no embedding cache"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn adapter_candidate_depth_and_threads_validation_e2e() {
    let dir = scratch("cand_threads");
    let corpus_path = dir.join("corpus.jsonl");
    let queries_path = dir.join("queries.jsonl");
    let out_dir = dir.join("out");
    fs::write(
        &corpus_path,
        "{\"_id\":\"d1\",\"text\":\"alpha beta\"}\n{\"_id\":\"d2\",\"text\":\"alpha gamma\"}\n",
    )
    .unwrap();
    fs::write(&queries_path, "{\"_id\":\"q1\",\"text\":\"alpha\"}\n").unwrap();

    for (label, bad_cfg, needle) in [
        (
            "zero_lex",
            r#"{"mode":"lexical","vectors":"none","lexical_candidates":0}"#,
            "lexical_candidates",
        ),
        (
            "zero_dense",
            r#"{"mode":"lexical","vectors":"none","dense_candidates":0}"#,
            "dense_candidates",
        ),
        (
            "threads_3",
            r#"{"mode":"lexical","vectors":"none","threads":3}"#,
            "threads=3",
        ),
    ] {
        let r = drive_adapter(
            &dir,
            &[
                format!(
                    r#"{{"id":1,"cmd":"load_corpus","path":"{}"}}"#,
                    corpus_path.display()
                ),
                format!(
                    r#"{{"id":2,"cmd":"build","seed":1,"scratch_dir":"{}","config":{bad_cfg}}}"#,
                    dir.join(label).display()
                ),
            ],
        );
        assert_eq!(r.len(), 2, "{label}");
        assert_eq!(
            r[1].get("ok").and_then(JsonValue::as_bool),
            Some(false),
            "{label}"
        );
        assert!(
            r[1].get("error")
                .and_then(JsonValue::as_str)
                .unwrap()
                .contains(needle),
            "{label}: {:?}",
            r[1]
        );
    }

    let ok_resps = drive_adapter(
        &dir,
        &[
            format!(
                r#"{{"id":1,"cmd":"load_corpus","path":"{}"}}"#,
                corpus_path.display()
            ),
            format!(
                r#"{{"id":2,"cmd":"build","seed":1,"scratch_dir":"{}","config":{{"mode":"lexical","vectors":"none","lexical_candidates":150,"dense_candidates":120,"threads":2}}}}"#,
                dir.join("ok_run").display()
            ),
            format!(
                r#"{{"id":3,"cmd":"query_batch","queries_path":"{}","k":2,"warmup_passes":0,"timed_passes":1,"out_dir":"{}"}}"#,
                queries_path.display(),
                out_dir.display()
            ),
            r#"{"id":4,"cmd":"shutdown"}"#.to_string(),
        ],
    );
    assert_eq!(ok_resps.len(), 4);
    for r in &ok_resps {
        assert_eq!(r.get("ok").and_then(JsonValue::as_bool), Some(true));
    }

    let _ = fs::remove_dir_all(&dir);
}
