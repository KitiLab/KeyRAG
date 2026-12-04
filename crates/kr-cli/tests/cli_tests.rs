//! End to end tests of the keyrag binary.
//!
//! The tests drive the built binary the way a user does, on a tiny corpus in
//! a scratch directory.
//!
//! The whole file is skipped under Miri: the tests spawn the binary as a
//! subprocess, and a Miri instrumented binary cannot run outside the Miri
//! interpreter.

#![cfg(not(miri))]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The corpus used by the tests.
const CORPUS: &str = r#"{"id": "doc-1", "title": "First", "text": "rust and the c abi integration"}
{"id": "doc-2", "title": "Second", "text": "unrelated content about gardening"}
{"id": "doc-3", "text": "more rust integration text"}
"#;

/// Counts the scratch directories handed out, so that two tests of the same
/// process never share one.
static SCRATCH_COUNTER: AtomicUsize = AtomicUsize::new(0);

/// Creates a scratch directory for one test.
fn scratch(name: &str) -> PathBuf {
    let counter = SCRATCH_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut dir = std::env::temp_dir();
    dir.push(format!(
        "kr-cli-test-{}-{name}-{counter}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("scratch directory must be creatable");
    dir
}

/// Runs the binary and returns its exit code and its output.
fn run(dir: &Path, args: &[&str]) -> (i32, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_keyrag"))
        .args(args)
        .current_dir(dir)
        .output()
        .expect("the keyrag binary must run");
    (
        output.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

fn write_corpus(dir: &Path, name: &str, body: &str) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, body).expect("corpus must be writable");
    path
}

#[test]
fn index_query_add_delete_verify_inspect() {
    let dir = scratch("flow");
    let corpus = write_corpus(&dir, "corpus.jsonl", CORPUS);
    let index = dir.join("idx");

    let (code, out, err) = run(
        &dir,
        &[
            "index",
            corpus.to_str().unwrap(),
            "--out",
            index.to_str().unwrap(),
        ],
    );
    assert_eq!(code, 0, "index failed: {out}{err}");
    assert!(
        out.contains("indexed 3 documents"),
        "unexpected output: {out}"
    );

    let (code, out, err) = run(
        &dir,
        &[
            "query",
            "rust integration",
            "--index",
            index.to_str().unwrap(),
            "--k",
            "3",
        ],
    );
    assert_eq!(code, 0, "query failed: {out}{err}");
    assert!(
        out.contains("doc-1") || out.contains("doc-3"),
        "unexpected output: {out}"
    );

    let (code, out, err) = run(
        &dir,
        &[
            "query",
            "rust integration",
            "--index",
            index.to_str().unwrap(),
            "--k",
            "3",
            "--json",
        ],
    );
    assert_eq!(code, 0, "query --json failed: {out}{err}");
    assert!(out.contains("\"hits\""), "unexpected output: {out}");
    assert!(
        out.contains("\"dense_rank\":null"),
        "unexpected output: {out}"
    );

    let (code, out, err) = run(
        &dir,
        &[
            "add",
            "--index",
            index.to_str().unwrap(),
            "--id",
            "doc-4",
            "--title",
            "Fourth",
            "--text",
            "another rust document",
        ],
    );
    assert_eq!(code, 0, "add failed: {out}{err}");

    let (code, out, err) = run(
        &dir,
        &[
            "query",
            "another",
            "--index",
            index.to_str().unwrap(),
            "--k",
            "5",
        ],
    );
    assert_eq!(code, 0, "query after add failed: {out}{err}");
    assert!(
        out.contains("doc-4"),
        "the added document must be found: {out}"
    );

    let (code, out, err) = run(
        &dir,
        &[
            "delete",
            "--index",
            index.to_str().unwrap(),
            "--id",
            "doc-2",
        ],
    );
    assert_eq!(code, 0, "delete failed: {out}{err}");

    let (code, out, err) = run(
        &dir,
        &[
            "query",
            "another",
            "--index",
            index.to_str().unwrap(),
            "--k",
            "5",
        ],
    );
    assert_eq!(code, 0, "query after delete failed: {out}{err}");
    assert!(
        !out.contains("doc-2"),
        "the deleted document must be gone: {out}"
    );

    let (code, out, err) = run(&dir, &["verify", "--index", index.to_str().unwrap()]);
    assert_eq!(code, 0, "verify failed: {out}{err}");
    assert!(out.contains("live documents"), "unexpected output: {out}");

    let (code, out, err) = run(&dir, &["inspect", "--index", index.to_str().unwrap()]);
    assert_eq!(code, 0, "inspect failed: {out}{err}");
    assert!(out.contains("segments:"), "unexpected output: {out}");
    assert!(out.contains("terms:"), "unexpected output: {out}");

    let (code, out, err) = run(
        &dir,
        &["inspect", "--index", index.to_str().unwrap(), "--json"],
    );
    assert_eq!(code, 0, "inspect --json failed: {out}{err}");
    assert!(out.contains("\"segments\""), "unexpected output: {out}");

    let (code, out, err) = run(
        &dir,
        &[
            "trace",
            "--index",
            index.to_str().unwrap(),
            "--text",
            "rust",
        ],
    );
    assert_eq!(code, 0, "trace failed: {out}{err}");
    assert!(out.contains("\"events\""), "unexpected output: {out}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn refresh_and_flush_succeed() {
    let dir = scratch("refresh");
    let corpus = write_corpus(&dir, "corpus.jsonl", CORPUS);
    let index = dir.join("idx");
    let (code, out, err) = run(
        &dir,
        &[
            "index",
            corpus.to_str().unwrap(),
            "--out",
            index.to_str().unwrap(),
        ],
    );
    assert_eq!(code, 0, "index failed: {out}{err}");

    let (code, out, err) = run(&dir, &["refresh", "--index", index.to_str().unwrap()]);
    assert_eq!(code, 0, "refresh failed: {out}{err}");

    let (code, out, err) = run(&dir, &["flush", "--index", index.to_str().unwrap()]);
    assert_eq!(code, 0, "flush failed: {out}{err}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn unknown_subcommand_is_a_usage_error() {
    let dir = scratch("usage");
    let (code, _out, err) = run(&dir, &["nonsense"]);
    assert_eq!(code, 1, "a usage error must exit with 1");
    assert!(
        err.contains("unknown subcommand"),
        "unexpected error: {err}"
    );

    let (code, _out, err) = run(&dir, &["query", "text"]);
    assert_eq!(code, 1, "a missing option must exit with 1");
    assert!(err.contains("--index"), "unexpected error: {err}");

    let (code, _out, err) = run(&dir, &["query", "text", "--index", "x", "--mode", "bogus"]);
    assert_eq!(code, 1, "an unknown mode must exit with 1");
    assert!(
        err.contains("unknown search mode"),
        "unexpected error: {err}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn broken_corpus_is_a_data_error() {
    let dir = scratch("data");
    let corpus = write_corpus(&dir, "corpus.jsonl", "{\"title\": \"no id here\"}\n");
    let index = dir.join("idx");
    let (code, _out, err) = run(
        &dir,
        &[
            "index",
            corpus.to_str().unwrap(),
            "--out",
            index.to_str().unwrap(),
        ],
    );
    assert_eq!(code, 2, "a data error must exit with 2: {err}");
    assert!(err.contains("missing an 'id'"), "unexpected error: {err}");

    let (code, _out, err) = run(
        &dir,
        &[
            "index",
            corpus.to_str().unwrap(),
            "--out",
            index.to_str().unwrap(),
        ],
    );
    assert_eq!(code, 2, "a duplicate id must exit with 2: {err}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn missing_index_directory_is_a_runtime_error() {
    let dir = scratch("missing");
    let (code, _out, err) = run(
        &dir,
        &["verify", "--index", dir.join("nope").to_str().unwrap()],
    );
    assert_eq!(code, 1, "a runtime error must exit with 1");
    assert!(err.contains("does not exist"), "unexpected error: {err}");

    let _ = fs::remove_dir_all(&dir);
}
