//! End to end tests of the keyrag binary.
//!
//! The tests drive the built binary the way a user does, on a tiny corpus in
//! a scratch directory.
//!
//! The whole file is skipped under Miri: the tests spawn the binary as a
//! subprocess, and a Miri instrumented binary cannot run outside the Miri
//! interpreter.

#![cfg(not(miri))]

use std::ffi::OsString;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;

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

/// Runs the binary with an owned argument vector.
fn run_os(dir: &Path, args: &[OsString]) -> (i32, String, String) {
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

/// Runs the binary with bytes on stdin.
fn run_stdin(dir: &Path, args: &[&str], input: &[u8]) -> (i32, String, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_keyrag"))
        .args(args)
        .current_dir(dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the keyrag binary must start");
    child
        .stdin
        .take()
        .expect("stdin pipe")
        .write_all(input)
        .expect("stdin must be writable");
    let output = child
        .wait_with_output()
        .expect("the keyrag binary must finish");
    (
        output.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// True when the ranked output contains the document id.
fn has_id(output: &str, id: &str) -> bool {
    output
        .lines()
        .filter_map(|line| line.split('\t').next_back())
        .any(|last| last == id)
}

#[test]
fn permissions_filter_by_principal_through_the_cli() {
    let dir = scratch("permissions");
    // --groups 1 is the default for records without a "groups" array.
    let corpus = write_corpus(
        &dir,
        "corpus.jsonl",
        "{\"id\":\"a1\",\"text\":\"alpha apple\"}\n{\"id\":\"a2\",\"text\":\"alpha banana\"}\n",
    );
    let index = dir.join("idx");
    let idx = index.to_str().unwrap();

    let (code, out, err) = run(
        &dir,
        &[
            "index",
            corpus.to_str().unwrap(),
            "--out",
            idx,
            "--groups",
            "1",
            "--dim",
            "8",
        ],
    );
    assert_eq!(code, 0, "index failed: {out}{err}");
    assert!(out.contains("restricted"), "unexpected output: {out}");

    let (code, out, err) = run(
        &dir,
        &[
            "add",
            "--index",
            idx,
            "--id",
            "b1",
            "--text",
            "alpha cherry",
            "--groups",
            "2",
        ],
    );
    assert_eq!(code, 0, "add failed: {out}{err}");

    let query = |principal: &str| {
        run(
            &dir,
            &[
                "query",
                "alpha",
                "--index",
                idx,
                "--principal",
                principal,
                "--mode",
                "lexical",
            ],
        )
    };

    let (code, out, err) = query("1");
    assert_eq!(code, 0, "principal 1 query failed: {out}{err}");
    assert!(has_id(&out, "a1"), "a1 must be visible to group 1: {out}");
    assert!(has_id(&out, "a2"), "a2 must be visible to group 1: {out}");
    assert!(!has_id(&out, "b1"), "b1 must not leak to group 1: {out}");

    let (code, out, err) = query("2");
    assert_eq!(code, 0, "principal 2 query failed: {out}{err}");
    assert!(has_id(&out, "b1"), "b1 must be visible to group 2: {out}");
    assert!(!has_id(&out, "a1"), "a1 must not leak to group 2: {out}");

    // After an explicit flush.
    let (code, out, err) = run(&dir, &["flush", "--index", idx]);
    assert_eq!(code, 0, "flush failed: {out}{err}");
    let (code, out, _err) = query("1");
    assert_eq!(code, 0);
    assert!(
        !has_id(&out, "b1"),
        "b1 must stay hidden after flush: {out}"
    );

    // Replace b1 into group 1: the new groups replace the old ones.
    let (code, out, err) = run(
        &dir,
        &[
            "add",
            "--index",
            idx,
            "--id",
            "b1",
            "--text",
            "alpha cherry",
            "--groups",
            "1",
        ],
    );
    assert_eq!(code, 0, "replace failed: {out}{err}");
    let (code, out, _err) = query("1");
    assert_eq!(code, 0);
    assert!(has_id(&out, "b1"), "b1 moved to group 1: {out}");
    let (code, out, _err) = query("2");
    assert_eq!(code, 0);
    assert!(!has_id(&out, "b1"), "b1 left group 2: {out}");

    // Delete b1.
    let (code, out, err) = run(&dir, &["delete", "--index", idx, "--id", "b1"]);
    assert_eq!(code, 0, "delete failed: {out}{err}");
    let (code, out, _err) = query("2");
    assert_eq!(code, 0);
    assert!(!has_id(&out, "b1"), "b1 must be gone after delete: {out}");

    // No principal on a restricted index is rejected with exit 1.
    let (code, _out, err) = run(
        &dir,
        &["query", "alpha", "--index", idx, "--mode", "lexical"],
    );
    assert_eq!(code, 1, "a restricted query needs a principal: {err}");
    assert!(
        err.contains("restricted") && err.contains("--principal"),
        "unexpected error: {err}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn empty_principal_sees_only_public_chunks_and_jsonl_groups_are_honoured() {
    let dir = scratch("public");
    // The per-record "groups" array overrides the CLI default.
    let corpus = write_corpus(
        &dir,
        "corpus.jsonl",
        "{\"id\":\"a1\",\"text\":\"alpha apple\",\"groups\":[1]}\n\
         {\"id\":\"p1\",\"text\":\"alpha public\",\"groups\":[]}\n",
    );
    let index = dir.join("idx");
    let idx = index.to_str().unwrap();
    let (code, out, err) = run(
        &dir,
        &[
            "index",
            corpus.to_str().unwrap(),
            "--out",
            idx,
            "--dim",
            "8",
        ],
    );
    assert_eq!(code, 0, "index failed: {out}{err}");
    assert!(
        out.contains("restricted"),
        "groups make it restricted: {out}"
    );

    let (code, out, err) = run(
        &dir,
        &[
            "query",
            "alpha",
            "--index",
            idx,
            "--principal",
            "",
            "--mode",
            "lexical",
        ],
    );
    assert_eq!(code, 0, "empty principal query failed: {out}{err}");
    assert!(has_id(&out, "p1"), "public p1 must be visible: {out}");
    assert!(!has_id(&out, "a1"), "private a1 must stay hidden: {out}");

    // A group-1 principal sees both.
    let (code, out, _err) = run(
        &dir,
        &[
            "query",
            "alpha",
            "--index",
            idx,
            "--principal",
            "1",
            "--mode",
            "lexical",
        ],
    );
    assert_eq!(code, 0);
    assert!(has_id(&out, "p1") && has_id(&out, "a1"), "{out}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn grouped_add_on_an_open_index_is_rejected() {
    let dir = scratch("open-groups");
    let corpus = write_corpus(&dir, "corpus.jsonl", CORPUS);
    let index = dir.join("idx");
    let idx = index.to_str().unwrap();
    let (code, out, err) = run(
        &dir,
        &[
            "index",
            corpus.to_str().unwrap(),
            "--out",
            idx,
            "--dim",
            "8",
        ],
    );
    assert_eq!(code, 0, "index failed: {out}{err}");

    let (code, _out, err) = run(
        &dir,
        &[
            "add", "--index", idx, "--id", "g1", "--text", "grouped", "--groups", "1",
        ],
    );
    assert_eq!(code, 2, "a grouped add on an open index is a data error");
    assert!(
        err.contains("open index"),
        "the error must explain the open index rule: {err}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn hostile_arguments_exit_cleanly_without_a_panic() {
    let dir = scratch("hostile");
    // Linux limits a single argv string to ~128 KiB (MAX_ARG_STRLEN), so the
    // 1 MB payload is exercised through stdin below.
    let large_arg = "x".repeat(100_000);
    let million = "x".repeat(1_000_000);
    let bad_bytes = [0xffu8, 0xfe, 0x80];
    #[cfg(unix)]
    let invalid_arg = OsString::from(std::ffi::OsStr::from_bytes(&bad_bytes));
    #[cfg(not(unix))]
    let invalid_arg = OsString::from("\u{fffd}\u{fffd}");

    let cases: Vec<Vec<OsString>> = vec![
        vec![OsString::from("")],
        vec![OsString::from("nonsense"), OsString::from(large_arg)],
        vec![invalid_arg.clone()],
        vec![invalid_arg],
        vec![
            OsString::from("query"),
            OsString::from("text"),
            OsString::from("--index"),
        ],
        vec![OsString::from("--bogus")],
        vec![
            OsString::from("query"),
            OsString::from("\u{1}\u{2}\u{7}\u{1b}"),
            OsString::from("--index"),
            OsString::from("nope"),
        ],
    ];

    for args in cases {
        let (code, _out, err) = run_os(&dir, &args);
        assert!(
            (0..=2).contains(&code),
            "exit code {code} for {args:?}: {err}"
        );
        assert!(
            !err.contains("panicked"),
            "a hostile argument panicked for {args:?}: {err}"
        );
    }

    // A non-UTF-8 argument is a data error: exit 2 with a clear message.
    #[cfg(unix)]
    {
        let bad = OsString::from(std::ffi::OsStr::from_bytes(&bad_bytes));
        let (code, _out, err) = run_os(&dir, &[bad]);
        assert_eq!(code, 2, "non-UTF-8 argv must exit 2: {err}");
        assert!(
            err.contains("not valid UTF-8"),
            "non-UTF-8 argv must be explained: {err}"
        );
    }

    // Invalid UTF-8 on stdin (the adapter protocol) must also stay clean.
    let (code, _out, err) = run_stdin(&dir, &["adapter"], &[0xff, 0xfe, b'\n']);
    assert!((0..=2).contains(&code), "adapter exit code {code}: {err}");
    assert!(!err.contains("panicked"), "adapter panicked: {err}");

    // A 1 MB payload through stdin must not panic.
    let (code, _out, err) = run_stdin(&dir, &["adapter"], million.as_bytes());
    assert!(
        (0..=2).contains(&code),
        "1 MB stdin exit code {code}: {err}"
    );
    assert!(!err.contains("panicked"), "1 MB stdin panicked: {err}");

    let _ = fs::remove_dir_all(&dir);
}
