//! The keyrag command line interface.
//!
//! Subcommands:
//!
//! - index:    build an index from a JSONL corpus
//! - query:    run a query against an index
//! - add:      add a document to an index
//! - delete:   delete a document from an index
//! - refresh:  rebuild the in-memory snapshot of an index
//! - flush:    commit the write buffer of an index to disk
//! - inspect:  report the layout of an index
//! - verify:   verify an index directory
//! - trace:    print the trace of a query
//! - adapter:  speak the kr-adapter/1 benchmark protocol on stdin/stdout
//!
//! Exit codes: 0 on success, 1 for a usage or runtime error, 2 for a data
//! error.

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

mod adapter;
mod args;
mod inspect;
mod query;
mod vectors;

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use kr_engine::lifecycle::{verify_dir, AddDoc, IndexHandle, LifecycleConfig};
use kr_ingest::json::{for_each_jsonl_line, JsonValue};

use args::Args;
use vectors::VectorSource;

/// Exit code for a usage or runtime error.
pub const EXIT_ERROR: u8 = 1;
/// Exit code for a data error.
pub const EXIT_DATA: u8 = 2;

/// An error of the command line interface, carrying its exit code.
#[derive(Debug)]
pub enum CliError {
    /// The command line was wrong.
    Usage(String),
    /// The operation failed at runtime.
    Runtime(String),
    /// The input data was invalid.
    Data(String),
}

impl CliError {
    /// The process exit code of this error.
    pub fn exit_code(&self) -> u8 {
        match self {
            Self::Usage(_) | Self::Runtime(_) => EXIT_ERROR,
            Self::Data(_) => EXIT_DATA,
        }
    }
}

impl std::fmt::Display for CliError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Usage(m) => write!(f, "{m}"),
            Self::Runtime(m) => write!(f, "{m}"),
            Self::Data(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for CliError {}

impl From<std::io::Error> for CliError {
    fn from(e: std::io::Error) -> Self {
        Self::Runtime(e.to_string())
    }
}

impl From<kr_format::FormatError> for CliError {
    fn from(e: kr_format::FormatError) -> Self {
        match e {
            kr_format::FormatError::Io(ref ioe) if ioe.kind() == std::io::ErrorKind::NotFound => {
                Self::Runtime(e.to_string())
            }
            other => Self::Data(other.to_string()),
        }
    }
}

impl From<kr_ingest::JsonError> for CliError {
    fn from(e: kr_ingest::JsonError) -> Self {
        Self::Data(e.to_string())
    }
}

/// A document of a JSONL corpus.
struct CorpusDoc {
    id: String,
    title: Option<String>,
    text: String,
    embedding: Option<Vec<f32>>,
    /// Per-record groups, when the record carries a `groups` array.
    groups: Option<Vec<u64>>,
}

/// Collects the process arguments as UTF-8 strings.
///
/// `std::env::args()` panics on a non-UTF-8 argument; the CLI must report a
/// data error instead.
fn collect_args() -> Result<Vec<String>, CliError> {
    let mut argv = Vec::new();
    for (index, arg) in std::env::args_os().skip(1).enumerate() {
        match arg.into_string() {
            Ok(text) => argv.push(text),
            Err(raw) => {
                return Err(CliError::Data(format!(
                    "argument {} is not valid UTF-8: {:?}",
                    index + 1,
                    raw
                )))
            }
        }
    }
    Ok(argv)
}

fn main() -> ExitCode {
    match collect_args().and_then(|argv| run(&argv)) {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("keyrag: {e}");
            ExitCode::from(e.exit_code())
        }
    }
}

/// Runs one command line and returns the process exit code.
fn run(argv: &[String]) -> Result<u8, CliError> {
    let args = Args::parse(argv).map_err(CliError::Usage)?;
    if args.command.is_empty() {
        print_usage();
        return Ok(0);
    }
    if args.has("help") {
        print_usage();
        return Ok(0);
    }
    match args.command.as_str() {
        "index" => cmd_index(&args),
        "query" => query::cmd_query(&args),
        "add" => cmd_add(&args),
        "delete" => cmd_delete(&args),
        "refresh" => cmd_refresh(&args),
        "flush" => cmd_flush(&args),
        "inspect" => inspect::cmd_inspect(&args),
        "verify" => cmd_verify(&args),
        "trace" => query::cmd_trace(&args),
        "adapter" => adapter::cmd_adapter(&args),
        other => Err(CliError::Usage(format!(
            "unknown subcommand '{other}'; run 'keyrag --help' for the list"
        ))),
    }
}

fn print_usage() {
    println!(
        r#"keyrag - the KeyRAG command line interface

USAGE:
    keyrag <command> [options]

COMMANDS:
    index <corpus.jsonl> --out DIR [--vectors CACHE_DIR] [--static-model FILE.krm]
                       [--groups IDS] [--restricted] [--dim N]
        Build an index from a JSONL corpus. Each record needs an 'id' and may
        carry 'title', 'text', 'embedding' and 'groups'.

    query <text> --index DIR [--vector-file FILE] [--k N] [--principal IDS]
                   [--mode hybrid|lexical|dense] [--verify] [--json]
        Run a query and print the ranked hits. --verify checks every section
        CRC before querying.

    add --index DIR --id ID [--title TITLE] --text TEXT [--vector-file FILE]
        [--groups IDS]
        Add one document and commit it.

    delete --index DIR --id ID
        Delete one document and commit it.

    refresh --index DIR
        Rebuild the in-memory snapshot without writing to disk.

    flush --index DIR
        Commit the write buffer to a new segment.

    inspect --index DIR [--json]
        Report the segments, the size of every section, the term count and the
        vector count of an index.

    verify --index DIR
        Verify an index directory and report its counters.

    trace --index DIR [--text TEXT] [--mode MODE] [--k N]
        Run a query and print the trace of its stages.

    adapter [--config FILE] [--scratch-dir DIR]
        Speak the kr-adapter/1 benchmark protocol on stdin and stdout.

EXIT CODES:
    0  success
    1  usage or runtime error
    2  data error
"#
    );
}

/// Builds a corpus record from a parsed JSON value.
fn corpus_doc(value: &JsonValue) -> Result<CorpusDoc, CliError> {
    let id = value
        .get("id")
        .or_else(|| value.get("_id"))
        .and_then(JsonValue::as_str)
        .ok_or_else(|| CliError::Data("corpus record is missing an 'id' field".to_string()))?
        .to_string();
    let text = value
        .get("text")
        .or_else(|| value.get("content"))
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_string();
    let title = value
        .get("title")
        .and_then(JsonValue::as_str)
        .map(|s| s.to_string());
    let embedding = match value.get("embedding").or_else(|| value.get("vector")) {
        None => None,
        Some(JsonValue::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let x = item.as_f64().ok_or_else(|| {
                    CliError::Data("corpus 'embedding' must hold only numbers".to_string())
                })?;
                out.push(x as f32);
            }
            Some(out)
        }
        Some(_) => {
            return Err(CliError::Data(
                "corpus 'embedding' must be an array of numbers".to_string(),
            ))
        }
    };
    let groups = match value.get("groups") {
        None => None,
        Some(JsonValue::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let raw = item.as_f64().ok_or_else(|| {
                    CliError::Data("corpus 'groups' must hold only integer group ids".to_string())
                })?;
                if raw < 0.0 || raw.fract() != 0.0 || raw > u64::MAX as f64 {
                    return Err(CliError::Data(
                        "corpus 'groups' must hold only non-negative integer group ids".to_string(),
                    ));
                }
                out.push(raw as u64);
            }
            Some(out)
        }
        Some(_) => {
            return Err(CliError::Data(
                "corpus 'groups' must be an array of integers".to_string(),
            ))
        }
    };
    Ok(CorpusDoc {
        id,
        title,
        text,
        embedding,
        groups,
    })
}

/// Reads a JSONL corpus and rejects duplicate ids.
fn load_corpus(path: &Path) -> Result<Vec<CorpusDoc>, CliError> {
    let mut docs: Vec<CorpusDoc> = Vec::new();
    for_each_jsonl_line(path, |_idx, value| {
        let doc = corpus_doc(&value)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
        docs.push(doc);
        Ok(())
    })
    .map_err(|e| match e {
        kr_ingest::JsonlError::Io(ioe) if ioe.kind() == std::io::ErrorKind::InvalidData => {
            CliError::Data(ioe.to_string())
        }
        kr_ingest::JsonlError::Io(ioe) => CliError::from(ioe),
        kr_ingest::JsonlError::Json(je) => CliError::from(je),
    })?;
    let mut seen = BTreeSet::new();
    for doc in &docs {
        if !seen.insert(doc.id.clone()) {
            return Err(CliError::Data(format!(
                "duplicate document id '{}' in {}",
                doc.id,
                path.display()
            )));
        }
    }
    Ok(docs)
}

/// Parses a comma separated list of group ids.
pub fn parse_groups(raw: Option<&str>) -> Result<Vec<u64>, CliError> {
    let Some(raw) = raw else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for part in raw.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let id = part
            .parse::<u64>()
            .map_err(|_| CliError::Usage(format!("'{part}' is not a valid group id")))?;
        out.push(id);
    }
    Ok(out)
}

/// Fails when an index directory does not exist.
pub fn require_index_dir(dir: &Path) -> Result<(), CliError> {
    if !dir.exists() {
        return Err(CliError::Runtime(format!(
            "index directory {} does not exist",
            dir.display()
        )));
    }
    Ok(())
}

/// Opens an index for writing.
fn open_for_write(dir: &Path, dimension: usize, restricted: bool) -> Result<IndexHandle, CliError> {
    if !dir.exists() {
        return Err(CliError::Runtime(format!(
            "index directory {} does not exist",
            dir.display()
        )));
    }
    let config = LifecycleConfig {
        dimension,
        open_mode: !restricted,
        restricted,
        ..Default::default()
    };
    Ok(IndexHandle::open_or_create(dir, config)?)
}

/// Builds an index from a JSONL corpus.
fn cmd_index(args: &Args) -> Result<u8, CliError> {
    let corpus_path = args
        .positional(0)
        .ok_or_else(|| CliError::Usage("index requires a corpus JSONL path".to_string()))?;
    let out = PathBuf::from(args.require("out").map_err(CliError::Usage)?);
    let cli_groups = parse_groups(args.value("groups"))?;
    let docs = load_corpus(Path::new(corpus_path))?;
    let source = VectorSource::resolve(args.value("vectors"), args.value("static-model"))?;
    let any_groups = !cli_groups.is_empty()
        || docs
            .iter()
            .any(|d| d.groups.as_ref().is_some_and(|g| !g.is_empty()));
    let restricted = args.has("restricted") || any_groups;

    let explicit_dim = match args.value("dim") {
        Some(raw) => Some(
            raw.parse::<usize>()
                .map_err(|_| CliError::Usage(format!("--dim must be a number, got '{raw}'")))?,
        ),
        None => None,
    };
    let inline_dim = docs
        .iter()
        .find_map(|d| d.embedding.as_ref().map(|e| e.len()));
    let dimension = explicit_dim
        .or_else(|| source.dimension())
        .or(inline_dim)
        .unwrap_or(384);

    let mut scratch = kr_models::static_embedder::StaticEmbedScratch::new(dimension);
    let mut buffer: Vec<f32> = Vec::new();
    std::fs::create_dir_all(&out)
        .map_err(|e| CliError::Runtime(format!("cannot create {}: {e}", out.display())))?;
    let index = open_for_write(&out, dimension, restricted)?;
    let mut added = 0usize;
    for doc in &docs {
        let inline = doc.embedding.as_deref();
        let vector = source.vector_for(&doc.id, &doc.text, inline, &mut scratch, &mut buffer)?;
        if let Some(v) = vector.as_ref() {
            if v.len() != dimension {
                return Err(CliError::Data(format!(
                    "document '{}' has {} dimensions but the index uses {dimension}",
                    doc.id,
                    v.len()
                )));
            }
        }
        let groups = doc.groups.clone().unwrap_or_else(|| cli_groups.clone());
        let is_public = groups.is_empty();
        index
            .add(AddDoc {
                external_id: doc.id.clone(),
                title: doc.title.clone(),
                text: doc.text.clone(),
                vector,
                group_ids: groups,
                is_public,
                columns: Vec::new(),
            })
            .map_err(|e| CliError::Data(format!("cannot add '{}': {e}", doc.id)))?;
        added += 1;
    }
    index.flush()?;
    let stats = index.stats()?;
    println!(
        "indexed {added} documents into {} (generation {}, {} live, {})",
        out.display(),
        stats.generation,
        stats.num_live,
        if restricted { "restricted" } else { "open" }
    );
    Ok(0)
}

/// Adds one document to an existing index.
fn cmd_add(args: &Args) -> Result<u8, CliError> {
    let dir = PathBuf::from(args.require("index").map_err(CliError::Usage)?);
    let id = args.require("id").map_err(CliError::Usage)?.to_string();
    let text = args.require("text").map_err(CliError::Usage)?.to_string();
    let title = args.value("title").map(|t| t.to_string());
    let groups = parse_groups(args.value("groups"))?;
    let is_public = groups.is_empty();
    let vector = match args.value("vector-file") {
        Some(p) => Some(vectors::read_vector_file(Path::new(p))?),
        None => None,
    };
    let index = open_for_write(&dir, 384, false)?;
    index
        .add(AddDoc {
            external_id: id.clone(),
            title,
            text,
            vector,
            group_ids: groups,
            is_public,
            columns: Vec::new(),
        })
        .map_err(|e| CliError::Data(format!("cannot add '{id}': {e}")))?;
    index.flush()?;
    println!("added '{id}'");
    Ok(0)
}

/// Deletes one document from an existing index.
fn cmd_delete(args: &Args) -> Result<u8, CliError> {
    let dir = PathBuf::from(args.require("index").map_err(CliError::Usage)?);
    let id = args.require("id").map_err(CliError::Usage)?.to_string();
    let index = open_for_write(&dir, 384, false)?;
    index
        .delete(&id)
        .map_err(|e| CliError::Data(format!("cannot delete '{id}': {e}")))?;
    index.flush()?;
    println!("deleted '{id}'");
    Ok(0)
}

/// Rebuilds the in-memory snapshot of an index.
fn cmd_refresh(args: &Args) -> Result<u8, CliError> {
    let dir = PathBuf::from(args.require("index").map_err(CliError::Usage)?);
    let index = open_for_write(&dir, 384, false)?;
    index.refresh()?;
    println!("refreshed {}", dir.display());
    Ok(0)
}

/// Commits the write buffer of an index.
fn cmd_flush(args: &Args) -> Result<u8, CliError> {
    let dir = PathBuf::from(args.require("index").map_err(CliError::Usage)?);
    let index = open_for_write(&dir, 384, false)?;
    index.flush()?;
    let stats = index.stats()?;
    println!(
        "flushed {} (generation {}, {} live)",
        dir.display(),
        stats.generation,
        stats.num_live
    );
    Ok(0)
}

/// Verifies an index directory.
fn cmd_verify(args: &Args) -> Result<u8, CliError> {
    let dir = PathBuf::from(args.require("index").map_err(CliError::Usage)?);
    require_index_dir(&dir)?;
    let report = verify_dir(&dir)?;
    println!(
        "verified {} (generation {}, {} segments, {} chunks, {} live documents)",
        dir.display(),
        report.generation,
        report.segments_checked,
        report.total_chunks,
        report.live_docs
    );
    Ok(0)
}
