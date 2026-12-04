//! The adapter subcommand: the kr-adapter/1 benchmark protocol.
//!
//! The harness sends one JSON command per line on stdin and expects exactly
//! one JSON response per line on stdout. Everything else goes to stderr, so
//! that a stray line never breaks the protocol.

use std::collections::BTreeMap;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use kr_engine::lifecycle::{AddDoc, IndexHandle, LifecycleConfig};
use kr_engine::{QueryHit, QueryScratch, QuerySpec, SearchMode};
use kr_ingest::json::{to_json_string, JsonValue};

use crate::args::Args;
use crate::CliError;

/// The protocol version this adapter speaks.
pub const PROTOCOL: &str = "kr-adapter/1";
/// The adapter name; it must match the registry entry.
pub const NAME: &str = "keyrag";
/// The run name written into the trec file.
pub const RUN_NAME: &str = "keyrag";

/// The state the adapter keeps between commands.
struct AdapterState {
    /// The corpus staged by the harness.
    corpus: Option<PathBuf>,
    /// The index built by the adapter.
    index_dir: Option<PathBuf>,
    /// The search mode of the build.
    mode: SearchMode,
}

impl Default for AdapterState {
    fn default() -> Self {
        Self {
            corpus: None,
            index_dir: None,
            mode: SearchMode::Hybrid,
        }
    }
}

/// Builds a response object.
fn response(id: i64, ok: bool) -> JsonValue {
    let mut root = JsonValue::object();
    root.insert("ok", JsonValue::Bool(ok));
    root.insert("id", JsonValue::number(id as f64));
    root
}

/// Reads a string field of a request.
fn request_str(request: &JsonValue, key: &str) -> Result<String, CliError> {
    request
        .get(key)
        .and_then(JsonValue::as_str)
        .map(|s| s.to_string())
        .ok_or_else(|| CliError::Data(format!("the request has no '{key}' field")))
}

/// Reads an integer field of a request.
fn request_i64(request: &JsonValue, key: &str) -> Result<i64, CliError> {
    request
        .get(key)
        .and_then(JsonValue::as_i64)
        .ok_or_else(|| CliError::Data(format!("the request has no '{key}' field")))
}

/// The total size of every file under a directory.
fn directory_bytes(dir: &Path) -> u64 {
    let mut total = 0u64;
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            total = total.saturating_add(directory_bytes(&path));
        } else if let Ok(meta) = entry.metadata() {
            total = total.saturating_add(meta.len());
        }
    }
    total
}

/// Reads the queries of a run.
fn read_queries(path: &Path) -> Result<Vec<(String, String)>, CliError> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| CliError::Runtime(format!("cannot read {}: {e}", path.display())))?;
    let mut out = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let value = kr_ingest::parse_json(line).map_err(CliError::from)?;
        let id = value
            .get("_id")
            .or_else(|| value.get("id"))
            .and_then(JsonValue::as_str)
            .ok_or_else(|| CliError::Data("a query record has no '_id' field".to_string()))?
            .to_string();
        let qtext = value
            .get("text")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string();
        out.push((id, qtext));
    }
    Ok(out)
}

/// Runs the adapter protocol.
pub fn cmd_adapter(args: &Args) -> Result<u8, CliError> {
    let mut state = AdapterState::default();
    if let Some(config) = args.value("config") {
        let text = std::fs::read_to_string(config)
            .map_err(|e| CliError::Runtime(format!("cannot read {config}: {e}")))?;
        let value = kr_ingest::parse_json(&text).map_err(CliError::from)?;
        if let Some(mode) = value.get("mode").and_then(JsonValue::as_str) {
            state.mode = match mode {
                "hybrid" => SearchMode::Hybrid,
                "lexical" => SearchMode::Lexical,
                "dense" => SearchMode::Dense,
                other => {
                    return Err(CliError::Usage(format!("unknown search mode '{other}'")));
                }
            };
        }
    }
    let scratch_override = args.value("scratch-dir").map(PathBuf::from);

    let stdin = std::io::stdin();
    let mut reader = stdin.lock();
    let stdout = std::io::stdout();
    let mut writer = stdout.lock();
    let mut line = String::new();

    loop {
        line.clear();
        let read = reader
            .read_line(&mut line)
            .map_err(|e| CliError::Runtime(format!("cannot read stdin: {e}")))?;
        if read == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let request = match kr_ingest::parse_json(trimmed) {
            Ok(value) => value,
            Err(e) => {
                let mut error = response(0, false);
                error.insert("error", JsonValue::string(e.to_string()));
                writeln!(writer, "{}", to_json_string(&error))?;
                writer.flush()?;
                break;
            }
        };
        let id = request.get("id").and_then(JsonValue::as_i64).unwrap_or(0);
        let cmd = request
            .get("cmd")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string();

        let answer = match handle(&mut state, &cmd, &request, id, scratch_override.as_deref()) {
            Ok(value) => value,
            Err(e) => {
                let mut error = response(id, false);
                error.insert("error", JsonValue::string(e.to_string()));
                writeln!(writer, "{}", to_json_string(&error))?;
                writer.flush()?;
                break;
            }
        };
        writeln!(writer, "{}", to_json_string(&answer))?;
        writer.flush()?;
        if cmd == "shutdown" {
            break;
        }
    }
    Ok(0)
}

/// Handles one protocol command.
fn handle(
    state: &mut AdapterState,
    cmd: &str,
    request: &JsonValue,
    id: i64,
    scratch_override: Option<&Path>,
) -> Result<JsonValue, CliError> {
    match cmd {
        "hello" => {
            let mut root = response(id, true);
            root.insert("protocol", JsonValue::string(PROTOCOL));
            root.insert("name", JsonValue::string(NAME));
            root.insert("version", JsonValue::string(env!("CARGO_PKG_VERSION")));
            root.insert("mode", JsonValue::string("in_process"));
            root.insert("test_only", JsonValue::Bool(false));
            root.insert("language", JsonValue::string("Rust"));
            root.insert(
                "notes",
                JsonValue::string(
                    "KeyRAG in-process adapter; index_bytes counts every file written under scratch_dir.",
                ),
            );
            Ok(root)
        }
        "load_corpus" => {
            let path = PathBuf::from(request_str(request, "path")?);
            let docs = crate::load_corpus(&path)?;
            let started = Instant::now();
            let mut ids = BTreeMap::new();
            for doc in &docs {
                ids.insert(doc.id.clone(), doc.text.clone());
            }
            state.corpus = Some(path);
            let mut root = response(id, true);
            root.insert("docs", JsonValue::number(docs.len() as f64));
            root.insert(
                "seconds",
                JsonValue::number(started.elapsed().as_secs_f64()),
            );
            Ok(root)
        }
        "build" => {
            let corpus = state
                .corpus
                .clone()
                .ok_or_else(|| CliError::Data("build came before load_corpus".to_string()))?;
            let scratch = match scratch_override {
                Some(dir) => dir.to_path_buf(),
                None => PathBuf::from(request_str(request, "scratch_dir")?),
            };
            let started = Instant::now();
            let index_dir = scratch.join("index");
            let docs = crate::load_corpus(&corpus)?;
            let config = LifecycleConfig {
                open_mode: true,
                ..Default::default()
            };
            let index = IndexHandle::open_or_create(&index_dir, config)?;
            for doc in &docs {
                index.add(AddDoc {
                    external_id: doc.id.clone(),
                    title: doc.title.clone(),
                    text: doc.text.clone(),
                    vector: None,
                    group_ids: Vec::new(),
                    is_public: true,
                    columns: Vec::new(),
                })?;
            }
            index.flush()?;
            state.index_dir = Some(index_dir);
            let mut root = response(id, true);
            root.insert(
                "seconds",
                JsonValue::number(started.elapsed().as_secs_f64()),
            );
            root.insert(
                "index_bytes",
                JsonValue::number(directory_bytes(&scratch) as f64),
            );
            Ok(root)
        }
        "query_batch" => {
            let index_dir = state
                .index_dir
                .clone()
                .ok_or_else(|| CliError::Data("query_batch came before build".to_string()))?;
            let queries_path = PathBuf::from(request_str(request, "queries_path")?);
            let out_dir = PathBuf::from(request_str(request, "out_dir")?);
            let k = request_i64(request, "k")?.max(1) as usize;
            let warmup = request_i64(request, "warmup_passes")?.max(0) as usize;
            let timed = request_i64(request, "timed_passes")?.max(1) as usize;

            let queries = read_queries(&queries_path)?;
            let engine = IndexHandle::open_read_only(&index_dir, true)?;
            let mut scratch = QueryScratch::for_engine(&engine);

            let mut latencies: Vec<u64> = Vec::with_capacity(timed * queries.len());
            let mut orders: Vec<Vec<String>> = Vec::with_capacity(timed);
            let mut previous: Option<Vec<String>> = None;
            let mut stable = true;

            for pass in 0..(warmup + timed) {
                let mut order: Vec<String> = Vec::with_capacity(queries.len());
                for (qid, qtext) in &queries {
                    let mut hits: Vec<QueryHit> = (0..k).map(|_| QueryHit::default()).collect();
                    let spec = QuerySpec {
                        text: qtext,
                        query_vector: None,
                        principal: None,
                        k,
                        mode: state.mode,
                        ..Default::default()
                    };
                    let started = Instant::now();
                    let n = engine.query(&spec, &mut scratch, &mut hits);
                    let elapsed = started.elapsed().as_nanos().max(1) as u64;
                    let n = n.map_err(|e| CliError::Runtime(format!("query failed: {e}")))?;
                    if pass >= warmup {
                        latencies.push(elapsed);
                    }
                    order.push(format!("{qid}\t{}", n));
                    let ids: Vec<String> =
                        hits.iter().take(n).map(|h| h.external_id.clone()).collect();
                    if pass >= warmup {
                        match &previous {
                            Some(prev) if *prev != ids => stable = false,
                            _ => {}
                        }
                    }
                    if pass >= warmup {
                        previous = Some(ids);
                    }
                }
                if pass >= warmup {
                    orders.push(order);
                }
            }

            // The trec file: one block per query, ranks contiguous from one.
            let mut trec = String::new();
            let mut ranks: BTreeMap<String, Vec<(String, f32)>> = BTreeMap::new();
            for (qid, qtext) in &queries {
                let mut hits: Vec<QueryHit> = (0..k).map(|_| QueryHit::default()).collect();
                let spec = QuerySpec {
                    text: qtext,
                    query_vector: None,
                    principal: None,
                    k,
                    mode: state.mode,
                    ..Default::default()
                };
                let n = engine
                    .query(&spec, &mut scratch, &mut hits)
                    .map_err(|e| CliError::Runtime(format!("query failed: {e}")))?;
                let mut rows = Vec::new();
                let mut last = f32::INFINITY;
                for hit in hits.iter().take(n) {
                    let score = hit.score.min(last);
                    last = score;
                    rows.push((hit.external_id.clone(), score));
                }
                ranks.insert(qid.clone(), rows);
            }
            for (qid, rows) in &ranks {
                for (i, (docid, score)) in rows.iter().enumerate() {
                    trec.push_str(&format!(
                        "{qid} Q0 {docid} {} {:.6} {RUN_NAME}\n",
                        i + 1,
                        score
                    ));
                }
            }

            std::fs::create_dir_all(&out_dir)?;
            let trec_path = out_dir.join("run.trec");
            let latency_path = out_dir.join("latencies.u64le");
            std::fs::write(&trec_path, trec.as_bytes())?;
            let mut bytes = Vec::with_capacity(latencies.len() * 8);
            for value in &latencies {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            std::fs::write(&latency_path, &bytes)?;

            let mut root = response(id, true);
            root.insert("queries", JsonValue::number(queries.len() as f64));
            root.insert("passes", JsonValue::number(timed as f64));
            root.insert("rank_stable", JsonValue::Bool(stable));
            Ok(root)
        }
        "shutdown" => Ok(response(id, true)),
        other => Err(CliError::Data(format!("unknown command '{other}'"))),
    }
}
