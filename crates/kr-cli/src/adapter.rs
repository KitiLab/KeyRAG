//! The adapter subcommand: the kr-adapter/1 benchmark protocol.
//!
//! The harness sends one JSON command per line on stdin and expects exactly
//! one JSON response per line on stdout. Everything else goes to stderr, so
//! that a stray line never breaks the protocol.

use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use kr_engine::lifecycle::{AddDoc, IndexHandle, LifecycleConfig};
use kr_engine::{QueryHit, QueryScratch, QuerySpec, SearchMode};
use kr_format::reader::{Segment, SEC_DOC_IDS, SEC_DOC_LEN, SEC_TEXTS, SEC_TITLES};
use kr_index::embedding_cache::load_embedding_cache;
use kr_index::lexical::{SEC_DICT, SEC_POSTINGS, SEC_TERM_META};
use kr_ingest::json::{to_json_string, JsonValue};
use kr_models::static_embedder::{StaticEmbedScratch, StaticEmbedder};
use kr_models::{SmallTransformerEncoder, TransformerScratch};

use crate::args::Args;
use crate::CliError;

/// The protocol version this adapter speaks.
pub const PROTOCOL: &str = "kr-adapter/1";
/// The adapter name; it must match the registry entry.
pub const NAME: &str = "keyrag";
/// The run name written into the trec file.
pub const RUN_NAME: &str = "keyrag";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VectorSourceKind {
    BgeCache,
    Static,
    Transformer,
    Cache,
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DenseKind {
    Hnsw,
    Exact,
}

#[derive(Debug, Clone)]
struct AdapterConfig {
    mode: SearchMode,
    vectors: VectorSourceKind,
    cache_root: String,
    cache_dir: Option<String>,
    static_model: String,
    transformer_model: Option<String>,
    embed_in_timer: bool,
    dimension: usize,
    dense: DenseKind,
    hnsw_ef: usize,
    w_lexical: f32,
    w_dense: f32,
    lexical_candidates: usize,
    dense_candidates: usize,
    threads: usize,
}

impl Default for AdapterConfig {
    fn default() -> Self {
        Self {
            mode: SearchMode::Hybrid,
            vectors: VectorSourceKind::BgeCache,
            cache_root: "bench/baselines/.cache/embeddings".to_string(),
            cache_dir: None,
            static_model: "models/static-bge-small-v1.krm".to_string(),
            transformer_model: None,
            embed_in_timer: true,
            dimension: 384,
            dense: DenseKind::Hnsw,
            hnsw_ef: 64,
            w_lexical: 1.0,
            w_dense: 1.0,
            lexical_candidates: 100,
            dense_candidates: 100,
            threads: 1,
        }
    }
}

/// The state the adapter keeps between commands.
#[derive(Default)]
struct AdapterState {
    /// The corpus staged by the harness.
    corpus: Option<PathBuf>,
    /// The index built by the adapter.
    index_dir: Option<PathBuf>,
    /// Active configuration (from CLI --config merged with build.config).
    config: AdapterConfig,
    /// Preloaded query vectors (for bge-cache / cache modes).
    query_vectors: HashMap<String, Vec<f32>>,
    /// Loaded static embedder (when vectors = static).
    static_embedder: Option<StaticEmbedder>,
    /// Loaded transformer encoder (when vectors = transformer).
    transformer_encoder: Option<SmallTransformerEncoder>,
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

/// Resolves a path from cwd or repo root (when spawned from bench/baselines/keyrag).
fn resolve_repo_path(raw: &str) -> PathBuf {
    let p = PathBuf::from(raw);
    if p.is_absolute() || p.exists() {
        return p;
    }
    let from_sys = Path::new("../../..").join(&p);
    if from_sys.exists() {
        return from_sys;
    }
    p
}

/// Minimal FIPS 180-4 SHA-256 hex digest (zero crates.io dependencies).
fn sha256_file_hex(path: &Path) -> Result<String, CliError> {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut file = std::fs::File::open(path)
        .map_err(|e| CliError::Runtime(format!("cannot open {}: {e}", path.display())))?;
    let mut data = Vec::new();
    file.read_to_end(&mut data)?;
    let bit_len = (data.len() as u64).wrapping_mul(8);
    data.push(0x80);
    while (data.len() % 64) != 56 {
        data.push(0);
    }
    data.extend_from_slice(&bit_len.to_be_bytes());
    for block in data.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (slot, word) in w.iter_mut().zip(block.as_chunks::<4>().0.iter()) {
            *slot = u32::from_be_bytes(*word);
        }
        for i in 16..64 {
            let w15 = w.get(i - 15).copied().unwrap_or(0);
            let w2 = w.get(i - 2).copied().unwrap_or(0);
            let w16 = w.get(i - 16).copied().unwrap_or(0);
            let w7 = w.get(i - 7).copied().unwrap_or(0);
            let s0 = w15.rotate_right(7) ^ w15.rotate_right(18) ^ (w15 >> 3);
            let s1 = w2.rotate_right(17) ^ w2.rotate_right(19) ^ (w2 >> 10);
            if let Some(slot) = w.get_mut(i) {
                *slot = w16.wrapping_add(s0).wrapping_add(w7).wrapping_add(s1);
            }
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for (wi, ki) in w.iter().zip(K.iter()) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(*ki)
                .wrapping_add(*wi);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h = [
            h[0].wrapping_add(a),
            h[1].wrapping_add(b),
            h[2].wrapping_add(c),
            h[3].wrapping_add(d),
            h[4].wrapping_add(e),
            h[5].wrapping_add(f),
            h[6].wrapping_add(g),
            h[7].wrapping_add(hh),
        ];
    }
    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write as _;
        let _ = write!(out, "{word:08x}");
    }
    Ok(out)
}

/// Parses a strict positive integer JSON value (rejects floats, strings, <= 0).
fn parse_positive_int(v: &JsonValue, key: &str) -> Result<usize, CliError> {
    let f = v
        .as_f64()
        .ok_or_else(|| CliError::Data(format!("config.{key} must be a positive integer")))?;
    if !f.is_finite() || f.fract() != 0.0 || f < 1.0 || f > (i64::MAX as f64) {
        return Err(CliError::Data(format!(
            "config.{key} must be a positive integer >= 1"
        )));
    }
    Ok(f as usize)
}

fn apply_config(cfg: &mut AdapterConfig, value: &JsonValue) -> Result<(), CliError> {
    if value.as_object().is_none() {
        return Err(CliError::Data("config must be a JSON object".to_string()));
    }
    if let Some(v) = value.get("mode") {
        let mode = v
            .as_str()
            .ok_or_else(|| CliError::Data("config.mode must be a string".to_string()))?;
        cfg.mode = match mode {
            "hybrid" => SearchMode::Hybrid,
            "lexical" => SearchMode::Lexical,
            "dense" => SearchMode::Dense,
            other => return Err(CliError::Data(format!("unknown config.mode '{other}'"))),
        };
    }
    if let Some(v) = value.get("vectors") {
        let vec_kind = v
            .as_str()
            .ok_or_else(|| CliError::Data("config.vectors must be a string".to_string()))?;
        cfg.vectors = match vec_kind {
            "bge-cache" => VectorSourceKind::BgeCache,
            "static" => VectorSourceKind::Static,
            "transformer" => VectorSourceKind::Transformer,
            "cache" => VectorSourceKind::Cache,
            "none" => VectorSourceKind::None,
            other => return Err(CliError::Data(format!("unknown config.vectors '{other}'"))),
        };
    }
    if let Some(v) = value.get("cache_root") {
        cfg.cache_root = v
            .as_str()
            .ok_or_else(|| CliError::Data("config.cache_root must be a string".to_string()))?
            .to_string();
    }
    if let Some(v) = value.get("cache_dir") {
        if matches!(v, JsonValue::Null) {
            cfg.cache_dir = None;
        } else {
            cfg.cache_dir = Some(
                v.as_str()
                    .ok_or_else(|| CliError::Data("config.cache_dir must be a string".to_string()))?
                    .to_string(),
            );
        }
    }
    if let Some(v) = value.get("static_model") {
        cfg.static_model = v
            .as_str()
            .ok_or_else(|| CliError::Data("config.static_model must be a string".to_string()))?
            .to_string();
    }
    if let Some(v) = value.get("transformer_model") {
        if matches!(v, JsonValue::Null) {
            cfg.transformer_model = None;
        } else {
            cfg.transformer_model = Some(
                v.as_str()
                    .ok_or_else(|| {
                        CliError::Data("config.transformer_model must be a string".to_string())
                    })?
                    .to_string(),
            );
        }
    }
    if let Some(v) = value.get("embed_in_timer") {
        cfg.embed_in_timer = v
            .as_bool()
            .ok_or_else(|| CliError::Data("config.embed_in_timer must be a boolean".to_string()))?;
    }
    if let Some(v) = value.get("dimension") {
        let dim = v
            .as_i64()
            .ok_or_else(|| CliError::Data("config.dimension must be an integer".to_string()))?;
        if dim <= 0 {
            return Err(CliError::Data("config.dimension must be > 0".to_string()));
        }
        cfg.dimension = dim as usize;
    }
    if let Some(v) = value.get("dense") {
        let dense = v
            .as_str()
            .ok_or_else(|| CliError::Data("config.dense must be a string".to_string()))?;
        cfg.dense = match dense {
            "hnsw" => DenseKind::Hnsw,
            "exact" => DenseKind::Exact,
            other => return Err(CliError::Data(format!("unknown config.dense '{other}'"))),
        };
    }
    if let Some(v) = value.get("hnsw_ef") {
        let ef = v
            .as_i64()
            .ok_or_else(|| CliError::Data("config.hnsw_ef must be an integer".to_string()))?;
        if ef < 0 {
            return Err(CliError::Data("config.hnsw_ef must be >= 0".to_string()));
        }
        cfg.hnsw_ef = ef as usize;
    }
    if let Some(v) = value.get("w_lexical") {
        cfg.w_lexical = v
            .as_f64()
            .ok_or_else(|| CliError::Data("config.w_lexical must be a number".to_string()))?
            as f32;
    }
    if let Some(v) = value.get("w_dense") {
        cfg.w_dense = v
            .as_f64()
            .ok_or_else(|| CliError::Data("config.w_dense must be a number".to_string()))?
            as f32;
    }
    if let Some(v) = value.get("lexical_candidates") {
        cfg.lexical_candidates = parse_positive_int(v, "lexical_candidates")?;
    }
    if let Some(v) = value.get("dense_candidates") {
        cfg.dense_candidates = parse_positive_int(v, "dense_candidates")?;
    }
    if let Some(v) = value.get("threads") {
        let t = parse_positive_int(v, "threads")?;
        if t != 1 && t != 2 {
            return Err(CliError::Data(format!(
                "config.threads={t} is not supported; engine supports threads=1 or threads=2"
            )));
        }
        cfg.threads = t;
    }
    Ok(())
}

/// Finds an embedding cache directory matching corpus SHA-256 and dimension.
fn find_cache_by_sha256(
    cache_root: &Path,
    corpus_sha: &str,
    dimension: usize,
) -> Result<PathBuf, CliError> {
    let entries = std::fs::read_dir(cache_root).map_err(|e| {
        CliError::Data(format!(
            "cannot read embedding cache root {}: {e}",
            cache_root.display()
        ))
    })?;
    let mut dirs: Vec<PathBuf> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    for dir in dirs {
        let meta_path = dir.join("meta.json");
        let Ok(meta_text) = std::fs::read_to_string(&meta_path) else {
            continue;
        };
        let Ok(meta) = kr_ingest::parse_json(&meta_text) else {
            continue;
        };
        let dim_ok = meta
            .get("dimension")
            .and_then(JsonValue::as_i64)
            .is_some_and(|d| d as usize == dimension);
        let sha_ok = meta
            .get("dataset_sha256")
            .and_then(|ds| ds.get("corpus.jsonl"))
            .and_then(JsonValue::as_str)
            .is_some_and(|s| s == corpus_sha);
        if dim_ok && sha_ok {
            return Ok(dir);
        }
    }
    Err(CliError::Data(format!(
        "no embedding cache in {} matches corpus sha256 {corpus_sha} and dimension {dimension}",
        cache_root.display()
    )))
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

/// Computes like-for-like index bytes (Gate G3):
/// excludes TEXTS and TITLES; in dense mode also excludes DOC_IDS and lexical sections.
fn comparable_index_bytes(index_dir: &Path, mode: SearchMode) -> Result<u64, CliError> {
    let total = directory_bytes(index_dir);
    let mut excluded = 0u64;
    for entry in std::fs::read_dir(index_dir)? {
        let path = entry?.path();
        if path.extension().and_then(|e| e.to_str()) != Some("krseg") {
            continue;
        }
        let seg = Segment::open(&path)?;
        for sec in seg.sections() {
            let skip = match sec.sec_type {
                SEC_TEXTS | SEC_TITLES => true,
                SEC_DOC_IDS | SEC_DOC_LEN | SEC_DICT | SEC_TERM_META | SEC_POSTINGS => {
                    mode == SearchMode::Dense
                }
                _ => false,
            };
            if skip {
                excluded = excluded.saturating_add(sec.length);
            }
        }
    }
    Ok(total.saturating_sub(excluded))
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
        apply_config(&mut state.config, &value)?;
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
                    "KeyRAG in-process adapter (Rust); index_bytes is like-for-like on-disk bytes excluding TEXTS/TITLES (and DOC_IDS+lexical in dense mode).",
                ),
            );
            Ok(root)
        }
        "load_corpus" => {
            let path = PathBuf::from(request_str(request, "path")?);
            let started = Instant::now();
            let docs = crate::load_corpus(&path)?;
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
            if let Some(cfg_val) = request.get("config") {
                apply_config(&mut state.config, cfg_val)?;
            }
            let cfg = &state.config;
            let started = Instant::now();
            let docs = crate::load_corpus(&corpus)?;

            state.query_vectors.clear();
            state.static_embedder = None;

            let need_vectors =
                cfg.mode != SearchMode::Lexical && cfg.vectors != VectorSourceKind::None;
            let mut doc_vecs: HashMap<String, Vec<f32>> = HashMap::new();

            if need_vectors {
                match cfg.vectors {
                    VectorSourceKind::BgeCache => {
                        let corpus_sha = sha256_file_hex(&corpus)?;
                        let root = resolve_repo_path(&cfg.cache_root);
                        let cache_dir = find_cache_by_sha256(&root, &corpus_sha, cfg.dimension)?;
                        let cache = load_embedding_cache(&cache_dir)?;
                        for (i, doc_id) in cache.doc_ids.iter().enumerate() {
                            let start = i * cache.dimension;
                            let end = start + cache.dimension;
                            if let Some(slice) = cache.doc_vectors.get(start..end) {
                                doc_vecs.insert(doc_id.clone(), slice.to_vec());
                            }
                        }
                        for (i, qid) in cache.query_ids.iter().enumerate() {
                            let start = i * cache.dimension;
                            let end = start + cache.dimension;
                            if let Some(slice) = cache.query_vectors.get(start..end) {
                                state.query_vectors.insert(qid.clone(), slice.to_vec());
                            }
                        }
                    }
                    VectorSourceKind::Cache => {
                        let raw_dir = cfg.cache_dir.as_deref().ok_or_else(|| {
                            CliError::Data(
                                "config.vectors='cache' requires config.cache_dir".to_string(),
                            )
                        })?;
                        let cache_dir = resolve_repo_path(raw_dir);
                        let cache = load_embedding_cache(&cache_dir)?;
                        if cache.dimension != cfg.dimension {
                            return Err(CliError::Data(format!(
                                "cache dimension {} != config.dimension {}",
                                cache.dimension, cfg.dimension
                            )));
                        }
                        for (i, doc_id) in cache.doc_ids.iter().enumerate() {
                            let start = i * cache.dimension;
                            let end = start + cache.dimension;
                            if let Some(slice) = cache.doc_vectors.get(start..end) {
                                doc_vecs.insert(doc_id.clone(), slice.to_vec());
                            }
                        }
                        for (i, qid) in cache.query_ids.iter().enumerate() {
                            let start = i * cache.dimension;
                            let end = start + cache.dimension;
                            if let Some(slice) = cache.query_vectors.get(start..end) {
                                state.query_vectors.insert(qid.clone(), slice.to_vec());
                            }
                        }
                    }
                    VectorSourceKind::Static => {
                        let model_path = resolve_repo_path(&cfg.static_model);
                        let embedder = StaticEmbedder::open(&model_path).map_err(|e| {
                            CliError::Data(format!(
                                "cannot open static model {}: {e}",
                                model_path.display()
                            ))
                        })?;
                        if embedder.dim() != cfg.dimension {
                            return Err(CliError::Data(format!(
                                "static model dimension {} != config.dimension {}",
                                embedder.dim(),
                                cfg.dimension
                            )));
                        }
                        state.static_embedder = Some(embedder);
                    }
                    VectorSourceKind::Transformer => {
                        let raw_path = cfg.transformer_model.as_deref().ok_or_else(|| {
                            CliError::Data(
                                "config.vectors='transformer' requires config.transformer_model"
                                    .to_string(),
                            )
                        })?;
                        let model_path = resolve_repo_path(raw_path);
                        let encoder = SmallTransformerEncoder::open(&model_path).map_err(|e| {
                            CliError::Data(format!(
                                "cannot open transformer model {}: {e}",
                                model_path.display()
                            ))
                        })?;
                        if encoder.dim() != cfg.dimension {
                            return Err(CliError::Data(format!(
                                "transformer model dimension {} != config.dimension {}",
                                encoder.dim(),
                                cfg.dimension
                            )));
                        }
                        state.transformer_encoder = Some(encoder);
                    }
                    VectorSourceKind::None => {}
                }
            }

            let index_dir = scratch.join("index");
            let lcfg = LifecycleConfig {
                dimension: cfg.dimension,
                open_mode: true,
                buffer_limit: docs.len().max(1),
                build_hnsw: need_vectors && cfg.dense == DenseKind::Hnsw,
                ..Default::default()
            };
            let index = IndexHandle::open_or_create(&index_dir, lcfg)?;
            let mut embed_scratch = StaticEmbedScratch::new(cfg.dimension);
            let mut tx_scratch: Option<TransformerScratch> =
                state.transformer_encoder.as_ref().map(|e| e.new_scratch());
            let mut vec_buf = vec![0.0f32; cfg.dimension];

            for doc in &docs {
                let vector = if !need_vectors {
                    None
                } else if let Some(ref emb) = state.static_embedder {
                    emb.embed_f32(&doc.text, &mut embed_scratch, &mut vec_buf)
                        .map_err(|e| CliError::Runtime(format!("static embed failed: {e}")))?;
                    Some(vec_buf.clone())
                } else if let Some(ref tx) = state.transformer_encoder {
                    let sc = tx_scratch
                        .as_mut()
                        .ok_or_else(|| CliError::Runtime("missing tx_scratch".to_string()))?;
                    tx.encode_f32(&doc.text, sc, &mut vec_buf)
                        .map_err(|e| CliError::Runtime(format!("transformer embed failed: {e}")))?;
                    Some(vec_buf.clone())
                } else {
                    let v = doc_vecs.get(&doc.id).ok_or_else(|| {
                        CliError::Data(format!("missing cached vector for doc '{}'", doc.id))
                    })?;
                    Some(v.clone())
                };
                index.add(AddDoc {
                    external_id: doc.id.clone(),
                    title: doc.title.clone(),
                    text: doc.text.clone(),
                    vector,
                    group_ids: Vec::new(),
                    is_public: true,
                    columns: Vec::new(),
                })?;
            }
            index.flush()?;
            let index_bytes = comparable_index_bytes(&index_dir, cfg.mode)?;
            state.index_dir = Some(index_dir);

            let mut root = response(id, true);
            root.insert(
                "seconds",
                JsonValue::number(started.elapsed().as_secs_f64()),
            );
            root.insert("index_bytes", JsonValue::number(index_bytes as f64));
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

            let cfg = &state.config;
            let queries = read_queries(&queries_path)?;
            let ef = match cfg.dense {
                DenseKind::Hnsw => cfg.hnsw_ef,
                DenseKind::Exact => 0,
            };
            let engine = IndexHandle::open_read_only(&index_dir)?.with_hnsw_ef(ef);
            let mut scratch = QueryScratch::for_engine(&engine);

            let need_vectors =
                cfg.mode != SearchMode::Lexical && cfg.vectors != VectorSourceKind::None;
            let mut tx_scratch: Option<TransformerScratch> =
                state.transformer_encoder.as_ref().map(|e| e.new_scratch());
            let preloaded_qvecs: Vec<Option<Vec<f32>>> = if !need_vectors {
                vec![None; queries.len()]
            } else if let Some(ref tx) = state.transformer_encoder {
                if !cfg.embed_in_timer {
                    let sc = tx_scratch
                        .as_mut()
                        .ok_or_else(|| CliError::Runtime("missing tx_scratch".to_string()))?;
                    let mut out = Vec::with_capacity(queries.len());
                    for (_, qtext) in &queries {
                        let mut qv = vec![0.0f32; cfg.dimension];
                        tx.encode_f32(qtext, sc, &mut qv)
                            .map_err(|e| CliError::Runtime(format!("tx embed failed: {e}")))?;
                        out.push(Some(qv));
                    }
                    out
                } else {
                    vec![None; queries.len()]
                }
            } else if state.static_embedder.is_none() {
                queries
                    .iter()
                    .map(|(qid, _)| {
                        state.query_vectors.get(qid).cloned().ok_or_else(|| {
                            CliError::Data(format!("missing cached query vector for '{qid}'"))
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?
                    .into_iter()
                    .map(Some)
                    .collect()
            } else {
                vec![None; queries.len()]
            };

            let mut latencies: Vec<u64> = Vec::with_capacity(timed * queries.len());
            let mut first_pass_ids: Vec<Vec<String>> = Vec::with_capacity(queries.len());
            let mut ranks: BTreeMap<String, Vec<(String, f32)>> = BTreeMap::new();
            let mut stable = true;

            let mut embed_scratch = StaticEmbedScratch::new(cfg.dimension);
            let mut static_qvec = vec![0.0f32; cfg.dimension];
            let mut hits: Vec<QueryHit> = (0..k).map(|_| QueryHit::default()).collect();

            for pass in 0..(warmup + timed) {
                for (qi, (qid, qtext)) in queries.iter().enumerate() {
                    let cached_vec = preloaded_qvecs.get(qi).and_then(|v| v.as_deref());
                    let started = Instant::now();
                    let qvec_slice: Option<&[f32]> = if !need_vectors {
                        None
                    } else if let Some(ref emb) = state.static_embedder {
                        emb.embed_f32(qtext, &mut embed_scratch, &mut static_qvec)
                            .map_err(|e| CliError::Runtime(format!("static embed failed: {e}")))?;
                        Some(&static_qvec)
                    } else if let Some(ref tx) = state.transformer_encoder {
                        if cfg.embed_in_timer {
                            let sc = tx_scratch.as_mut().ok_or_else(|| {
                                CliError::Runtime("missing tx_scratch".to_string())
                            })?;
                            tx.encode_f32(qtext, sc, &mut static_qvec)
                                .map_err(|e| CliError::Runtime(format!("tx embed failed: {e}")))?;
                            Some(&static_qvec)
                        } else {
                            cached_vec
                        }
                    } else {
                        cached_vec
                    };
                    let spec = QuerySpec {
                        text: qtext,
                        query_vector: qvec_slice,
                        principal: None,
                        k,
                        mode: cfg.mode,
                        lexical_candidates: cfg.lexical_candidates,
                        dense_candidates: cfg.dense_candidates,
                        w_lexical: cfg.w_lexical,
                        w_dense: cfg.w_dense,
                        threads: cfg.threads,
                        ..Default::default()
                    };
                    let n = engine.query(&spec, &mut scratch, &mut hits);
                    let elapsed = started.elapsed().as_nanos().max(1) as u64;
                    let n = n.map_err(|e| CliError::Runtime(format!("query failed: {e}")))?;

                    if pass >= warmup {
                        latencies.push(elapsed);
                        let ids: Vec<String> =
                            hits.iter().take(n).map(|h| h.external_id.clone()).collect();
                        if pass == warmup {
                            first_pass_ids.push(ids);
                            let mut rows = Vec::with_capacity(n);
                            let mut last = f32::INFINITY;
                            for hit in hits.iter().take(n) {
                                let score = hit.score.min(last);
                                last = score;
                                rows.push((hit.external_id.clone(), score));
                            }
                            ranks.insert(qid.clone(), rows);
                        } else if first_pass_ids.get(qi) != Some(&ids) {
                            stable = false;
                        }
                    }
                }
            }

            let mut trec = String::new();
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adapter_config_defaults_and_candidate_depth_validation() {
        let mut cfg = AdapterConfig::default();
        assert_eq!(cfg.lexical_candidates, 100);
        assert_eq!(cfg.dense_candidates, 100);
        assert_eq!(cfg.threads, 1);

        let valid = kr_ingest::parse_json(
            r#"{"lexical_candidates": 200, "dense_candidates": 150, "threads": 2}"#,
        )
        .unwrap();
        apply_config(&mut cfg, &valid).unwrap();
        assert_eq!(cfg.lexical_candidates, 200);
        assert_eq!(cfg.dense_candidates, 150);
        assert_eq!(cfg.threads, 2);

        for bad in [
            r#"{"lexical_candidates": 0}"#,
            r#"{"lexical_candidates": -5}"#,
            r#"{"lexical_candidates": 12.5}"#,
            r#"{"lexical_candidates": "100"}"#,
            r#"{"dense_candidates": 0}"#,
            r#"{"dense_candidates": -1}"#,
            r#"{"dense_candidates": 1.5}"#,
            r#"{"dense_candidates": true}"#,
            r#"{"threads": 0}"#,
            r#"{"threads": 3}"#,
        ] {
            let mut c = AdapterConfig::default();
            let v = kr_ingest::parse_json(bad).unwrap();
            assert!(
                apply_config(&mut c, &v).is_err(),
                "expected error for {bad}"
            );
        }
    }
}
