//! The query and trace subcommands.

use std::path::{Path, PathBuf};

use kr_engine::lifecycle::{verify_dir, IndexHandle};
use kr_engine::{QueryError, QueryHit, QueryScratch, QuerySpec, SearchMode};
use kr_ingest::json::JsonValue;

use crate::args::Args;
use crate::vectors::read_vector_file;
use crate::CliError;

/// Parses the search mode of a query.
pub fn parse_mode(raw: Option<&str>) -> Result<SearchMode, CliError> {
    match raw.unwrap_or("hybrid") {
        "hybrid" => Ok(SearchMode::Hybrid),
        "lexical" => Ok(SearchMode::Lexical),
        "dense" => Ok(SearchMode::Dense),
        other => Err(CliError::Usage(format!(
            "unknown search mode '{other}'; use hybrid, lexical or dense"
        ))),
    }
}

/// The name of a search mode.
pub fn mode_name(mode: SearchMode) -> &'static str {
    match mode {
        SearchMode::Hybrid => "hybrid",
        SearchMode::Lexical => "lexical",
        SearchMode::Dense => "dense",
    }
}

/// Parses the number of results a query asks for.
pub fn parse_k(raw: Option<&str>) -> Result<usize, CliError> {
    let k = match raw {
        Some(text) => text
            .parse::<usize>()
            .map_err(|_| CliError::Usage(format!("--k must be a number, got '{text}'")))?,
        None => 10,
    };
    if k == 0 || k > 100 {
        return Err(CliError::Usage("--k must be between 1 and 100".to_string()));
    }
    Ok(k)
}

/// Turns a query error into a command line error.
fn query_error(e: QueryError) -> CliError {
    match e {
        QueryError::MissingPrincipal => {
            CliError::Usage("this index is restricted; pass --principal to query it".to_string())
        }
        QueryError::InvalidK => CliError::Usage("k must be between 1 and 100".to_string()),
        QueryError::InvalidThreads => CliError::Usage("threads must be 1 or 2".to_string()),
        QueryError::WorkerPanicked => {
            CliError::Runtime("dense worker thread panicked during query".to_string())
        }
        QueryError::BufferTooSmall { .. } => {
            CliError::Runtime("the engine result buffer was too small".to_string())
        }
        QueryError::Format(e) => CliError::from(e),
    }
}

/// Renders a rank, using null for a rank the retriever did not produce.
fn rank_value(rank: u32) -> JsonValue {
    if rank == 0 {
        JsonValue::Null
    } else {
        JsonValue::number(f64::from(rank))
    }
}

/// Runs a query and prints the ranked hits.
pub fn cmd_query(args: &Args) -> Result<u8, CliError> {
    let text = args.positional(0).unwrap_or("").to_string();
    let dir = PathBuf::from(args.require("index").map_err(CliError::Usage)?);
    let k = parse_k(args.value("k"))?;
    let mode = parse_mode(args.value("mode"))?;
    crate::require_index_dir(&dir)?;
    // A present --principal always filters; an empty one sees only public
    // chunks. An absent --principal asks for unrestricted access.
    let principal = if args.has("principal") {
        Some(crate::parse_groups(args.value("principal"))?)
    } else {
        None
    };
    let query_vector = match args.value("vector-file") {
        Some(p) => Some(read_vector_file(Path::new(p))?),
        None => None,
    };
    if mode == SearchMode::Dense && query_vector.is_none() {
        return Err(CliError::Usage(
            "a dense query needs a --vector-file".to_string(),
        ));
    }
    if args.has("verify") {
        verify_dir(&dir)?;
    }

    let engine = IndexHandle::open_read_only(&dir)?;
    let mut scratch = QueryScratch::for_engine(&engine);
    let mut hits: Vec<QueryHit> = (0..k).map(|_| QueryHit::default()).collect();
    let spec = QuerySpec {
        text: &text,
        query_vector: query_vector.as_deref(),
        principal: principal.as_deref(),
        k,
        mode,
        ..Default::default()
    };
    let n = engine
        .query(&spec, &mut scratch, &mut hits)
        .map_err(query_error)?;

    if args.has("json") {
        let mut list = JsonValue::array();
        for (i, hit) in hits.iter().take(n).enumerate() {
            let mut item = JsonValue::object();
            item.insert("rank", JsonValue::number((i + 1) as f64));
            item.insert("score", JsonValue::number(f64::from(hit.score)));
            item.insert("id", JsonValue::string(hit.external_id.clone()));
            item.insert("lexical_rank", rank_value(hit.lexical_rank));
            item.insert("dense_rank", rank_value(hit.dense_rank));
            list.push(item);
        }
        let mut root = JsonValue::object();
        root.insert("k", JsonValue::number(k as f64));
        root.insert("mode", JsonValue::string(mode_name(mode)));
        root.insert("hits", list);
        println!("{}", kr_ingest::to_json_string(&root));
    } else {
        println!("{n} hits (k={k}, mode={})", mode_name(mode));
        for (i, hit) in hits.iter().take(n).enumerate() {
            println!("{}\t{}\t{}", i + 1, hit.score, hit.external_id);
        }
    }
    Ok(0)
}

/// The name of a trace stage.
fn stage_name(stage: u16) -> &'static str {
    match stage {
        0 => "query_start",
        1 => "allowed_set",
        2 => "analyze",
        3 => "lexical",
        4 => "dense",
        5 => "fusion",
        6 => "pack",
        _ => "unknown",
    }
}

/// Runs a query and prints the trace of its stages.
pub fn cmd_trace(args: &Args) -> Result<u8, CliError> {
    let dir = PathBuf::from(args.require("index").map_err(CliError::Usage)?);
    let text = args.value("text").unwrap_or("").to_string();
    let k = parse_k(args.value("k"))?;
    let mode = parse_mode(args.value("mode"))?;
    crate::require_index_dir(&dir)?;
    let query_vector = match args.value("vector-file") {
        Some(p) => Some(read_vector_file(Path::new(p))?),
        None => None,
    };

    let engine = IndexHandle::open_read_only(&dir)?;
    let mut scratch = QueryScratch::for_engine(&engine);
    let mut hits: Vec<QueryHit> = (0..k).map(|_| QueryHit::default()).collect();
    let spec = QuerySpec {
        text: &text,
        query_vector: query_vector.as_deref(),
        principal: None,
        k,
        mode,
        ..Default::default()
    };
    let n = engine
        .query(&spec, &mut scratch, &mut hits)
        .map_err(query_error)?;

    let mut events = Vec::new();
    scratch.trace.recent(&mut events);
    let mut list = JsonValue::array();
    for ev in &events {
        let mut item = JsonValue::object();
        item.insert("stage", JsonValue::number(f64::from(ev.stage)));
        item.insert("stage_name", JsonValue::string(stage_name(ev.stage)));
        item.insert("a", JsonValue::number(f64::from(ev.a)));
        item.insert("b", JsonValue::number(f64::from(ev.b)));
        item.insert("t_ns", JsonValue::number(ev.timestamp_ns as f64));
        list.push(item);
    }
    let mut root = JsonValue::object();
    root.insert("hits", JsonValue::number(n as f64));
    root.insert("count", JsonValue::number(events.len() as f64));
    root.insert("events", list);
    println!("{}", kr_ingest::to_json_string(&root));
    Ok(0)
}
