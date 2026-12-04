//! The inspect subcommand.
//!
//! The report covers the segments of an index, the size and the element count
//! of every section, the number of distinct terms and the number of vectors.

use std::path::PathBuf;

use kr_engine::lifecycle::verify_dir;
use kr_format::reader::{
    Segment, SEC_COLUMNS, SEC_DOC_IDS, SEC_DOC_LEN, SEC_HNSW, SEC_PERMS, SEC_SEG_META, SEC_TEXTS,
    SEC_TITLES, SEC_TOMBSTONES, SEC_VEC_BIN, SEC_VEC_F32, SEC_VEC_I8,
};
use kr_index::lexical::{LexicalReader, SEC_DICT, SEC_POSTINGS, SEC_TERM_META};
use kr_ingest::json::JsonValue;

use crate::args::Args;
use crate::CliError;

/// A section of a segment, as reported.
struct SectionInfo {
    name: &'static str,
    length: u64,
    count: u64,
}

/// A segment of an index, as reported.
struct SegmentInfo {
    name: String,
    chunks: u32,
    bytes: u64,
    terms: u64,
    sections: Vec<SectionInfo>,
}

/// The human readable name of a section type.
fn section_name(sec_type: u32) -> &'static str {
    match sec_type {
        SEC_DOC_IDS => "doc_ids",
        SEC_TEXTS => "texts",
        SEC_TITLES => "titles",
        SEC_DOC_LEN => "doc_len",
        SEC_DICT => "dict",
        SEC_TERM_META => "term_meta",
        SEC_POSTINGS => "postings",
        SEC_VEC_I8 => "vec_i8",
        SEC_VEC_BIN => "vec_bin",
        SEC_TOMBSTONES => "tombstones",
        SEC_PERMS => "perms",
        SEC_COLUMNS => "columns",
        SEC_SEG_META => "seg_meta",
        SEC_VEC_F32 => "vec_f32",
        SEC_HNSW => "hnsw",
        _ => "unknown",
    }
}

/// Reads the layout of an index directory.
fn read_layout(dir: &PathBuf) -> Result<(Vec<SegmentInfo>, u64, usize), CliError> {
    let mut segments = Vec::new();
    let mut vectors = 0u64;
    let mut dimension = 0usize;

    let mut entries: Vec<std::fs::DirEntry> = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        entries.push(entry?);
    }
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.ends_with(".krseg") {
            continue;
        }
        let segment = Segment::open(&path)?;
        let chunks = segment.num_chunks();
        let mut bytes = 0u64;
        let mut sections = Vec::new();
        for section in segment.sections() {
            bytes = bytes.saturating_add(section.length);
            if section.sec_type == SEC_VEC_F32 || section.sec_type == SEC_VEC_I8 {
                vectors = vectors.saturating_add(section.count);
                if section.sec_type == SEC_VEC_F32 && section.count > 0 {
                    dimension = (section.length / section.count) as usize / 4;
                }
            }
            sections.push(SectionInfo {
                name: section_name(section.sec_type),
                length: section.length,
                count: section.count,
            });
        }
        let terms = match LexicalReader::from_segment(&segment) {
            Ok(reader) => u64::from(reader.term_count()),
            Err(_) => 0,
        };
        segments.push(SegmentInfo {
            name,
            chunks,
            bytes,
            terms,
            sections,
        });
    }
    Ok((segments, vectors, dimension))
}

/// Reports the layout of an index.
pub fn cmd_inspect(args: &Args) -> Result<u8, CliError> {
    let dir = PathBuf::from(args.require("index").map_err(CliError::Usage)?);
    crate::require_index_dir(&dir)?;
    let report = verify_dir(&dir)?;
    let (segments, vectors, dimension) = read_layout(&dir)?;
    let terms: u64 = segments.iter().map(|s| s.terms).sum();

    if args.has("json") {
        let mut list = JsonValue::array();
        for segment in &segments {
            let mut secs = JsonValue::array();
            for section in &segment.sections {
                let mut item = JsonValue::object();
                item.insert("name", JsonValue::string(section.name));
                item.insert("bytes", JsonValue::number(section.length as f64));
                item.insert("count", JsonValue::number(section.count as f64));
                secs.push(item);
            }
            let mut item = JsonValue::object();
            item.insert("name", JsonValue::string(segment.name.clone()));
            item.insert("chunks", JsonValue::number(f64::from(segment.chunks)));
            item.insert("bytes", JsonValue::number(segment.bytes as f64));
            item.insert("terms", JsonValue::number(segment.terms as f64));
            item.insert("sections", secs);
            list.push(item);
        }
        let mut root = JsonValue::object();
        root.insert("generation", JsonValue::number(report.generation as f64));
        root.insert("segments", list);
        root.insert("live_documents", JsonValue::number(report.live_docs as f64));
        root.insert(
            "total_chunks",
            JsonValue::number(report.total_chunks as f64),
        );
        root.insert("terms", JsonValue::number(terms as f64));
        root.insert("vectors", JsonValue::number(vectors as f64));
        root.insert("dimension", JsonValue::number(dimension as f64));
        println!("{}", kr_ingest::to_json_string(&root));
        return Ok(0);
    }

    println!("index: {}", dir.display());
    println!("generation: {}", report.generation);
    println!("live documents: {}", report.live_docs);
    println!("total chunks: {}", report.total_chunks);
    println!("segments: {}", segments.len());
    for segment in &segments {
        println!(
            "  {}  chunks={} bytes={} terms={}",
            segment.name, segment.chunks, segment.bytes, segment.terms
        );
        for section in &segment.sections {
            println!(
                "    {:<12} bytes={:<12} count={}",
                section.name, section.length, section.count
            );
        }
    }
    println!("terms: {terms}");
    println!("vectors: {vectors}");
    println!("dimension: {dimension}");
    Ok(0)
}
