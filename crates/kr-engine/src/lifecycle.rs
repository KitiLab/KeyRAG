//! Index directory lifecycle: WAL, atomic commits, tombstones, tiered merge, snapshots, verification.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::JoinHandle;

use kr_format::{
    crc32c, ChunkInput, ColumnValue, DirLock, FormatError, RoaringBitmap, Segment, SegmentBuilder,
};
use kr_index::dense::{DenseView, HnswIndex};
use kr_index::lexical::LexicalBuilder;
use kr_models::analyzer::analyze_to_vec;

use crate::{Engine, QueryError, QueryHit, QueryScratch, QuerySpec};

const TOMB_MAGIC: &[u8; 8] = b"KRTOMB\0\0";
const WAL_TAG_ADD: u8 = 1;
const WAL_TAG_DELETE: u8 = 2;
const MERGE_FANOUT: usize = 8;

/// WAL fsync durability policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FsyncPolicy {
    #[default]
    OnCommit,
    PerRecord,
}

/// Access mode of a persistent index, stored in its manifest.
///
/// An open index does not filter by group; a restricted index does, and a
/// query without a principal is rejected on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AccessMode {
    /// Every query sees every live chunk (the default).
    #[default]
    Open,
    /// Queries filter by principal; a principal is required.
    Restricted,
}

impl AccessMode {
    /// Whether queries may run without a principal.
    pub fn is_open(self) -> bool {
        matches!(self, Self::Open)
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Open => "open",
            Self::Restricted => "restricted",
        }
    }

    fn from_str(raw: &str) -> Option<Self> {
        match raw {
            "open" => Some(Self::Open),
            "restricted" => Some(Self::Restricted),
            _ => None,
        }
    }
}

/// Configuration for opening or creating a persistent index directory.
#[derive(Debug, Clone)]
pub struct LifecycleConfig {
    pub dimension: usize,
    /// Whether queries may skip the principal check. Derived from the
    /// manifest's [`AccessMode`] when an existing index is opened.
    pub open_mode: bool,
    /// Access mode used when the directory is created. Ignored when an
    /// existing manifest is found.
    pub restricted: bool,
    pub buffer_limit: usize,
    pub fsync_policy: FsyncPolicy,
    pub k1: f32,
    pub b: f32,
    pub analyzer_id: String,
    pub analyzer_ver: String,
    pub build_hnsw: bool,
    pub auto_merge: bool,
}

impl Default for LifecycleConfig {
    fn default() -> Self {
        Self {
            dimension: 384,
            open_mode: true,
            restricted: false,
            buffer_limit: 10_000,
            fsync_policy: FsyncPolicy::OnCommit,
            k1: 1.2,
            b: 0.75,
            analyzer_id: "en_stem".to_string(),
            analyzer_ver: "1".to_string(),
            build_hnsw: false,
            auto_merge: true,
        }
    }
}

/// Owned column value for lifecycle writes and WAL persistence.
#[derive(Debug, Clone, PartialEq)]
pub enum OwnedColumnValue {
    I64(i64),
    F64(f64),
    Bool(bool),
    Categorical(String),
}

/// Owned document payload for `add()`.
#[derive(Debug, Clone)]
pub struct AddDoc {
    pub external_id: String,
    pub title: Option<String>,
    pub text: String,
    pub vector: Option<Vec<f32>>,
    pub group_ids: Vec<u64>,
    pub is_public: bool,
    pub columns: Vec<(String, OwnedColumnValue)>,
}

/// Snapshot statistics of a lifecycle index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexStats {
    pub generation: u64,
    pub num_segments: usize,
    pub num_chunks: u64,
    pub num_live: u64,
    pub dimension: usize,
    pub buffer_len: usize,
}

/// Result returned by `verify_dir()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyReport {
    pub generation: u64,
    pub segments_checked: usize,
    pub total_chunks: u64,
    pub live_docs: u64,
}

#[derive(Debug, Clone)]
struct ManifestSegEntry {
    file_name: String,
    seg_id: u64,
    chunk_count: u32,
    byte_len: u64,
    crc32c: u32,
}

#[derive(Debug, Clone)]
struct Manifest {
    generation: u64,
    dimension: usize,
    analyzer_id: String,
    analyzer_ver: String,
    k1: f32,
    b: f32,
    access: AccessMode,
    segments: Vec<ManifestSegEntry>,
    tomb_file: String,
    tomb_len: u64,
    tomb_crc: u32,
}

struct CommitState {
    generation: u64,
    next_seg_id: u64,
    manifest: Manifest,
    tombstones: HashMap<u64, RoaringBitmap>,
    pending_tombstones: HashMap<u64, RoaringBitmap>,
    ext_map: HashMap<String, (u64, u32)>,
    buffer: Vec<AddDoc>,
    buffer_ext_idx: HashMap<String, usize>,
    wal_file: File,
    in_mem_seg_bytes: Option<Vec<u8>>,
}

/// Crash-safe, multi-reader / single-writer index handle.
pub struct IndexHandle {
    dir: PathBuf,
    config: LifecycleConfig,
    snapshot: RwLock<Arc<Engine>>,
    state: Mutex<CommitState>,
    merge_thread: Mutex<Option<JoinHandle<()>>>,
    _lock: DirLock,
}

#[derive(Clone, Copy)]
enum WalOp<'a> {
    Add(&'a AddDoc),
    Delete(&'a str),
}

enum OwnedWalOp {
    Add(AddDoc),
    Delete(String),
}

fn maybe_fault(step: u8) {
    if let Ok(v) = std::env::var("KR_FAULT_AT") {
        if v.trim().parse::<u8>().ok() == Some(step) {
            std::process::abort();
        }
    }
}

fn seg_filename(seg_id: u64) -> String {
    format!("seg-{seg_id:016x}.krseg")
}

fn wal_filename(gen: u64) -> String {
    format!("wal-{gen}.log")
}

fn manifest_filename(gen: u64) -> String {
    format!("manifest-{gen}.txt")
}

fn tomb_filename(gen: u64) -> String {
    format!("tomb-{gen}.krt")
}

fn fsync_dir(dir: &Path) -> Result<(), FormatError> {
    let f = File::open(dir)?;
    f.sync_all()?;
    Ok(())
}

fn write_file_bytes(path: &Path, bytes: &[u8]) -> Result<(), FormatError> {
    let mut f = File::create(path)?;
    f.write_all(bytes)?;
    f.flush()?;
    Ok(())
}

fn fsync_path(path: &Path) -> Result<(), FormatError> {
    let f = OpenOptions::new().read(true).write(true).open(path)?;
    f.sync_all()?;
    Ok(())
}

fn file_len_and_crc(path: &Path) -> Result<(u64, u32), FormatError> {
    let bytes = fs::read(path)?;
    Ok((bytes.len() as u64, crc32c(0, &bytes)))
}

fn encode_tombstones(map: &HashMap<u64, RoaringBitmap>) -> Vec<u8> {
    let mut keys: Vec<u64> = map
        .iter()
        .filter(|(_, bm)| !bm.is_empty())
        .map(|(&k, _)| k)
        .collect();
    keys.sort_unstable();

    let mut out = Vec::with_capacity(16 + keys.len() * 32);
    out.extend_from_slice(TOMB_MAGIC);
    out.extend_from_slice(&(keys.len() as u32).to_le_bytes());
    for seg_id in keys {
        if let Some(bm) = map.get(&seg_id) {
            let b = bm.to_bytes();
            out.extend_from_slice(&seg_id.to_le_bytes());
            out.extend_from_slice(&(b.len() as u32).to_le_bytes());
            out.extend_from_slice(&b);
        }
    }
    let crc = crc32c(0, &out);
    out.extend_from_slice(&crc.to_le_bytes());
    out
}

fn decode_tombstones(bytes: &[u8]) -> Result<HashMap<u64, RoaringBitmap>, FormatError> {
    if bytes.len() < 16 {
        return Err(FormatError::SectionMalformed("tombstone file too small"));
    }
    if bytes.get(..8) != Some(TOMB_MAGIC.as_slice()) {
        return Err(FormatError::SectionMalformed("tombstone magic mismatch"));
    }
    let body_end = bytes.len() - 4;
    let body = bytes
        .get(..body_end)
        .ok_or(FormatError::SectionMalformed("tombstone body oob"))?;
    let expected_crc = u32::from_le_bytes(
        bytes
            .get(body_end..)
            .and_then(|s| s.try_into().ok())
            .ok_or(FormatError::SectionMalformed("tombstone crc oob"))?,
    );
    if crc32c(0, body) != expected_crc {
        return Err(FormatError::SectionMalformed("tombstone CRC mismatch"));
    }
    let count = u32::from_le_bytes(
        body.get(8..12)
            .and_then(|s| s.try_into().ok())
            .ok_or(FormatError::SectionMalformed("tombstone count oob"))?,
    ) as usize;
    let mut off = 12usize;
    let mut map = HashMap::with_capacity(count);
    for _ in 0..count {
        let seg_id = u64::from_le_bytes(
            body.get(off..off + 8)
                .and_then(|s| s.try_into().ok())
                .ok_or(FormatError::SectionMalformed("tombstone seg_id oob"))?,
        );
        off += 8;
        let len = u32::from_le_bytes(
            body.get(off..off + 4)
                .and_then(|s| s.try_into().ok())
                .ok_or(FormatError::SectionMalformed("tombstone len oob"))?,
        ) as usize;
        off += 4;
        let bm_bytes = body
            .get(off..off + len)
            .ok_or(FormatError::SectionMalformed("tombstone payload oob"))?;
        off += len;
        let bm = RoaringBitmap::from_bytes(bm_bytes)?;
        map.insert(seg_id, bm);
    }
    if off != body_end {
        return Err(FormatError::SectionMalformed("tombstone trailing bytes"));
    }
    Ok(map)
}

fn encode_manifest(m: &Manifest) -> String {
    use std::fmt::Write;
    let mut s = String::new();
    let _ = writeln!(s, "KRMANIFEST 1");
    let _ = writeln!(s, "generation {}", m.generation);
    let _ = writeln!(s, "dimension {}", m.dimension);
    let _ = writeln!(s, "analyzer {} {}", m.analyzer_id, m.analyzer_ver);
    let _ = writeln!(s, "bm25 {:.6} {:.6}", m.k1, m.b);
    let _ = writeln!(s, "segments {}", m.segments.len());
    for seg in &m.segments {
        let _ = writeln!(
            s,
            "seg {} {:016x} {} {} {:08x}",
            seg.file_name, seg.seg_id, seg.chunk_count, seg.byte_len, seg.crc32c
        );
    }
    let _ = writeln!(s, "tomb {} {} {:08x}", m.tomb_file, m.tomb_len, m.tomb_crc);
    let _ = writeln!(s, "access {}", m.access.as_str());
    let crc = crc32c(0, s.as_bytes());
    let _ = writeln!(s, "CRC {crc:08x}");
    s
}

fn decode_manifest(text: &str) -> Result<Manifest, FormatError> {
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() < 8 {
        return Err(FormatError::SectionMalformed("manifest too short"));
    }
    let last = lines
        .last()
        .copied()
        .ok_or(FormatError::SectionMalformed("manifest missing CRC"))?;
    let crc_hex = last
        .strip_prefix("CRC ")
        .ok_or(FormatError::SectionMalformed("manifest final line not CRC"))?;
    let expected_crc = u32::from_str_radix(crc_hex.trim(), 16)
        .map_err(|_| FormatError::SectionMalformed("manifest invalid CRC hex"))?;
    let crc_pos = text
        .rfind("CRC ")
        .ok_or(FormatError::SectionMalformed("manifest missing CRC pos"))?;
    let body = text
        .get(..crc_pos)
        .ok_or(FormatError::SectionMalformed("manifest body oob"))?;
    if crc32c(0, body.as_bytes()) != expected_crc {
        return Err(FormatError::SectionMalformed("manifest CRC mismatch"));
    }

    if lines.first().copied() != Some("KRMANIFEST 1") {
        return Err(FormatError::SectionMalformed("manifest magic mismatch"));
    }
    let generation: u64 = lines
        .get(1)
        .and_then(|l| l.strip_prefix("generation "))
        .and_then(|v| v.parse().ok())
        .ok_or(FormatError::SectionMalformed("manifest generation"))?;
    let dimension: usize = lines
        .get(2)
        .and_then(|l| l.strip_prefix("dimension "))
        .and_then(|v| v.parse().ok())
        .ok_or(FormatError::SectionMalformed("manifest dimension"))?;

    let an_parts: Vec<&str> = lines
        .get(3)
        .and_then(|l| l.strip_prefix("analyzer "))
        .map(|s| s.split_whitespace().collect())
        .unwrap_or_default();
    let (analyzer_id, analyzer_ver) = match (an_parts.first(), an_parts.get(1)) {
        (Some(id), Some(ver)) => ((*id).to_string(), (*ver).to_string()),
        _ => return Err(FormatError::SectionMalformed("manifest analyzer")),
    };

    let bm_parts: Vec<&str> = lines
        .get(4)
        .and_then(|l| l.strip_prefix("bm25 "))
        .map(|s| s.split_whitespace().collect())
        .unwrap_or_default();
    let (k1, b) = match (
        bm_parts.first().and_then(|s| s.parse::<f32>().ok()),
        bm_parts.get(1).and_then(|s| s.parse::<f32>().ok()),
    ) {
        (Some(k1), Some(b)) => (k1, b),
        _ => return Err(FormatError::SectionMalformed("manifest bm25")),
    };

    let n_segs: usize = lines
        .get(5)
        .and_then(|l| l.strip_prefix("segments "))
        .and_then(|v| v.parse().ok())
        .ok_or(FormatError::SectionMalformed("manifest segments count"))?;

    let tomb_idx = 6 + n_segs;
    // Older manifests have `tomb` + `CRC`; current ones also carry an
    // `access` line between them. Accept both so Phase 1 indexes stay readable.
    if lines.len() != tomb_idx + 2 && lines.len() != tomb_idx + 3 {
        return Err(FormatError::SectionMalformed("manifest line count"));
    }
    let mut access = AccessMode::Open;
    if lines.len() == tomb_idx + 3 {
        let access_line = lines
            .get(tomb_idx + 1)
            .ok_or(FormatError::SectionMalformed("manifest access line"))?;
        let raw = access_line
            .strip_prefix("access ")
            .ok_or(FormatError::SectionMalformed("manifest access line"))?;
        access = AccessMode::from_str(raw.trim())
            .ok_or(FormatError::SectionMalformed("manifest access mode"))?;
    }

    let mut segments = Vec::with_capacity(n_segs);
    for idx in 0..n_segs {
        let parts: Vec<&str> = lines
            .get(6 + idx)
            .map(|l| l.split_whitespace().collect())
            .unwrap_or_default();
        if parts.len() != 6 || parts.first().copied() != Some("seg") {
            return Err(FormatError::SectionMalformed("manifest seg line"));
        }
        let file_name = parts
            .get(1)
            .ok_or(FormatError::SectionMalformed("manifest seg file"))?
            .to_string();
        let seg_id = parts
            .get(2)
            .and_then(|s| u64::from_str_radix(s, 16).ok())
            .ok_or(FormatError::SectionMalformed("manifest seg id"))?;
        let chunk_count = parts
            .get(3)
            .and_then(|s| s.parse::<u32>().ok())
            .ok_or(FormatError::SectionMalformed("manifest seg chunks"))?;
        let byte_len = parts
            .get(4)
            .and_then(|s| s.parse::<u64>().ok())
            .ok_or(FormatError::SectionMalformed("manifest seg len"))?;
        let crc = parts
            .get(5)
            .and_then(|s| u32::from_str_radix(s, 16).ok())
            .ok_or(FormatError::SectionMalformed("manifest seg crc"))?;
        segments.push(ManifestSegEntry {
            file_name,
            seg_id,
            chunk_count,
            byte_len,
            crc32c: crc,
        });
    }

    let tomb_parts: Vec<&str> = lines
        .get(tomb_idx)
        .map(|l| l.split_whitespace().collect())
        .unwrap_or_default();
    if tomb_parts.len() != 4 || tomb_parts.first().copied() != Some("tomb") {
        return Err(FormatError::SectionMalformed("manifest tomb line"));
    }
    let tomb_file = tomb_parts
        .get(1)
        .ok_or(FormatError::SectionMalformed("manifest tomb file"))?
        .to_string();
    let tomb_len = tomb_parts
        .get(2)
        .and_then(|s| s.parse::<u64>().ok())
        .ok_or(FormatError::SectionMalformed("manifest tomb len"))?;
    let tomb_crc = tomb_parts
        .get(3)
        .and_then(|s| u32::from_str_radix(s, 16).ok())
        .ok_or(FormatError::SectionMalformed("manifest tomb crc"))?;

    Ok(Manifest {
        generation,
        dimension,
        analyzer_id,
        analyzer_ver,
        k1,
        b,
        access,
        segments,
        tomb_file,
        tomb_len,
        tomb_crc,
    })
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    buf.extend_from_slice(&(b.len() as u32).to_le_bytes());
    buf.extend_from_slice(b);
}

fn encode_wal_record(op: WalOp<'_>) -> Vec<u8> {
    let mut payload = Vec::new();
    match op {
        WalOp::Add(doc) => {
            payload.push(WAL_TAG_ADD);
            push_str(&mut payload, &doc.external_id);
            match &doc.title {
                Some(t) => {
                    payload.push(1);
                    push_str(&mut payload, t);
                }
                None => payload.push(0),
            }
            push_str(&mut payload, &doc.text);
            match &doc.vector {
                Some(v) => {
                    payload.extend_from_slice(&(v.len() as u32).to_le_bytes());
                    for &x in v {
                        payload.extend_from_slice(&x.to_le_bytes());
                    }
                }
                None => payload.extend_from_slice(&0u32.to_le_bytes()),
            }
            payload.push(u8::from(doc.is_public));
            payload.extend_from_slice(&(doc.group_ids.len() as u32).to_le_bytes());
            for &g in &doc.group_ids {
                payload.extend_from_slice(&g.to_le_bytes());
            }
            payload.extend_from_slice(&(doc.columns.len() as u32).to_le_bytes());
            for (name, val) in &doc.columns {
                push_str(&mut payload, name);
                match val {
                    OwnedColumnValue::I64(x) => {
                        payload.push(1);
                        payload.extend_from_slice(&x.to_le_bytes());
                    }
                    OwnedColumnValue::F64(x) => {
                        payload.push(2);
                        payload.extend_from_slice(&x.to_le_bytes());
                    }
                    OwnedColumnValue::Bool(x) => {
                        payload.push(3);
                        payload.push(u8::from(*x));
                    }
                    OwnedColumnValue::Categorical(s) => {
                        payload.push(4);
                        push_str(&mut payload, s);
                    }
                }
            }
        }
        WalOp::Delete(ext_id) => {
            payload.push(WAL_TAG_DELETE);
            push_str(&mut payload, ext_id);
        }
    }
    let crc = crc32c(0, &payload);
    let mut rec = Vec::with_capacity(8 + payload.len());
    rec.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    rec.extend_from_slice(&crc.to_le_bytes());
    rec.extend_from_slice(&payload);
    rec
}

fn read_wal_str(buf: &[u8], off: &mut usize) -> Option<String> {
    let len = u32::from_le_bytes(buf.get(*off..*off + 4)?.try_into().ok()?) as usize;
    *off += 4;
    let bytes = buf.get(*off..*off + len)?;
    *off += len;
    std::str::from_utf8(bytes).ok().map(str::to_string)
}

fn decode_wal_payload(p: &[u8]) -> Option<OwnedWalOp> {
    let tag = *p.first()?;
    let mut off = 1usize;
    match tag {
        WAL_TAG_ADD => {
            let external_id = read_wal_str(p, &mut off)?;
            let has_title = *p.get(off)?;
            off += 1;
            let title = if has_title == 1 {
                Some(read_wal_str(p, &mut off)?)
            } else {
                None
            };
            let text = read_wal_str(p, &mut off)?;
            let vlen = u32::from_le_bytes(p.get(off..off + 4)?.try_into().ok()?) as usize;
            off += 4;
            let vector = if vlen > 0 {
                let mut v = Vec::with_capacity(vlen);
                for _ in 0..vlen {
                    let f = f32::from_le_bytes(p.get(off..off + 4)?.try_into().ok()?);
                    off += 4;
                    v.push(f);
                }
                Some(v)
            } else {
                None
            };
            let is_public = *p.get(off)? != 0;
            off += 1;
            let n_groups = u32::from_le_bytes(p.get(off..off + 4)?.try_into().ok()?) as usize;
            off += 4;
            let mut group_ids = Vec::with_capacity(n_groups);
            for _ in 0..n_groups {
                let g = u64::from_le_bytes(p.get(off..off + 8)?.try_into().ok()?);
                off += 8;
                group_ids.push(g);
            }
            let n_cols = u32::from_le_bytes(p.get(off..off + 4)?.try_into().ok()?) as usize;
            off += 4;
            let mut columns = Vec::with_capacity(n_cols);
            for _ in 0..n_cols {
                let name = read_wal_str(p, &mut off)?;
                let ctag = *p.get(off)?;
                off += 1;
                let val = match ctag {
                    1 => {
                        let x = i64::from_le_bytes(p.get(off..off + 8)?.try_into().ok()?);
                        off += 8;
                        OwnedColumnValue::I64(x)
                    }
                    2 => {
                        let x = f64::from_le_bytes(p.get(off..off + 8)?.try_into().ok()?);
                        off += 8;
                        OwnedColumnValue::F64(x)
                    }
                    3 => {
                        let b = *p.get(off)? != 0;
                        off += 1;
                        OwnedColumnValue::Bool(b)
                    }
                    4 => OwnedColumnValue::Categorical(read_wal_str(p, &mut off)?),
                    _ => return None,
                };
                columns.push((name, val));
            }
            if off != p.len() {
                return None;
            }
            Some(OwnedWalOp::Add(AddDoc {
                external_id,
                title,
                text,
                vector,
                group_ids,
                is_public,
                columns,
            }))
        }
        WAL_TAG_DELETE => {
            let ext_id = read_wal_str(p, &mut off)?;
            if off != p.len() {
                return None;
            }
            Some(OwnedWalOp::Delete(ext_id))
        }
        _ => None,
    }
}

fn replay_wal_file(path: &Path) -> Result<(Vec<OwnedWalOp>, u64), FormatError> {
    if !path.exists() {
        return Ok((Vec::new(), 0));
    }
    let bytes = fs::read(path)?;
    let mut ops = Vec::new();
    let mut off = 0usize;
    while off + 8 <= bytes.len() {
        let len = match bytes.get(off..off + 4).and_then(|s| s.try_into().ok()) {
            Some(arr) => u32::from_le_bytes(arr) as usize,
            None => break,
        };
        let crc = match bytes.get(off + 4..off + 8).and_then(|s| s.try_into().ok()) {
            Some(arr) => u32::from_le_bytes(arr),
            None => break,
        };
        let end = match (off + 8).checked_add(len) {
            Some(e) if e <= bytes.len() => e,
            _ => break,
        };
        let payload = match bytes.get(off + 8..end) {
            Some(p) => p,
            None => break,
        };
        if crc32c(0, payload) != crc {
            break;
        }
        let Some(op) = decode_wal_payload(payload) else {
            break;
        };
        ops.push(op);
        off = end;
    }
    Ok((ops, off as u64))
}

fn build_segment_bytes(
    docs: &[AddDoc],
    seg_id: u64,
    config: &LifecycleConfig,
) -> Result<Vec<u8>, FormatError> {
    let mut sb = SegmentBuilder::new(config.dimension)
        .fixed_id(seg_id)
        .fixed_time(0)
        .analyzer(&config.analyzer_id, &config.analyzer_ver);
    let mut lb = LexicalBuilder::new(config.k1, config.b);

    for (idx, doc) in docs.iter().enumerate() {
        let mut combined = String::new();
        if let Some(ref t) = doc.title {
            combined.push_str(t);
            combined.push(' ');
        }
        combined.push_str(&doc.text);
        let toks = analyze_to_vec(&combined);
        let dl = toks.len() as u32;
        lb.add_chunk_tokens(idx as u32, &toks)?;

        let mut cols = Vec::with_capacity(doc.columns.len());
        for (name, v) in &doc.columns {
            let cv = match v {
                OwnedColumnValue::I64(x) => ColumnValue::I64(*x),
                OwnedColumnValue::F64(x) => ColumnValue::F64(*x),
                OwnedColumnValue::Bool(x) => ColumnValue::Bool(*x),
                OwnedColumnValue::Categorical(s) => ColumnValue::Categorical(s.clone()),
            };
            cols.push((name.as_str(), cv));
        }

        sb.add_chunk(ChunkInput {
            external_id: &doc.external_id,
            text: &doc.text,
            title: doc.title.as_deref(),
            token_count: dl,
            vector: doc.vector.as_deref(),
            group_ids: &doc.group_ids,
            is_public: doc.is_public,
            tombstoned: false,
            columns: &cols,
        })?;
    }

    lb.write_into_segment_builder(&mut sb)?;

    if config.build_hnsw && !docs.is_empty() && docs.iter().all(|d| d.vector.is_some()) {
        let base_bytes = sb.build_to_vec()?;
        let seg_tmp = Segment::from_bytes(&base_bytes)?;
        let dense = DenseView::from_segment(&seg_tmp)?;
        let hnsw = HnswIndex::build(&dense, 32, 200, seg_id.max(1));
        hnsw.write_into_segment_builder(&mut sb)?;
    }

    sb.build_to_vec()
}

fn read_segment_cols(
    seg: &Segment,
    row: u32,
    col_names: &[String],
) -> Result<Vec<(String, OwnedColumnValue)>, FormatError> {
    let mut out = Vec::new();
    for name in col_names {
        if let Some(cv) = seg.column_value(name, row)? {
            let ov = match cv {
                ColumnValue::I64(x) => OwnedColumnValue::I64(x),
                ColumnValue::F64(x) => OwnedColumnValue::F64(x),
                ColumnValue::Bool(x) => OwnedColumnValue::Bool(x),
                ColumnValue::Categorical(s) => OwnedColumnValue::Categorical(s),
            };
            out.push((name.clone(), ov));
        }
    }
    Ok(out)
}

fn read_segment_groups(
    seg: &Segment,
    row: u32,
    known_groups: &[u64],
) -> Result<Vec<u64>, FormatError> {
    let mut out = Vec::new();
    for &gid in known_groups {
        if let Some(bm) = seg.perms_group(gid)? {
            if bm.contains(row) {
                out.push(gid);
            }
        }
    }
    Ok(out)
}

type SegMetaKeys = (Vec<String>, Vec<u64>, Option<RoaringBitmap>);

fn segment_metadata_keys(seg: &Segment) -> Result<SegMetaKeys, FormatError> {
    let mut col_names = Vec::new();
    if let Some(sec) = seg.raw_section(12) {
        let b = sec.bytes;
        if b.len() >= 8 {
            let ncol = u32::from_le_bytes(
                b.get(..4)
                    .and_then(|s| s.try_into().ok())
                    .ok_or(FormatError::SectionMalformed("cols"))?,
            ) as usize;
            for i in 0..ncol {
                let off = 8 + i * 32;
                let nlen = u32::from_le_bytes(
                    b.get(off + 4..off + 8)
                        .and_then(|s| s.try_into().ok())
                        .ok_or(FormatError::SectionMalformed("col nlen"))?,
                ) as usize;
                let noff = u64::from_le_bytes(
                    b.get(off + 8..off + 16)
                        .and_then(|s| s.try_into().ok())
                        .ok_or(FormatError::SectionMalformed("col noff"))?,
                ) as usize;
                if let Some(slice) = b.get(noff..noff + nlen) {
                    if let Ok(s) = std::str::from_utf8(slice) {
                        col_names.push(s.to_string());
                    }
                }
            }
        }
    }

    let mut groups = Vec::new();
    if let Some(sec) = seg.raw_section(11) {
        let b = sec.bytes;
        if b.len() >= 8 {
            let ng = u32::from_le_bytes(
                b.get(..4)
                    .and_then(|s| s.try_into().ok())
                    .ok_or(FormatError::SectionMalformed("perms"))?,
            ) as usize;
            for i in 0..ng {
                let off = 8 + i * 16;
                if let Some(gid) = b
                    .get(off..off + 8)
                    .and_then(|s| s.try_into().ok())
                    .map(u64::from_le_bytes)
                {
                    groups.push(gid);
                }
            }
        }
    }

    let pub_bm = seg.perms_public()?;
    Ok((col_names, groups, pub_bm))
}

fn rebuild_snapshot(
    dir: &Path,
    manifest: &Manifest,
    tombstones: &HashMap<u64, RoaringBitmap>,
    pending_tombstones: &HashMap<u64, RoaringBitmap>,
    in_mem_seg_bytes: Option<&[u8]>,
    open_mode: bool,
) -> Result<Arc<Engine>, FormatError> {
    let mut segs =
        Vec::with_capacity(manifest.segments.len() + usize::from(in_mem_seg_bytes.is_some()));
    let mut extra_tombs =
        Vec::with_capacity(manifest.segments.len() + usize::from(in_mem_seg_bytes.is_some()));
    for entry in &manifest.segments {
        let seg = Segment::open(&dir.join(&entry.file_name))?;
        let seg_id = entry.seg_id;
        segs.push(seg);
        let mut combined = tombstones.get(&seg_id).cloned().unwrap_or_default();
        if let Some(p) = pending_tombstones.get(&seg_id) {
            for id in p.iter() {
                combined.add(id);
            }
        }
        extra_tombs.push(if combined.is_empty() {
            None
        } else {
            Some(combined)
        });
    }
    if let Some(bytes) = in_mem_seg_bytes {
        segs.push(Segment::from_bytes(bytes)?);
        extra_tombs.push(None);
    }
    let eng = Engine::new_with_tombstones(segs, open_mode, &extra_tombs)?;
    Ok(Arc::new(eng))
}

fn clean_orphans(dir: &Path, manifest: &Manifest, active_wal: &str) -> Result<(), FormatError> {
    let mut keep: HashSet<String> = HashSet::new();
    keep.insert("LOCK".to_string());
    keep.insert("CURRENT".to_string());
    keep.insert(manifest_filename(manifest.generation));
    keep.insert(manifest.tomb_file.clone());
    keep.insert(active_wal.to_string());
    for s in &manifest.segments {
        keep.insert(s.file_name.clone());
    }
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if !keep.contains(name_str.as_ref()) {
            let _ = fs::remove_file(entry.path());
        }
    }
    Ok(())
}

type CommittedState = (Manifest, Vec<Segment>, HashMap<u64, RoaringBitmap>);

fn load_committed_state(dir: &Path) -> Result<CommittedState, FormatError> {
    let cur_raw = fs::read_to_string(dir.join("CURRENT"))?;
    let m_name = cur_raw.trim();
    let m_text = fs::read_to_string(dir.join(m_name))?;
    let manifest = decode_manifest(&m_text)?;

    let tomb_bytes = fs::read(dir.join(&manifest.tomb_file))?;
    if tomb_bytes.len() as u64 != manifest.tomb_len || crc32c(0, &tomb_bytes) != manifest.tomb_crc {
        return Err(FormatError::SectionMalformed(
            "tombstone file manifest mismatch",
        ));
    }
    let tombstones = decode_tombstones(&tomb_bytes)?;

    let mut disk_segments = Vec::with_capacity(manifest.segments.len());
    for entry in &manifest.segments {
        let seg_path = dir.join(&entry.file_name);
        let meta = fs::metadata(&seg_path)?;
        if meta.len() != entry.byte_len {
            return Err(FormatError::SectionMalformed(
                "segment byte length mismatch",
            ));
        }
        let seg = Segment::open(&seg_path)?;
        if seg.num_chunks() != entry.chunk_count {
            return Err(FormatError::SectionMalformed(
                "segment chunk count mismatch",
            ));
        }
        disk_segments.push(seg);
    }

    Ok((manifest, disk_segments, tombstones))
}

fn build_ext_map(
    disk_segments: &[Segment],
    tombstones: &HashMap<u64, RoaringBitmap>,
) -> Result<HashMap<String, (u64, u32)>, FormatError> {
    let total: usize = disk_segments.iter().map(|s| s.num_chunks() as usize).sum();
    let mut ext_map = HashMap::with_capacity(total);
    for seg in disk_segments {
        let seg_id = seg.header().segment_id;
        let seg_tomb = seg.tombstones()?;
        let ext_tomb = tombstones.get(&seg_id);
        let n = seg.num_chunks();
        for i in 0..n {
            let dead = seg_tomb.as_ref().is_some_and(|b| b.contains(i))
                || ext_tomb.is_some_and(|b| b.contains(i));
            if !dead {
                let id = seg.doc_id(i)?;
                ext_map.insert(id.to_string(), (seg_id, i));
            }
        }
    }
    Ok(ext_map)
}

impl IndexHandle {
    /// Opens an existing index directory or initializes a new empty one, acquiring `LOCK`.
    pub fn open_or_create(dir: &Path, mut config: LifecycleConfig) -> Result<Self, FormatError> {
        fs::create_dir_all(dir)?;
        let lock = DirLock::try_acquire(&dir.join("LOCK"))?;

        let cur_path = dir.join("CURRENT");
        if !cur_path.exists() {
            let tomb_map: HashMap<u64, RoaringBitmap> = HashMap::new();
            let tomb_bytes = encode_tombstones(&tomb_map);
            let tomb_name = tomb_filename(0);
            write_file_bytes(&dir.join(&tomb_name), &tomb_bytes)?;
            fsync_path(&dir.join(&tomb_name))?;

            let manifest = Manifest {
                generation: 0,
                dimension: config.dimension,
                analyzer_id: config.analyzer_id.clone(),
                analyzer_ver: config.analyzer_ver.clone(),
                k1: config.k1,
                b: config.b,
                access: if config.restricted {
                    AccessMode::Restricted
                } else {
                    AccessMode::Open
                },
                segments: Vec::new(),
                tomb_file: tomb_name,
                tomb_len: tomb_bytes.len() as u64,
                tomb_crc: crc32c(0, &tomb_bytes),
            };
            let m_name = manifest_filename(0);
            write_file_bytes(&dir.join(&m_name), encode_manifest(&manifest).as_bytes())?;
            fsync_path(&dir.join(&m_name))?;

            let cur_tmp = dir.join("CURRENT.tmp");
            write_file_bytes(&cur_tmp, format!("{m_name}\n").as_bytes())?;
            fsync_path(&cur_tmp)?;
            fs::rename(&cur_tmp, &cur_path)?;
            fsync_dir(dir)?;
        }

        let (manifest, disk_segments, tombstones) = load_committed_state(dir)?;
        config.dimension = manifest.dimension;
        config.k1 = manifest.k1;
        config.b = manifest.b;
        config.analyzer_id = manifest.analyzer_id.clone();
        config.analyzer_ver = manifest.analyzer_ver.clone();
        // The manifest is authoritative: a restricted index stays restricted
        // even when the caller asks for an open handle.
        config.open_mode = manifest.access.is_open();

        let wal_name = wal_filename(manifest.generation);
        let wal_path = dir.join(&wal_name);
        let (wal_ops, valid_wal_len) = replay_wal_file(&wal_path)?;

        // Clean orphans & truncate partial WAL tail after replay.
        clean_orphans(dir, &manifest, &wal_name)?;
        let mut wal_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&wal_path)?;
        wal_file.set_len(valid_wal_len)?;
        wal_file.seek(SeekFrom::End(0))?;

        let next_seg_id = manifest
            .segments
            .iter()
            .map(|s| s.seg_id)
            .max()
            .unwrap_or(0)
            + 1;
        let ext_map = build_ext_map(&disk_segments, &tombstones)?;

        let mut st = CommitState {
            generation: manifest.generation,
            next_seg_id,
            manifest,
            tombstones,
            pending_tombstones: HashMap::new(),
            ext_map,
            buffer: Vec::new(),
            buffer_ext_idx: HashMap::new(),
            wal_file,
            in_mem_seg_bytes: None,
        };
        drop(disk_segments);

        for op in wal_ops {
            match op {
                OwnedWalOp::Add(doc) => apply_add_mem(&mut st, doc),
                OwnedWalOp::Delete(ext_id) => apply_delete_mem(&mut st, &ext_id),
            }
        }
        if !st.buffer.is_empty() {
            st.in_mem_seg_bytes = Some(build_segment_bytes(&st.buffer, u64::MAX, &config)?);
        }

        let snap = rebuild_snapshot(
            dir,
            &st.manifest,
            &st.tombstones,
            &st.pending_tombstones,
            st.in_mem_seg_bytes.as_deref(),
            config.open_mode,
        )?;

        Ok(Self {
            dir: dir.to_path_buf(),
            config,
            snapshot: RwLock::new(snap),
            state: Mutex::new(st),
            merge_thread: Mutex::new(None),
            _lock: lock,
        })
    }

    /// Acquires a read-only handle over the last committed state without acquiring `LOCK`.
    ///
    /// The access mode comes from the manifest: a restricted index rejects a
    /// query without a principal.
    pub fn open_read_only(dir: &Path) -> Result<Engine, FormatError> {
        let (manifest, disk_segments, tombstones) = load_committed_state(dir)?;
        let extra: Vec<Option<RoaringBitmap>> = disk_segments
            .iter()
            .map(|s| tombstones.get(&s.header().segment_id).cloned())
            .collect();
        Engine::new_with_tombstones(disk_segments, manifest.access.is_open(), &extra)
    }

    /// Clones the current immutable query snapshot (nanosecond lock) and executes the query.
    pub fn query(
        &self,
        spec: &QuerySpec<'_>,
        scratch: &mut QueryScratch,
        out: &mut [QueryHit],
    ) -> Result<usize, QueryError> {
        let snap = self.snapshot_arc();
        snap.query(spec, scratch, out)
    }

    /// Returns a cloned `Arc<Engine>` of the current snapshot.
    pub fn snapshot_arc(&self) -> Arc<Engine> {
        match self.snapshot.read() {
            Ok(g) => Arc::clone(&g),
            Err(poisoned) => Arc::clone(&poisoned.into_inner()),
        }
    }

    /// Adds or replaces a document by `external_id`, appending to the WAL.
    pub fn add(&self, mut doc: AddDoc) -> Result<(), FormatError> {
        if !doc.group_ids.is_empty() && self.config.open_mode {
            return Err(FormatError::InvalidInput(
                "cannot add a grouped chunk to an open index; create it as restricted",
            ));
        }
        // A chunk with no groups is public; groups are the only privacy input.
        doc.is_public = doc.group_ids.is_empty();
        if let Some(ref v) = doc.vector {
            if v.len() != self.config.dimension {
                return Err(FormatError::InvalidInput("vector dimension mismatch"));
            }
        }
        let rec = encode_wal_record(WalOp::Add(&doc));
        let mut st = self
            .state
            .lock()
            .map_err(|_| FormatError::InvalidInput("state mutex poisoned"))?;
        st.wal_file.write_all(&rec)?;
        st.wal_file.flush()?;
        if self.config.fsync_policy == FsyncPolicy::PerRecord {
            st.wal_file.sync_data()?;
        }
        apply_add_mem(&mut st, doc);
        let auto_flush =
            st.buffer.len() >= self.config.buffer_limit && self.config.buffer_limit > 0;
        drop(st);
        if auto_flush {
            self.flush()?;
        }
        Ok(())
    }

    /// Deletes an `external_id` if present, appending a tombstone op to the WAL.
    pub fn delete(&self, external_id: &str) -> Result<(), FormatError> {
        let rec = encode_wal_record(WalOp::Delete(external_id));
        let mut st = self
            .state
            .lock()
            .map_err(|_| FormatError::InvalidInput("state mutex poisoned"))?;
        st.wal_file.write_all(&rec)?;
        st.wal_file.flush()?;
        if self.config.fsync_policy == FsyncPolicy::PerRecord {
            st.wal_file.sync_data()?;
        }
        apply_delete_mem(&mut st, external_id);
        Ok(())
    }

    /// Rebuilds the in-memory buffer segment and publishes a new reader snapshot without flushing to disk.
    pub fn refresh(&self) -> Result<(), FormatError> {
        let mut st = self
            .state
            .lock()
            .map_err(|_| FormatError::InvalidInput("state mutex poisoned"))?;
        st.in_mem_seg_bytes = if st.buffer.is_empty() {
            None
        } else {
            Some(build_segment_bytes(&st.buffer, u64::MAX, &self.config)?)
        };
        let snap = rebuild_snapshot(
            &self.dir,
            &st.manifest,
            &st.tombstones,
            &st.pending_tombstones,
            st.in_mem_seg_bytes.as_deref(),
            self.config.open_mode,
        )?;
        self.publish_snapshot(snap);
        Ok(())
    }

    /// Flushes WAL/buffer to a new segment, writes tombstones & manifest, atomically swaps `CURRENT`, rotates WAL.
    pub fn flush(&self) -> Result<(), FormatError> {
        self.join_merge_thread();
        let should_merge = {
            let mut st = self
                .state
                .lock()
                .map_err(|_| FormatError::InvalidInput("state mutex poisoned"))?;
            self.commit_locked(&mut st)?;
            find_merge_tier(&st.manifest.segments).is_some()
        };
        if should_merge && self.config.auto_merge {
            self.merge_now()?;
        }
        Ok(())
    }

    /// Alias for `flush()`.
    pub fn commit(&self) -> Result<(), FormatError> {
        self.flush()
    }

    /// Spawns background tiered compaction when a size tier reaches 8 segments.
    pub fn maybe_spawn_merge(self: &Arc<Self>) {
        if !self.config.auto_merge {
            return;
        }
        let Ok(mut slot) = self.merge_thread.lock() else {
            return;
        };
        if slot.is_some() {
            return;
        }
        let me = Arc::clone(self);
        *slot = Some(std::thread::spawn(move || {
            let _ = me.merge_now();
        }));
    }

    /// Runs tiered merging synchronously if any size bucket contains at least 8 segments.
    pub fn merge_now(&self) -> Result<bool, FormatError> {
        let mut st = self
            .state
            .lock()
            .map_err(|_| FormatError::InvalidInput("state mutex poisoned"))?;
        let Some(indices) = find_merge_tier(&st.manifest.segments) else {
            return Ok(false);
        };
        let idx_set: HashSet<usize> = indices.iter().copied().collect();
        let mut merged_docs = Vec::new();
        let mut drop_files = Vec::new();
        let mut drop_seg_ids = Vec::new();

        for &idx in &indices {
            let m_entry = st
                .manifest
                .segments
                .get(idx)
                .ok_or(FormatError::SectionMalformed("merge seg idx oob"))?;
            let seg = Segment::open(&self.dir.join(&m_entry.file_name))?;
            let seg_id = seg.header().segment_id;
            drop_files.push(m_entry.file_name.clone());
            drop_seg_ids.push(seg_id);
            let seg_tomb = seg.tombstones()?;
            let ext_tomb = st.tombstones.get(&seg_id);
            let pend_tomb = st.pending_tombstones.get(&seg_id);
            let (col_names, groups, pub_bm) = segment_metadata_keys(&seg)?;
            let n = seg.num_chunks();
            for row in 0..n {
                let dead = seg_tomb.as_ref().is_some_and(|b| b.contains(row))
                    || ext_tomb.is_some_and(|b| b.contains(row))
                    || pend_tomb.is_some_and(|b| b.contains(row));
                if dead {
                    continue;
                }
                let external_id = seg.doc_id(row)?.to_string();
                let text = seg.text(row)?.to_string();
                let title = seg
                    .title(row)?
                    .filter(|t| !t.is_empty())
                    .map(str::to_string);
                let vector = seg.vec_f32_row(row)?;
                let is_public = pub_bm.as_ref().is_some_and(|b| b.contains(row));
                let group_ids = read_segment_groups(&seg, row, &groups)?;
                let columns = read_segment_cols(&seg, row, &col_names)?;
                merged_docs.push(AddDoc {
                    external_id,
                    title,
                    text,
                    vector,
                    group_ids,
                    is_public,
                    columns,
                });
            }
        }

        let new_gen = st.generation + 1;
        let old_wal = wal_filename(st.generation);
        let old_manifest = manifest_filename(st.generation);
        let old_tomb = st.manifest.tomb_file.clone();

        let mut new_manifest = st.manifest.clone();
        new_manifest.generation = new_gen;
        let mut kept_entries = Vec::new();
        for (i, entry) in st.manifest.segments.iter().enumerate() {
            if !idx_set.contains(&i) {
                kept_entries.push(entry.clone());
            }
        }

        let mut merged_seg_obj: Option<Segment> = None;
        if !merged_docs.is_empty() {
            let new_seg_id = st.next_seg_id;
            st.next_seg_id += 1;
            let s_bytes = build_segment_bytes(&merged_docs, new_seg_id, &self.config)?;
            let s_name = seg_filename(new_seg_id);
            let s_final = self.dir.join(&s_name);
            let s_tmp = self.dir.join(format!("{s_name}.tmp"));
            write_file_bytes(&s_tmp, &s_bytes)?;
            fsync_path(&s_tmp)?;
            fs::rename(&s_tmp, &s_final)?;
            let seg = Segment::open(&s_final)?;
            let (byte_len, crc) = file_len_and_crc(&s_final)?;
            kept_entries.push(ManifestSegEntry {
                file_name: s_name,
                seg_id: new_seg_id,
                chunk_count: merged_docs.len() as u32,
                byte_len,
                crc32c: crc,
            });
            merged_seg_obj = Some(seg);
        }

        let mut next_tombs = st.tombstones.clone();
        for (sid, bm) in &st.pending_tombstones {
            let entry = next_tombs.entry(*sid).or_default();
            for id in bm.iter() {
                entry.add(id);
            }
        }
        for sid in &drop_seg_ids {
            next_tombs.remove(sid);
        }

        let t_bytes = encode_tombstones(&next_tombs);
        let t_name = tomb_filename(new_gen);
        let t_tmp = self.dir.join(format!("{t_name}.tmp"));
        write_file_bytes(&t_tmp, &t_bytes)?;
        fsync_path(&t_tmp)?;
        fs::rename(&t_tmp, self.dir.join(&t_name))?;

        new_manifest.segments = kept_entries;
        new_manifest.tomb_file = t_name;
        new_manifest.tomb_len = t_bytes.len() as u64;
        new_manifest.tomb_crc = crc32c(0, &t_bytes);

        let m_name = manifest_filename(new_gen);
        let m_tmp = self.dir.join(format!("{m_name}.tmp"));
        write_file_bytes(&m_tmp, encode_manifest(&new_manifest).as_bytes())?;
        fsync_path(&m_tmp)?;
        fs::rename(&m_tmp, self.dir.join(&m_name))?;

        let cur_tmp = self.dir.join("CURRENT.tmp");
        write_file_bytes(&cur_tmp, format!("{m_name}\n").as_bytes())?;
        fsync_path(&cur_tmp)?;
        fs::rename(&cur_tmp, self.dir.join("CURRENT"))?;
        fsync_dir(&self.dir)?;

        // Rotate WAL & delete old files (keep active buffer intact if any).
        let mut buf_ops = Vec::with_capacity(st.buffer.len());
        for d in &st.buffer {
            buf_ops.extend_from_slice(&encode_wal_record(WalOp::Add(d)));
        }
        let new_wal_path = self.dir.join(wal_filename(new_gen));
        let mut new_wal = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(true)
            .open(&new_wal_path)?;
        if !buf_ops.is_empty() {
            new_wal.write_all(&buf_ops)?;
            new_wal.flush()?;
        }
        st.wal_file = new_wal;

        for f in drop_files {
            let _ = fs::remove_file(self.dir.join(f));
        }
        let _ = fs::remove_file(self.dir.join(old_manifest));
        let _ = fs::remove_file(self.dir.join(old_tomb));
        let _ = fs::remove_file(self.dir.join(old_wal));

        if let Some(ref seg) = merged_seg_obj {
            let sid = seg.header().segment_id;
            for i in 0..seg.num_chunks() {
                if let Ok(eid) = seg.doc_id(i) {
                    st.ext_map.insert(eid.to_string(), (sid, i));
                }
            }
        }
        st.generation = new_gen;
        st.manifest = new_manifest;
        st.tombstones = next_tombs;
        st.pending_tombstones.clear();

        let snap = rebuild_snapshot(
            &self.dir,
            &st.manifest,
            &st.tombstones,
            &st.pending_tombstones,
            st.in_mem_seg_bytes.as_deref(),
            self.config.open_mode,
        )?;
        self.publish_snapshot(snap);
        Ok(true)
    }

    /// Returns current index statistics.
    pub fn stats(&self) -> Result<IndexStats, FormatError> {
        let st = self
            .state
            .lock()
            .map_err(|_| FormatError::InvalidInput("state mutex poisoned"))?;
        let total_chunks: u64 = st
            .manifest
            .segments
            .iter()
            .map(|s| u64::from(s.chunk_count))
            .sum::<u64>()
            + st.buffer.len() as u64;
        let num_live = st.ext_map.len() as u64 + st.buffer.len() as u64;
        Ok(IndexStats {
            generation: st.generation,
            num_segments: st.manifest.segments.len(),
            num_chunks: total_chunks,
            num_live,
            dimension: self.config.dimension,
            buffer_len: st.buffer.len(),
        })
    }

    fn publish_snapshot(&self, snap: Arc<Engine>) {
        match self.snapshot.write() {
            Ok(mut g) => *g = snap,
            Err(poisoned) => *poisoned.into_inner() = snap,
        }
    }

    fn join_merge_thread(&self) {
        if let Ok(mut slot) = self.merge_thread.lock() {
            if let Some(h) = slot.take() {
                let _ = h.join();
            }
        }
    }

    fn commit_locked(&self, st: &mut CommitState) -> Result<(), FormatError> {
        st.wal_file.sync_all()?;
        if st.buffer.is_empty() && st.pending_tombstones.is_empty() {
            return Ok(());
        }

        let new_gen = st.generation + 1;
        let old_wal = wal_filename(st.generation);
        let old_manifest = manifest_filename(st.generation);
        let old_tomb = st.manifest.tomb_file.clone();

        let mut new_manifest = st.manifest.clone();
        new_manifest.generation = new_gen;
        let mut new_seg_entry: Option<(Segment, ManifestSegEntry, Vec<String>)> = None;

        if !st.buffer.is_empty() {
            let new_seg_id = st.next_seg_id;
            st.next_seg_id += 1;
            let seg_bytes = build_segment_bytes(&st.buffer, new_seg_id, &self.config)?;
            let s_name = seg_filename(new_seg_id);
            let s_tmp = self.dir.join(format!("{s_name}.tmp"));
            let s_final = self.dir.join(&s_name);

            // Step 1: write segment temp file
            write_file_bytes(&s_tmp, &seg_bytes)?;
            maybe_fault(1);
            // Step 2: fsync segment temp file
            fsync_path(&s_tmp)?;
            maybe_fault(2);
            // Step 3: rename segment temp file
            fs::rename(&s_tmp, &s_final)?;
            maybe_fault(3);

            let seg = Segment::open(&s_final)?;
            let (byte_len, crc) = file_len_and_crc(&s_final)?;
            let eids: Vec<String> = st.buffer.iter().map(|d| d.external_id.clone()).collect();
            let entry = ManifestSegEntry {
                file_name: s_name,
                seg_id: new_seg_id,
                chunk_count: st.buffer.len() as u32,
                byte_len,
                crc32c: crc,
            };
            new_manifest.segments.push(entry.clone());
            new_seg_entry = Some((seg, entry, eids));
        }

        let mut next_tombs = st.tombstones.clone();
        for (sid, bm) in &st.pending_tombstones {
            let entry = next_tombs.entry(*sid).or_default();
            for id in bm.iter() {
                entry.add(id);
            }
        }
        let t_bytes = encode_tombstones(&next_tombs);
        let t_name = tomb_filename(new_gen);
        let t_tmp = self.dir.join(format!("{t_name}.tmp"));
        let t_final = self.dir.join(&t_name);

        // Step 4: write tombstone temp file
        write_file_bytes(&t_tmp, &t_bytes)?;
        maybe_fault(4);
        // Step 5: fsync tombstone temp file
        fsync_path(&t_tmp)?;
        maybe_fault(5);
        // Step 6: rename tombstone temp file
        fs::rename(&t_tmp, &t_final)?;
        maybe_fault(6);

        new_manifest.tomb_file = t_name;
        new_manifest.tomb_len = t_bytes.len() as u64;
        new_manifest.tomb_crc = crc32c(0, &t_bytes);

        let m_name = manifest_filename(new_gen);
        let m_tmp = self.dir.join(format!("{m_name}.tmp"));
        let m_final = self.dir.join(&m_name);

        // Step 7: write manifest temp file
        write_file_bytes(&m_tmp, encode_manifest(&new_manifest).as_bytes())?;
        maybe_fault(7);
        // Step 8: fsync manifest temp file
        fsync_path(&m_tmp)?;
        maybe_fault(8);
        // Step 9: rename manifest temp file
        fs::rename(&m_tmp, &m_final)?;
        maybe_fault(9);

        let cur_tmp = self.dir.join("CURRENT.tmp");
        let cur_final = self.dir.join("CURRENT");

        // Step 10: write CURRENT temp file
        write_file_bytes(&cur_tmp, format!("{m_name}\n").as_bytes())?;
        maybe_fault(10);
        // Step 11: fsync CURRENT temp file
        fsync_path(&cur_tmp)?;
        maybe_fault(11);
        // Step 12: rename CURRENT temp file
        fs::rename(&cur_tmp, &cur_final)?;
        maybe_fault(12);

        // Step 13: fsync directory
        fsync_dir(&self.dir)?;
        maybe_fault(13);

        // Rotate WAL before deleting old WAL
        let new_wal_path = self.dir.join(wal_filename(new_gen));
        let new_wal = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(true)
            .open(&new_wal_path)?;
        st.wal_file = new_wal;

        // Step 14: delete obsolete files
        let _ = fs::remove_file(self.dir.join(old_manifest));
        let _ = fs::remove_file(self.dir.join(old_tomb));
        let _ = fs::remove_file(self.dir.join(old_wal));
        maybe_fault(14);

        if let Some((seg, _entry, eids)) = new_seg_entry {
            let sid = seg.header().segment_id;
            for (local_id, eid) in eids.into_iter().enumerate() {
                st.ext_map.insert(eid, (sid, local_id as u32));
            }
        }

        st.generation = new_gen;
        st.manifest = new_manifest;
        st.tombstones = next_tombs;
        st.pending_tombstones.clear();
        st.buffer.clear();
        st.buffer_ext_idx.clear();
        st.in_mem_seg_bytes = None;

        let snap = rebuild_snapshot(
            &self.dir,
            &st.manifest,
            &st.tombstones,
            &st.pending_tombstones,
            None,
            self.config.open_mode,
        )?;
        self.publish_snapshot(snap);
        Ok(())
    }
}

impl Drop for IndexHandle {
    fn drop(&mut self) {
        self.join_merge_thread();
    }
}

/// Verifies every manifest, tombstone file, and segment CRC32C in `dir`.
pub fn verify_dir(dir: &Path) -> Result<VerifyReport, FormatError> {
    let cur_raw = fs::read_to_string(dir.join("CURRENT"))?;
    let m_name = cur_raw.trim();
    let m_text = fs::read_to_string(dir.join(m_name))?;
    let manifest = decode_manifest(&m_text)?;

    let tomb_bytes = fs::read(dir.join(&manifest.tomb_file))?;
    if tomb_bytes.len() as u64 != manifest.tomb_len || crc32c(0, &tomb_bytes) != manifest.tomb_crc {
        return Err(FormatError::SectionMalformed("verify: tombstone mismatch"));
    }
    let tombstones = decode_tombstones(&tomb_bytes)?;

    let mut total_chunks = 0u64;
    let mut live_docs = 0u64;
    for entry in &manifest.segments {
        let seg_path = dir.join(&entry.file_name);
        let bytes = fs::read(&seg_path)?;
        if bytes.len() as u64 != entry.byte_len || crc32c(0, &bytes) != entry.crc32c {
            return Err(FormatError::SectionMalformed(
                "verify: segment manifest mismatch",
            ));
        }
        let seg = Segment::from_bytes(&bytes)?;
        seg.verify_full()?;
        if seg.num_chunks() != entry.chunk_count {
            return Err(FormatError::SectionMalformed(
                "verify: chunk count mismatch",
            ));
        }
        let seg_tomb = seg.tombstones()?;
        let ext_tomb = tombstones.get(&entry.seg_id);
        let n = seg.num_chunks();
        total_chunks += u64::from(n);
        for i in 0..n {
            let dead = seg_tomb.as_ref().is_some_and(|b| b.contains(i))
                || ext_tomb.is_some_and(|b| b.contains(i));
            if !dead {
                live_docs += 1;
            }
        }
    }

    Ok(VerifyReport {
        generation: manifest.generation,
        segments_checked: manifest.segments.len(),
        total_chunks,
        live_docs,
    })
}

fn apply_add_mem(st: &mut CommitState, doc: AddDoc) {
    // Replace existing live external ID: tombstone disk occurrence or overwrite in buffer
    if let Some((seg_id, local_id)) = st.ext_map.remove(&doc.external_id) {
        st.pending_tombstones
            .entry(seg_id)
            .or_default()
            .add(local_id);
    }
    if let Some(&old_idx) = st.buffer_ext_idx.get(&doc.external_id) {
        if let Some(slot) = st.buffer.get_mut(old_idx) {
            *slot = doc;
            return;
        }
    }
    let idx = st.buffer.len();
    st.buffer_ext_idx.insert(doc.external_id.clone(), idx);
    st.buffer.push(doc);
}

fn apply_delete_mem(st: &mut CommitState, external_id: &str) {
    if let Some((seg_id, local_id)) = st.ext_map.remove(external_id) {
        st.pending_tombstones
            .entry(seg_id)
            .or_default()
            .add(local_id);
    }
    if let Some(old_idx) = st.buffer_ext_idx.remove(external_id) {
        let last_idx = st.buffer.len().saturating_sub(1);
        st.buffer.swap_remove(old_idx);
        if old_idx < last_idx {
            if let Some(moved) = st.buffer.get(old_idx) {
                st.buffer_ext_idx.insert(moved.external_id.clone(), old_idx);
            }
        }
    }
}

fn size_tier(bytes: u64) -> u32 {
    if bytes == 0 {
        0
    } else {
        (63 - bytes.leading_zeros()) / 2 // factor-4 size buckets
    }
}

fn find_merge_tier(entries: &[ManifestSegEntry]) -> Option<Vec<usize>> {
    let mut by_tier: HashMap<u32, Vec<usize>> = HashMap::new();
    for (idx, e) in entries.iter().enumerate() {
        let t = size_tier(e.byte_len);
        let list = by_tier.entry(t).or_default();
        list.push(idx);
        if list.len() >= MERGE_FANOUT {
            return Some(list.clone());
        }
    }
    None
}
