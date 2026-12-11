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

pub mod lifecycle;
pub mod maxsim;
pub mod trace;

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use kr_format::{FormatError, RoaringBitmap, Segment};
use kr_index::bm25::{search_bm25_into, Bm25Hit, LexicalScratch};
use kr_index::dense::{
    quantize_query_i8, search_exact_into, DenseHit, DenseScratch, DenseView, HnswIndex, SEC_VEC_I8,
};
use kr_index::lexical::{IndexLexicalStats, LexicalReader, SEC_DICT};
use kr_models::analyzer::{analyze_into_scratch, AnalyzerScratch};

pub use maxsim::{
    rerank_maxsim, MaxSimContext, MaxSimRerankConfig, MaxSimRerankError, MaxSimRerankScratch,
    MaxSimReranker,
};
pub use trace::{TraceEvent, TraceRing, TraceStage};

const SEC_PERMS: u32 = 11;
const SEC_COLUMNS: u32 = 12;
const RRF_K: f32 = 60.0;
pub const DEFAULT_PARALLEL_MIN_CHUNKS: usize = 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchMode {
    Hybrid,
    Lexical,
    Dense,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Filter {
    I64Eq { column: String, value: i64 },
    I64Range { column: String, min: i64, max: i64 },
    CategoricalEq { column: String, value: String },
}

#[derive(Debug, Clone)]
pub struct QuerySpec<'a> {
    pub text: &'a str,
    pub query_vector: Option<&'a [f32]>,
    pub filters: &'a [Filter],
    pub principal: Option<&'a [u64]>,
    pub k: usize,
    pub mode: SearchMode,
    /// Per-segment lexical candidate depth (`lexical_candidates.max(k)` requested per segment,
    /// then merged and globally truncated to `lexical_candidates.max(k)` before RRF).
    pub lexical_candidates: usize,
    /// Per-segment dense candidate depth (`dense_candidates.max(k)` requested per segment,
    /// then merged and globally truncated to `dense_candidates.max(k)` before RRF).
    pub dense_candidates: usize,
    pub w_lexical: f32,
    pub w_dense: f32,
    /// Execution threads (`1` = sequential, `2` = parallel lexical + dense when eligible).
    pub threads: usize,
}

impl<'a> Default for QuerySpec<'a> {
    fn default() -> Self {
        Self {
            text: "",
            query_vector: None,
            filters: &[],
            principal: None,
            k: 10,
            mode: SearchMode::Hybrid,
            lexical_candidates: 100,
            dense_candidates: 100,
            w_lexical: 1.0,
            w_dense: 1.0,
            threads: 1,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct QueryHit {
    pub external_id: String,
    pub segment_idx: usize,
    pub local_id: u32,
    pub score: f32,
    pub lexical_rank: u32,
    pub dense_rank: u32,
}

impl QueryHit {
    pub fn with_capacity(id_cap: usize) -> Self {
        Self {
            external_id: String::with_capacity(id_cap),
            segment_idx: 0,
            local_id: 0,
            score: 0.0,
            lexical_rank: 0,
            dense_rank: 0,
        }
    }
}

#[derive(Debug)]
pub enum QueryError {
    MissingPrincipal,
    InvalidK,
    InvalidThreads,
    WorkerPanicked,
    BufferTooSmall { required: usize },
    Format(FormatError),
}

impl fmt::Display for QueryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingPrincipal => write!(f, "query principal required unless open_mode=true"),
            Self::InvalidK => write!(f, "k must be in 1..=100"),
            Self::InvalidThreads => write!(f, "threads must be 1 or 2"),
            Self::WorkerPanicked => write!(f, "dense worker thread panicked"),
            Self::BufferTooSmall { required } => {
                write!(f, "output buffer too small, required {required}")
            }
            Self::Format(e) => write!(f, "format error: {e}"),
        }
    }
}

impl std::error::Error for QueryError {}

impl From<FormatError> for QueryError {
    fn from(e: FormatError) -> Self {
        Self::Format(e)
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct GlobalCand {
    seg_idx: u32,
    local_id: u32,
    score: f32,
}

#[derive(Debug, Clone, Copy, Default)]
struct RrfEntry {
    seg_idx: u32,
    local_id: u32,
    lex_rank: u32,
    dense_rank: u32,
    score: f32,
}

enum WorkerOutcome {
    Ok,
    Format(FormatError),
    Panicked,
}

struct DenseJobState {
    ready: bool,
    done: bool,
    dead: bool,
    shutdown: bool,
    #[cfg(test)]
    inject_panic: bool,
    core: Option<Arc<EngineCore>>,
    qscale: f32,
    hnsw_ef: usize,
    dense_k: usize,
    q_i8: Vec<i8>,
    allowed_bitsets: Vec<Vec<u64>>,
    dense_scratch: DenseScratch,
    seg_dense_hits: Vec<DenseHit>,
    dense_global: Vec<GlobalCand>,
    outcome: WorkerOutcome,
}

struct DenseWorker {
    shared: Arc<(Mutex<DenseJobState>, Condvar)>,
    join: Option<JoinHandle<()>>,
}

impl DenseWorker {
    fn new(scratch: &QueryScratch, padded_dim: usize, force_spawn_fail: bool) -> Self {
        let max_chunks = scratch
            .allowed_bitsets
            .iter()
            .map(|w| w.len() * 64)
            .max()
            .unwrap_or(0);
        let pdim = padded_dim.max(64);
        let bin_stride = (pdim / 8).div_ceil(16) * 16;
        let n_segs = scratch.allowed_bitsets.len().max(1);
        let allowed_bitsets = scratch
            .allowed_bitsets
            .iter()
            .map(|w| vec![0u64; w.len()])
            .collect();
        let state = DenseJobState {
            ready: false,
            done: false,
            dead: force_spawn_fail,
            shutdown: false,
            #[cfg(test)]
            inject_panic: false,
            core: None,
            qscale: 0.0,
            hnsw_ef: 64,
            dense_k: 100,
            q_i8: vec![0i8; pdim],
            allowed_bitsets,
            dense_scratch: DenseScratch::new(pdim, bin_stride, 100, max_chunks),
            seg_dense_hits: Vec::with_capacity(128),
            dense_global: Vec::with_capacity(n_segs * 128),
            outcome: WorkerOutcome::Ok,
        };
        let shared = Arc::new((Mutex::new(state), Condvar::new()));
        if force_spawn_fail {
            return Self { shared, join: None };
        }
        let worker_shared = Arc::clone(&shared);
        let join = std::thread::Builder::new()
            .name("kr-dense-worker".to_string())
            .spawn(move || {
                let (lock, cvar) = &*worker_shared;
                loop {
                    let mut st = match lock.lock() {
                        Ok(g) => g,
                        Err(p) => p.into_inner(),
                    };
                    while !st.ready && !st.shutdown {
                        st = match cvar.wait(st) {
                            Ok(g) => g,
                            Err(p) => p.into_inner(),
                        };
                    }
                    if st.shutdown {
                        break;
                    }
                    st.ready = false;
                    #[cfg(test)]
                    let do_panic = st.inject_panic;
                    #[cfg(test)]
                    {
                        st.inject_panic = false;
                    }
                    let DenseJobState {
                        core,
                        qscale,
                        hnsw_ef,
                        dense_k,
                        q_i8,
                        allowed_bitsets,
                        dense_scratch,
                        seg_dense_hits,
                        dense_global,
                        outcome,
                        ..
                    } = &mut *st;
                    let run_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        #[cfg(test)]
                        if do_panic {
                            panic!("injected dense worker panic");
                        }
                        if let Some(ref c) = *core {
                            run_dense_segments(
                                c,
                                q_i8,
                                *qscale,
                                *hnsw_ef,
                                *dense_k,
                                allowed_bitsets,
                                dense_scratch,
                                seg_dense_hits,
                                dense_global,
                            )
                        } else {
                            Ok(())
                        }
                    }));
                    *core = None;
                    let panicked = match run_res {
                        Ok(Ok(())) => {
                            *outcome = WorkerOutcome::Ok;
                            false
                        }
                        Ok(Err(e)) => {
                            *outcome = WorkerOutcome::Format(e);
                            false
                        }
                        Err(_) => {
                            seg_dense_hits.clear();
                            dense_global.clear();
                            *outcome = WorkerOutcome::Panicked;
                            true
                        }
                    };
                    if panicked {
                        st.dead = true;
                    }
                    st.done = true;
                    cvar.notify_one();
                    if panicked {
                        break;
                    }
                }
            })
            .ok();
        if join.is_none() {
            let (lock, _) = &*shared;
            let mut st = match lock.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            st.dead = true;
        }
        Self { shared, join }
    }
}

impl Drop for DenseWorker {
    fn drop(&mut self) {
        {
            let (lock, cvar) = &*self.shared;
            let mut st = match lock.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            st.shutdown = true;
            cvar.notify_all();
        }
        if let Some(h) = self.join.take() {
            let _ = h.join();
        }
    }
}

pub struct QueryScratch {
    allowed_bitsets: Vec<Vec<u64>>,
    tmp_bitset: Vec<u64>,
    analyzer: AnalyzerScratch,
    lex_scratch: LexicalScratch,
    dense_scratch: DenseScratch,
    term_dfs: Vec<u64>,
    seg_lex_hits: Vec<Bm25Hit>,
    seg_dense_hits: Vec<DenseHit>,
    lex_global: Vec<GlobalCand>,
    dense_global: Vec<GlobalCand>,
    rrf_entries: Vec<RrfEntry>,
    q_i8: Vec<i8>,
    dense_worker: Option<DenseWorker>,
    last_parallel_used: bool,
    worker_spawn_failed: bool,
    #[cfg(test)]
    force_spawn_fail: bool,
    #[cfg(test)]
    force_worker_panic: bool,
    pub trace: TraceRing,
}

impl QueryScratch {
    pub fn for_engine(engine: &Engine) -> Self {
        let max_chunks = engine
            .core
            .segments
            .iter()
            .map(|s| s.num_chunks() as usize)
            .max()
            .unwrap_or(0);
        let max_words = max_chunks.div_ceil(64).max(1);
        let allowed_bitsets = engine
            .core
            .segments
            .iter()
            .map(|s| vec![0u64; (s.num_chunks() as usize).div_ceil(64).max(1)])
            .collect();
        let padded_dim = engine.core.padded_dim.max(64);
        let bin_stride = (padded_dim / 8).div_ceil(16) * 16;
        let n_segs = engine.core.segments.len().max(1);

        Self {
            allowed_bitsets,
            tmp_bitset: vec![0u64; max_words],
            analyzer: AnalyzerScratch::new(),
            lex_scratch: LexicalScratch::new(64, 100, max_chunks),
            dense_scratch: DenseScratch::new(padded_dim, bin_stride, 100, max_chunks),
            term_dfs: vec![0u64; 256],
            seg_lex_hits: Vec::with_capacity(128),
            seg_dense_hits: Vec::with_capacity(128),
            lex_global: Vec::with_capacity(n_segs * 128),
            dense_global: Vec::with_capacity(n_segs * 128),
            rrf_entries: Vec::with_capacity(n_segs * 256),
            q_i8: vec![0i8; padded_dim],
            dense_worker: None,
            last_parallel_used: false,
            worker_spawn_failed: false,
            #[cfg(test)]
            force_spawn_fail: false,
            #[cfg(test)]
            force_worker_panic: false,
            trace: TraceRing::new(),
        }
    }

    /// Returns whether the most recent `Engine::query` call dispatched parallel retrieval.
    pub fn last_parallel_used(&self) -> bool {
        self.last_parallel_used
    }

    /// Returns whether spawning the reusable dense worker thread failed.
    pub fn worker_spawn_failed(&self) -> bool {
        self.worker_spawn_failed
    }

    /// Pre-spawns the reusable dense worker thread so subsequent `threads=2` queries
    /// incur zero thread-creation or heap-allocation overhead.
    pub fn warm_parallel_worker(&mut self, engine: &Engine) {
        if let Some(ref worker) = self.dense_worker {
            let dead = {
                let (lock, _) = &*worker.shared;
                let st = match lock.lock() {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
                st.dead
            };
            if dead && !self.worker_spawn_failed {
                // Drop and respawn only if the previous worker exited due to a panic,
                // not when thread creation itself failed.
                self.dense_worker = None;
            }
        }
        if self.dense_worker.is_none() && !self.worker_spawn_failed {
            #[cfg(test)]
            let force_fail = self.force_spawn_fail;
            #[cfg(not(test))]
            let force_fail = false;
            let worker = DenseWorker::new(self, engine.core.padded_dim, force_fail);
            if worker.join.is_none() {
                self.worker_spawn_failed = true;
            }
            self.dense_worker = Some(worker);
        }
    }
}

struct CachedSegmentMeta {
    has_lexical: bool,
    lex_k1: f32,
    lex_b: f32,
    lex_total_tokens: u64,
    lex_avgdl: f64,
    has_dense: bool,
    dense_scales: Vec<f32>,
    hnsw: Option<HnswIndex>,
    tombstones: Option<RoaringBitmap>,
    public_perms: Option<RoaringBitmap>,
    group_perms: HashMap<u64, RoaringBitmap>,
}

struct EngineCore {
    segments: Vec<Segment>,
    meta: Vec<CachedSegmentMeta>,
    lex_stats: IndexLexicalStats,
    padded_dim: usize,
    total_chunks: usize,
}

pub struct Engine {
    core: Arc<EngineCore>,
    open_mode: bool,
    hnsw_ef: usize,
    parallel_min_chunks: usize,
}

#[inline]
fn r_u32(b: &[u8], off: usize) -> Option<u32> {
    let end = off.checked_add(4)?;
    let s = b.get(off..end)?;
    let arr: [u8; 4] = s.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

#[inline]
fn r_u64(b: &[u8], off: usize) -> Option<u64> {
    let end = off.checked_add(8)?;
    let s = b.get(off..end)?;
    let arr: [u8; 8] = s.try_into().ok()?;
    Some(u64::from_le_bytes(arr))
}

#[inline]
fn r_i64(b: &[u8], off: usize) -> Option<i64> {
    let end = off.checked_add(8)?;
    let s = b.get(off..end)?;
    let arr: [u8; 8] = s.try_into().ok()?;
    Some(i64::from_le_bytes(arr))
}

#[inline]
fn r_f32(b: &[u8], off: usize) -> Option<f32> {
    Some(f32::from_bits(r_u32(b, off)?))
}

fn parse_all_groups(seg: &Segment) -> Result<HashMap<u64, RoaringBitmap>, FormatError> {
    let mut map = HashMap::new();
    let Some(sec) = seg.raw_section(SEC_PERMS) else {
        return Ok(map);
    };
    let b = sec.bytes;
    if b.len() < 8 {
        return Err(FormatError::SectionMalformed("PERMS header too small"));
    }
    let num_groups = r_u32(b, 0).ok_or(FormatError::SectionMalformed("PERMS num_groups"))? as usize;
    for i in 0..num_groups {
        let base = 8usize
            .checked_add(i * 16)
            .ok_or(FormatError::SectionMalformed("PERMS entry overflow"))?;
        let gid = r_u64(b, base).ok_or(FormatError::SectionMalformed("PERMS gid"))?;
        let off = r_u32(b, base + 8).ok_or(FormatError::SectionMalformed("PERMS off"))? as usize;
        let len = r_u32(b, base + 12).ok_or(FormatError::SectionMalformed("PERMS len"))? as usize;
        let end = off
            .checked_add(len)
            .ok_or(FormatError::SectionMalformed("PERMS bm end overflow"))?;
        let bm_bytes = b
            .get(off..end)
            .ok_or(FormatError::SectionMalformed("PERMS bm out of bounds"))?;
        let bm = RoaringBitmap::from_bytes(bm_bytes)?;
        map.insert(gid, bm);
    }
    Ok(map)
}

#[inline]
fn set_bitmap_bits(bm: &RoaringBitmap, n_chunks: usize, words: &mut [u64]) {
    bm.for_each(|id| {
        let idx = id as usize;
        if idx < n_chunks {
            if let Some(w) = words.get_mut(idx >> 6) {
                *w |= 1u64 << (idx & 63);
            }
        }
    });
}

#[inline]
fn clear_bitmap_bits(bm: &RoaringBitmap, n_chunks: usize, words: &mut [u64]) {
    bm.for_each(|id| {
        let idx = id as usize;
        if idx < n_chunks {
            if let Some(w) = words.get_mut(idx >> 6) {
                *w &= !(1u64 << (idx & 63));
            }
        }
    });
}

#[inline]
fn mask_tail_bits(n_chunks: usize, words: &mut [u64]) {
    let n_words = n_chunks.div_ceil(64);
    if n_words > 0 && !n_chunks.is_multiple_of(64) {
        if let Some(last) = words.get_mut(n_words - 1) {
            let rem = n_chunks & 63;
            *last &= (1u64 << rem) - 1;
        }
    }
}

#[inline]
fn bitmap_and_words(dst: &mut [u64], src: &[u64]) {
    #[cfg(not(miri))]
    {
        let mut tmp = [0u64; 256];
        let mut off = 0usize;
        while off < dst.len() {
            let len = (dst.len() - off).min(tmp.len());
            if let (Some(d), Some(s), Some(t)) = (
                dst.get_mut(off..off + len),
                src.get(off..off + len),
                tmp.get_mut(..len),
            ) {
                t.copy_from_slice(d);
                let _ = kr_kernels::bitmap_and(d, t, s);
            }
            off += len;
        }
    }
    #[cfg(miri)]
    {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d &= s;
        }
    }
}

fn apply_column_filter(
    seg: &Segment,
    filter: &Filter,
    n_chunks: usize,
    tmp_words: &mut [u64],
    allowed_words: &mut [u64],
) {
    let n_words = n_chunks.div_ceil(64);
    if n_words == 0 {
        return;
    }
    if let Some(t) = tmp_words.get_mut(..n_words) {
        t.fill(0);
    } else {
        return;
    }

    let Some(sec) = seg.raw_section(SEC_COLUMNS) else {
        if let Some(a) = allowed_words.get_mut(..n_words) {
            a.fill(0);
        }
        return;
    };
    let b = sec.bytes;
    let Some(num_cols) = r_u32(b, 0).map(|v| v as usize) else {
        return;
    };

    let target_name = match filter {
        Filter::I64Eq { column, .. }
        | Filter::I64Range { column, .. }
        | Filter::CategoricalEq { column, .. } => column.as_bytes(),
    };

    let mut found: Option<(u8, usize, usize)> = None;
    for i in 0..num_cols {
        let Some(base) = 8usize.checked_add(i * 32) else {
            break;
        };
        let Some(&col_type) = b.get(base) else {
            break;
        };
        let Some(name_len) = r_u32(b, base + 4).map(|v| v as usize) else {
            break;
        };
        let Some(name_off) = r_u64(b, base + 8).and_then(|v| usize::try_from(v).ok()) else {
            break;
        };
        let Some(data_off) = r_u64(b, base + 16).and_then(|v| usize::try_from(v).ok()) else {
            break;
        };
        let Some(data_len) = r_u64(b, base + 24).and_then(|v| usize::try_from(v).ok()) else {
            break;
        };
        let Some(name_end) = name_off.checked_add(name_len) else {
            continue;
        };
        if b.get(name_off..name_end) == Some(target_name) {
            found = Some((col_type, data_off, data_len));
            break;
        }
    }

    let Some((col_type, data_off, data_len)) = found else {
        if let Some(a) = allowed_words.get_mut(..n_words) {
            a.fill(0);
        }
        return;
    };

    let Some(data_end) = data_off.checked_add(data_len) else {
        return;
    };
    let Some(data) = b.get(data_off..data_end) else {
        return;
    };

    match (col_type, filter) {
        (1, Filter::I64Eq { value, .. }) => {
            for row in 0..n_chunks {
                if let Some(v) = r_i64(data, row * 8) {
                    if v == *value {
                        if let Some(w) = tmp_words.get_mut(row >> 6) {
                            *w |= 1u64 << (row & 63);
                        }
                    }
                }
            }
        }
        (1, Filter::I64Range { min, max, .. }) => {
            for row in 0..n_chunks {
                if let Some(v) = r_i64(data, row * 8) {
                    if v >= *min && v <= *max {
                        if let Some(w) = tmp_words.get_mut(row >> 6) {
                            *w |= 1u64 << (row & 63);
                        }
                    }
                }
            }
        }
        (4, Filter::CategoricalEq { value, .. }) => {
            let Some(dict_count) = r_u32(data, 0).map(|v| v as usize) else {
                return;
            };
            let Some(offs_bytes) = dict_count.checked_add(1).and_then(|v| v.checked_mul(4)) else {
                return;
            };
            let Some(pool_start) = 4usize.checked_add(offs_bytes) else {
                return;
            };
            let Some(codes_bytes) = n_chunks.checked_mul(4) else {
                return;
            };
            if data.len() < pool_start + codes_bytes {
                return;
            }
            let pool_end = data.len() - codes_bytes;
            let pool = data.get(pool_start..pool_end).unwrap_or(&[]);
            let codes = data.get(pool_end..).unwrap_or(&[]);

            let target_b = value.as_bytes();
            let mut target_code: Option<u32> = None;
            for cid in 0..dict_count {
                let s = r_u32(data, 4 + cid * 4).unwrap_or(0) as usize;
                let e = r_u32(data, 4 + (cid + 1) * 4).unwrap_or(0) as usize;
                if pool.get(s..e) == Some(target_b) {
                    target_code = Some(cid as u32);
                    break;
                }
            }
            if let Some(tc) = target_code {
                for row in 0..n_chunks {
                    if r_u32(codes, row * 4) == Some(tc) {
                        if let Some(w) = tmp_words.get_mut(row >> 6) {
                            *w |= 1u64 << (row & 63);
                        }
                    }
                }
            }
        }
        _ => {}
    }

    if let (Some(a), Some(t)) = (allowed_words.get_mut(..n_words), tmp_words.get(..n_words)) {
        bitmap_and_words(a, t);
    }
}

impl Engine {
    pub fn new(segments: Vec<Segment>, open_mode: bool) -> Result<Self, FormatError> {
        Self::new_with_tombstones(segments, open_mode, &[])
    }

    pub fn new_with_tombstones(
        segments: Vec<Segment>,
        open_mode: bool,
        extra_tombstones: &[Option<RoaringBitmap>],
    ) -> Result<Self, FormatError> {
        let mut meta = Vec::with_capacity(segments.len());
        let mut lex_readers = Vec::new();
        let mut padded_dim = 64usize;

        for (i, seg) in segments.iter().enumerate() {
            let has_lexical = seg.raw_section(SEC_DICT).is_some();
            let (lex_k1, lex_b, lex_total_tokens, lex_avgdl) = if has_lexical {
                let lr = LexicalReader::from_segment(seg)?;
                let res = (lr.k1, lr.b, lr.total_tokens, lr.avgdl);
                lex_readers.push(lr);
                res
            } else {
                (1.2, 0.75, 0, 0.0)
            };
            let mut dense_scales = Vec::new();
            let has_dense = seg.raw_section(SEC_VEC_I8).is_some();
            if has_dense {
                if let Some(hdr) = seg.vec_i8_header()? {
                    padded_dim = padded_dim.max(hdr.padded_dim as usize);
                    let n_rows = usize::try_from(hdr.rows)
                        .map_err(|_| FormatError::SectionMalformed("rows overflow"))?;
                    if let Some(sec8) = seg.raw_section(SEC_VEC_I8) {
                        let s_end = 64usize
                            .checked_add(n_rows * 4)
                            .ok_or(FormatError::SectionMalformed("scales overflow"))?;
                        let s_slice = sec8
                            .bytes
                            .get(64..s_end)
                            .ok_or(FormatError::SectionMalformed("VEC_I8 scales truncated"))?;
                        dense_scales.reserve(n_rows);
                        for off in (0..s_slice.len()).step_by(4) {
                            if let Some(v) = r_f32(s_slice, off) {
                                dense_scales.push(v);
                            }
                        }
                    }
                }
            }
            let hnsw = if has_dense {
                HnswIndex::from_segment(seg)?
            } else {
                None
            };
            let mut tombstones = seg.tombstones()?;
            if let Some(Some(extra)) = extra_tombstones.get(i) {
                let mut combined = tombstones.unwrap_or_default();
                for id in extra.iter() {
                    combined.add(id);
                }
                tombstones = if combined.is_empty() {
                    None
                } else {
                    Some(combined)
                };
            }
            let public_perms = seg.perms_public()?;
            let group_perms = parse_all_groups(seg)?;

            meta.push(CachedSegmentMeta {
                has_lexical,
                lex_k1,
                lex_b,
                lex_total_tokens,
                lex_avgdl,
                has_dense,
                dense_scales,
                hnsw,
                tombstones,
                public_perms,
                group_perms,
            });
        }

        let total_chunks: usize = segments.iter().map(|s| s.num_chunks() as usize).sum();
        let lex_stats = IndexLexicalStats::from_readers(&lex_readers);
        Ok(Self {
            core: Arc::new(EngineCore {
                segments,
                meta,
                lex_stats,
                padded_dim,
                total_chunks,
            }),
            open_mode,
            hnsw_ef: 64,
            parallel_min_chunks: DEFAULT_PARALLEL_MIN_CHUNKS,
        })
    }

    pub fn with_hnsw_ef(mut self, ef: usize) -> Self {
        self.hnsw_ef = ef;
        self
    }

    pub fn with_parallel_min_chunks(mut self, min_chunks: usize) -> Self {
        self.parallel_min_chunks = min_chunks;
        self
    }

    pub fn num_segments(&self) -> usize {
        self.core.segments.len()
    }

    pub fn segments(&self) -> &[Segment] {
        &self.core.segments
    }

    pub fn query(
        &self,
        spec: &QuerySpec<'_>,
        scratch: &mut QueryScratch,
        out: &mut [QueryHit],
    ) -> Result<usize, QueryError> {
        scratch.last_parallel_used = false;
        if spec.principal.is_none() && !self.open_mode {
            return Err(QueryError::MissingPrincipal);
        }
        if spec.k == 0 || spec.k > 100 {
            return Err(QueryError::InvalidK);
        }
        if spec.threads != 1 && spec.threads != 2 {
            return Err(QueryError::InvalidThreads);
        }
        scratch.trace.record(TraceStage::QueryStart, 0, 0);

        // 1. Build allowed bitset per segment
        for (seg_idx, seg) in self.core.segments.iter().enumerate() {
            let n_chunks = seg.num_chunks() as usize;
            let n_words = n_chunks.div_ceil(64);
            let Some(m) = self.core.meta.get(seg_idx) else {
                continue;
            };
            let Some(words) = scratch.allowed_bitsets.get_mut(seg_idx) else {
                continue;
            };
            if n_words == 0 {
                continue;
            }
            if let Some(wslice) = words.get_mut(..n_words) {
                if let Some(groups) = spec.principal {
                    wslice.fill(0);
                    for &gid in groups {
                        if let Some(bm) = m.group_perms.get(&gid) {
                            set_bitmap_bits(bm, n_chunks, wslice);
                        }
                    }
                    if let Some(ref pub_bm) = m.public_perms {
                        set_bitmap_bits(pub_bm, n_chunks, wslice);
                    }
                } else {
                    wslice.fill(u64::MAX);
                    mask_tail_bits(n_chunks, wslice);
                }
                if let Some(ref tomb) = m.tombstones {
                    clear_bitmap_bits(tomb, n_chunks, wslice);
                }
                for flt in spec.filters {
                    apply_column_filter(seg, flt, n_chunks, &mut scratch.tmp_bitset, wslice);
                }
            }
            scratch
                .trace
                .record(TraceStage::AllowedSet, seg_idx as u32, n_chunks as u32);
        }

        let want_lex =
            matches!(spec.mode, SearchMode::Hybrid | SearchMode::Lexical) && !spec.text.is_empty();
        let want_dense = matches!(spec.mode, SearchMode::Hybrid | SearchMode::Dense)
            && spec.query_vector.is_some();

        // 2. Analyze text (zero alloc)
        let n_terms = if want_lex {
            let cnt = analyze_into_scratch(spec.text, &mut scratch.analyzer);
            scratch.trace.record(TraceStage::Analyze, cnt as u32, 0);
            cnt
        } else {
            0
        };

        let lex_active = want_lex && n_terms > 0 && self.core.lex_stats.avgdl > 0.0;
        let dense_active = want_dense && spec.query_vector.is_some();

        // Prepare global term DFs before dispatching workers
        scratch.lex_global.clear();
        if lex_active {
            if scratch.term_dfs.len() < n_terms {
                scratch.term_dfs.resize(n_terms, 0);
            }
            if let Some(dfs) = scratch.term_dfs.get_mut(..n_terms) {
                dfs.fill(0);
            }
            for (seg_idx, seg) in self.core.segments.iter().enumerate() {
                let Some(m) = self.core.meta.get(seg_idx) else {
                    continue;
                };
                if !m.has_lexical {
                    continue;
                }
                let lr = LexicalReader::from_segment_with_bm25(
                    seg,
                    m.lex_k1,
                    m.lex_b,
                    m.lex_total_tokens,
                    m.lex_avgdl,
                )?;
                for ti in 0..n_terms {
                    if let Some(tok) = scratch.analyzer.tokens.get(ti) {
                        if let Some(tmeta) = lr.lookup_term(tok.as_str()) {
                            if let Some(slot) = scratch.term_dfs.get_mut(ti) {
                                *slot = slot.saturating_add(u64::from(tmeta.df));
                            }
                        }
                    }
                }
            }
        }

        // Quantize query vector before dispatching workers
        scratch.dense_global.clear();
        let qscale = if let Some(q_f32) = spec.query_vector.filter(|_| dense_active) {
            quantize_query_i8(q_f32, self.core.padded_dim, &mut scratch.q_i8)
        } else {
            0.0
        };

        let lex_k = spec.lexical_candidates.max(spec.k);
        let dense_k = spec.dense_candidates.max(spec.k);
        let run_parallel = spec.threads == 2
            && lex_active
            && dense_active
            && self.core.total_chunks >= self.parallel_min_chunks;

        if run_parallel {
            scratch.warm_parallel_worker(self);
            let mut dispatched = false;
            if let Some(ref worker) = scratch.dense_worker {
                if worker.join.is_some() {
                    let (lock, cvar) = &*worker.shared;
                    let mut st = match lock.lock() {
                        Ok(g) => g,
                        Err(p) => p.into_inner(),
                    };
                    if st.q_i8.len() != scratch.q_i8.len() {
                        st.q_i8.resize(scratch.q_i8.len(), 0);
                    }
                    st.q_i8.copy_from_slice(&scratch.q_i8);
                    if st.allowed_bitsets.len() != scratch.allowed_bitsets.len() {
                        st.allowed_bitsets
                            .resize_with(scratch.allowed_bitsets.len(), Vec::new);
                    }
                    for (dst, src) in st
                        .allowed_bitsets
                        .iter_mut()
                        .zip(scratch.allowed_bitsets.iter())
                    {
                        if dst.len() != src.len() {
                            dst.resize(src.len(), 0);
                        }
                        dst.copy_from_slice(src);
                    }
                    st.core = Some(Arc::clone(&self.core));
                    st.qscale = qscale;
                    st.hnsw_ef = self.hnsw_ef;
                    st.dense_k = dense_k;
                    st.outcome = WorkerOutcome::Ok;
                    #[cfg(test)]
                    {
                        st.inject_panic = scratch.force_worker_panic;
                        scratch.force_worker_panic = false;
                    }
                    st.done = false;
                    st.ready = true;
                    cvar.notify_one();
                    dispatched = true;
                    scratch.last_parallel_used = true;
                }
            }

            if dispatched {
                let lex_res = run_lexical_segments(
                    &self.core,
                    &scratch.analyzer.tokens,
                    n_terms,
                    &scratch.term_dfs,
                    &scratch.allowed_bitsets,
                    lex_k,
                    &mut scratch.lex_scratch,
                    &mut scratch.seg_lex_hits,
                    &mut scratch.lex_global,
                );
                let dense_res = if let Some(ref worker) = scratch.dense_worker {
                    let (lock, cvar) = &*worker.shared;
                    let mut st = match lock.lock() {
                        Ok(g) => g,
                        Err(p) => p.into_inner(),
                    };
                    while !st.done {
                        st = match cvar.wait(st) {
                            Ok(g) => g,
                            Err(p) => p.into_inner(),
                        };
                    }
                    std::mem::swap(&mut scratch.dense_global, &mut st.dense_global);
                    match std::mem::replace(&mut st.outcome, WorkerOutcome::Ok) {
                        WorkerOutcome::Ok => Ok(()),
                        WorkerOutcome::Format(e) => Err(QueryError::Format(e)),
                        WorkerOutcome::Panicked => Err(QueryError::WorkerPanicked),
                    }
                } else {
                    Ok(())
                };
                lex_res?;
                dense_res?;
                scratch
                    .trace
                    .record(TraceStage::Lexical, 0, scratch.lex_global.len() as u32);
                scratch
                    .trace
                    .record(TraceStage::Dense, 0, scratch.dense_global.len() as u32);
            } else {
                run_lexical_segments(
                    &self.core,
                    &scratch.analyzer.tokens,
                    n_terms,
                    &scratch.term_dfs,
                    &scratch.allowed_bitsets,
                    lex_k,
                    &mut scratch.lex_scratch,
                    &mut scratch.seg_lex_hits,
                    &mut scratch.lex_global,
                )?;
                scratch
                    .trace
                    .record(TraceStage::Lexical, 0, scratch.lex_global.len() as u32);
                run_dense_segments(
                    &self.core,
                    &scratch.q_i8,
                    qscale,
                    self.hnsw_ef,
                    dense_k,
                    &scratch.allowed_bitsets,
                    &mut scratch.dense_scratch,
                    &mut scratch.seg_dense_hits,
                    &mut scratch.dense_global,
                )?;
                scratch
                    .trace
                    .record(TraceStage::Dense, 0, scratch.dense_global.len() as u32);
            }
        } else {
            // 3. Lexical search across all segments
            if lex_active {
                run_lexical_segments(
                    &self.core,
                    &scratch.analyzer.tokens,
                    n_terms,
                    &scratch.term_dfs,
                    &scratch.allowed_bitsets,
                    lex_k,
                    &mut scratch.lex_scratch,
                    &mut scratch.seg_lex_hits,
                    &mut scratch.lex_global,
                )?;
                scratch
                    .trace
                    .record(TraceStage::Lexical, 0, scratch.lex_global.len() as u32);
            }

            // 4. Dense search across all segments (ADR-0006 A-exact)
            if dense_active {
                run_dense_segments(
                    &self.core,
                    &scratch.q_i8,
                    qscale,
                    self.hnsw_ef,
                    dense_k,
                    &scratch.allowed_bitsets,
                    &mut scratch.dense_scratch,
                    &mut scratch.seg_dense_hits,
                    &mut scratch.dense_global,
                )?;
                scratch
                    .trace
                    .record(TraceStage::Dense, 0, scratch.dense_global.len() as u32);
            }
        }

        // 5. Fusion (RRF k = 60, ranks 1-based, ties broken by lower global ordinal)
        scratch.lex_global.sort_unstable_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.seg_idx.cmp(&b.seg_idx))
                .then_with(|| a.local_id.cmp(&b.local_id))
        });
        let lex_cap = spec.lexical_candidates.max(spec.k);
        if scratch.lex_global.len() > lex_cap {
            scratch.lex_global.truncate(lex_cap);
        }

        scratch.dense_global.sort_unstable_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.seg_idx.cmp(&b.seg_idx))
                .then_with(|| a.local_id.cmp(&b.local_id))
        });
        let dense_cap = spec.dense_candidates.max(spec.k);
        if scratch.dense_global.len() > dense_cap {
            scratch.dense_global.truncate(dense_cap);
        }
        scratch.trace.record(
            TraceStage::CandidateMerge,
            scratch.lex_global.len() as u32,
            scratch.dense_global.len() as u32,
        );

        scratch.rrf_entries.clear();
        for (idx, c) in scratch.lex_global.iter().enumerate() {
            let rank = (idx + 1) as u32;
            scratch.rrf_entries.push(RrfEntry {
                seg_idx: c.seg_idx,
                local_id: c.local_id,
                lex_rank: rank,
                dense_rank: 0,
                score: spec.w_lexical / (RRF_K + rank as f32),
            });
        }
        for (idx, c) in scratch.dense_global.iter().enumerate() {
            let rank = (idx + 1) as u32;
            scratch.rrf_entries.push(RrfEntry {
                seg_idx: c.seg_idx,
                local_id: c.local_id,
                lex_rank: 0,
                dense_rank: rank,
                score: spec.w_dense / (RRF_K + rank as f32),
            });
        }

        // Coalesce identical (seg_idx, local_id) pairs without HashMap allocation
        scratch.rrf_entries.sort_unstable_by(|a, b| {
            a.seg_idx
                .cmp(&b.seg_idx)
                .then_with(|| a.local_id.cmp(&b.local_id))
        });

        let mut write_idx = 0usize;
        let total = scratch.rrf_entries.len();
        let mut read_idx = 0usize;
        while read_idx < total {
            let Some(mut cur) = scratch.rrf_entries.get(read_idx).copied() else {
                break;
            };
            read_idx += 1;
            while read_idx < total {
                let Some(next) = scratch.rrf_entries.get(read_idx).copied() else {
                    break;
                };
                if next.seg_idx == cur.seg_idx && next.local_id == cur.local_id {
                    if cur.lex_rank == 0 {
                        cur.lex_rank = next.lex_rank;
                    }
                    if cur.dense_rank == 0 {
                        cur.dense_rank = next.dense_rank;
                    }
                    cur.score += next.score;
                    read_idx += 1;
                } else {
                    break;
                }
            }
            if let Some(slot) = scratch.rrf_entries.get_mut(write_idx) {
                *slot = cur;
            }
            write_idx += 1;
        }
        scratch.rrf_entries.truncate(write_idx);

        scratch.rrf_entries.sort_unstable_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.seg_idx.cmp(&b.seg_idx))
                .then_with(|| a.local_id.cmp(&b.local_id))
        });

        let n_out = scratch.rrf_entries.len().min(spec.k);
        scratch
            .trace
            .record(TraceStage::Fusion, write_idx as u32, n_out as u32);

        if out.len() < n_out {
            return Err(QueryError::BufferTooSmall { required: n_out });
        }

        // 6. Pack caller buffer (reusing existing String capacity)
        for i in 0..n_out {
            let Some(entry) = scratch.rrf_entries.get(i).copied() else {
                break;
            };
            let Some(seg) = self.core.segments.get(entry.seg_idx as usize) else {
                continue;
            };
            let ext_id = seg.doc_id(entry.local_id)?;
            if let Some(dst) = out.get_mut(i) {
                dst.external_id.clear();
                dst.external_id.push_str(ext_id);
                dst.segment_idx = entry.seg_idx as usize;
                dst.local_id = entry.local_id;
                dst.score = entry.score;
                dst.lexical_rank = entry.lex_rank;
                dst.dense_rank = entry.dense_rank;
            }
        }
        scratch.trace.record(TraceStage::Pack, n_out as u32, 0);

        Ok(n_out)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_lexical_segments(
    core: &EngineCore,
    tokens: &[String],
    n_terms: usize,
    term_dfs: &[u64],
    allowed_bitsets: &[Vec<u64>],
    lex_k: usize,
    lex_scratch: &mut LexicalScratch,
    seg_lex_hits: &mut Vec<Bm25Hit>,
    lex_global: &mut Vec<GlobalCand>,
) -> Result<(), FormatError> {
    lex_global.clear();
    let dfs = term_dfs.get(..n_terms).unwrap_or(&[]);
    for (seg_idx, seg) in core.segments.iter().enumerate() {
        let Some(m) = core.meta.get(seg_idx) else {
            continue;
        };
        if !m.has_lexical {
            continue;
        }
        let n_words = (seg.num_chunks() as usize).div_ceil(64);
        let allowed = allowed_bitsets.get(seg_idx).and_then(|w| w.get(..n_words));
        let lr = LexicalReader::from_segment_with_bm25(
            seg,
            m.lex_k1,
            m.lex_b,
            m.lex_total_tokens,
            m.lex_avgdl,
        )?;
        if n_terms <= 64 {
            let mut stack_terms = [""; 64];
            for ti in 0..n_terms {
                if let (Some(dst), Some(src)) = (stack_terms.get_mut(ti), tokens.get(ti)) {
                    *dst = src.as_str();
                }
            }
            search_bm25_into(
                &lr,
                &core.lex_stats,
                stack_terms.get(..n_terms).unwrap_or(&[]),
                dfs,
                allowed,
                lex_k,
                lex_scratch,
                seg_lex_hits,
            )?;
        } else {
            let heap_terms: Vec<&str> = tokens.iter().take(n_terms).map(String::as_str).collect();
            search_bm25_into(
                &lr,
                &core.lex_stats,
                &heap_terms,
                dfs,
                allowed,
                lex_k,
                lex_scratch,
                seg_lex_hits,
            )?;
        }
        for h in seg_lex_hits.iter() {
            lex_global.push(GlobalCand {
                seg_idx: seg_idx as u32,
                local_id: h.doc_id,
                score: h.score,
            });
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_dense_segments(
    core: &EngineCore,
    q_i8: &[i8],
    qscale: f32,
    hnsw_ef: usize,
    dense_k: usize,
    allowed_bitsets: &[Vec<u64>],
    dense_scratch: &mut DenseScratch,
    seg_dense_hits: &mut Vec<DenseHit>,
    dense_global: &mut Vec<GlobalCand>,
) -> Result<(), FormatError> {
    dense_global.clear();
    for (seg_idx, seg) in core.segments.iter().enumerate() {
        let Some(m) = core.meta.get(seg_idx) else {
            continue;
        };
        if !m.has_dense {
            continue;
        }
        let n_words = (seg.num_chunks() as usize).div_ceil(64);
        let allowed = allowed_bitsets.get(seg_idx).and_then(|w| w.get(..n_words));
        let dv = DenseView::from_segment_with_scales(seg, &m.dense_scales)?;
        if let Some(ref hnsw) = m.hnsw {
            if hnsw_ef > 0 {
                hnsw.search_into(
                    &dv,
                    q_i8,
                    qscale,
                    hnsw_ef,
                    allowed,
                    dense_k,
                    dense_scratch,
                    seg_dense_hits,
                );
            } else {
                search_exact_into(
                    &dv,
                    q_i8,
                    qscale,
                    allowed,
                    dense_k,
                    dense_scratch,
                    seg_dense_hits,
                );
            }
        } else {
            search_exact_into(
                &dv,
                q_i8,
                qscale,
                allowed,
                dense_k,
                dense_scratch,
                seg_dense_hits,
            );
        }
        for h in seg_dense_hits.iter() {
            dense_global.push(GlobalCand {
                seg_idx: seg_idx as u32,
                local_id: h.doc_id,
                score: h.score,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use kr_format::{ChunkInput, SegmentBuilder};
    use kr_index::lexical::LexicalBuilder;

    fn make_test_engine() -> Engine {
        let dim = 64usize;
        let mut sb = SegmentBuilder::new(dim).fixed_time(1).fixed_id(1);
        let mut lb = LexicalBuilder::default();
        for i in 0..8u32 {
            let toks = vec!["alpha".to_string(), format!("t{i}")];
            let v: Vec<f32> = (0..dim)
                .map(|j| if j == i as usize { 1.0 } else { 0.1 })
                .collect();
            lb.add_chunk_tokens(i, &toks).unwrap();
            sb.add_chunk(ChunkInput {
                external_id: &format!("d{i}"),
                title: None,
                text: "alpha",
                vector: Some(&v),
                group_ids: &[],
                is_public: true,
                tombstoned: false,
                columns: &[],
                token_count: toks.len() as u32,
            })
            .unwrap();
        }
        lb.write_into_segment_builder(&mut sb).unwrap();
        let seg = Segment::from_bytes(&sb.build_to_vec().unwrap()).unwrap();
        Engine::new(vec![seg], true)
            .unwrap()
            .with_hnsw_ef(0)
            .with_parallel_min_chunks(0)
    }

    #[test]
    fn test_worker_spawn_failure_falls_back_sequentially_and_is_observable() {
        let engine = make_test_engine();
        let mut s_seq = QueryScratch::for_engine(&engine);
        let mut s_fail = QueryScratch::for_engine(&engine);
        s_fail.force_spawn_fail = true;

        let qvec = vec![0.25f32; 64];
        let spec_seq = QuerySpec {
            text: "alpha t2",
            query_vector: Some(&qvec),
            k: 5,
            mode: SearchMode::Hybrid,
            threads: 1,
            ..Default::default()
        };
        let spec_par = QuerySpec {
            threads: 2,
            ..spec_seq.clone()
        };

        let mut out_seq = vec![QueryHit::with_capacity(16); 5];
        let mut out_fail = vec![QueryHit::with_capacity(16); 5];
        let n1 = engine.query(&spec_seq, &mut s_seq, &mut out_seq).unwrap();
        let n2 = engine.query(&spec_par, &mut s_fail, &mut out_fail).unwrap();

        assert!(!s_seq.last_parallel_used());
        assert!(!s_fail.last_parallel_used());
        assert!(s_fail.worker_spawn_failed());
        assert_eq!(n1, n2);
        for i in 0..n1 {
            assert_eq!(out_seq[i].external_id, out_fail[i].external_id);
            assert!((out_seq[i].score - out_fail[i].score).abs() < 1e-6);
        }
    }

    #[test]
    fn test_worker_panic_returns_terminal_error_and_allows_recovery() {
        let engine = make_test_engine();
        let mut scratch = QueryScratch::for_engine(&engine);
        scratch.warm_parallel_worker(&engine);
        scratch.force_worker_panic = true;

        let qvec = vec![0.25f32; 64];
        let spec = QuerySpec {
            text: "alpha t1",
            query_vector: Some(&qvec),
            k: 5,
            mode: SearchMode::Hybrid,
            threads: 2,
            ..Default::default()
        };
        let mut out = vec![QueryHit::with_capacity(16); 5];
        let err = engine.query(&spec, &mut scratch, &mut out);
        assert!(matches!(err, Err(QueryError::WorkerPanicked)));
        assert!(scratch.last_parallel_used());
        assert!(!scratch.worker_spawn_failed());

        // Subsequent threads=2 query respawns a clean worker and succeeds with identical results
        let mut s_seq = QueryScratch::for_engine(&engine);
        let mut out_seq = vec![QueryHit::with_capacity(16); 5];
        let spec_seq = QuerySpec {
            threads: 1,
            ..spec.clone()
        };
        let n_seq = engine.query(&spec_seq, &mut s_seq, &mut out_seq).unwrap();
        let n_rec = engine.query(&spec, &mut scratch, &mut out).unwrap();
        assert!(scratch.last_parallel_used());
        assert_eq!(n_seq, n_rec);
        for i in 0..n_seq {
            assert_eq!(out_seq[i].external_id, out[i].external_id);
            assert!((out_seq[i].score - out[i].score).abs() < 1e-6);
        }
    }
}
