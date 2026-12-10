use std::time::Instant;

use kr_format::FormatError;

use crate::lexical::{
    decode_block_u32, prefix_sum_u32, IndexLexicalStats, LexicalReader, SkipEntry, TermMeta,
    BLOCK_SIZE,
};

#[derive(Debug, Clone, Copy, Default)]
pub struct Bm25ProfileCounters {
    pub active_terms: u64,
    pub skip_entries_inspected: u64,
    pub blocks_loaded: u64,
    pub blocks_skipped: u64,
    pub doc_ids_decoded: u64,
    pub tf_blocks_decoded: u64,
    pub docs_scored_exact: u64,
    pub init_ns: u64,
    pub eval_ns: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bm25Hit {
    pub doc_id: u32,
    pub score: f32,
}

#[derive(Clone)]
struct PostingsCursor {
    meta: TermMeta,
    w: f32,
    term_max_score: f32,
    seg_max_scale: f32,
    cur_block: u32,
    cur_block_last: u32,
    block_len: usize,
    pos_in_block: usize,
    doc_ids: [u32; BLOCK_SIZE],
    tfs: [u32; BLOCK_SIZE],
    tfs_decoded: bool,
    tf_is_one: bool,
    tf_block_off: usize,
    cur_block_max: f32,
    exhausted: bool,
}

impl Default for PostingsCursor {
    fn default() -> Self {
        Self {
            meta: TermMeta {
                postings_offset: 0,
                df: 0,
                postings_len: 0,
                skip_count: 0,
                term_offset: 0,
                term_len: 0,
            },
            w: 0.0,
            term_max_score: 0.0,
            seg_max_scale: 1.0,
            cur_block: 0,
            cur_block_last: 0,
            block_len: 0,
            pos_in_block: 0,
            doc_ids: [0u32; BLOCK_SIZE],
            tfs: [0u32; BLOCK_SIZE],
            tfs_decoded: false,
            tf_is_one: false,
            tf_block_off: 0,
            cur_block_max: 0.0,
            exhausted: true,
        }
    }
}

impl PostingsCursor {
    fn init<const PROFILE: bool>(
        &mut self,
        reader: &LexicalReader<'_>,
        meta: TermMeta,
        w: f32,
        seg_max_scale: f32,
        prof: &mut Bm25ProfileCounters,
    ) -> Result<(), FormatError> {
        self.meta = meta;
        self.w = w;
        self.seg_max_scale = seg_max_scale;
        self.cur_block = 0;
        self.block_len = 0;
        self.pos_in_block = 0;
        self.cur_block_max = 0.0;
        self.exhausted = meta.df == 0;

        let mut max_tf_norm = 0.0f32;
        for b in 0..meta.skip_count {
            let e = self.skip_entry(reader, b)?;
            if PROFILE {
                prof.skip_entries_inspected += 1;
            }
            if e.block_max_tf_norm > max_tf_norm {
                max_tf_norm = e.block_max_tf_norm;
            }
        }
        self.term_max_score = w * max_tf_norm * seg_max_scale;
        self.cur_block_last = 0;
        Ok(())
    }

    #[inline]
    fn skip_entry(
        &self,
        reader: &LexicalReader<'_>,
        block_idx: u32,
    ) -> Result<SkipEntry, FormatError> {
        reader.term_skip_entry(self.meta, block_idx)
    }

    fn load_block<const PROFILE: bool>(
        &mut self,
        reader: &LexicalReader<'_>,
        block_idx: u32,
        prof: &mut Bm25ProfileCounters,
    ) -> Result<(), FormatError> {
        if block_idx >= self.meta.skip_count {
            self.exhausted = true;
            return Ok(());
        }
        let entry = self.skip_entry(reader, block_idx)?;
        if PROFILE {
            prof.skip_entries_inspected += 1;
        }
        let prev_last = if block_idx == 0 {
            0
        } else {
            if PROFILE {
                prof.skip_entries_inspected += 1;
            }
            self.skip_entry(reader, block_idx - 1)?.last_doc_id
        };
        let remaining = (self.meta.df as usize).saturating_sub((block_idx as usize) * BLOCK_SIZE);
        let m = remaining.min(BLOCK_SIZE);
        if m == 0 {
            self.exhausted = true;
            return Ok(());
        }

        let blocks_slice = reader.term_blocks_slice(self.meta)?;
        let b_off = entry.block_offset as usize;
        let block = blocks_slice
            .get(b_off..)
            .ok_or(FormatError::SectionMalformed("block offset out of bounds"))?;
        let dw = *block
            .first()
            .ok_or(FormatError::SectionMalformed("missing doc_width"))?;
        let d_bytes = (m * usize::from(dw)).div_ceil(8);
        let d_slice = block
            .get(1..1 + d_bytes)
            .ok_or(FormatError::SectionMalformed("truncated doc deltas"))?;
        decode_block_u32(d_slice, dw, m, &mut self.doc_ids)?;
        prefix_sum_u32(&mut self.doc_ids, m, prev_last)?;
        if PROFILE {
            prof.blocks_loaded += 1;
            prof.doc_ids_decoded += m as u64;
        }

        let tw_off = 1 + d_bytes;
        self.cur_block = block_idx;
        self.cur_block_last = entry.last_doc_id;
        self.block_len = m;
        self.pos_in_block = 0;
        self.tfs_decoded = false;
        self.tf_is_one = false;
        self.tf_block_off = b_off + tw_off;
        self.cur_block_max = self.w * entry.block_max_tf_norm * self.seg_max_scale;
        self.exhausted = false;
        Ok(())
    }

    fn ensure_tfs_decoded<const PROFILE: bool>(
        &mut self,
        reader: &LexicalReader<'_>,
        prof: &mut Bm25ProfileCounters,
    ) -> Result<(), FormatError> {
        if self.tfs_decoded {
            return Ok(());
        }
        let blocks_slice = reader.term_blocks_slice(self.meta)?;
        let block = blocks_slice
            .get(self.tf_block_off..)
            .ok_or(FormatError::SectionMalformed(
                "tf block offset out of bounds",
            ))?;
        let tw = *block
            .first()
            .ok_or(FormatError::SectionMalformed("missing tf_width"))?;
        if tw == 0 {
            self.tf_is_one = true;
            self.tfs_decoded = true;
            return Ok(());
        }
        let m = self.block_len;
        let t_bytes = (m * usize::from(tw)).div_ceil(8);
        let t_slice = block
            .get(1..1 + t_bytes)
            .ok_or(FormatError::SectionMalformed("truncated tf block"))?;
        decode_block_u32(t_slice, tw, m, &mut self.tfs)?;
        for v in self.tfs.iter_mut().take(m) {
            *v = v.saturating_add(1);
        }
        if PROFILE {
            prof.tf_blocks_decoded += 1;
        }
        self.tf_is_one = false;
        self.tfs_decoded = true;
        Ok(())
    }

    #[inline]
    fn cur_doc(&self) -> Option<u32> {
        if self.exhausted {
            None
        } else {
            self.doc_ids.get(self.pos_in_block).copied()
        }
    }

    #[inline]
    fn cur_tf<const PROFILE: bool>(
        &mut self,
        reader: &LexicalReader<'_>,
        prof: &mut Bm25ProfileCounters,
    ) -> Result<u32, FormatError> {
        if !self.tfs_decoded {
            self.ensure_tfs_decoded::<PROFILE>(reader, prof)?;
        }
        if self.tf_is_one {
            Ok(1)
        } else {
            Ok(self.tfs.get(self.pos_in_block).copied().unwrap_or(0))
        }
    }

    fn skip_blocks_below<const PROFILE: bool>(
        &mut self,
        reader: &LexicalReader<'_>,
        start_block: u32,
        non_ess_max: f32,
        thresh: f32,
        prof: &mut Bm25ProfileCounters,
    ) -> Result<(), FormatError> {
        let mut b = start_block;
        while b < self.meta.skip_count {
            let entry = self.skip_entry(reader, b)?;
            if PROFILE {
                prof.skip_entries_inspected += 1;
            }
            let bmax = self.w * entry.block_max_tf_norm * self.seg_max_scale;
            if bmax + non_ess_max + 1e-5 > thresh {
                return self.load_block::<PROFILE>(reader, b, prof);
            }
            if PROFILE {
                prof.blocks_skipped += 1;
            }
            b += 1;
        }
        self.exhausted = true;
        Ok(())
    }

    fn skip_to<const PROFILE: bool>(
        &mut self,
        reader: &LexicalReader<'_>,
        target: u32,
        prof: &mut Bm25ProfileCounters,
    ) -> Result<(), FormatError> {
        if self.exhausted {
            return Ok(());
        }
        if self.block_len == 0 {
            let mut lo = 0u32;
            let mut hi = self.meta.skip_count;
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                let last = self.skip_entry(reader, mid)?.last_doc_id;
                if PROFILE {
                    prof.skip_entries_inspected += 1;
                }
                if last < target {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            if lo >= self.meta.skip_count {
                if PROFILE {
                    prof.blocks_skipped += u64::from(self.meta.skip_count);
                }
                self.exhausted = true;
                return Ok(());
            }
            if PROFILE && lo > 0 {
                prof.blocks_skipped += u64::from(lo);
            }
            self.load_block::<PROFILE>(reader, lo, prof)?;
        }
        if let Some(cur) = self.cur_doc() {
            if cur >= target {
                return Ok(());
            }
        }
        let cur_last = self.cur_block_last;
        if target > cur_last {
            let mut lo = self.cur_block + 1;
            let mut hi = self.meta.skip_count;
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                let last = self.skip_entry(reader, mid)?.last_doc_id;
                if PROFILE {
                    prof.skip_entries_inspected += 1;
                }
                if last < target {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            if lo >= self.meta.skip_count {
                if PROFILE {
                    prof.blocks_skipped += u64::from(self.meta.skip_count - (self.cur_block + 1));
                }
                self.exhausted = true;
                return Ok(());
            }
            if PROFILE && lo > self.cur_block + 1 {
                prof.blocks_skipped += u64::from(lo - (self.cur_block + 1));
            }
            self.load_block::<PROFILE>(reader, lo, prof)?;
        }
        let slice = self
            .doc_ids
            .get(self.pos_in_block..self.block_len)
            .ok_or(FormatError::SectionMalformed("block slice out of bounds"))?;
        let rel = slice.partition_point(|&d| d < target);
        self.pos_in_block += rel;
        if self.pos_in_block >= self.block_len {
            self.exhausted = true;
        }
        Ok(())
    }
}

pub struct LexicalScratch {
    cursors: Vec<PostingsCursor>,
    prefix_max: Vec<f32>,
    heap: Vec<Bm25Hit>,
    win_scores: Vec<f64>,
    win_dirty: Vec<u64>,
}

const WIN_SIZE: usize = 256;
const WIN_WORDS: usize = WIN_SIZE / 64;

impl LexicalScratch {
    pub fn new(max_terms: usize, max_k: usize, _max_docs: usize) -> Self {
        let cap_terms = max_terms.max(16);
        let cap_k = max_k.max(16);
        Self {
            cursors: vec![PostingsCursor::default(); cap_terms],
            prefix_max: vec![0.0; cap_terms],
            heap: Vec::with_capacity(cap_k),
            win_scores: vec![0.0f64; WIN_SIZE],
            win_dirty: vec![0u64; WIN_WORDS],
        }
    }

    fn ensure_term_capacity(&mut self, n: usize) {
        if self.cursors.len() < n {
            self.cursors.resize_with(n, PostingsCursor::default);
            self.prefix_max.resize(n, 0.0);
        }
    }
}

#[inline]
fn hit_worse(a: Bm25Hit, b: Bm25Hit) -> bool {
    a.score < b.score || (a.score == b.score && a.doc_id > b.doc_id)
}

fn sift_up(heap: &mut [Bm25Hit], mut i: usize) {
    while i > 0 {
        let p = (i - 1) / 2;
        let (Some(&hi), Some(&hp)) = (heap.get(i), heap.get(p)) else {
            break;
        };
        if !hit_worse(hi, hp) {
            break;
        }
        heap.swap(i, p);
        i = p;
    }
}

fn sift_down(heap: &mut [Bm25Hit], mut i: usize) {
    let n = heap.len();
    loop {
        let left = 2 * i + 1;
        if left >= n {
            break;
        }
        let mut best = left;
        let right = left + 1;
        if let (Some(&hr), Some(&hl)) = (heap.get(right), heap.get(left)) {
            if hit_worse(hr, hl) {
                best = right;
            }
        }
        let (Some(&hb), Some(&hi)) = (heap.get(best), heap.get(i)) else {
            break;
        };
        if !hit_worse(hb, hi) {
            break;
        }
        heap.swap(i, best);
        i = best;
    }
}

#[inline]
fn is_allowed(allowed_bitset: Option<&[u64]>, doc_id: u32) -> bool {
    match allowed_bitset {
        None => true,
        Some(bs) => {
            let w = (doc_id as usize) >> 6;
            let b = doc_id & 63;
            bs.get(w).is_some_and(|&word| ((word >> b) & 1) != 0)
        }
    }
}

/// Document-at-a-time BM25 search with MaxScore and block-max pruning.
/// Zero heap allocation when `scratch` and `out_hits` were pre-sized.
#[allow(clippy::too_many_arguments)]
pub fn search_bm25_into(
    reader: &LexicalReader<'_>,
    stats: &IndexLexicalStats,
    terms: &[&str],
    term_dfs: &[u64],
    allowed_bitset: Option<&[u64]>,
    k: usize,
    scratch: &mut LexicalScratch,
    out_hits: &mut Vec<Bm25Hit>,
) -> Result<(), FormatError> {
    let _ = search_bm25_inner::<false>(
        reader,
        stats,
        terms,
        term_dfs,
        allowed_bitset,
        k,
        scratch,
        out_hits,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn search_bm25_profiled(
    reader: &LexicalReader<'_>,
    stats: &IndexLexicalStats,
    terms: &[&str],
    term_dfs: &[u64],
    allowed_bitset: Option<&[u64]>,
    k: usize,
    scratch: &mut LexicalScratch,
    out_hits: &mut Vec<Bm25Hit>,
) -> Result<Bm25ProfileCounters, FormatError> {
    search_bm25_inner::<true>(
        reader,
        stats,
        terms,
        term_dfs,
        allowed_bitset,
        k,
        scratch,
        out_hits,
    )
}

#[allow(clippy::too_many_arguments)]
fn search_bm25_inner<const PROFILE: bool>(
    reader: &LexicalReader<'_>,
    stats: &IndexLexicalStats,
    terms: &[&str],
    term_dfs: &[u64],
    allowed_bitset: Option<&[u64]>,
    k: usize,
    scratch: &mut LexicalScratch,
    out_hits: &mut Vec<Bm25Hit>,
) -> Result<Bm25ProfileCounters, FormatError> {
    let mut prof = Bm25ProfileCounters::default();
    out_hits.clear();
    if k == 0 || reader.num_chunks() == 0 || terms.is_empty() || stats.avgdl <= 0.0 {
        return Ok(prof);
    }
    let init_t0 = if PROFILE { Some(Instant::now()) } else { None };

    // Deduplicate query terms into scratch.eval_tfs / eval_ws? To preserve zero-alloc for arbitrary strings,
    // handle up to terms.len() cursors, merging identical term strings via linear scan (terms <= 12 typically).
    scratch.ensure_term_capacity(terms.len());
    let mut n_active = 0usize;
    let seg_max_scale = if reader.avgdl > 0.0 && stats.avgdl > reader.avgdl {
        (stats.avgdl / reader.avgdl) as f32
    } else {
        1.0
    };

    for (i, &term) in terms.iter().enumerate() {
        // Check if already added
        let mut merged = false;
        for j in 0..n_active {
            if let Some(c) = scratch.cursors.get_mut(j) {
                if reader.term_bytes(c.meta).ok() == Some(term.as_bytes()) {
                    let df = term_dfs.get(i).copied().unwrap_or(0);
                    let idf = stats.bm25_idf(df);
                    let w_add = idf * (stats.k1 + 1.0);
                    c.w += w_add;
                    c.term_max_score += w_add * (c.term_max_score / (c.w - w_add).max(1e-30));
                    c.cur_block_max = c.w * (c.cur_block_max / (c.w - w_add).max(1e-30));
                    merged = true;
                    break;
                }
            }
        }
        if merged {
            continue;
        }
        if let Some(meta) = reader.lookup_term(term) {
            if meta.df > 0 {
                let df = term_dfs.get(i).copied().unwrap_or(u64::from(meta.df));
                let idf = stats.bm25_idf(df);
                if idf > 0.0 {
                    let w = idf * (stats.k1 + 1.0);
                    if let Some(cur) = scratch.cursors.get_mut(n_active) {
                        cur.init::<PROFILE>(reader, meta, w, seg_max_scale, &mut prof)?;
                        n_active += 1;
                    }
                }
            }
        }
    }
    if PROFILE {
        prof.active_terms = n_active as u64;
        if let Some(t0) = init_t0 {
            prof.init_ns = t0.elapsed().as_nanos() as u64;
        }
    }

    if n_active == 0 {
        return Ok(prof);
    }
    let eval_t0 = if PROFILE { Some(Instant::now()) } else { None };

    // Sort active cursors by term_max_score ascending for MaxScore
    if let Some(active) = scratch.cursors.get_mut(..n_active) {
        active.sort_unstable_by(|a, b| a.term_max_score.total_cmp(&b.term_max_score));
    }

    let mut acc = 0.0f32;
    for i in 0..n_active {
        let tm = scratch.cursors.get(i).map_or(0.0, |c| c.term_max_score);
        acc += tm;
        if let Some(p) = scratch.prefix_max.get_mut(i) {
            *p = acc;
        }
    }

    let c0 = stats.k1 * (1.0 - stats.b);
    let c1 = (f64::from(stats.k1) * f64::from(stats.b) / stats.avgdl) as f32;

    scratch.heap.clear();
    if scratch.heap.capacity() < k {
        scratch.heap.reserve(k - scratch.heap.capacity());
    }

    // Load block 0 for all initially essential cursors (pivot = 0 -> all)
    for c in scratch.cursors.get_mut(..n_active).unwrap_or(&mut []) {
        if !c.exhausted && c.block_len == 0 {
            c.load_block::<PROFILE>(reader, 0, &mut prof)?;
        }
    }

    let mut pivot = 0usize;
    let num_docs = reader.num_chunks();
    let mut win_start = 0u32;

    while win_start < num_docs {
        let heap_full = scratch.heap.len() >= k;
        let mut thresh = if heap_full {
            scratch.heap.first().map_or(0.0, |h| h.score)
        } else {
            -1.0
        };

        if heap_full {
            while pivot < n_active {
                let pm = scratch.prefix_max.get(pivot).copied().unwrap_or(0.0);
                if pm + 1e-5 > thresh {
                    break;
                }
                pivot += 1;
            }
            if pivot >= n_active {
                break;
            }
        }

        let non_ess_max = if pivot == 0 {
            0.0
        } else {
            scratch.prefix_max.get(pivot - 1).copied().unwrap_or(0.0)
        };

        // Find minimum cur_doc among essential cursors to jump empty windows
        let mut min_ess_doc = u32::MAX;
        for c in scratch.cursors.get(pivot..n_active).unwrap_or(&[]) {
            if let Some(d) = c.cur_doc() {
                if d < min_ess_doc {
                    min_ess_doc = d;
                }
            }
        }
        if min_ess_doc == u32::MAX {
            break;
        }
        if min_ess_doc >= win_start.saturating_add(WIN_SIZE as u32) {
            win_start = (min_ess_doc / WIN_SIZE as u32) * (WIN_SIZE as u32);
        }
        let win_end = win_start.saturating_add(WIN_SIZE as u32).min(num_docs);

        // Accumulate all essential postings in [win_start, win_end) into L1-resident win_scores
        for c in scratch.cursors.get_mut(pivot..n_active).unwrap_or(&mut []) {
            while !c.exhausted {
                if let Some(first_d) = c.cur_doc() {
                    if first_d >= win_end {
                        break;
                    }
                } else {
                    break;
                }
                // Check if entire remaining block can be skipped when single essential term remains
                if pivot + 1 == n_active
                    && heap_full
                    && c.cur_block_max + non_ess_max + 1e-5 <= thresh
                {
                    let next_b = c.cur_block + 1;
                    c.skip_blocks_below::<PROFILE>(reader, next_b, non_ess_max, thresh, &mut prof)?;
                    continue;
                }
                c.ensure_tfs_decoded::<PROFILE>(reader, &mut prof)?;
                let mut pos = c.pos_in_block;
                let len = c.block_len;
                let w = c.w;
                let tf_one = c.tf_is_one;
                while pos < len {
                    let Some(&d) = c.doc_ids.get(pos) else {
                        break;
                    };
                    if d >= win_end {
                        break;
                    }
                    let slot = (d - win_start) as usize;
                    let tf_f = if tf_one {
                        1.0f32
                    } else {
                        c.tfs.get(pos).copied().unwrap_or(0) as f32
                    };
                    let dl_f = reader.doc_len(d) as f32;
                    let contrib = f64::from(w * tf_f / (tf_f + c0 + c1 * dl_f));
                    if let (Some(ws), Some(wd)) = (
                        scratch.win_scores.get_mut(slot),
                        scratch.win_dirty.get_mut(slot >> 6),
                    ) {
                        *ws += contrib;
                        *wd |= 1u64 << (slot & 63);
                    }
                    pos += 1;
                }
                c.pos_in_block = pos;
                if pos >= len {
                    if c.cur_block + 1 >= c.meta.skip_count {
                        c.exhausted = true;
                    } else if pivot + 1 == n_active && heap_full {
                        let next_b = c.cur_block + 1;
                        c.skip_blocks_below::<PROFILE>(
                            reader,
                            next_b,
                            non_ess_max,
                            thresh,
                            &mut prof,
                        )?;
                    } else {
                        c.load_block::<PROFILE>(reader, c.cur_block + 1, &mut prof)?;
                    }
                }
            }
        }

        // Drain dirty docs in [win_start, win_end)
        for (wi, word_ref) in scratch.win_dirty.iter_mut().enumerate() {
            let mut word = *word_ref;
            if word == 0 {
                continue;
            }
            *word_ref = 0;
            let base = win_start + (wi as u32) * 64;
            while word != 0 {
                let bit = word.trailing_zeros();
                word &= word - 1;
                let slot = wi * 64 + bit as usize;
                let mut score_f64 = scratch.win_scores.get(slot).copied().unwrap_or(0.0);
                if let Some(ws) = scratch.win_scores.get_mut(slot) {
                    *ws = 0.0;
                }
                let doc_id = base + bit;

                if !is_allowed(allowed_bitset, doc_id) {
                    continue;
                }
                if PROFILE {
                    prof.docs_scored_exact += 1;
                }

                let heap_full_now = scratch.heap.len() >= k;
                if heap_full_now {
                    thresh = scratch.heap.first().map_or(0.0, |h| h.score);
                    if (score_f64 as f32) + non_ess_max + 1e-5 <= thresh {
                        continue;
                    }
                }

                if pivot > 0 {
                    let dl_f = reader.doc_len(doc_id) as f32;
                    let mut ne_ub = (score_f64 as f32) + non_ess_max;
                    for i in (0..pivot).rev() {
                        let Some(c) = scratch.cursors.get_mut(i) else {
                            continue;
                        };
                        let term_max = c.term_max_score;
                        c.skip_to::<PROFILE>(reader, doc_id, &mut prof)?;
                        if c.cur_doc() == Some(doc_id) {
                            let tf_f = c.cur_tf::<PROFILE>(reader, &mut prof)? as f32;
                            score_f64 += f64::from(c.w * tf_f / (tf_f + c0 + c1 * dl_f));
                        } else {
                            ne_ub -= term_max;
                            if heap_full_now && ne_ub + 1e-5 <= thresh {
                                break;
                            }
                        }
                    }
                }

                let score = score_f64 as f32;
                if scratch.heap.len() < k {
                    scratch.heap.push(Bm25Hit { doc_id, score });
                    let last = scratch.heap.len() - 1;
                    sift_up(&mut scratch.heap, last);
                } else if let Some(top) = scratch.heap.first_mut() {
                    let new_hit = Bm25Hit { doc_id, score };
                    if hit_worse(*top, new_hit) {
                        *top = new_hit;
                        sift_down(&mut scratch.heap, 0);
                    }
                }
            }
        }

        win_start = win_end;
    }

    scratch.heap.sort_unstable_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.doc_id.cmp(&b.doc_id))
    });
    out_hits.extend_from_slice(&scratch.heap);
    if PROFILE {
        if let Some(t0) = eval_t0 {
            prof.eval_ns = t0.elapsed().as_nanos() as u64;
        }
    }
    Ok(prof)
}

pub fn search_bm25(
    reader: &LexicalReader<'_>,
    stats: &IndexLexicalStats,
    terms: &[&str],
    term_dfs: &[u64],
    allowed_bitset: Option<&[u64]>,
    k: usize,
    scratch: &mut LexicalScratch,
) -> Result<Vec<Bm25Hit>, FormatError> {
    let mut out = Vec::with_capacity(k);
    search_bm25_into(
        reader,
        stats,
        terms,
        term_dfs,
        allowed_bitset,
        k,
        scratch,
        &mut out,
    )?;
    Ok(out)
}
