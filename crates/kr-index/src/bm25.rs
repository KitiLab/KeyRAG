use kr_format::FormatError;

use crate::lexical::{
    decode_block_u32, prefix_sum_u32, IndexLexicalStats, LexicalReader, SkipEntry, TermMeta,
    BLOCK_SIZE,
};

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
            tf_block_off: 0,
            cur_block_max: 0.0,
            exhausted: true,
        }
    }
}

impl PostingsCursor {
    fn init(
        &mut self,
        reader: &LexicalReader<'_>,
        meta: TermMeta,
        w: f32,
        seg_max_scale: f32,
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
            if e.block_max_tf_norm > max_tf_norm {
                max_tf_norm = e.block_max_tf_norm;
            }
        }
        self.term_max_score = w * max_tf_norm * seg_max_scale;
        if !self.exhausted {
            self.load_block(reader, 0)?;
        }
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

    fn load_block(
        &mut self,
        reader: &LexicalReader<'_>,
        block_idx: u32,
    ) -> Result<(), FormatError> {
        if block_idx >= self.meta.skip_count {
            self.exhausted = true;
            return Ok(());
        }
        let entry = self.skip_entry(reader, block_idx)?;
        let prev_last = if block_idx == 0 {
            0
        } else {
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

        let tw_off = 1 + d_bytes;
        self.cur_block = block_idx;
        self.cur_block_last = entry.last_doc_id;
        self.block_len = m;
        self.pos_in_block = 0;
        self.tfs_decoded = false;
        self.tf_block_off = b_off + tw_off;
        self.cur_block_max = self.w * entry.block_max_tf_norm * self.seg_max_scale;
        self.exhausted = false;
        Ok(())
    }

    fn ensure_tfs_decoded(&mut self, reader: &LexicalReader<'_>) -> Result<(), FormatError> {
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
        let m = self.block_len;
        let t_bytes = (m * usize::from(tw)).div_ceil(8);
        let t_slice = block
            .get(1..1 + t_bytes)
            .ok_or(FormatError::SectionMalformed("truncated tf block"))?;
        decode_block_u32(t_slice, tw, m, &mut self.tfs)?;
        for v in self.tfs.iter_mut().take(m) {
            *v = v.saturating_add(1);
        }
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
    fn cur_tf(&mut self, reader: &LexicalReader<'_>) -> Result<u32, FormatError> {
        self.ensure_tfs_decoded(reader)?;
        Ok(self.tfs.get(self.pos_in_block).copied().unwrap_or(0))
    }

    fn skip_blocks_below(
        &mut self,
        reader: &LexicalReader<'_>,
        start_block: u32,
        non_ess_max: f32,
        thresh: f32,
    ) -> Result<(), FormatError> {
        let mut b = start_block;
        while b < self.meta.skip_count {
            let entry = self.skip_entry(reader, b)?;
            let bmax = self.w * entry.block_max_tf_norm * self.seg_max_scale;
            if bmax + non_ess_max + 1e-5 > thresh {
                return self.load_block(reader, b);
            }
            b += 1;
        }
        self.exhausted = true;
        Ok(())
    }

    #[inline]
    fn advance(&mut self, reader: &LexicalReader<'_>) -> Result<(), FormatError> {
        if self.exhausted {
            return Ok(());
        }
        self.pos_in_block += 1;
        if self.pos_in_block < self.block_len {
            return Ok(());
        }
        if self.cur_block + 1 >= self.meta.skip_count {
            self.exhausted = true;
            return Ok(());
        }
        self.load_block(reader, self.cur_block + 1)
    }

    fn skip_to(&mut self, reader: &LexicalReader<'_>, target: u32) -> Result<(), FormatError> {
        if self.exhausted {
            return Ok(());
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
                if last < target {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            if lo >= self.meta.skip_count {
                self.exhausted = true;
                return Ok(());
            }
            self.load_block(reader, lo)?;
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
    eval_ids: Vec<u32>,
    eval_tfs: Vec<u32>,
    eval_ws: Vec<f32>,
    eval_scores: Vec<f32>,
}

impl LexicalScratch {
    pub fn new(max_terms: usize, max_k: usize, _max_docs: usize) -> Self {
        let cap_terms = max_terms.max(16);
        let cap_k = max_k.max(16);
        Self {
            cursors: vec![PostingsCursor::default(); cap_terms],
            prefix_max: vec![0.0; cap_terms],
            heap: Vec::with_capacity(cap_k),
            eval_ids: vec![0u32; cap_terms],
            eval_tfs: vec![0u32; cap_terms],
            eval_ws: vec![0.0f32; cap_terms],
            eval_scores: vec![0.0f32; cap_terms],
        }
    }

    fn ensure_term_capacity(&mut self, n: usize) {
        if self.cursors.len() < n {
            self.cursors.resize_with(n, PostingsCursor::default);
            self.prefix_max.resize(n, 0.0);
            self.eval_ids.resize(n, 0);
            self.eval_tfs.resize(n, 0);
            self.eval_ws.resize(n, 0.0);
            self.eval_scores.resize(n, 0.0);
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

#[inline]
fn accumulate_term_scores(
    doc_ids: &[u32],
    tfs: &[u32],
    reader: &LexicalReader<'_>,
    ws: &[f32],
    c0: f32,
    c1: f32,
    scores: &mut [f32],
) -> f64 {
    let mut total = 0.0f64;
    for i in 0..doc_ids.len() {
        let (Some(&did), Some(&tf), Some(&w)) = (doc_ids.get(i), tfs.get(i), ws.get(i)) else {
            continue;
        };
        let dl = reader.doc_len(did);
        let tf_f = tf as f32;
        let dl_f = dl as f32;
        let s = w * tf_f / (tf_f + c0 + c1 * dl_f);
        if let Some(slot) = scores.get_mut(i) {
            *slot = s;
        }
        total += f64::from(s);
    }
    total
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
    out_hits.clear();
    if k == 0 || reader.num_chunks() == 0 || terms.is_empty() || stats.avgdl <= 0.0 {
        return Ok(());
    }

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
                        cur.init(reader, meta, w, seg_max_scale)?;
                        n_active += 1;
                    }
                }
            }
        }
    }

    if n_active == 0 {
        return Ok(());
    }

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

    let mut pivot = 0usize;
    loop {
        if scratch.heap.len() >= k {
            let thresh = scratch.heap.first().map_or(0.0, |h| h.score);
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

        // Single pass over essential cursors [pivot..n_active] to find min_doc and its block-max ub
        let non_ess_max = if pivot == 0 {
            0.0
        } else {
            scratch.prefix_max.get(pivot - 1).copied().unwrap_or(0.0)
        };
        let mut min_doc = u32::MAX;
        let mut ess_ub = 0.0f32;
        for c in scratch.cursors.get(pivot..n_active).unwrap_or(&[]) {
            if let Some(d) = c.cur_doc() {
                if d < min_doc {
                    min_doc = d;
                    ess_ub = c.cur_block_max;
                } else if d == min_doc {
                    ess_ub += c.cur_block_max;
                }
            }
        }
        if min_doc == u32::MAX {
            break;
        }
        let doc_id = min_doc;

        if !is_allowed(allowed_bitset, doc_id) {
            for c in scratch.cursors.get_mut(pivot..n_active).unwrap_or(&mut []) {
                if c.cur_doc() == Some(doc_id) {
                    c.advance(reader)?;
                }
            }
            continue;
        }

        let ub = non_ess_max + ess_ub;

        let thresh = if scratch.heap.len() >= k {
            scratch.heap.first().map_or(0.0, |h| h.score)
        } else {
            -1.0
        };

        if scratch.heap.len() >= k && ub + 1e-5 <= thresh {
            if pivot + 1 == n_active {
                if let Some(c) = scratch.cursors.get_mut(pivot) {
                    let next_b = c.cur_block + 1;
                    c.skip_blocks_below(reader, next_b, non_ess_max, thresh)?;
                }
            } else {
                for c in scratch.cursors.get_mut(pivot..n_active).unwrap_or(&mut []) {
                    if c.cur_doc() == Some(doc_id) {
                        c.advance(reader)?;
                    }
                }
            }
            continue;
        }

        // Evaluate essential matching terms first, then check non-essential terms descending
        let mut m_cnt = 0usize;
        for c in scratch.cursors.get_mut(pivot..n_active).unwrap_or(&mut []) {
            if c.cur_doc() == Some(doc_id) {
                if let (Some(id_s), Some(tf_s), Some(w_s)) = (
                    scratch.eval_ids.get_mut(m_cnt),
                    scratch.eval_tfs.get_mut(m_cnt),
                    scratch.eval_ws.get_mut(m_cnt),
                ) {
                    *id_s = doc_id;
                    *tf_s = c.cur_tf(reader)?;
                    *w_s = c.w;
                    m_cnt += 1;
                }
                if pivot + 1 == n_active
                    && scratch.heap.len() >= k
                    && c.pos_in_block + 1 >= c.block_len
                {
                    let next_b = c.cur_block + 1;
                    c.skip_blocks_below(reader, next_b, non_ess_max, thresh)?;
                } else {
                    c.advance(reader)?;
                }
            }
        }

        let mut score_f64 = accumulate_term_scores(
            scratch.eval_ids.get(..m_cnt).unwrap_or(&[]),
            scratch.eval_tfs.get(..m_cnt).unwrap_or(&[]),
            reader,
            scratch.eval_ws.get(..m_cnt).unwrap_or(&[]),
            c0,
            c1,
            scratch.eval_scores.get_mut(..m_cnt).unwrap_or(&mut []),
        );

        let mut ne_ub = (score_f64 as f32) + non_ess_max;
        if !(scratch.heap.len() >= k && ne_ub + 1e-5 <= thresh) {
            let mut ne_cnt = 0usize;
            for i in (0..pivot).rev() {
                let term_max = scratch.cursors.get(i).map_or(0.0, |c| c.term_max_score);
                if let Some(c) = scratch.cursors.get_mut(i) {
                    c.skip_to(reader, doc_id)?;
                    if c.cur_doc() == Some(doc_id) {
                        if let (Some(id_s), Some(tf_s), Some(w_s)) = (
                            scratch.eval_ids.get_mut(ne_cnt),
                            scratch.eval_tfs.get_mut(ne_cnt),
                            scratch.eval_ws.get_mut(ne_cnt),
                        ) {
                            *id_s = doc_id;
                            *tf_s = c.cur_tf(reader)?;
                            *w_s = c.w;
                            ne_cnt += 1;
                        }
                    } else {
                        ne_ub -= term_max;
                        if scratch.heap.len() >= k && ne_ub + 1e-5 <= thresh {
                            break;
                        }
                    }
                }
            }
            if ne_cnt > 0 {
                score_f64 += accumulate_term_scores(
                    scratch.eval_ids.get(..ne_cnt).unwrap_or(&[]),
                    scratch.eval_tfs.get(..ne_cnt).unwrap_or(&[]),
                    reader,
                    scratch.eval_ws.get(..ne_cnt).unwrap_or(&[]),
                    c0,
                    c1,
                    scratch.eval_scores.get_mut(..ne_cnt).unwrap_or(&mut []),
                );
            }
        }
        let score = score_f64 as f32;

        if scratch.heap.len() < k {
            scratch.heap.push(Bm25Hit { doc_id, score });
            let last = scratch.heap.len() - 1;
            sift_up(&mut scratch.heap, last);
        } else if score > thresh {
            if let Some(top) = scratch.heap.first_mut() {
                *top = Bm25Hit { doc_id, score };
            }
            sift_down(&mut scratch.heap, 0);
        }
    }

    scratch.heap.sort_unstable_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.doc_id.cmp(&b.doc_id))
    });
    out_hits.extend_from_slice(&scratch.heap);
    Ok(())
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
