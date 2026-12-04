use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

use kr_format::{FormatError, Segment};

pub const SEC_VEC_I8: u32 = 8;
pub const SEC_VEC_BIN: u32 = 9;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DenseHit {
    pub doc_id: u32,
    pub score: f32,
}

#[inline]
fn hit_cmp_desc(a: &DenseHit, b: &DenseHit) -> Ordering {
    b.score
        .total_cmp(&a.score)
        .then_with(|| a.doc_id.cmp(&b.doc_id))
}

#[derive(Debug, Clone, Copy)]
struct MinCand {
    doc_id: u32,
    score: f32,
}

impl PartialEq for MinCand {
    fn eq(&self, other: &Self) -> bool {
        self.doc_id == other.doc_id && self.score == other.score
    }
}
impl Eq for MinCand {}
impl PartialOrd for MinCand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MinCand {
    // BinaryHeap is max-heap; reverse order so smallest score (or largest id on tie) pops first.
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.doc_id.cmp(&other.doc_id))
    }
}

#[derive(Debug, Clone, Copy)]
struct MaxCand {
    doc_id: u32,
    score: f32,
}
impl PartialEq for MaxCand {
    fn eq(&self, other: &Self) -> bool {
        self.doc_id == other.doc_id && self.score == other.score
    }
}
impl Eq for MaxCand {}
impl PartialOrd for MaxCand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MaxCand {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.doc_id.cmp(&self.doc_id))
    }
}

struct Xr64(u64);
impl Xr64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn next_f64(&mut self) -> f64 {
        let v = (self.next() >> 11) as f64 / ((1u64 << 53) as f64);
        v.max(1e-12)
    }
    fn range(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next() as usize) % n
        }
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
pub fn quantize_query_i8(query_f32: &[f32], padded_dim: usize, out_i8: &mut [i8]) -> f32 {
    #[cfg(not(miri))]
    {
        kr_kernels::quantize_i8(query_f32, padded_dim, out_i8).unwrap_or(1.0)
    }
    #[cfg(miri)]
    {
        let mut max_abs = 0.0f32;
        for &v in query_f32 {
            let a = v.abs();
            if a.is_finite() && a > max_abs {
                max_abs = a;
            }
        }
        if max_abs == 0.0 {
            out_i8.fill(0);
            return 1.0;
        }
        let scale = max_abs / 127.0;
        for (i, dst) in out_i8.iter_mut().take(padded_dim).enumerate() {
            let x = query_f32.get(i).copied().unwrap_or(0.0);
            let q = (x / scale).round().clamp(-127.0, 127.0) as i8;
            *dst = q;
        }
        scale
    }
}

#[inline]
pub fn sign_bits_query(query_f32: &[f32], row_stride: usize, out_bits: &mut [u8]) {
    #[cfg(not(miri))]
    {
        let _ = kr_kernels::sign_bits(query_f32, row_stride, out_bits);
    }
    #[cfg(miri)]
    {
        out_bits.fill(0);
        for (i, &x) in query_f32.iter().enumerate() {
            if x > 0.0 {
                if let Some(b) = out_bits.get_mut(i >> 3) {
                    *b |= 1u8 << (i & 7);
                }
            }
        }
    }
}

#[inline]
fn score_rows_slice(
    q_i8: &[i8],
    qscale: f32,
    rows_i8: &[i8],
    scales: &[f32],
    padded_dim: usize,
    row_ids: &[u32],
    out_scores: &mut [f32],
) {
    #[cfg(not(miri))]
    {
        let _ = kr_kernels::i8_score_rows(
            q_i8, qscale, rows_i8, scales, padded_dim, row_ids, out_scores,
        );
    }
    #[cfg(miri)]
    {
        for (i, &rid) in row_ids.iter().enumerate() {
            let r = rid as usize;
            let start = r * padded_dim;
            let row = rows_i8.get(start..start + padded_dim).unwrap_or(&[]);
            let mut dot = 0i32;
            for (&a, &b) in q_i8.iter().zip(row.iter()) {
                dot += i32::from(a) * i32::from(b);
            }
            let rs = scales.get(r).copied().unwrap_or(0.0);
            if let Some(dst) = out_scores.get_mut(i) {
                *dst = (dot as f32) * (qscale * rs);
            }
        }
    }
}

#[inline]
fn f32_dot_slice(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(not(miri))]
    {
        kr_kernels::f32_dot(a, b).unwrap_or(0.0)
    }
    #[cfg(miri)]
    {
        let mut s = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            s += x * y;
        }
        s
    }
}

pub struct DenseView<'a> {
    pub dim: usize,
    pub padded_dim: usize,
    pub n_rows: usize,
    pub scales: Cow<'a, [f32]>,
    pub rows_i8: &'a [i8],
    pub bin_stride: usize,
    pub bin_rows: &'a [u8],
}

impl<'a> DenseView<'a> {
    pub fn from_segment(seg: &'a Segment) -> Result<Self, FormatError> {
        Self::from_segment_inner(seg, None)
    }

    pub fn from_segment_with_scales(
        seg: &'a Segment,
        scales: &'a [f32],
    ) -> Result<Self, FormatError> {
        Self::from_segment_inner(seg, Some(scales))
    }

    fn from_segment_inner(
        seg: &'a Segment,
        pre_scales: Option<&'a [f32]>,
    ) -> Result<Self, FormatError> {
        if seg.num_chunks() == 0 && seg.raw_section(SEC_VEC_I8).is_none() {
            let dim = seg.seg_meta()?.map_or(64, |m| m.dimension.max(1) as usize);
            let padded_dim = dim.div_ceil(64) * 64;
            let bin_stride = (padded_dim / 8).div_ceil(16) * 16;
            return Ok(Self {
                dim,
                padded_dim,
                n_rows: 0,
                scales: Cow::Borrowed(&[]),
                rows_i8: &[],
                bin_stride,
                bin_rows: &[],
            });
        }
        let hdr = seg
            .vec_i8_header()?
            .ok_or(FormatError::MissingSection(SEC_VEC_I8))?;
        let sec8 = seg
            .raw_section(SEC_VEC_I8)
            .ok_or(FormatError::MissingSection(SEC_VEC_I8))?;
        let sec9 = seg
            .raw_section(SEC_VEC_BIN)
            .ok_or(FormatError::MissingSection(SEC_VEC_BIN))?;

        let n_rows = usize::try_from(hdr.rows)
            .map_err(|_| FormatError::SectionMalformed("rows overflow"))?;
        let dim = hdr.dim as usize;
        let padded_dim = hdr.padded_dim as usize;
        let scales_bytes = n_rows
            .checked_mul(4)
            .ok_or(FormatError::SectionMalformed("scales overflow"))?;
        let scales_start = 64usize;
        let scales_end = scales_start
            .checked_add(scales_bytes)
            .ok_or(FormatError::SectionMalformed("scales end overflow"))?;

        let scales = match pre_scales {
            Some(s) => Cow::Borrowed(
                s.get(..n_rows)
                    .ok_or(FormatError::SectionMalformed("pre_scales too short"))?,
            ),
            None => {
                let scales_slice = sec8
                    .bytes
                    .get(scales_start..scales_end)
                    .ok_or(FormatError::SectionMalformed("VEC_I8 scales truncated"))?;
                let mut v = Vec::with_capacity(n_rows);
                for &arr in scales_slice.as_chunks::<4>().0 {
                    v.push(f32::from_le_bytes(arr));
                }
                Cow::Owned(v)
            }
        };

        let vecs_bytes = n_rows
            .checked_mul(padded_dim)
            .ok_or(FormatError::SectionMalformed("VEC_I8 rows overflow"))?;
        let vecs_end = scales_end
            .checked_add(vecs_bytes)
            .ok_or(FormatError::SectionMalformed("VEC_I8 end overflow"))?;
        let rows_u8 = sec8
            .bytes
            .get(scales_end..vecs_end)
            .ok_or(FormatError::SectionMalformed("VEC_I8 rows truncated"))?;
        let rows_i8 = kr_kernels::cast_u8_to_i8(rows_u8);

        let bin_stride = usize::try_from(sec9.aux)
            .map_err(|_| FormatError::SectionMalformed("bin_stride overflow"))?;
        let bin_bytes = n_rows
            .checked_mul(bin_stride)
            .ok_or(FormatError::SectionMalformed("VEC_BIN overflow"))?;
        let bin_rows = sec9
            .bytes
            .get(..bin_bytes)
            .ok_or(FormatError::SectionMalformed("VEC_BIN truncated"))?;

        Ok(Self {
            dim,
            padded_dim,
            n_rows,
            scales,
            rows_i8,
            bin_stride,
            bin_rows,
        })
    }

    pub fn dequantize_row(&self, row: usize, out: &mut [f32]) {
        let scale = self.scales.get(row).copied().unwrap_or(0.0);
        let start = row * self.padded_dim;
        if let Some(src) = self.rows_i8.get(start..start + self.dim) {
            for (d, &q) in out.iter_mut().take(self.dim).zip(src.iter()) {
                *d = (q as f32) * scale;
            }
        }
        if let Some(tail) = out.get_mut(self.dim..self.padded_dim) {
            tail.fill(0.0);
        }
    }
}

pub struct DenseScratch {
    pub q_i8: Vec<i8>,
    pub q_bits: Vec<u8>,
    pub out_ids: Vec<u32>,
    pub out_scores: Vec<f32>,
    pub cand_ids: Vec<u32>,
    pub cand_dists: Vec<u32>,
    pub cand_scores: Vec<f32>,
    pub centroid_scores: Vec<(u32, f32)>,
    visited_gen: Vec<u32>,
    gen_counter: u32,
    cand_heap: BinaryHeap<MaxCand>,
    res_heap: BinaryHeap<MinCand>,
    batch_ids: Vec<u32>,
    batch_scores: Vec<f32>,
}

impl DenseScratch {
    pub fn new(padded_dim: usize, bin_stride: usize, max_cands: usize, n_rows: usize) -> Self {
        let cap = max_cands.max(128);
        Self {
            q_i8: vec![0i8; padded_dim],
            q_bits: vec![0u8; bin_stride],
            out_ids: vec![0u32; cap],
            out_scores: vec![0.0f32; cap],
            cand_ids: vec![0u32; cap],
            cand_dists: vec![0u32; cap],
            cand_scores: vec![0.0f32; cap],
            centroid_scores: Vec::with_capacity(4096),
            visited_gen: vec![0u32; n_rows],
            gen_counter: 0,
            cand_heap: BinaryHeap::with_capacity(512),
            res_heap: BinaryHeap::with_capacity(512),
            batch_ids: Vec::with_capacity(64),
            batch_scores: vec![0.0f32; 64],
        }
    }

    fn ensure_cands(&mut self, cap: usize) {
        if self.cand_ids.len() < cap {
            self.cand_ids.resize(cap, 0);
            self.cand_dists.resize(cap, 0);
            self.cand_scores.resize(cap, 0.0);
        }
        if self.out_ids.len() < cap {
            self.out_ids.resize(cap, 0);
            self.out_scores.resize(cap, 0.0);
        }
    }

    fn reset_visited(&mut self, n_rows: usize) -> u32 {
        if self.visited_gen.len() < n_rows {
            self.visited_gen.resize(n_rows, 0);
        }
        self.gen_counter = self.gen_counter.wrapping_add(1);
        if self.gen_counter == 0 {
            self.visited_gen.fill(0);
            self.gen_counter = 1;
        }
        self.gen_counter
    }
}

/// Candidate A: Exact int8 flat scan (`kr_i8_score_topk`) into `out_hits` with zero allocation.
pub fn search_exact_into(
    dense: &DenseView<'_>,
    q_i8: &[i8],
    qscale: f32,
    allowed_bitset: Option<&[u64]>,
    k: usize,
    scratch: &mut DenseScratch,
    out_hits: &mut Vec<DenseHit>,
) {
    out_hits.clear();
    if k == 0 || dense.n_rows == 0 {
        return;
    }
    scratch.ensure_cands(k);
    let cnt = {
        #[cfg(not(miri))]
        {
            kr_kernels::i8_score_topk(
                q_i8,
                qscale,
                dense.rows_i8,
                &dense.scales,
                dense.n_rows,
                dense.padded_dim,
                allowed_bitset,
                k,
                &mut scratch.out_ids,
                &mut scratch.out_scores,
            )
            .unwrap_or(0)
        }
        #[cfg(miri)]
        {
            let mut heap: BinaryHeap<MinCand> = BinaryHeap::with_capacity(k);
            for r in 0..dense.n_rows {
                if !is_allowed(allowed_bitset, r as u32) {
                    continue;
                }
                let start = r * dense.padded_dim;
                let row = dense
                    .rows_i8
                    .get(start..start + dense.padded_dim)
                    .unwrap_or(&[]);
                let mut dot = 0i32;
                for (&a, &b) in q_i8.iter().zip(row.iter()) {
                    dot += i32::from(a) * i32::from(b);
                }
                let rs = dense.scales.get(r).copied().unwrap_or(0.0);
                let score = (dot as f32) * (qscale * rs);
                if heap.len() < k {
                    heap.push(MinCand {
                        doc_id: r as u32,
                        score,
                    });
                } else if let Some(&top) = heap.peek() {
                    if score > top.score {
                        heap.pop();
                        heap.push(MinCand {
                            doc_id: r as u32,
                            score,
                        });
                    }
                }
            }
            for c in heap {
                out_hits.push(DenseHit {
                    doc_id: c.doc_id,
                    score: c.score,
                });
            }
            out_hits.sort_by(hit_cmp_desc);
            return;
        }
    };
    for i in 0..cnt {
        if let (Some(&doc_id), Some(&score)) = (scratch.out_ids.get(i), scratch.out_scores.get(i)) {
            out_hits.push(DenseHit { doc_id, score });
        }
    }
}

pub fn search_exact(
    dense: &DenseView<'_>,
    q_i8: &[i8],
    qscale: f32,
    allowed_bitset: Option<&[u64]>,
    k: usize,
    scratch: &mut DenseScratch,
) -> Vec<DenseHit> {
    let mut hits = Vec::with_capacity(k);
    search_exact_into(dense, q_i8, qscale, allowed_bitset, k, scratch, &mut hits);
    hits
}

/// Candidate B: Binary prefilter (`hamming_scan_topk`) + exact int8 rescore (`i8_score_rows`).
#[allow(clippy::too_many_arguments)]
pub fn search_prefilter(
    dense: &DenseView<'_>,
    q_bits: &[u8],
    q_i8: &[i8],
    qscale: f32,
    oversample: usize,
    allowed_bitset: Option<&[u64]>,
    k: usize,
    scratch: &mut DenseScratch,
) -> Vec<DenseHit> {
    if k == 0 || dense.n_rows == 0 || oversample == 0 {
        return Vec::new();
    }
    let m = k.saturating_mul(oversample).min(dense.n_rows);
    scratch.ensure_cands(m);

    let c_cnt = {
        #[cfg(not(miri))]
        {
            kr_kernels::hamming_scan_topk(
                q_bits,
                dense.bin_rows,
                dense.n_rows,
                dense.bin_stride,
                allowed_bitset,
                m,
                &mut scratch.cand_ids,
                &mut scratch.cand_dists,
            )
            .unwrap_or(0)
        }
        #[cfg(miri)]
        {
            let mut v = Vec::new();
            for r in 0..dense.n_rows {
                if !is_allowed(allowed_bitset, r as u32) {
                    continue;
                }
                let start = r * dense.bin_stride;
                let row = dense
                    .bin_rows
                    .get(start..start + dense.bin_stride)
                    .unwrap_or(&[]);
                let mut dist = 0u32;
                for (&a, &b) in q_bits.iter().zip(row.iter()) {
                    dist += (a ^ b).count_ones();
                }
                v.push((dist, r as u32));
            }
            v.sort_unstable();
            v.truncate(m);
            for (i, &(_, id)) in v.iter().enumerate() {
                if let Some(s) = scratch.cand_ids.get_mut(i) {
                    *s = id;
                }
            }
            v.len()
        }
    };

    if c_cnt == 0 {
        return Vec::new();
    }

    let cids = scratch.cand_ids.get(..c_cnt).unwrap_or(&[]);
    let cscores = scratch.cand_scores.get_mut(..c_cnt).unwrap_or(&mut []);
    score_rows_slice(
        q_i8,
        qscale,
        dense.rows_i8,
        &dense.scales,
        dense.padded_dim,
        cids,
        cscores,
    );

    let mut heap: BinaryHeap<MinCand> = BinaryHeap::with_capacity(k.min(c_cnt));
    for i in 0..c_cnt {
        let (Some(&doc_id), Some(&score)) = (scratch.cand_ids.get(i), scratch.cand_scores.get(i))
        else {
            continue;
        };
        if heap.len() < k {
            heap.push(MinCand { doc_id, score });
        } else if let Some(&top) = heap.peek() {
            if score > top.score || (score == top.score && doc_id < top.doc_id) {
                heap.pop();
                heap.push(MinCand { doc_id, score });
            }
        }
    }
    let mut hits: Vec<DenseHit> = heap
        .into_iter()
        .map(|c| DenseHit {
            doc_id: c.doc_id,
            score: c.score,
        })
        .collect();
    hits.sort_by(hit_cmp_desc);
    hits
}

/// Candidate C: IVF (spherical k-means centroids + C1 gather or C2 contiguous lists).
pub struct IvfIndex {
    pub nlist: usize,
    pub padded_dim: usize,
    pub centroids: Vec<f32>,
    pub list_offsets: Vec<u32>,
    pub list_ids: Vec<u32>,
    pub contiguous: bool,
    pub packed_rows: Vec<i8>,
    pub packed_scales: Vec<f32>,
}

impl IvfIndex {
    pub fn build(
        dense: &DenseView<'_>,
        nlist_req: usize,
        max_iters: usize,
        seed: u64,
        contiguous: bool,
    ) -> Self {
        let n = dense.n_rows;
        let pdim = dense.padded_dim;
        if n == 0 {
            return Self {
                nlist: 0,
                padded_dim: pdim,
                centroids: Vec::new(),
                list_offsets: vec![0],
                list_ids: Vec::new(),
                contiguous,
                packed_rows: Vec::new(),
                packed_scales: Vec::new(),
            };
        }
        let nlist = nlist_req.max(1).min(n);
        let mut rng = Xr64(seed ^ 0x9E37_79B9_7F4A_7C15);

        // Deterministic reservoir/Fisher-Yates partial shuffle for initial centroids
        let mut chosen = Vec::with_capacity(nlist);
        let mut pool: Vec<u32> = (0..n as u32).collect();
        for i in 0..nlist {
            let j = i + rng.range(n - i);
            pool.swap(i, j);
            if let Some(&id) = pool.get(i) {
                chosen.push(id as usize);
            }
        }

        let mut centroids = vec![0.0f32; nlist * pdim];
        for (c, &row) in chosen.iter().enumerate() {
            if let Some(dst) = centroids.get_mut(c * pdim..(c + 1) * pdim) {
                dense.dequantize_row(row, dst);
                normalize_l2(dst);
            }
        }

        let mut assign = vec![0usize; n];
        let mut tmp_vec = vec![0.0f32; pdim];
        let mut new_centroids = vec![0.0f32; nlist * pdim];
        let mut counts = vec![0u32; nlist];

        for _iter in 0..max_iters {
            new_centroids.fill(0.0);
            counts.fill(0);
            let mut changed = 0usize;

            for (r, a_slot) in assign.iter_mut().enumerate() {
                dense.dequantize_row(r, &mut tmp_vec);
                let mut best_c = 0usize;
                let mut best_s = f32::NEG_INFINITY;
                for c in 0..nlist {
                    let cen = centroids.get(c * pdim..(c + 1) * pdim).unwrap_or(&[]);
                    let s = f32_dot_slice(&tmp_vec, cen);
                    if s > best_s {
                        best_s = s;
                        best_c = c;
                    }
                }
                if *a_slot != best_c {
                    *a_slot = best_c;
                    changed += 1;
                }
                if let Some(cnt) = counts.get_mut(best_c) {
                    *cnt += 1;
                }
                if let Some(acc) = new_centroids.get_mut(best_c * pdim..(best_c + 1) * pdim) {
                    for (dst, &x) in acc.iter_mut().zip(tmp_vec.iter()) {
                        *dst += x;
                    }
                }
            }

            for c in 0..nlist {
                let cnt = counts.get(c).copied().unwrap_or(0);
                if cnt > 0 {
                    if let Some(dst) = new_centroids.get_mut(c * pdim..(c + 1) * pdim) {
                        normalize_l2(dst);
                    }
                } else {
                    // Empty cluster: reseed deterministically
                    let rr = rng.range(n);
                    if let Some(dst) = new_centroids.get_mut(c * pdim..(c + 1) * pdim) {
                        dense.dequantize_row(rr, dst);
                        normalize_l2(dst);
                    }
                }
            }
            centroids.copy_from_slice(&new_centroids);
            if changed == 0 {
                break;
            }
        }

        // Build CSR lists
        let mut list_counts = vec![0u32; nlist];
        for &c in &assign {
            if let Some(cnt) = list_counts.get_mut(c) {
                *cnt += 1;
            }
        }
        let mut list_offsets = Vec::with_capacity(nlist + 1);
        list_offsets.push(0u32);
        let mut acc = 0u32;
        for &cnt in &list_counts {
            acc += cnt;
            list_offsets.push(acc);
        }

        let mut list_ids = vec![0u32; n];
        let mut cursors = list_offsets.clone();
        for (r, &c) in assign.iter().enumerate() {
            if let Some(pos) = cursors.get_mut(c) {
                if let Some(dst) = list_ids.get_mut(*pos as usize) {
                    *dst = r as u32;
                }
                *pos += 1;
            }
        }

        let (packed_rows, packed_scales) = if contiguous {
            let mut pr = Vec::with_capacity(n * pdim);
            let mut ps = Vec::with_capacity(n);
            for &id in &list_ids {
                let r = id as usize;
                let s = dense.scales.get(r).copied().unwrap_or(0.0);
                ps.push(s);
                if let Some(row) = dense.rows_i8.get(r * pdim..(r + 1) * pdim) {
                    pr.extend_from_slice(row);
                }
            }
            (pr, ps)
        } else {
            (Vec::new(), Vec::new())
        };

        Self {
            nlist,
            padded_dim: pdim,
            centroids,
            list_offsets,
            list_ids,
            contiguous,
            packed_rows,
            packed_scales,
        }
    }

    pub fn extra_bytes(&self) -> usize {
        self.centroids.len() * 4
            + self.list_offsets.len() * 4
            + self.list_ids.len() * 4
            + self.packed_rows.len()
            + self.packed_scales.len() * 4
    }

    #[allow(clippy::too_many_arguments)]
    pub fn search(
        &self,
        dense: &DenseView<'_>,
        q_f32: &[f32],
        q_i8: &[i8],
        qscale: f32,
        nprobe: usize,
        allowed_bitset: Option<&[u64]>,
        k: usize,
        scratch: &mut DenseScratch,
    ) -> Vec<DenseHit> {
        if k == 0 || self.nlist == 0 || nprobe == 0 {
            return Vec::new();
        }
        scratch.centroid_scores.clear();
        for c in 0..self.nlist {
            let cen = self
                .centroids
                .get(c * self.padded_dim..(c + 1) * self.padded_dim)
                .unwrap_or(&[]);
            let s = f32_dot_slice(q_f32, cen);
            scratch.centroid_scores.push((c as u32, s));
        }
        let np = nprobe.min(self.nlist);
        scratch
            .centroid_scores
            .select_nth_unstable_by(np - 1, |a, b| {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            });

        let mut heap: BinaryHeap<MinCand> = BinaryHeap::with_capacity(k);

        if self.contiguous {
            for i in 0..np {
                let c = scratch.centroid_scores.get(i).map_or(0, |x| x.0 as usize);
                let start = self.list_offsets.get(c).copied().unwrap_or(0) as usize;
                let end = self.list_offsets.get(c + 1).copied().unwrap_or(0) as usize;
                let len = end.saturating_sub(start);
                if len == 0 {
                    continue;
                }
                scratch.ensure_cands(len);
                let rows_slice = self
                    .packed_rows
                    .get(start * self.padded_dim..end * self.padded_dim)
                    .unwrap_or(&[]);
                let scales_slice = self.packed_scales.get(start..end).unwrap_or(&[]);
                // Score contiguous list with i8_score_topk? Or compute dots + filter allowed!
                // Using batch i8_score_topk when allowed_bitset is None is super fast, else gather-filter:
                if allowed_bitset.is_none() {
                    let kk = k.min(len);
                    #[cfg(not(miri))]
                    let got = kr_kernels::i8_score_topk(
                        q_i8,
                        qscale,
                        rows_slice,
                        scales_slice,
                        len,
                        self.padded_dim,
                        None,
                        kk,
                        &mut scratch.out_ids,
                        &mut scratch.out_scores,
                    )
                    .unwrap_or(0);
                    #[cfg(miri)]
                    let got = {
                        let _ = (rows_slice, scales_slice, kk);
                        0usize
                    };
                    for j in 0..got {
                        let local = scratch.out_ids.get(j).copied().unwrap_or(0) as usize;
                        let score = scratch.out_scores.get(j).copied().unwrap_or(0.0);
                        let doc_id = self.list_ids.get(start + local).copied().unwrap_or(0);
                        push_min_heap(&mut heap, k, doc_id, score);
                    }
                    if cfg!(miri) {
                        for j in 0..len {
                            let doc_id = self.list_ids.get(start + j).copied().unwrap_or(0);
                            let mut dot = 0i32;
                            if let Some(row) =
                                rows_slice.get(j * self.padded_dim..(j + 1) * self.padded_dim)
                            {
                                for (&a, &b) in q_i8.iter().zip(row.iter()) {
                                    dot += i32::from(a) * i32::from(b);
                                }
                            }
                            let sc = (dot as f32)
                                * (qscale * scales_slice.get(j).copied().unwrap_or(0.0));
                            push_min_heap(&mut heap, k, doc_id, sc);
                        }
                    }
                } else {
                    for (j, &doc_id) in self
                        .list_ids
                        .get(start..end)
                        .unwrap_or(&[])
                        .iter()
                        .enumerate()
                    {
                        if !is_allowed(allowed_bitset, doc_id) {
                            continue;
                        }
                        let mut dot = 0i32;
                        if let Some(row) =
                            rows_slice.get(j * self.padded_dim..(j + 1) * self.padded_dim)
                        {
                            for (&a, &b) in q_i8.iter().zip(row.iter()) {
                                dot += i32::from(a) * i32::from(b);
                            }
                        }
                        let sc =
                            (dot as f32) * (qscale * scales_slice.get(j).copied().unwrap_or(0.0));
                        push_min_heap(&mut heap, k, doc_id, sc);
                    }
                }
            }
        } else {
            // C1: gather allowed ids across probed lists, then i8_score_rows
            let mut total_cands = 0usize;
            for i in 0..np {
                let c = scratch.centroid_scores.get(i).map_or(0, |x| x.0 as usize);
                let start = self.list_offsets.get(c).copied().unwrap_or(0) as usize;
                let end = self.list_offsets.get(c + 1).copied().unwrap_or(0) as usize;
                let list = self.list_ids.get(start..end).unwrap_or(&[]);
                scratch.ensure_cands(total_cands + list.len());
                for &doc_id in list {
                    if is_allowed(allowed_bitset, doc_id) {
                        if let Some(slot) = scratch.cand_ids.get_mut(total_cands) {
                            *slot = doc_id;
                            total_cands += 1;
                        }
                    }
                }
            }
            if total_cands > 0 {
                let cids = scratch.cand_ids.get(..total_cands).unwrap_or(&[]);
                let cscores = scratch
                    .cand_scores
                    .get_mut(..total_cands)
                    .unwrap_or(&mut []);
                score_rows_slice(
                    q_i8,
                    qscale,
                    dense.rows_i8,
                    &dense.scales,
                    dense.padded_dim,
                    cids,
                    cscores,
                );
                for i in 0..total_cands {
                    if let (Some(&doc_id), Some(&score)) =
                        (scratch.cand_ids.get(i), scratch.cand_scores.get(i))
                    {
                        push_min_heap(&mut heap, k, doc_id, score);
                    }
                }
            }
        }

        let mut hits: Vec<DenseHit> = heap
            .into_iter()
            .map(|c| DenseHit {
                doc_id: c.doc_id,
                score: c.score,
            })
            .collect();
        hits.sort_by(hit_cmp_desc);
        hits
    }
}

#[inline]
fn push_min_heap(heap: &mut BinaryHeap<MinCand>, k: usize, doc_id: u32, score: f32) {
    if heap.len() < k {
        heap.push(MinCand { doc_id, score });
    } else if let Some(&top) = heap.peek() {
        if score > top.score || (score == top.score && doc_id < top.doc_id) {
            heap.pop();
            heap.push(MinCand { doc_id, score });
        }
    }
}

fn normalize_l2(v: &mut [f32]) {
    let mut norm2 = 0.0f32;
    for &x in v.iter() {
        norm2 += x * x;
    }
    if norm2 > 0.0 {
        let inv = 1.0 / norm2.sqrt();
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

/// Candidate D: Deterministic HNSW-style graph over int8 vectors using `i8_score_rows` (with prefetch).
pub struct HnswIndex {
    pub m: usize,
    pub m0: usize,
    pub ef_construction: usize,
    pub entry_point: Option<u32>,
    pub max_level: usize,
    pub node_levels: Vec<u8>,
    /// Per level `l`: `offsets[l]` of len `n + 1`, `neighbors[l]` flat neighbor ids.
    pub level_offsets: Vec<Vec<u32>>,
    pub level_neighbors: Vec<Vec<u32>>,
}

impl HnswIndex {
    pub fn build(dense: &DenseView<'_>, m: usize, ef_construction: usize, seed: u64) -> Self {
        let n = dense.n_rows;
        let m = m.max(4);
        let m0 = m * 2;
        if n == 0 {
            return Self {
                m,
                m0,
                ef_construction,
                entry_point: None,
                max_level: 0,
                node_levels: Vec::new(),
                level_offsets: Vec::new(),
                level_neighbors: Vec::new(),
            };
        }

        let mut rng = Xr64(seed ^ 0xA5A5_5A5A_1234_5678);
        let ml = 1.0 / (m as f64).ln();
        let mut node_levels = Vec::with_capacity(n);
        let mut max_lvl = 0usize;
        for _ in 0..n {
            let lvl = ((-rng.next_f64().ln()) * ml).floor() as usize;
            let lvl = lvl.min(16);
            if lvl > max_lvl {
                max_lvl = lvl;
            }
            node_levels.push(lvl as u8);
        }

        // Dynamic adjacency during build, flattened at end
        let mut adj: Vec<Vec<Vec<u32>>> = (0..=max_lvl)
            .map(|l| {
                let cap = if l == 0 { m0 } else { m };
                vec![Vec::with_capacity(cap); n]
            })
            .collect();

        let mut entry = 0u32;
        let mut cur_max_lvl = usize::from(node_levels.first().copied().unwrap_or(0));
        let mut scratch = DenseScratch::new(dense.padded_dim, dense.bin_stride, ef_construction, n);

        for id in 1..n {
            let lvl = usize::from(node_levels.get(id).copied().unwrap_or(0));
            let q_start = id * dense.padded_dim;
            let q_i8 = dense
                .rows_i8
                .get(q_start..q_start + dense.padded_dim)
                .unwrap_or(&[]);
            let qscale = dense.scales.get(id).copied().unwrap_or(1.0);

            let mut curr = entry;
            let mut curr_score = score_one(dense, q_i8, qscale, curr);

            // Greedy descent from cur_max_lvl down to lvl + 1
            for l in (lvl + 1..=cur_max_lvl).rev() {
                loop {
                    let mut improved = false;
                    let nbrs = adj
                        .get(l)
                        .and_then(|v| v.get(curr as usize))
                        .map(Vec::as_slice)
                        .unwrap_or(&[]);
                    if !nbrs.is_empty() {
                        scratch.batch_ids.clear();
                        scratch.batch_ids.extend_from_slice(nbrs);
                        if scratch.batch_scores.len() < nbrs.len() {
                            scratch.batch_scores.resize(nbrs.len(), 0.0);
                        }
                        score_rows_slice(
                            q_i8,
                            qscale,
                            dense.rows_i8,
                            &dense.scales,
                            dense.padded_dim,
                            &scratch.batch_ids,
                            &mut scratch.batch_scores,
                        );
                        for (ni, &nb) in nbrs.iter().enumerate() {
                            let s = scratch
                                .batch_scores
                                .get(ni)
                                .copied()
                                .unwrap_or(f32::NEG_INFINITY);
                            if s > curr_score || (s == curr_score && nb < curr) {
                                curr_score = s;
                                curr = nb;
                                improved = true;
                            }
                        }
                    }
                    if !improved {
                        break;
                    }
                }
            }

            let top_l = lvl.min(cur_max_lvl);
            for l in (0..=top_l).rev() {
                let ef = ef_construction.max(if l == 0 { m0 } else { m });
                let cands = search_layer_adj(
                    dense,
                    adj.get(l).map(Vec::as_slice).unwrap_or(&[]),
                    q_i8,
                    qscale,
                    curr,
                    ef,
                    &mut scratch,
                );
                let max_deg = if l == 0 { m0 } else { m };
                let selected = select_neighbors_heuristic(dense, id as u32, &cands, max_deg);
                if let Some(list) = adj.get_mut(l).and_then(|v| v.get_mut(id)) {
                    *list = selected.clone();
                }
                for &nb in &selected {
                    let need_prune = {
                        if let Some(nlist) = adj.get_mut(l).and_then(|v| v.get_mut(nb as usize)) {
                            nlist.push(id as u32);
                            nlist.len() > max_deg
                        } else {
                            false
                        }
                    };
                    if need_prune {
                        let nb_start = (nb as usize) * dense.padded_dim;
                        let nb_q = dense
                            .rows_i8
                            .get(nb_start..nb_start + dense.padded_dim)
                            .unwrap_or(&[]);
                        let nb_qs = dense.scales.get(nb as usize).copied().unwrap_or(1.0);
                        let nlist_copy = adj
                            .get(l)
                            .and_then(|v| v.get(nb as usize))
                            .cloned()
                            .unwrap_or_default();
                        let mut scores = vec![0.0f32; nlist_copy.len()];
                        score_rows_slice(
                            nb_q,
                            nb_qs,
                            dense.rows_i8,
                            &dense.scales,
                            dense.padded_dim,
                            &nlist_copy,
                            &mut scores,
                        );
                        let mut paired: Vec<DenseHit> = nlist_copy
                            .into_iter()
                            .zip(scores)
                            .map(|(doc_id, score)| DenseHit { doc_id, score })
                            .collect();
                        paired.sort_by(hit_cmp_desc);
                        let kept = select_neighbors_heuristic(dense, nb, &paired, max_deg);
                        if let Some(nlist) = adj.get_mut(l).and_then(|v| v.get_mut(nb as usize)) {
                            *nlist = kept;
                        }
                    }
                }
                if let Some(best) = cands.first() {
                    curr = best.doc_id;
                }
            }

            if lvl > cur_max_lvl {
                cur_max_lvl = lvl;
                entry = id as u32;
            }
        }

        // Flatten adjacency lists
        let mut level_offsets = Vec::with_capacity(max_lvl + 1);
        let mut level_neighbors = Vec::with_capacity(max_lvl + 1);
        for level_adj in adj {
            let mut offs = Vec::with_capacity(n + 1);
            let mut flat = Vec::new();
            offs.push(0u32);
            for nbrs in level_adj {
                flat.extend_from_slice(&nbrs);
                offs.push(flat.len() as u32);
            }
            level_offsets.push(offs);
            level_neighbors.push(flat);
        }

        Self {
            m,
            m0,
            ef_construction,
            entry_point: Some(entry),
            max_level: cur_max_lvl,
            node_levels,
            level_offsets,
            level_neighbors,
        }
    }

    pub fn write_into_segment_builder(
        &self,
        sb: &mut kr_format::SegmentBuilder,
    ) -> Result<(), FormatError> {
        let n = self.node_levels.len() as u64;
        sb.add_raw_section(kr_format::SEC_HNSW, 0, n, self.m as u64, self.to_bytes());
        Ok(())
    }

    pub fn from_segment(seg: &Segment) -> Result<Option<Self>, FormatError> {
        let Some(sec) = seg.raw_section(kr_format::SEC_HNSW) else {
            return Ok(None);
        };
        Self::from_bytes(sec.bytes).map(Some)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let n = self.node_levels.len();
        let levels = if self.entry_point.is_none() {
            0
        } else {
            self.level_offsets.len()
        };
        let mut out = Vec::with_capacity(24 + n + levels * ((n + 1) * 4 + 4));
        out.extend_from_slice(&(self.m as u32).to_le_bytes());
        out.extend_from_slice(&(self.m0 as u32).to_le_bytes());
        out.extend_from_slice(&(self.ef_construction as u32).to_le_bytes());
        out.extend_from_slice(&(self.max_level as u32).to_le_bytes());
        out.extend_from_slice(&(n as u32).to_le_bytes());
        let ep1 = self.entry_point.map_or(0u32, |id| id.saturating_add(1));
        out.extend_from_slice(&ep1.to_le_bytes());
        out.extend_from_slice(&self.node_levels);
        if levels > 0 {
            for (offs, nbrs) in self.level_offsets.iter().zip(self.level_neighbors.iter()) {
                for &o in offs {
                    out.extend_from_slice(&o.to_le_bytes());
                }
                out.extend_from_slice(&(nbrs.len() as u32).to_le_bytes());
                for &nb in nbrs {
                    out.extend_from_slice(&nb.to_le_bytes());
                }
            }
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FormatError> {
        let read_u32 = |off: usize| -> Result<u32, FormatError> {
            let s = bytes
                .get(off..off + 4)
                .ok_or(FormatError::SectionMalformed("SEC_HNSW truncated"))?;
            let arr: [u8; 4] = s
                .try_into()
                .map_err(|_| FormatError::SectionMalformed("SEC_HNSW u32"))?;
            Ok(u32::from_le_bytes(arr))
        };
        if bytes.len() < 24 {
            return Err(FormatError::SectionMalformed("SEC_HNSW header too short"));
        }
        let m = read_u32(0)? as usize;
        let m0 = read_u32(4)? as usize;
        let ef_construction = read_u32(8)? as usize;
        let max_level = read_u32(12)? as usize;
        let n = read_u32(16)? as usize;
        let ep1 = read_u32(20)?;
        let entry_point = if ep1 == 0 {
            None
        } else {
            let ep = ep1 - 1;
            if (ep as usize) >= n {
                return Err(FormatError::SectionMalformed("SEC_HNSW entry_point OOB"));
            }
            Some(ep)
        };
        let mut pos = 24usize;
        let lvls = bytes
            .get(pos..pos + n)
            .ok_or(FormatError::SectionMalformed(
                "SEC_HNSW node_levels truncated",
            ))?
            .to_vec();
        pos += n;
        if entry_point.is_none() {
            return Ok(Self {
                m,
                m0,
                ef_construction,
                entry_point: None,
                max_level: 0,
                node_levels: lvls,
                level_offsets: Vec::new(),
                level_neighbors: Vec::new(),
            });
        }
        let mut max_node_lvl = 0usize;
        for &l in &lvls {
            max_node_lvl = max_node_lvl.max(usize::from(l));
        }
        let num_levels = max_node_lvl.max(max_level) + 1;
        let mut level_offsets = Vec::with_capacity(num_levels);
        let mut level_neighbors = Vec::with_capacity(num_levels);
        for _ in 0..num_levels {
            let mut offs = Vec::with_capacity(n + 1);
            let mut prev = 0u32;
            for i in 0..=n {
                let v = read_u32(pos)?;
                pos += 4;
                if (i == 0 && v != 0) || v < prev {
                    return Err(FormatError::SectionMalformed("SEC_HNSW invalid offsets"));
                }
                prev = v;
                offs.push(v);
            }
            let nbr_len = read_u32(pos)? as usize;
            pos += 4;
            if offs.last().copied().unwrap_or(0) as usize != nbr_len {
                return Err(FormatError::SectionMalformed(
                    "SEC_HNSW offset/len mismatch",
                ));
            }
            let mut nbrs = Vec::with_capacity(nbr_len);
            for _ in 0..nbr_len {
                let nb = read_u32(pos)?;
                pos += 4;
                if (nb as usize) >= n {
                    return Err(FormatError::SectionMalformed("SEC_HNSW neighbor id OOB"));
                }
                nbrs.push(nb);
            }
            level_offsets.push(offs);
            level_neighbors.push(nbrs);
        }
        Ok(Self {
            m,
            m0,
            ef_construction,
            entry_point,
            max_level,
            node_levels: lvls,
            level_offsets,
            level_neighbors,
        })
    }

    pub fn extra_bytes(&self) -> usize {
        let mut total = self.node_levels.len();
        for o in &self.level_offsets {
            total += o.len() * 4;
        }
        for nb in &self.level_neighbors {
            total += nb.len() * 4;
        }
        total
    }

    #[inline]
    fn neighbors(&self, level: usize, node: u32) -> &[u32] {
        let (Some(offs), Some(flat)) = (
            self.level_offsets.get(level),
            self.level_neighbors.get(level),
        ) else {
            return &[];
        };
        let idx = node as usize;
        let s = offs.get(idx).copied().unwrap_or(0) as usize;
        let e = offs.get(idx + 1).copied().unwrap_or(0) as usize;
        flat.get(s..e).unwrap_or(&[])
    }

    #[allow(clippy::too_many_arguments)]
    pub fn search(
        &self,
        dense: &DenseView<'_>,
        q_i8: &[i8],
        qscale: f32,
        ef_search: usize,
        allowed_bitset: Option<&[u64]>,
        k: usize,
        scratch: &mut DenseScratch,
    ) -> Vec<DenseHit> {
        let mut out = Vec::with_capacity(k);
        self.search_into(
            dense,
            q_i8,
            qscale,
            ef_search,
            allowed_bitset,
            k,
            scratch,
            &mut out,
        );
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub fn search_into(
        &self,
        dense: &DenseView<'_>,
        q_i8: &[i8],
        qscale: f32,
        ef_search: usize,
        allowed_bitset: Option<&[u64]>,
        k: usize,
        scratch: &mut DenseScratch,
        out: &mut Vec<DenseHit>,
    ) {
        out.clear();
        let Some(entry) = self.entry_point else {
            return;
        };
        if k == 0 || dense.n_rows == 0 {
            return;
        }

        let mut curr = entry;
        let mut curr_score = score_one(dense, q_i8, qscale, curr);

        for l in (1..=self.max_level).rev() {
            loop {
                let mut improved = false;
                let nbrs = self.neighbors(l, curr);
                if !nbrs.is_empty() {
                    scratch.batch_ids.clear();
                    scratch.batch_ids.extend_from_slice(nbrs);
                    if scratch.batch_scores.len() < nbrs.len() {
                        scratch.batch_scores.resize(nbrs.len(), 0.0);
                    }
                    score_rows_slice(
                        q_i8,
                        qscale,
                        dense.rows_i8,
                        &dense.scales,
                        dense.padded_dim,
                        &scratch.batch_ids,
                        &mut scratch.batch_scores,
                    );
                    for (ni, &nb) in nbrs.iter().enumerate() {
                        let s = scratch
                            .batch_scores
                            .get(ni)
                            .copied()
                            .unwrap_or(f32::NEG_INFINITY);
                        if s > curr_score || (s == curr_score && nb < curr) {
                            curr_score = s;
                            curr = nb;
                            improved = true;
                        }
                    }
                }
                if !improved {
                    break;
                }
            }
        }

        let ef = ef_search.max(k);
        let gen = scratch.reset_visited(dense.n_rows);
        scratch.cand_heap.clear();
        scratch.res_heap.clear();

        if let Some(vg) = scratch.visited_gen.get_mut(curr as usize) {
            *vg = gen;
        }
        scratch.cand_heap.push(MaxCand {
            doc_id: curr,
            score: curr_score,
        });
        if is_allowed(allowed_bitset, curr) {
            scratch.res_heap.push(MinCand {
                doc_id: curr,
                score: curr_score,
            });
        }

        while let Some(top_cand) = scratch.cand_heap.pop() {
            // Stop when best remaining candidate is worse than worst in full ef result heap
            if scratch.res_heap.len() >= ef {
                if let Some(&worst) = scratch.res_heap.peek() {
                    if top_cand.score < worst.score {
                        break;
                    }
                }
            }

            let nbrs = self.neighbors(0, top_cand.doc_id);
            scratch.batch_ids.clear();
            for &nb in nbrs {
                if let Some(vg) = scratch.visited_gen.get_mut(nb as usize) {
                    if *vg != gen {
                        *vg = gen;
                        scratch.batch_ids.push(nb);
                    }
                }
            }
            if scratch.batch_ids.is_empty() {
                continue;
            }
            if scratch.batch_scores.len() < scratch.batch_ids.len() {
                scratch.batch_scores.resize(scratch.batch_ids.len(), 0.0);
            }
            score_rows_slice(
                q_i8,
                qscale,
                dense.rows_i8,
                &dense.scales,
                dense.padded_dim,
                &scratch.batch_ids,
                &mut scratch.batch_scores,
            );

            for i in 0..scratch.batch_ids.len() {
                let (Some(&nb), Some(&sc)) =
                    (scratch.batch_ids.get(i), scratch.batch_scores.get(i))
                else {
                    continue;
                };
                let worst_res = scratch
                    .res_heap
                    .peek()
                    .map_or(f32::NEG_INFINITY, |w| w.score);
                if scratch.res_heap.len() < ef || sc > worst_res {
                    scratch.cand_heap.push(MaxCand {
                        doc_id: nb,
                        score: sc,
                    });
                    if is_allowed(allowed_bitset, nb) {
                        scratch.res_heap.push(MinCand {
                            doc_id: nb,
                            score: sc,
                        });
                        if scratch.res_heap.len() > ef {
                            scratch.res_heap.pop();
                        }
                    }
                }
            }
        }

        out.extend(scratch.res_heap.drain().map(|c| DenseHit {
            doc_id: c.doc_id,
            score: c.score,
        }));
        out.sort_unstable_by(hit_cmp_desc);
        out.truncate(k);
    }
}

#[inline]
fn score_one(dense: &DenseView<'_>, q_i8: &[i8], qscale: f32, row_id: u32) -> f32 {
    let mut out = [0.0f32; 1];
    score_rows_slice(
        q_i8,
        qscale,
        dense.rows_i8,
        &dense.scales,
        dense.padded_dim,
        &[row_id],
        &mut out,
    );
    out[0]
}

/// HNSW Algorithm 4 (`SELECT-NEIGHBORS-HEURISTIC` with `keepPrunedConnections`).
/// `cands` must be sorted by descending similarity to `self_id`.
fn select_neighbors_heuristic(
    dense: &DenseView<'_>,
    self_id: u32,
    cands: &[DenseHit],
    max_deg: usize,
) -> Vec<u32> {
    let mut selected: Vec<u32> = Vec::with_capacity(max_deg);
    let mut pruned: Vec<u32> = Vec::new();
    let mut pair_scores: Vec<f32> = Vec::with_capacity(max_deg);

    for &cand in cands {
        if cand.doc_id == self_id {
            continue;
        }
        if selected.len() >= max_deg {
            break;
        }
        let mut keep = true;
        if !selected.is_empty() {
            let e_start = (cand.doc_id as usize) * dense.padded_dim;
            let e_i8 = dense
                .rows_i8
                .get(e_start..e_start + dense.padded_dim)
                .unwrap_or(&[]);
            let e_scale = dense
                .scales
                .get(cand.doc_id as usize)
                .copied()
                .unwrap_or(1.0);
            pair_scores.resize(selected.len(), 0.0);
            score_rows_slice(
                e_i8,
                e_scale,
                dense.rows_i8,
                &dense.scales,
                dense.padded_dim,
                &selected,
                &mut pair_scores,
            );
            for &sim_er in &pair_scores {
                if sim_er >= cand.score {
                    keep = false;
                    break;
                }
            }
        }
        if keep {
            selected.push(cand.doc_id);
        } else {
            pruned.push(cand.doc_id);
        }
    }

    for id in pruned {
        if selected.len() >= max_deg {
            break;
        }
        selected.push(id);
    }
    selected
}

fn search_layer_adj(
    dense: &DenseView<'_>,
    adj_level: &[Vec<u32>],
    q_i8: &[i8],
    qscale: f32,
    entry: u32,
    ef: usize,
    scratch: &mut DenseScratch,
) -> Vec<DenseHit> {
    let gen = scratch.reset_visited(dense.n_rows);
    scratch.cand_heap.clear();
    scratch.res_heap.clear();
    let entry_sc = score_one(dense, q_i8, qscale, entry);
    if let Some(vg) = scratch.visited_gen.get_mut(entry as usize) {
        *vg = gen;
    }
    scratch.cand_heap.push(MaxCand {
        doc_id: entry,
        score: entry_sc,
    });
    scratch.res_heap.push(MinCand {
        doc_id: entry,
        score: entry_sc,
    });

    while let Some(top_cand) = scratch.cand_heap.pop() {
        if scratch.res_heap.len() >= ef {
            if let Some(&worst) = scratch.res_heap.peek() {
                if top_cand.score < worst.score {
                    break;
                }
            }
        }
        let nbrs = adj_level
            .get(top_cand.doc_id as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        scratch.batch_ids.clear();
        for &nb in nbrs {
            if let Some(vg) = scratch.visited_gen.get_mut(nb as usize) {
                if *vg != gen {
                    *vg = gen;
                    scratch.batch_ids.push(nb);
                }
            }
        }
        if scratch.batch_ids.is_empty() {
            continue;
        }
        if scratch.batch_scores.len() < scratch.batch_ids.len() {
            scratch.batch_scores.resize(scratch.batch_ids.len(), 0.0);
        }
        score_rows_slice(
            q_i8,
            qscale,
            dense.rows_i8,
            &dense.scales,
            dense.padded_dim,
            &scratch.batch_ids,
            &mut scratch.batch_scores,
        );
        for i in 0..scratch.batch_ids.len() {
            let (Some(&nb), Some(&sc)) = (scratch.batch_ids.get(i), scratch.batch_scores.get(i))
            else {
                continue;
            };
            let worst_res = scratch
                .res_heap
                .peek()
                .map_or(f32::NEG_INFINITY, |w| w.score);
            if scratch.res_heap.len() < ef || sc > worst_res {
                scratch.cand_heap.push(MaxCand {
                    doc_id: nb,
                    score: sc,
                });
                scratch.res_heap.push(MinCand {
                    doc_id: nb,
                    score: sc,
                });
                if scratch.res_heap.len() > ef {
                    scratch.res_heap.pop();
                }
            }
        }
    }
    let mut hits: Vec<DenseHit> = scratch
        .res_heap
        .drain()
        .map(|c| DenseHit {
            doc_id: c.doc_id,
            score: c.score,
        })
        .collect();
    hits.sort_by(hit_cmp_desc);
    hits
}
