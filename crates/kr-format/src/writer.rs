//! Deterministic segment writer (`SegmentBuilder`).

use crate::bitmap::RoaringBitmap;
use crate::crc32c::crc32c;
use crate::error::FormatError;
use crate::reader::{
    ColumnValue, FOOTER_LEN, FOOTER_MAGIC, HEADER_LEN, HEADER_MAGIC, SECTION_ENTRY_LEN,
    SEC_COLUMNS, SEC_DOC_IDS, SEC_DOC_LEN, SEC_MULTI_VEC, SEC_PERMS, SEC_SEG_META, SEC_TEXTS,
    SEC_TITLES, SEC_TOMBSTONES, SEC_VEC_BIN, SEC_VEC_F32, SEC_VEC_I8,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Write;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct ChunkInput<'a> {
    pub external_id: &'a str,
    pub text: &'a str,
    pub title: Option<&'a str>,
    pub token_count: u32,
    pub vector: Option<&'a [f32]>,
    pub group_ids: &'a [u64],
    pub is_public: bool,
    pub tombstoned: bool,
    pub columns: &'a [(&'a str, ColumnValue)],
}

#[derive(Debug, Clone)]
struct RawSec {
    sec_type: u32,
    flags: u32,
    count: u64,
    aux: u64,
    bytes: Vec<u8>,
}

pub struct SegmentBuilder {
    dimension: usize,
    fixed_time: Option<u64>,
    fixed_id: Option<u64>,
    write_f32_copy: bool,
    k1: f32,
    b: f32,
    analyzer_id: String,
    analyzer_ver: String,
    model_name: String,
    model_rev: String,

    ext_ids_seen: BTreeSet<String>,
    doc_ids: Vec<String>,
    texts: Vec<String>,
    titles: Vec<String>,
    has_any_title: bool,
    doc_lens: Vec<u32>,
    total_tokens: u64,

    has_vectors: Option<bool>,
    scales: Vec<f32>,
    vecs_i8: Vec<i8>,
    vecs_bin: Vec<u8>,
    vecs_f32: Vec<f32>,

    tombstones: RoaringBitmap,
    group_bitmaps: BTreeMap<u64, RoaringBitmap>,
    public_bitmap: RoaringBitmap,
    has_public: bool,

    col_types: BTreeMap<String, u8>,
    col_vals: BTreeMap<String, Vec<ColumnValue>>,
    raw_sections: Vec<RawSec>,

    mv_enabled: bool,
    mv_dim: usize,
    mv_max_tokens_per_doc: u32,
    mv_offsets: Vec<u64>,
    mv_scales: Vec<f32>,
    mv_vecs_i8: Vec<i8>,
}

impl SegmentBuilder {
    pub fn new(dimension: usize) -> Self {
        Self {
            dimension,
            fixed_time: None,
            fixed_id: None,
            write_f32_copy: false,
            k1: 1.2,
            b: 0.75,
            analyzer_id: "en_stem".to_string(),
            analyzer_ver: "1".to_string(),
            model_name: "none".to_string(),
            model_rev: "0".to_string(),
            ext_ids_seen: BTreeSet::new(),
            doc_ids: Vec::new(),
            texts: Vec::new(),
            titles: Vec::new(),
            has_any_title: false,
            doc_lens: Vec::new(),
            total_tokens: 0,
            has_vectors: None,
            scales: Vec::new(),
            vecs_i8: Vec::new(),
            vecs_bin: Vec::new(),
            vecs_f32: Vec::new(),
            tombstones: RoaringBitmap::new(),
            group_bitmaps: BTreeMap::new(),
            public_bitmap: RoaringBitmap::new(),
            has_public: false,
            col_types: BTreeMap::new(),
            col_vals: BTreeMap::new(),
            raw_sections: Vec::new(),
            mv_enabled: false,
            mv_dim: 0,
            mv_max_tokens_per_doc: 0,
            mv_offsets: vec![0],
            mv_scales: Vec::new(),
            mv_vecs_i8: Vec::new(),
        }
    }

    pub fn with_multi_vectors(
        mut self,
        dim: usize,
        max_tokens_per_doc: u32,
    ) -> Result<Self, FormatError> {
        if dim == 0 || max_tokens_per_doc == 0 {
            return Err(FormatError::InvalidInput(
                "multi-vector dim and max_tokens_per_doc must be > 0",
            ));
        }
        let pdim = u32::try_from(dim)
            .ok()
            .and_then(|d| d.div_ceil(64).checked_mul(64))
            .ok_or(FormatError::InvalidInput("multi-vector dim overflow"))?;
        if (pdim as usize) > kr_kernels::MAX_MAXSIM_DIM {
            return Err(FormatError::InvalidInput(
                "multi-vector padded_dim exceeds MAX_MAXSIM_DIM",
            ));
        }
        self.mv_enabled = true;
        self.mv_dim = dim;
        self.mv_max_tokens_per_doc = max_tokens_per_doc;
        Ok(self)
    }

    pub fn add_doc_multi_vectors(
        &mut self,
        flat_f32: &[f32],
        n_tokens: usize,
    ) -> Result<(), FormatError> {
        if !self.mv_enabled {
            return Err(FormatError::InvalidInput("multi-vectors not enabled"));
        }
        let n_tok_u32 = u32::try_from(n_tokens)
            .map_err(|_| FormatError::InvalidInput("multi-vector token count overflow"))?;
        if n_tok_u32 > self.mv_max_tokens_per_doc {
            return Err(FormatError::InvalidInput(
                "multi-vector token count exceeds max_tokens_per_doc",
            ));
        }
        let expected_f32 = n_tokens
            .checked_mul(self.mv_dim)
            .ok_or(FormatError::InvalidInput("multi-vector f32 len overflow"))?;
        if flat_f32.len() != expected_f32 {
            return Err(FormatError::InvalidInput(
                "multi-vector slice length mismatch",
            ));
        }
        let pdim = self.mv_dim.div_ceil(64) * 64;
        let mut q = vec![0i8; pdim];
        for t in 0..n_tokens {
            let start = t * self.mv_dim;
            let vec_slice = flat_f32
                .get(start..start + self.mv_dim)
                .ok_or(FormatError::InvalidInput("multi-vector slice bounds"))?;
            if vec_slice.iter().any(|x| !x.is_finite()) {
                return Err(FormatError::InvalidInput(
                    "non-finite float in multi-vector",
                ));
            }
            let scale = kr_kernels::quantize_i8(vec_slice, pdim, &mut q)
                .map_err(|_| FormatError::InvalidInput("quantize_i8 failed"))?;
            if !scale.is_finite() || scale <= 0.0 {
                return Err(FormatError::InvalidInput("invalid multi-vector scale"));
            }
            self.mv_scales.push(scale);
            self.mv_vecs_i8.extend_from_slice(&q);
        }
        let prev = self.mv_offsets.last().copied().unwrap_or(0);
        let next = prev
            .checked_add(u64::from(n_tok_u32))
            .ok_or(FormatError::InvalidInput(
                "multi-vector total_tokens overflow",
            ))?;
        self.mv_offsets.push(next);
        Ok(())
    }

    pub fn fixed_time(mut self, ms: u64) -> Self {
        self.fixed_time = Some(ms);
        self
    }

    pub fn fixed_id(mut self, id: u64) -> Self {
        self.fixed_id = Some(id);
        self
    }

    pub fn write_f32_copy(mut self, enable: bool) -> Self {
        self.write_f32_copy = enable;
        self
    }

    pub fn bm25_params(mut self, k1: f32, b: f32) -> Self {
        self.k1 = k1;
        self.b = b;
        self
    }

    pub fn analyzer(mut self, id: &str, ver: &str) -> Self {
        self.analyzer_id = id.to_string();
        self.analyzer_ver = ver.to_string();
        self
    }

    pub fn vector_model(mut self, name: &str, rev: &str) -> Self {
        self.model_name = name.to_string();
        self.model_rev = rev.to_string();
        self
    }

    pub fn add_raw_section(
        &mut self,
        sec_type: u32,
        flags: u32,
        count: u64,
        aux: u64,
        bytes: Vec<u8>,
    ) {
        self.raw_sections.push(RawSec {
            sec_type,
            flags,
            count,
            aux,
            bytes,
        });
    }

    pub fn add_chunk(&mut self, c: ChunkInput<'_>) -> Result<u32, FormatError> {
        if c.external_id.is_empty() || c.external_id.chars().any(char::is_whitespace) {
            return Err(FormatError::InvalidInput(
                "external_id empty or contains whitespace",
            ));
        }
        if !self.ext_ids_seen.insert(c.external_id.to_string()) {
            return Err(FormatError::InvalidInput("duplicate external_id"));
        }
        let chunk_idx = u32::try_from(self.doc_ids.len())
            .map_err(|_| FormatError::InvalidInput("segment chunk count >= 2^32"))?;

        let has_vec = c.vector.is_some();
        match self.has_vectors {
            None => self.has_vectors = Some(has_vec),
            Some(prev) if prev != has_vec => {
                return Err(FormatError::InvalidInput(
                    "inconsistent vector presence across chunks",
                ));
            }
            _ => {}
        }

        if let Some(v) = c.vector {
            if self.dimension == 0 || v.len() != self.dimension {
                return Err(FormatError::InvalidInput("vector dimension mismatch"));
            }
            if v.iter().any(|x| !x.is_finite()) {
                return Err(FormatError::InvalidInput("non-finite float in vector"));
            }
            let pdim = self.dimension.div_ceil(64) * 64;
            let stride = (pdim / 8).div_ceil(16) * 16;
            let mut q = vec![0i8; pdim];
            let scale = kr_kernels::quantize_i8(v, pdim, &mut q)
                .map_err(|_| FormatError::InvalidInput("quantize_i8 failed"))?;
            let mut bits = vec![0u8; stride];
            kr_kernels::sign_bits(v, stride, &mut bits)
                .map_err(|_| FormatError::InvalidInput("sign_bits failed"))?;

            self.scales.push(scale);
            self.vecs_i8.extend_from_slice(&q);
            self.vecs_bin.extend_from_slice(&bits);
            if self.write_f32_copy {
                self.vecs_f32.extend_from_slice(v);
            }
        }

        self.doc_ids.push(c.external_id.to_string());
        self.texts.push(c.text.to_string());
        if let Some(t) = c.title {
            self.has_any_title = true;
            self.titles.push(t.to_string());
        } else {
            self.titles.push(String::new());
        }
        self.doc_lens.push(c.token_count);
        self.total_tokens = self.total_tokens.saturating_add(u64::from(c.token_count));

        if c.tombstoned {
            self.tombstones.add(chunk_idx);
        }
        for &gid in c.group_ids {
            self.group_bitmaps.entry(gid).or_default().add(chunk_idx);
        }
        if c.is_public {
            self.has_public = true;
            self.public_bitmap.add(chunk_idx);
        }

        for &(name, ref val) in c.columns {
            let ctype: u8 = match val {
                ColumnValue::I64(_) => 1,
                ColumnValue::F64(_) => 2,
                ColumnValue::Bool(_) => 3,
                ColumnValue::Categorical(_) => 4,
            };
            if let Some(&prev_t) = self.col_types.get(name) {
                if prev_t != ctype {
                    return Err(FormatError::InvalidInput("column type mismatch"));
                }
            } else if chunk_idx != 0 {
                return Err(FormatError::InvalidInput(
                    "column missing on earlier chunks",
                ));
            } else {
                self.col_types.insert(name.to_string(), ctype);
            }
            self.col_vals
                .entry(name.to_string())
                .or_default()
                .push(val.clone());
        }
        for (name, vals) in &self.col_vals {
            if vals.len() != (chunk_idx as usize) + 1 {
                let _ = name;
                return Err(FormatError::InvalidInput("column missing on current chunk"));
            }
        }

        Ok(chunk_idx)
    }

    pub fn build_to_vec(&self) -> Result<Vec<u8>, FormatError> {
        let n = self.doc_ids.len() as u64;
        let mut secs: Vec<RawSec> = Vec::new();

        secs.push(RawSec {
            sec_type: SEC_DOC_IDS,
            flags: 0,
            count: n,
            aux: 0,
            bytes: encode_str_pool(&self.doc_ids),
        });
        secs.push(RawSec {
            sec_type: SEC_TEXTS,
            flags: 0,
            count: n,
            aux: 0,
            bytes: encode_str_pool(&self.texts),
        });
        if self.has_any_title {
            secs.push(RawSec {
                sec_type: SEC_TITLES,
                flags: 0,
                count: n,
                aux: 0,
                bytes: encode_str_pool(&self.titles),
            });
        }
        let mut dl_bytes = Vec::with_capacity(self.doc_lens.len() * 4);
        for &dl in &self.doc_lens {
            dl_bytes.extend_from_slice(&dl.to_le_bytes());
        }
        secs.push(RawSec {
            sec_type: SEC_DOC_LEN,
            flags: 0,
            count: n,
            aux: 0,
            bytes: dl_bytes,
        });

        for rs in &self.raw_sections {
            secs.push(rs.clone());
        }

        if self.has_vectors == Some(true) {
            let pdim = self.dimension.div_ceil(64) * 64;
            let stride = (pdim / 8).div_ceil(16) * 16;

            let mut v8 = Vec::with_capacity(64 + self.scales.len() * 4 + self.vecs_i8.len());
            v8.extend_from_slice(&(self.dimension as u32).to_le_bytes());
            v8.extend_from_slice(&(pdim as u32).to_le_bytes());
            v8.extend_from_slice(&n.to_le_bytes());
            v8.resize(64, 0);
            for &s in &self.scales {
                v8.extend_from_slice(&s.to_le_bytes());
            }
            for &q in &self.vecs_i8 {
                v8.push(q as u8);
            }
            secs.push(RawSec {
                sec_type: SEC_VEC_I8,
                flags: 0,
                count: n,
                aux: self.dimension as u64,
                bytes: v8,
            });
            secs.push(RawSec {
                sec_type: SEC_VEC_BIN,
                flags: 0,
                count: n,
                aux: stride as u64,
                bytes: self.vecs_bin.clone(),
            });
            if self.write_f32_copy {
                let mut vf = Vec::with_capacity(self.vecs_f32.len() * 4);
                for &x in &self.vecs_f32 {
                    vf.extend_from_slice(&x.to_le_bytes());
                }
                secs.push(RawSec {
                    sec_type: SEC_VEC_F32,
                    flags: 0,
                    count: n,
                    aux: self.dimension as u64,
                    bytes: vf,
                });
            }
        }

        if !self.tombstones.is_empty() {
            secs.push(RawSec {
                sec_type: SEC_TOMBSTONES,
                flags: 0,
                count: self.tombstones.cardinality(),
                aux: n,
                bytes: self.tombstones.to_bytes(),
            });
        }

        if !self.group_bitmaps.is_empty() || self.has_public {
            secs.push(RawSec {
                sec_type: SEC_PERMS,
                flags: 0,
                count: self.group_bitmaps.len() as u64,
                aux: u64::from(self.has_public),
                bytes: encode_perms(&self.group_bitmaps, self.has_public, &self.public_bitmap),
            });
        }

        if !self.col_types.is_empty() {
            secs.push(RawSec {
                sec_type: SEC_COLUMNS,
                flags: 0,
                count: self.col_types.len() as u64,
                aux: 0,
                bytes: encode_columns(&self.col_types, &self.col_vals, self.doc_ids.len()),
            });
        }

        let avg_dl = if n == 0 {
            0.0
        } else {
            self.total_tokens as f64 / n as f64
        };
        let mut meta = Vec::new();
        meta.extend_from_slice(&self.k1.to_le_bytes());
        meta.extend_from_slice(&self.b.to_le_bytes());
        meta.extend_from_slice(&self.total_tokens.to_le_bytes());
        meta.extend_from_slice(&avg_dl.to_le_bytes());
        meta.extend_from_slice(&(self.dimension as u32).to_le_bytes());
        meta.extend_from_slice(&(self.analyzer_id.len() as u16).to_le_bytes());
        meta.extend_from_slice(&(self.analyzer_ver.len() as u16).to_le_bytes());
        meta.extend_from_slice(&(self.model_name.len() as u16).to_le_bytes());
        meta.extend_from_slice(&(self.model_rev.len() as u16).to_le_bytes());
        meta.extend_from_slice(self.analyzer_id.as_bytes());
        meta.extend_from_slice(self.analyzer_ver.as_bytes());
        meta.extend_from_slice(self.model_name.as_bytes());
        meta.extend_from_slice(self.model_rev.as_bytes());
        secs.push(RawSec {
            sec_type: SEC_SEG_META,
            flags: 0,
            count: 1,
            aux: 0,
            bytes: meta,
        });

        if self.mv_enabled {
            let n_usize = usize::try_from(n)
                .map_err(|_| FormatError::InvalidInput("multi-vector num_chunks overflow"))?;
            if self.mv_offsets.len() != n_usize + 1 {
                return Err(FormatError::InvalidInput(
                    "multi-vector doc count does not match num_chunks",
                ));
            }
            let dim_u32 = u32::try_from(self.mv_dim)
                .map_err(|_| FormatError::InvalidInput("multi-vector dim overflow"))?;
            let pdim = self.mv_dim.div_ceil(64) * 64;
            let pdim_u32 = u32::try_from(pdim)
                .map_err(|_| FormatError::InvalidInput("multi-vector pdim overflow"))?;
            let total_tokens = self.mv_offsets.last().copied().unwrap_or(0);
            let total_tok_usize = usize::try_from(total_tokens)
                .map_err(|_| FormatError::InvalidInput("multi-vector total_tokens overflow"))?;
            let offsets_bytes_len =
                (n_usize + 1)
                    .checked_mul(8)
                    .ok_or(FormatError::InvalidInput(
                        "multi-vector offsets len overflow",
                    ))?;
            let scales_bytes_len =
                total_tok_usize
                    .checked_mul(4)
                    .ok_or(FormatError::InvalidInput(
                        "multi-vector scales len overflow",
                    ))?;
            let vecs_bytes_len = total_tok_usize
                .checked_mul(pdim)
                .ok_or(FormatError::InvalidInput("multi-vector vecs len overflow"))?;
            let payload_len = 64usize
                .checked_add(offsets_bytes_len)
                .and_then(|v| v.checked_add(scales_bytes_len))
                .and_then(|v| v.checked_add(vecs_bytes_len))
                .ok_or(FormatError::InvalidInput(
                    "multi-vector payload len overflow",
                ))?;
            let mut mv_buf = Vec::with_capacity(payload_len);
            mv_buf.extend_from_slice(&1u16.to_le_bytes());
            mv_buf.extend_from_slice(&0u16.to_le_bytes());
            mv_buf.extend_from_slice(&dim_u32.to_le_bytes());
            mv_buf.extend_from_slice(&pdim_u32.to_le_bytes());
            mv_buf.extend_from_slice(&self.mv_max_tokens_per_doc.to_le_bytes());
            mv_buf.extend_from_slice(&(n as u32).to_le_bytes());
            mv_buf.extend_from_slice(&0u32.to_le_bytes());
            mv_buf.extend_from_slice(&total_tokens.to_le_bytes());
            mv_buf.extend_from_slice(&[0u8; 32]);
            for &off in &self.mv_offsets {
                mv_buf.extend_from_slice(&off.to_le_bytes());
            }
            for &sc in &self.mv_scales {
                mv_buf.extend_from_slice(&sc.to_le_bytes());
            }
            for &q in &self.mv_vecs_i8 {
                mv_buf.push(q as u8);
            }
            secs.push(RawSec {
                sec_type: SEC_MULTI_VEC,
                flags: 0,
                count: total_tokens,
                aux: u64::from(dim_u32),
                bytes: mv_buf,
            });
        }

        secs.sort_by_key(|s| s.sec_type);
        for w in secs.windows(2) {
            if let [a, b] = w {
                if a.sec_type == b.sec_type {
                    return Err(FormatError::InvalidInput("duplicate section type"));
                }
            }
        }

        let num_sections = secs.len() as u32;
        let table_len = secs.len() * SECTION_ENTRY_LEN;
        let mut cursor = align64(HEADER_LEN + table_len);

        let mut offsets = Vec::with_capacity(secs.len());
        for s in &secs {
            offsets.push(cursor as u64);
            cursor = align64(cursor + s.bytes.len());
        }
        let body_end = cursor;
        let total_len = body_end + FOOTER_LEN;

        let mut out = vec![0u8; total_len];
        // Header [0..128)
        let mut hdr = [0u8; HEADER_LEN];
        if let Some(dst) = hdr.get_mut(0..8) {
            dst.copy_from_slice(&HEADER_MAGIC);
        }
        let flags: u32 = if self.write_f32_copy && self.has_vectors == Some(true) {
            1
        } else {
            0
        };
        let seg_id = self.fixed_id.unwrap_or(0x4B52_5345_475F_3031);
        let created_ms = self.fixed_time.unwrap_or(0);
        let minor = if secs.iter().any(|s| s.sec_type == SEC_MULTI_VEC) {
            2
        } else if secs.iter().any(|s| s.sec_type >= 32) {
            1
        } else {
            0
        };
        write_hdr_u16(&mut hdr, 8, 1);
        write_hdr_u16(&mut hdr, 10, minor);
        write_hdr_u32(&mut hdr, 12, flags);
        write_hdr_u64(&mut hdr, 16, seg_id);
        write_hdr_u64(&mut hdr, 24, created_ms);
        write_hdr_u32(&mut hdr, 32, n as u32);
        write_hdr_u32(&mut hdr, 36, num_sections);
        write_hdr_u64(&mut hdr, 40, HEADER_LEN as u64);
        write_hdr_u64(&mut hdr, 48, table_len as u64);
        let hcrc = crc32c(0, hdr.get(..56).unwrap_or(&[]));
        write_hdr_u32(&mut hdr, 56, hcrc);
        if let Some(dst) = out.get_mut(0..HEADER_LEN) {
            dst.copy_from_slice(&hdr);
        }

        // Section table + payloads
        for (i, (s, &off)) in secs.iter().zip(offsets.iter()).enumerate() {
            let te_off = HEADER_LEN + i * SECTION_ENTRY_LEN;
            let scrc = crc32c(0, &s.bytes);
            if let Some(te) = out.get_mut(te_off..te_off + SECTION_ENTRY_LEN) {
                write_slice_u32(te, 0, s.sec_type);
                write_slice_u32(te, 4, s.flags);
                write_slice_u64(te, 8, off);
                write_slice_u64(te, 16, s.bytes.len() as u64);
                write_slice_u32(te, 24, scrc);
                write_slice_u32(te, 28, 0);
                write_slice_u64(te, 32, s.count);
                write_slice_u64(te, 40, s.aux);
            }
            let off_us = off as usize;
            if let Some(dst) = out.get_mut(off_us..off_us + s.bytes.len()) {
                dst.copy_from_slice(&s.bytes);
            }
        }

        // Footer
        let file_crc = crc32c(0, out.get(..body_end).unwrap_or(&[]));
        if let Some(ftr) = out.get_mut(body_end..total_len) {
            if let Some(m) = ftr.get_mut(0..8) {
                m.copy_from_slice(&FOOTER_MAGIC);
            }
            write_slice_u64(ftr, 8, total_len as u64);
            write_slice_u32(ftr, 16, file_crc);
            let fcrc = crc32c(0, ftr.get(..20).unwrap_or(&[]));
            write_slice_u32(ftr, 20, fcrc);
        }

        Ok(out)
    }

    pub fn write_to_file(&self, path: &Path) -> Result<(), FormatError> {
        let bytes = self.build_to_vec()?;
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("segment");
        let tmp_path = parent.join(format!(".{file_name}.tmp"));
        {
            let mut f = File::create(&tmp_path)?;
            f.write_all(&bytes)?;
            f.sync_all()?;
        }
        std::fs::rename(&tmp_path, path)?;
        if let Ok(dir) = File::open(parent) {
            let _ = dir.sync_all();
        }
        Ok(())
    }
}

fn align64(v: usize) -> usize {
    (v + 63) & !63
}

fn write_hdr_u16(buf: &mut [u8], off: usize, v: u16) {
    if let Some(s) = buf.get_mut(off..off + 2) {
        s.copy_from_slice(&v.to_le_bytes());
    }
}
fn write_hdr_u32(buf: &mut [u8], off: usize, v: u32) {
    if let Some(s) = buf.get_mut(off..off + 4) {
        s.copy_from_slice(&v.to_le_bytes());
    }
}
fn write_hdr_u64(buf: &mut [u8], off: usize, v: u64) {
    if let Some(s) = buf.get_mut(off..off + 8) {
        s.copy_from_slice(&v.to_le_bytes());
    }
}
fn write_slice_u32(buf: &mut [u8], off: usize, v: u32) {
    if let Some(s) = buf.get_mut(off..off + 4) {
        s.copy_from_slice(&v.to_le_bytes());
    }
}
fn write_slice_u64(buf: &mut [u8], off: usize, v: u64) {
    if let Some(s) = buf.get_mut(off..off + 8) {
        s.copy_from_slice(&v.to_le_bytes());
    }
}

fn encode_str_pool(items: &[String]) -> Vec<u8> {
    let mut off = 0u64;
    let mut out = Vec::with_capacity((items.len() + 1) * 8);
    out.extend_from_slice(&0u64.to_le_bytes());
    for s in items {
        off += s.len() as u64;
        out.extend_from_slice(&off.to_le_bytes());
    }
    for s in items {
        out.extend_from_slice(s.as_bytes());
    }
    out
}

fn encode_perms(
    groups: &BTreeMap<u64, RoaringBitmap>,
    has_public: bool,
    public_bm: &RoaringBitmap,
) -> Vec<u8> {
    let ng = groups.len();
    let header_len = 8 + ng * 16 + if has_public { 8 } else { 0 };
    let mut out = vec![0u8; header_len];
    write_slice_u32(&mut out, 0, ng as u32);
    write_slice_u32(&mut out, 4, u32::from(has_public));

    for (i, (&gid, bm)) in groups.iter().enumerate() {
        let bm_bytes = bm.to_bytes();
        let off = out.len() as u32;
        let len = bm_bytes.len() as u32;
        out.extend_from_slice(&bm_bytes);
        let e_off = 8 + i * 16;
        if let Some(slot) = out.get_mut(e_off..e_off + 16) {
            write_slice_u64(slot, 0, gid);
            write_slice_u32(slot, 8, off);
            write_slice_u32(slot, 12, len);
        }
    }
    if has_public {
        let bm_bytes = public_bm.to_bytes();
        let off = out.len() as u32;
        let len = bm_bytes.len() as u32;
        out.extend_from_slice(&bm_bytes);
        let p_off = 8 + ng * 16;
        write_slice_u32(&mut out, p_off, off);
        write_slice_u32(&mut out, p_off + 4, len);
    }
    out
}

fn encode_columns(
    col_types: &BTreeMap<String, u8>,
    col_vals: &BTreeMap<String, Vec<ColumnValue>>,
    n: usize,
) -> Vec<u8> {
    let nc = col_types.len();
    let header_len = 8 + nc * 32;
    let mut out = vec![0u8; header_len];
    write_slice_u32(&mut out, 0, nc as u32);
    write_slice_u32(&mut out, 4, 0);

    for (i, (name, &ctype)) in col_types.iter().enumerate() {
        let name_off = out.len() as u64;
        out.extend_from_slice(name.as_bytes());
        let data_off = out.len() as u64;
        let vals = col_vals.get(name).map(Vec::as_slice).unwrap_or(&[]);
        match ctype {
            1 => {
                for v in vals {
                    if let ColumnValue::I64(x) = v {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                }
            }
            2 => {
                for v in vals {
                    if let ColumnValue::F64(x) = v {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                }
            }
            3 => {
                let mut bytes = vec![0u8; n.div_ceil(8)];
                for (ci, v) in vals.iter().enumerate() {
                    if let ColumnValue::Bool(true) = v {
                        if let Some(slot) = bytes.get_mut(ci >> 3) {
                            *slot |= 1u8 << (ci & 7);
                        }
                    }
                }
                out.extend_from_slice(&bytes);
            }
            4 => {
                let mut dict = BTreeSet::new();
                for v in vals {
                    if let ColumnValue::Categorical(s) = v {
                        dict.insert(s.clone());
                    }
                }
                let dict_vec: Vec<String> = dict.into_iter().collect();
                let mut map = BTreeMap::new();
                for (di, s) in dict_vec.iter().enumerate() {
                    map.insert(s.as_str(), di as u32);
                }
                out.extend_from_slice(&(dict_vec.len() as u32).to_le_bytes());
                let mut str_off = 0u32;
                out.extend_from_slice(&0u32.to_le_bytes());
                for s in &dict_vec {
                    str_off += s.len() as u32;
                    out.extend_from_slice(&str_off.to_le_bytes());
                }
                for s in &dict_vec {
                    out.extend_from_slice(s.as_bytes());
                }
                for v in vals {
                    if let ColumnValue::Categorical(s) = v {
                        let code = map.get(s.as_str()).copied().unwrap_or(0);
                        out.extend_from_slice(&code.to_le_bytes());
                    }
                }
            }
            _ => {}
        }
        let data_len = out.len() as u64 - data_off;
        let e_off = 8 + i * 32;
        if let Some(slot) = out.get_mut(e_off..e_off + 32) {
            if let Some(b) = slot.get_mut(0) {
                *b = ctype;
            }
            write_slice_u32(slot, 4, name.len() as u32);
            write_slice_u64(slot, 8, name_off);
            write_slice_u64(slot, 16, data_off);
            write_slice_u64(slot, 24, data_len);
        }
    }
    out
}
