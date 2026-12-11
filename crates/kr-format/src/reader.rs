//! Zero-panic segment reader (`Segment::open`, `Segment::from_bytes`, `SegmentRef`).

use crate::bitmap::RoaringBitmap;
use crate::crc32c::crc32c;
use crate::error::FormatError;
use crate::mmap::Mmap;
use crate::mmap_views::{
    read_f32_le, read_f64_le, read_i64_le, read_u16_le, read_u32_le, read_u64_le, slice_at,
};
use std::path::Path;

pub const HEADER_MAGIC: [u8; 8] = *b"KRSEG\0\0\0";
pub const FOOTER_MAGIC: [u8; 8] = *b"KRSEGEND";
pub const HEADER_LEN: usize = 128;
pub const SECTION_ENTRY_LEN: usize = 48;
pub const FOOTER_LEN: usize = 32;

pub const SEC_DOC_IDS: u32 = 1;
pub const SEC_TEXTS: u32 = 2;
pub const SEC_TITLES: u32 = 3;
pub const SEC_DOC_LEN: u32 = 4;
pub const SEC_VEC_I8: u32 = 8;
pub const SEC_VEC_BIN: u32 = 9;
pub const SEC_TOMBSTONES: u32 = 10;
pub const SEC_PERMS: u32 = 11;
pub const SEC_COLUMNS: u32 = 12;
pub const SEC_SEG_META: u32 = 13;
pub const SEC_VEC_F32: u32 = 14;
pub const SEC_HNSW: u32 = 32;
pub const SEC_MULTI_VEC: u32 = 33;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentHeader {
    pub major: u16,
    pub minor: u16,
    pub flags: u32,
    pub segment_id: u64,
    pub created_ms: u64,
    pub num_chunks: u32,
    pub num_sections: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SectionEntry {
    pub sec_type: u32,
    pub flags: u32,
    pub offset: u64,
    pub length: u64,
    pub crc32c: u32,
    pub count: u64,
    pub aux: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct RawSection<'a> {
    pub sec_type: u32,
    pub flags: u32,
    pub bytes: &'a [u8],
    pub count: u64,
    pub aux: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VecI8Header {
    pub dim: u32,
    pub padded_dim: u32,
    pub rows: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultiVecHeader {
    pub version: u16,
    pub dim: u32,
    pub padded_dim: u32,
    pub max_tokens_per_doc: u32,
    pub num_chunks: u32,
    pub total_tokens: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct MultiVecView<'a> {
    header: MultiVecHeader,
    offsets_bytes: &'a [u8],
    scales_bytes: &'a [u8],
    vecs_bytes: &'a [u8],
}

impl<'a> MultiVecView<'a> {
    pub fn header(&self) -> &MultiVecHeader {
        &self.header
    }

    pub fn doc_token_range(&self, doc_id: u32) -> Result<(usize, usize), FormatError> {
        if doc_id >= self.header.num_chunks {
            return Err(FormatError::SectionMalformed(
                "MULTI_VEC doc_id out of range",
            ));
        }
        let idx = usize::try_from(doc_id)
            .map_err(|_| FormatError::SectionMalformed("MULTI_VEC doc_id overflow"))?;
        let off0 = idx
            .checked_mul(8)
            .ok_or(FormatError::SectionMalformed("MULTI_VEC offset overflow"))?;
        let off1 = off0
            .checked_add(8)
            .ok_or(FormatError::SectionMalformed("MULTI_VEC offset overflow"))?;
        let s = usize::try_from(read_u64_le(self.offsets_bytes, off0)?)
            .map_err(|_| FormatError::SectionMalformed("MULTI_VEC range overflow"))?;
        let e = usize::try_from(read_u64_le(self.offsets_bytes, off1)?)
            .map_err(|_| FormatError::SectionMalformed("MULTI_VEC range overflow"))?;
        Ok((s, e))
    }

    pub fn token_scale(&self, tok_idx: usize) -> Result<f32, FormatError> {
        let off = tok_idx
            .checked_mul(4)
            .ok_or(FormatError::SectionMalformed("MULTI_VEC scale overflow"))?;
        read_f32_le(self.scales_bytes, off)
    }

    pub fn doc_scales_bytes(&self, doc_id: u32) -> Result<&'a [u8], FormatError> {
        let (s, e) = self.doc_token_range(doc_id)?;
        let off = s.checked_mul(4).ok_or(FormatError::SectionMalformed(
            "MULTI_VEC scales off overflow",
        ))?;
        let len = e.checked_sub(s).and_then(|n| n.checked_mul(4)).ok_or(
            FormatError::SectionMalformed("MULTI_VEC scales len overflow"),
        )?;
        slice_at(self.scales_bytes, off, len)
    }

    pub fn doc_vecs_bytes(&self, doc_id: u32) -> Result<&'a [u8], FormatError> {
        let (s, e) = self.doc_token_range(doc_id)?;
        let pdim = usize::try_from(self.header.padded_dim)
            .map_err(|_| FormatError::SectionMalformed("MULTI_VEC padded_dim overflow"))?;
        let off = s
            .checked_mul(pdim)
            .ok_or(FormatError::SectionMalformed("MULTI_VEC vecs off overflow"))?;
        let len = e
            .checked_sub(s)
            .and_then(|n| n.checked_mul(pdim))
            .ok_or(FormatError::SectionMalformed("MULTI_VEC vecs len overflow"))?;
        slice_at(self.vecs_bytes, off, len)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SegMeta {
    pub k1: f32,
    pub b: f32,
    pub total_tokens: u64,
    pub avg_dl: f64,
    pub dimension: u32,
    pub analyzer_id: String,
    pub analyzer_ver: String,
    pub model_name: String,
    pub model_rev: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ColumnValue {
    I64(i64),
    F64(f64),
    Bool(bool),
    Categorical(String),
}

enum Backing {
    Mmap(Mmap),
    Owned(Vec<u8>),
}

impl Backing {
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Mmap(m) => m,
            Self::Owned(v) => v,
        }
    }
}

pub struct Segment {
    backing: Backing,
    header: SegmentHeader,
    sections: Vec<SectionEntry>,
    file_crc32c: u32,
}

impl Segment {
    pub fn open(path: &Path) -> Result<Self, FormatError> {
        let mmap = Mmap::open(path)?;
        let (header, sections, file_crc32c) = parse_envelope(&mmap)?;
        Ok(Self {
            backing: Backing::Mmap(mmap),
            header,
            sections,
            file_crc32c,
        })
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FormatError> {
        let (header, sections, file_crc32c) = parse_envelope(bytes)?;
        Ok(Self {
            backing: Backing::Owned(bytes.to_vec()),
            header,
            sections,
            file_crc32c,
        })
    }

    pub fn header(&self) -> &SegmentHeader {
        &self.header
    }

    pub fn num_chunks(&self) -> u32 {
        self.header.num_chunks
    }

    pub fn sections(&self) -> &[SectionEntry] {
        &self.sections
    }

    pub fn raw_section(&self, sec_type: u32) -> Option<RawSection<'_>> {
        let idx = self
            .sections
            .binary_search_by_key(&sec_type, |s| s.sec_type)
            .ok()?;
        let entry = self.sections.get(idx)?;
        let off = usize::try_from(entry.offset).ok()?;
        let len = usize::try_from(entry.length).ok()?;
        let bytes = slice_at(self.backing.as_bytes(), off, len).ok()?;
        Some(RawSection {
            sec_type: entry.sec_type,
            flags: entry.flags,
            bytes,
            count: entry.count,
            aux: entry.aux,
        })
    }

    pub fn verify_full(&self) -> Result<(), FormatError> {
        let data = self.backing.as_bytes();
        let body_end = data
            .len()
            .checked_sub(FOOTER_LEN)
            .ok_or(FormatError::TooSmall)?;
        let body = slice_at(data, 0, body_end)?;
        if crc32c(0, body) != self.file_crc32c {
            return Err(FormatError::FileCrcMismatch);
        }
        for s in &self.sections {
            let off = usize::try_from(s.offset)
                .map_err(|_| FormatError::SectionTableInvalid("offset overflow"))?;
            let len = usize::try_from(s.length)
                .map_err(|_| FormatError::SectionTableInvalid("length overflow"))?;
            let sec_bytes = slice_at(data, off, len)?;
            if crc32c(0, sec_bytes) != s.crc32c {
                return Err(FormatError::SectionCrcMismatch(s.sec_type));
            }
        }
        Ok(())
    }

    fn read_str_pool_item(&self, sec_type: u32, idx: u32) -> Result<&str, FormatError> {
        let sec = self
            .raw_section(sec_type)
            .ok_or(FormatError::MissingSection(sec_type))?;
        let n = self.header.num_chunks as usize;
        if idx as usize >= n {
            return Err(FormatError::SectionMalformed("chunk index out of bounds"));
        }
        let table_bytes = (n + 1)
            .checked_mul(8)
            .ok_or(FormatError::SectionMalformed("offset table overflow"))?;
        if sec.bytes.len() < table_bytes {
            return Err(FormatError::SectionMalformed(
                "truncated string offset table",
            ));
        }
        let start_u64 = read_u64_le(sec.bytes, (idx as usize) * 8)?;
        let end_u64 = read_u64_le(sec.bytes, (idx as usize + 1) * 8)?;
        let total_u64 = read_u64_le(sec.bytes, n * 8)?;
        let pool_len = sec.bytes.len() - table_bytes;
        if end_u64 < start_u64 || usize::try_from(total_u64).ok() != Some(pool_len) {
            return Err(FormatError::SectionMalformed("invalid string pool offsets"));
        }
        let start = usize::try_from(start_u64)
            .map_err(|_| FormatError::SectionMalformed("offset overflow"))?
            .checked_add(table_bytes)
            .ok_or(FormatError::SectionMalformed("offset overflow"))?;
        let len = usize::try_from(end_u64 - start_u64)
            .map_err(|_| FormatError::SectionMalformed("length overflow"))?;
        let slice = slice_at(sec.bytes, start, len)?;
        std::str::from_utf8(slice)
            .map_err(|_| FormatError::SectionMalformed("invalid UTF-8 in string pool"))
    }

    pub fn doc_id(&self, idx: u32) -> Result<&str, FormatError> {
        self.read_str_pool_item(SEC_DOC_IDS, idx)
    }

    pub fn text(&self, idx: u32) -> Result<&str, FormatError> {
        self.read_str_pool_item(SEC_TEXTS, idx)
    }

    pub fn title(&self, idx: u32) -> Result<Option<&str>, FormatError> {
        if self.raw_section(SEC_TITLES).is_none() {
            return Ok(None);
        }
        Ok(Some(self.read_str_pool_item(SEC_TITLES, idx)?))
    }

    pub fn doc_len(&self, idx: u32) -> Result<Option<u32>, FormatError> {
        let Some(sec) = self.raw_section(SEC_DOC_LEN) else {
            return Ok(None);
        };
        let n = self.header.num_chunks as usize;
        if sec.bytes.len()
            != n.checked_mul(4)
                .ok_or(FormatError::SectionMalformed("doc_len overflow"))?
        {
            return Err(FormatError::SectionMalformed("DOC_LEN size mismatch"));
        }
        if idx as usize >= n {
            return Err(FormatError::SectionMalformed("doc_len index oob"));
        }
        Ok(Some(read_u32_le(sec.bytes, (idx as usize) * 4)?))
    }

    pub fn vec_i8_header(&self) -> Result<Option<VecI8Header>, FormatError> {
        let Some(sec) = self.raw_section(SEC_VEC_I8) else {
            return Ok(None);
        };
        if sec.bytes.len() < 64 {
            return Err(FormatError::SectionMalformed("VEC_I8 subheader < 64B"));
        }
        let dim = read_u32_le(sec.bytes, 0)?;
        let padded_dim = read_u32_le(sec.bytes, 4)?;
        let rows = read_u64_le(sec.bytes, 8)?;
        if padded_dim == 0
            || padded_dim % 64 != 0
            || padded_dim < dim
            || rows != u64::from(self.header.num_chunks)
        {
            return Err(FormatError::SectionMalformed("VEC_I8 subheader invalid"));
        }
        let n = self.header.num_chunks as usize;
        let expected = 64usize
            .checked_add(
                n.checked_mul(4)
                    .ok_or(FormatError::SectionMalformed("scales overflow"))?,
            )
            .and_then(|v| v.checked_add(n.checked_mul(padded_dim as usize)?))
            .ok_or(FormatError::SectionMalformed("VEC_I8 size overflow"))?;
        if sec.bytes.len() != expected {
            return Err(FormatError::SectionMalformed(
                "VEC_I8 payload length mismatch",
            ));
        }
        Ok(Some(VecI8Header {
            dim,
            padded_dim,
            rows,
        }))
    }

    pub fn vec_i8_scale(&self, idx: u32) -> Result<Option<f32>, FormatError> {
        let Some(hdr) = self.vec_i8_header()? else {
            return Ok(None);
        };
        let _ = hdr;
        if idx >= self.header.num_chunks {
            return Err(FormatError::SectionMalformed("vec_i8 index oob"));
        }
        let sec = self
            .raw_section(SEC_VEC_I8)
            .ok_or(FormatError::MissingSection(SEC_VEC_I8))?;
        Ok(Some(read_f32_le(sec.bytes, 64 + (idx as usize) * 4)?))
    }

    pub fn vec_i8_row(&self, idx: u32) -> Result<Option<Vec<i8>>, FormatError> {
        let Some(hdr) = self.vec_i8_header()? else {
            return Ok(None);
        };
        if idx >= self.header.num_chunks {
            return Err(FormatError::SectionMalformed("vec_i8 index oob"));
        }
        let sec = self
            .raw_section(SEC_VEC_I8)
            .ok_or(FormatError::MissingSection(SEC_VEC_I8))?;
        let n = self.header.num_chunks as usize;
        let pdim = hdr.padded_dim as usize;
        let base = 64 + n * 4 + (idx as usize) * pdim;
        let raw = slice_at(sec.bytes, base, pdim)?;
        let mut out = Vec::with_capacity(pdim);
        for &b in raw {
            let v = b as i8;
            if v == -128 {
                return Err(FormatError::SectionMalformed("forbidden -128 in VEC_I8"));
            }
            out.push(v);
        }
        Ok(Some(out))
    }

    pub fn vec_bin_row(&self, idx: u32) -> Result<Option<&[u8]>, FormatError> {
        let Some(sec) = self.raw_section(SEC_VEC_BIN) else {
            return Ok(None);
        };
        let n = self.header.num_chunks as usize;
        if idx as usize >= n {
            return Err(FormatError::SectionMalformed("vec_bin index oob"));
        }
        let stride = usize::try_from(sec.aux)
            .map_err(|_| FormatError::SectionMalformed("stride overflow"))?;
        if stride == 0 || stride % 16 != 0 {
            return Err(FormatError::SectionMalformed("invalid VEC_BIN stride"));
        }
        let expected = n
            .checked_mul(stride)
            .ok_or(FormatError::SectionMalformed("VEC_BIN overflow"))?;
        if sec.bytes.len() != expected {
            return Err(FormatError::SectionMalformed("VEC_BIN length mismatch"));
        }
        Ok(Some(slice_at(sec.bytes, (idx as usize) * stride, stride)?))
    }

    pub fn vec_f32_row(&self, idx: u32) -> Result<Option<Vec<f32>>, FormatError> {
        let Some(sec) = self.raw_section(SEC_VEC_F32) else {
            return Ok(None);
        };
        let n = self.header.num_chunks as usize;
        if idx as usize >= n {
            return Err(FormatError::SectionMalformed("vec_f32 index oob"));
        }
        let dim =
            usize::try_from(sec.aux).map_err(|_| FormatError::SectionMalformed("dim overflow"))?;
        let expected = n
            .checked_mul(dim)
            .and_then(|v| v.checked_mul(4))
            .ok_or(FormatError::SectionMalformed("VEC_F32 overflow"))?;
        if sec.bytes.len() != expected {
            return Err(FormatError::SectionMalformed("VEC_F32 length mismatch"));
        }
        let base = (idx as usize) * dim * 4;
        let mut out = Vec::with_capacity(dim);
        for j in 0..dim {
            out.push(read_f32_le(sec.bytes, base + j * 4)?);
        }
        Ok(Some(out))
    }

    pub fn tombstones(&self) -> Result<Option<RoaringBitmap>, FormatError> {
        let Some(sec) = self.raw_section(SEC_TOMBSTONES) else {
            return Ok(None);
        };
        Ok(Some(RoaringBitmap::from_bytes(sec.bytes)?))
    }

    pub fn perms_group(&self, group_id: u64) -> Result<Option<RoaringBitmap>, FormatError> {
        let Some(sec) = self.raw_section(SEC_PERMS) else {
            return Ok(None);
        };
        let num_groups = read_u32_le(sec.bytes, 0)? as usize;
        let mut lo = 0usize;
        let mut hi = num_groups;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let gid = read_u64_le(sec.bytes, 8 + mid * 16)?;
            if gid == group_id {
                let off = read_u32_le(sec.bytes, 8 + mid * 16 + 8)? as usize;
                let len = read_u32_le(sec.bytes, 8 + mid * 16 + 12)? as usize;
                return Ok(Some(RoaringBitmap::from_bytes(slice_at(
                    sec.bytes, off, len,
                )?)?));
            } else if gid < group_id {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        Ok(None)
    }

    pub fn perms_public(&self) -> Result<Option<RoaringBitmap>, FormatError> {
        let Some(sec) = self.raw_section(SEC_PERMS) else {
            return Ok(None);
        };
        let num_groups = read_u32_le(sec.bytes, 0)? as usize;
        let has_pub = read_u32_le(sec.bytes, 4)?;
        if has_pub == 0 {
            return Ok(None);
        }
        let pub_ptr_off = 8usize
            .checked_add(
                num_groups
                    .checked_mul(16)
                    .ok_or(FormatError::SectionMalformed("perms overflow"))?,
            )
            .ok_or(FormatError::SectionMalformed("perms overflow"))?;
        let off = read_u32_le(sec.bytes, pub_ptr_off)? as usize;
        let len = read_u32_le(sec.bytes, pub_ptr_off + 4)? as usize;
        Ok(Some(RoaringBitmap::from_bytes(slice_at(
            sec.bytes, off, len,
        )?)?))
    }

    pub fn column_value(
        &self,
        col_name: &str,
        idx: u32,
    ) -> Result<Option<ColumnValue>, FormatError> {
        let Some(sec) = self.raw_section(SEC_COLUMNS) else {
            return Ok(None);
        };
        let n = self.header.num_chunks as usize;
        if idx as usize >= n {
            return Err(FormatError::SectionMalformed("column chunk index oob"));
        }
        let num_cols = read_u32_le(sec.bytes, 0)? as usize;
        for c in 0..num_cols {
            let entry_off = 8usize
                .checked_add(
                    c.checked_mul(32)
                        .ok_or(FormatError::SectionMalformed("col overflow"))?,
                )
                .ok_or(FormatError::SectionMalformed("col overflow"))?;
            let col_type = *sec
                .bytes
                .get(entry_off)
                .ok_or(FormatError::SectionMalformed("col_type oob"))?;
            let name_len = read_u32_le(sec.bytes, entry_off + 4)? as usize;
            let name_off = usize::try_from(read_u64_le(sec.bytes, entry_off + 8)?)
                .map_err(|_| FormatError::SectionMalformed("name_off overflow"))?;
            let name_bytes = slice_at(sec.bytes, name_off, name_len)?;
            let name_str = std::str::from_utf8(name_bytes)
                .map_err(|_| FormatError::SectionMalformed("invalid UTF-8 col name"))?;
            if name_str != col_name {
                continue;
            }
            let data_off = usize::try_from(read_u64_le(sec.bytes, entry_off + 16)?)
                .map_err(|_| FormatError::SectionMalformed("data_off overflow"))?;
            let data_len = usize::try_from(read_u64_le(sec.bytes, entry_off + 24)?)
                .map_err(|_| FormatError::SectionMalformed("data_len overflow"))?;
            let payload = slice_at(sec.bytes, data_off, data_len)?;
            return match col_type {
                1 => {
                    if payload.len() != n * 8 {
                        return Err(FormatError::SectionMalformed("i64 column len mismatch"));
                    }
                    Ok(Some(ColumnValue::I64(read_i64_le(
                        payload,
                        (idx as usize) * 8,
                    )?)))
                }
                2 => {
                    if payload.len() != n * 8 {
                        return Err(FormatError::SectionMalformed("f64 column len mismatch"));
                    }
                    Ok(Some(ColumnValue::F64(read_f64_le(
                        payload,
                        (idx as usize) * 8,
                    )?)))
                }
                3 => {
                    if payload.len() != n.div_ceil(8) {
                        return Err(FormatError::SectionMalformed("bool column len mismatch"));
                    }
                    let byte = *payload
                        .get((idx as usize) >> 3)
                        .ok_or(FormatError::SectionMalformed("bool col oob"))?;
                    Ok(Some(ColumnValue::Bool(((byte >> (idx & 7)) & 1) != 0)))
                }
                4 => {
                    let dict_cnt = read_u32_le(payload, 0)? as usize;
                    let offsets_end = 4usize
                        .checked_add((dict_cnt + 1) * 4)
                        .ok_or(FormatError::SectionMalformed("cat dict overflow"))?;
                    if payload.len() < offsets_end {
                        return Err(FormatError::SectionMalformed("cat dict truncated"));
                    }
                    let pool_len = read_u32_le(payload, 4 + dict_cnt * 4)? as usize;
                    let codes_off = offsets_end
                        .checked_add(pool_len)
                        .ok_or(FormatError::SectionMalformed("cat codes overflow"))?;
                    if payload.len() != codes_off + n * 4 {
                        return Err(FormatError::SectionMalformed("cat col len mismatch"));
                    }
                    let code = read_u32_le(payload, codes_off + (idx as usize) * 4)? as usize;
                    if code >= dict_cnt {
                        return Err(FormatError::SectionMalformed("cat code oob"));
                    }
                    let s_off = read_u32_le(payload, 4 + code * 4)? as usize;
                    let e_off = read_u32_le(payload, 4 + (code + 1) * 4)? as usize;
                    if e_off < s_off || e_off > pool_len {
                        return Err(FormatError::SectionMalformed("cat dict offsets invalid"));
                    }
                    let s =
                        std::str::from_utf8(slice_at(payload, offsets_end + s_off, e_off - s_off)?)
                            .map_err(|_| FormatError::SectionMalformed("cat UTF-8 invalid"))?;
                    Ok(Some(ColumnValue::Categorical(s.to_string())))
                }
                _ => Err(FormatError::SectionMalformed("unknown column type")),
            };
        }
        Ok(None)
    }

    pub fn seg_meta(&self) -> Result<Option<SegMeta>, FormatError> {
        let Some(sec) = self.raw_section(SEC_SEG_META) else {
            return Ok(None);
        };
        if sec.bytes.len() < 36 {
            return Err(FormatError::SectionMalformed("SEG_META < 36B"));
        }
        let k1 = read_f32_le(sec.bytes, 0)?;
        let b = read_f32_le(sec.bytes, 4)?;
        let total_tokens = read_u64_le(sec.bytes, 8)?;
        let avg_dl = read_f64_le(sec.bytes, 16)?;
        let dimension = read_u32_le(sec.bytes, 24)?;
        let l1 = usize::from(read_u16_le(sec.bytes, 28)?);
        let l2 = usize::from(read_u16_le(sec.bytes, 30)?);
        let l3 = usize::from(read_u16_le(sec.bytes, 32)?);
        let l4 = usize::from(read_u16_le(sec.bytes, 34)?);
        let mut pos = 36usize;
        let mut read_str = |len: usize| -> Result<String, FormatError> {
            let s = std::str::from_utf8(slice_at(sec.bytes, pos, len)?)
                .map_err(|_| FormatError::SectionMalformed("SEG_META invalid UTF-8"))?;
            pos += len;
            Ok(s.to_string())
        };
        let analyzer_id = read_str(l1)?;
        let analyzer_ver = read_str(l2)?;
        let model_name = read_str(l3)?;
        let model_rev = read_str(l4)?;
        if pos != sec.bytes.len() {
            return Err(FormatError::SectionMalformed("SEG_META trailing bytes"));
        }
        Ok(Some(SegMeta {
            k1,
            b,
            total_tokens,
            avg_dl,
            dimension,
            analyzer_id,
            analyzer_ver,
            model_name,
            model_rev,
        }))
    }

    pub fn multi_vec_view(&self) -> Result<Option<MultiVecView<'_>>, FormatError> {
        let Some(sec) = self.raw_section(SEC_MULTI_VEC) else {
            return Ok(None);
        };
        if self.header.minor < 2 {
            return Err(FormatError::SectionMalformed(
                "SEC_MULTI_VEC requires header.minor >= 2",
            ));
        }
        let b = sec.bytes;
        if b.len() < 64 {
            return Err(FormatError::SectionMalformed("MULTI_VEC sub-header < 64B"));
        }
        let version = read_u16_le(b, 0)?;
        let reserved0 = read_u16_le(b, 2)?;
        let dim = read_u32_le(b, 4)?;
        let padded_dim = read_u32_le(b, 8)?;
        let max_tokens_per_doc = read_u32_le(b, 12)?;
        let num_chunks = read_u32_le(b, 16)?;
        let reserved1 = read_u32_le(b, 20)?;
        let total_tokens = read_u64_le(b, 24)?;
        let reserved2 = slice_at(b, 32, 32)?;

        if version != 1 || reserved0 != 0 || reserved1 != 0 || reserved2.iter().any(|&x| x != 0) {
            return Err(FormatError::SectionMalformed(
                "MULTI_VEC invalid version or non-zero reserved",
            ));
        }
        if dim == 0 || max_tokens_per_doc == 0 {
            return Err(FormatError::SectionMalformed(
                "MULTI_VEC dim and max_tokens_per_doc must be > 0",
            ));
        }
        let expected_pdim =
            dim.div_ceil(64)
                .checked_mul(64)
                .ok_or(FormatError::SectionMalformed(
                    "MULTI_VEC padded_dim overflow",
                ))?;
        if padded_dim != expected_pdim {
            return Err(FormatError::SectionMalformed(
                "MULTI_VEC padded_dim mismatch",
            ));
        }
        if (padded_dim as usize) > kr_kernels::MAX_MAXSIM_DIM {
            return Err(FormatError::SectionMalformed(
                "MULTI_VEC padded_dim exceeds MAX_MAXSIM_DIM",
            ));
        }
        if num_chunks != self.header.num_chunks {
            return Err(FormatError::SectionMalformed(
                "MULTI_VEC num_chunks mismatch",
            ));
        }
        if total_tokens != sec.count || u64::from(dim) != sec.aux {
            return Err(FormatError::SectionMalformed(
                "MULTI_VEC section table count/aux mismatch",
            ));
        }

        let n_offsets = usize::try_from(num_chunks)
            .ok()
            .and_then(|n| n.checked_add(1))
            .ok_or(FormatError::SectionMalformed(
                "MULTI_VEC offsets count overflow",
            ))?;
        let offsets_len = n_offsets
            .checked_mul(8)
            .ok_or(FormatError::SectionMalformed(
                "MULTI_VEC offsets bytes overflow",
            ))?;
        let total_tok_usize = usize::try_from(total_tokens)
            .map_err(|_| FormatError::SectionMalformed("MULTI_VEC total_tokens overflow"))?;
        let pdim_usize = usize::try_from(padded_dim)
            .map_err(|_| FormatError::SectionMalformed("MULTI_VEC padded_dim overflow"))?;
        let dim_usize = usize::try_from(dim)
            .map_err(|_| FormatError::SectionMalformed("MULTI_VEC dim overflow"))?;
        let scales_len = total_tok_usize
            .checked_mul(4)
            .ok_or(FormatError::SectionMalformed(
                "MULTI_VEC scales bytes overflow",
            ))?;
        let vecs_len =
            total_tok_usize
                .checked_mul(pdim_usize)
                .ok_or(FormatError::SectionMalformed(
                    "MULTI_VEC vecs bytes overflow",
                ))?;
        let expected_len = 64usize
            .checked_add(offsets_len)
            .and_then(|v| v.checked_add(scales_len))
            .and_then(|v| v.checked_add(vecs_len))
            .ok_or(FormatError::SectionMalformed(
                "MULTI_VEC total len overflow",
            ))?;
        if b.len() != expected_len {
            return Err(FormatError::SectionMalformed(
                "MULTI_VEC payload length mismatch",
            ));
        }

        let offsets_bytes = slice_at(b, 64, offsets_len)?;
        let scales_off = 64usize
            .checked_add(offsets_len)
            .ok_or(FormatError::SectionMalformed(
                "MULTI_VEC scales off overflow",
            ))?;
        let scales_bytes = slice_at(b, scales_off, scales_len)?;
        let vecs_off = scales_off
            .checked_add(scales_len)
            .ok_or(FormatError::SectionMalformed("MULTI_VEC vecs off overflow"))?;
        let vecs_bytes = slice_at(b, vecs_off, vecs_len)?;

        // Validate offsets: first == 0, non-decreasing, per-doc <= max_tokens_per_doc, last == total_tokens
        let mut prev = read_u64_le(offsets_bytes, 0)?;
        if prev != 0 {
            return Err(FormatError::SectionMalformed("MULTI_VEC offsets[0] != 0"));
        }
        let max_tok_u64 = u64::from(max_tokens_per_doc);
        for i in 1..n_offsets {
            let cur = read_u64_le(offsets_bytes, i * 8)?;
            if cur < prev {
                return Err(FormatError::SectionMalformed(
                    "MULTI_VEC offsets non-monotonic",
                ));
            }
            if cur - prev > max_tok_u64 {
                return Err(FormatError::SectionMalformed(
                    "MULTI_VEC doc token count exceeds max_tokens_per_doc",
                ));
            }
            prev = cur;
        }
        if prev != total_tokens {
            return Err(FormatError::SectionMalformed(
                "MULTI_VEC final offset != total_tokens",
            ));
        }

        // Validate scales (finite and strictly positive)
        for ti in 0..total_tok_usize {
            let sc = read_f32_le(scales_bytes, ti * 4)?;
            if !sc.is_finite() || sc <= 0.0 {
                return Err(FormatError::SectionMalformed(
                    "MULTI_VEC invalid token scale",
                ));
            }
        }

        // Validate i8 range (-128 forbidden) and zero padding
        for ti in 0..total_tok_usize {
            let row_off = ti
                .checked_mul(pdim_usize)
                .ok_or(FormatError::SectionMalformed("MULTI_VEC row overflow"))?;
            let row = slice_at(vecs_bytes, row_off, pdim_usize)?;
            for &raw in row.get(..dim_usize).unwrap_or(&[]) {
                if (raw as i8) == i8::MIN {
                    return Err(FormatError::SectionMalformed("MULTI_VEC -128 component"));
                }
            }
            for &pad in row.get(dim_usize..).unwrap_or(&[]) {
                if pad != 0 {
                    return Err(FormatError::SectionMalformed("MULTI_VEC non-zero padding"));
                }
            }
        }

        Ok(Some(MultiVecView {
            header: MultiVecHeader {
                version,
                dim,
                padded_dim,
                max_tokens_per_doc,
                num_chunks,
                total_tokens,
            },
            offsets_bytes,
            scales_bytes,
            vecs_bytes,
        }))
    }
}

fn parse_envelope(data: &[u8]) -> Result<(SegmentHeader, Vec<SectionEntry>, u32), FormatError> {
    if data.len() < HEADER_LEN + FOOTER_LEN {
        return Err(FormatError::TooSmall);
    }
    if slice_at(data, 0, 8)? != HEADER_MAGIC {
        return Err(FormatError::BadMagic);
    }
    let major = read_u16_le(data, 8)?;
    if major == 0 || major > 1 {
        return Err(FormatError::UnsupportedVersion(major));
    }
    let minor = read_u16_le(data, 10)?;
    let flags = read_u32_le(data, 12)?;
    let segment_id = read_u64_le(data, 16)?;
    let created_ms = read_u64_le(data, 24)?;
    let num_chunks = read_u32_le(data, 32)?;
    let num_sections = read_u32_le(data, 36)?;
    let table_offset = read_u64_le(data, 40)?;
    let table_length = read_u64_le(data, 48)?;
    let header_crc = read_u32_le(data, 56)?;

    if crc32c(0, slice_at(data, 0, 56)?) != header_crc {
        return Err(FormatError::HeaderCorrupt("header CRC32C mismatch"));
    }
    if table_offset != HEADER_LEN as u64 {
        return Err(FormatError::HeaderCorrupt("table_offset != 128"));
    }
    let expected_tlen = u64::from(num_sections)
        .checked_mul(SECTION_ENTRY_LEN as u64)
        .ok_or(FormatError::HeaderCorrupt("table_length overflow"))?;
    if table_length != expected_tlen {
        return Err(FormatError::HeaderCorrupt("table_length mismatch"));
    }
    let body_end = data.len() - FOOTER_LEN;
    let table_end = usize::try_from(
        table_offset
            .checked_add(table_length)
            .ok_or(FormatError::HeaderCorrupt("table_end overflow"))?,
    )
    .map_err(|_| FormatError::HeaderCorrupt("table_end exceeds usize"))?;
    if table_end > body_end {
        return Err(FormatError::HeaderCorrupt(
            "section table extends past footer",
        ));
    }

    // Footer validation
    let footer_off = body_end;
    if slice_at(data, footer_off, 8)? != FOOTER_MAGIC {
        return Err(FormatError::BadMagic);
    }
    let total_length = read_u64_le(data, footer_off + 8)?;
    let file_crc32c = read_u32_le(data, footer_off + 16)?;
    let footer_crc = read_u32_le(data, footer_off + 20)?;
    if total_length != data.len() as u64 {
        return Err(FormatError::FooterCorrupt("total_length mismatch"));
    }
    if crc32c(0, slice_at(data, footer_off, 20)?) != footer_crc {
        return Err(FormatError::FooterCorrupt("footer CRC32C mismatch"));
    }
    if slice_at(data, footer_off + 24, 8)? != [0u8; 8] {
        return Err(FormatError::FooterCorrupt("non-zero footer reserved"));
    }

    // Section table validation
    let mut sections = Vec::with_capacity(num_sections as usize);
    let mut prev_type: Option<u32> = None;
    let mut prev_end: u64 = table_end as u64;
    for i in 0..(num_sections as usize) {
        let off = HEADER_LEN + i * SECTION_ENTRY_LEN;
        let sec_type = read_u32_le(data, off)?;
        let s_flags = read_u32_le(data, off + 4)?;
        let s_offset = read_u64_le(data, off + 8)?;
        let s_length = read_u64_le(data, off + 16)?;
        let s_crc = read_u32_le(data, off + 24)?;
        let s_count = read_u64_le(data, off + 32)?;
        let s_aux = read_u64_le(data, off + 40)?;

        if let Some(pt) = prev_type {
            if sec_type <= pt {
                return Err(FormatError::SectionTableInvalid(
                    "section types not strictly ascending",
                ));
            }
        }
        prev_type = Some(sec_type);

        if s_offset % 64 != 0 || s_offset < prev_end {
            return Err(FormatError::SectionTableInvalid(
                "unaligned or overlapping section offset",
            ));
        }
        let s_end = s_offset
            .checked_add(s_length)
            .ok_or(FormatError::SectionTableInvalid("section end overflow"))?;
        if s_end > body_end as u64 {
            return Err(FormatError::SectionTableInvalid(
                "section extends past footer",
            ));
        }
        prev_end = s_end;

        if sec_type == SEC_MULTI_VEC && minor < 2 {
            return Err(FormatError::SectionMalformed(
                "SEC_MULTI_VEC requires header.minor >= 2",
            ));
        }
        sections.push(SectionEntry {
            sec_type,
            flags: s_flags,
            offset: s_offset,
            length: s_length,
            crc32c: s_crc,
            count: s_count,
            aux: s_aux,
        });
    }

    Ok((
        SegmentHeader {
            major,
            minor,
            flags,
            segment_id,
            created_ms,
            num_chunks,
            num_sections,
        },
        sections,
        file_crc32c,
    ))
}
