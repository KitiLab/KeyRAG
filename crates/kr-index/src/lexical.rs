use std::collections::BTreeMap;

use kr_format::{FormatError, Segment, SegmentBuilder};

pub const SEC_DOC_LEN: u32 = 4;
pub const SEC_DICT: u32 = 5;
pub const SEC_TERM_META: u32 = 6;
pub const SEC_POSTINGS: u32 = 7;
pub const SEC_SEG_META: u32 = 13;

pub const DEFAULT_HASH_SEED: u64 = 0x517c_c1b7_2722_0a95;
pub const BLOCK_SIZE: usize = 128;

#[inline]
pub fn fmix64_fnv1a64(bytes: &[u8], seed: u64) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ seed;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3u64);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccdu64);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53u64);
    h ^= h >> 33;
    h
}

#[inline]
fn bit_width(max_val: u32) -> u8 {
    if max_val == 0 {
        0
    } else {
        (32 - max_val.leading_zeros()) as u8
    }
}

pub fn bitpack_u32(vals: &[u32], width: u8, out: &mut Vec<u8>) {
    if width == 0 || vals.is_empty() {
        return;
    }
    let w = width as usize;
    let total_bytes = (vals.len() * w).div_ceil(8);
    let start = out.len();
    out.resize(start + total_bytes, 0);
    let mut bit_pos = 0usize;
    let mask = if w == 32 {
        u64::from(u32::MAX)
    } else {
        (1u64 << w) - 1
    };
    for &v in vals {
        let mut x = u64::from(v) & mask;
        let mut rem = w;
        while rem > 0 {
            let byte_idx = start + (bit_pos >> 3);
            let bit_off = bit_pos & 7;
            let take = rem.min(8 - bit_off);
            let chunk = ((x & ((1u64 << take) - 1)) as u8) << bit_off;
            if let Some(slot) = out.get_mut(byte_idx) {
                *slot |= chunk;
            }
            x >>= take;
            bit_pos += take;
            rem -= take;
        }
    }
}

pub fn bitunpack128_pure(src: &[u8], width: u8, count: usize, out: &mut [u32]) {
    if count == 0 {
        return;
    }
    if width == 0 {
        if let Some(s) = out.get_mut(..count) {
            s.fill(0);
        }
        return;
    }
    let w = width as usize;
    let mut bit_pos = 0usize;
    for dst in out.iter_mut().take(count) {
        let mut val = 0u64;
        let mut got = 0usize;
        while got < w {
            let byte_idx = bit_pos >> 3;
            let bit_off = bit_pos & 7;
            let take = (w - got).min(8 - bit_off);
            let byte = src.get(byte_idx).copied().unwrap_or(0) as u64;
            let mask = (1u64 << take) - 1;
            val |= ((byte >> bit_off) & mask) << got;
            bit_pos += take;
            got += take;
        }
        *dst = val as u32;
    }
}

#[inline]
pub fn decode_block_u32(
    src: &[u8],
    width: u8,
    count: usize,
    out: &mut [u32],
) -> Result<(), FormatError> {
    if width > 32 || count > BLOCK_SIZE || out.len() < count {
        return Err(FormatError::SectionMalformed(
            "invalid bitunpack parameters",
        ));
    }
    let need_bytes = (count * usize::from(width)).div_ceil(8);
    if src.len() < need_bytes {
        return Err(FormatError::SectionMalformed("truncated bitpacked block"));
    }
    #[cfg(miri)]
    {
        bitunpack128_pure(src, width, count, out);
        Ok(())
    }
    #[cfg(not(miri))]
    {
        kr_kernels::bitunpack128(src, width, count, out)
            .map_err(|_| FormatError::SectionMalformed("bitunpack128 kernel failed"))
    }
}

#[inline]
pub fn prefix_sum_u32(buf: &mut [u32], count: usize, initial: u32) -> Result<(), FormatError> {
    if count == 0 {
        return Ok(());
    }
    #[cfg(miri)]
    {
        let mut acc = initial;
        for v in buf.iter_mut().take(count) {
            acc = acc.wrapping_add(*v);
            *v = acc;
        }
        Ok(())
    }
    #[cfg(not(miri))]
    {
        let slice = buf
            .get_mut(..count)
            .ok_or(FormatError::SectionMalformed("prefix_sum buffer too small"))?;
        kr_kernels::prefix_sum(slice, initial);
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TermMeta {
    pub postings_offset: u64,
    pub df: u32,
    pub postings_len: u32,
    pub skip_count: u32,
    pub term_offset: u32,
    pub term_len: u16,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkipEntry {
    pub last_doc_id: u32,
    pub block_offset: u32,
    pub block_max_tf_norm: f32,
}

#[derive(Debug, Clone)]
pub struct BuiltLexicalSections {
    pub dict_bytes: Vec<u8>,
    pub dict_count: u64,
    pub dict_aux: u64,
    pub term_meta_bytes: Vec<u8>,
    pub term_meta_count: u64,
    pub term_meta_aux: u64,
    pub postings_bytes: Vec<u8>,
    pub postings_count: u64,
    pub total_tokens: u64,
    pub avgdl: f64,
}

pub struct LexicalBuilder {
    k1: f32,
    b: f32,
    hash_seed: u64,
    doc_lens: Vec<u32>,
    total_tokens: u64,
    postings: BTreeMap<String, Vec<(u32, u32)>>,
}

impl Default for LexicalBuilder {
    fn default() -> Self {
        Self::new(1.2, 0.75)
    }
}

impl LexicalBuilder {
    pub fn new(k1: f32, b: f32) -> Self {
        Self {
            k1,
            b,
            hash_seed: DEFAULT_HASH_SEED,
            doc_lens: Vec::new(),
            total_tokens: 0,
            postings: BTreeMap::new(),
        }
    }

    pub fn hash_seed(mut self, seed: u64) -> Self {
        self.hash_seed = seed;
        self
    }

    pub fn add_chunk_tokens(&mut self, doc_id: u32, tokens: &[String]) -> Result<(), FormatError> {
        if usize::try_from(doc_id).ok() != Some(self.doc_lens.len()) {
            return Err(FormatError::InvalidInput(
                "doc_id must be sequential starting at 0",
            ));
        }
        let dl = u32::try_from(tokens.len())
            .map_err(|_| FormatError::InvalidInput("too many tokens in chunk"))?;
        self.doc_lens.push(dl);
        self.total_tokens = self
            .total_tokens
            .checked_add(u64::from(dl))
            .ok_or(FormatError::SectionMalformed("total_tokens overflow"))?;

        let mut tf_map: BTreeMap<&str, u32> = BTreeMap::new();
        for tok in tokens {
            let e = tf_map.entry(tok.as_str()).or_insert(0);
            *e = e.saturating_add(1);
        }
        for (term, tf) in tf_map {
            if let Some(list) = self.postings.get_mut(term) {
                list.push((doc_id, tf));
            } else {
                self.postings.insert(term.to_owned(), vec![(doc_id, tf)]);
            }
        }
        Ok(())
    }

    pub fn add_chunk_text(&mut self, doc_id: u32, text: &str) -> Result<u32, FormatError> {
        let tokens = kr_models::analyzer::analyze_to_vec(text);
        let len = u32::try_from(tokens.len())
            .map_err(|_| FormatError::InvalidInput("too many tokens"))?;
        self.add_chunk_tokens(doc_id, &tokens)?;
        Ok(len)
    }

    pub fn num_chunks(&self) -> u32 {
        self.doc_lens.len() as u32
    }

    pub fn total_tokens(&self) -> u64 {
        self.total_tokens
    }

    pub fn build_sections(&self) -> Result<BuiltLexicalSections, FormatError> {
        let n = self.doc_lens.len();
        let avgdl = if n == 0 {
            0.0
        } else {
            (self.total_tokens as f64) / (n as f64)
        };
        let c0 = self.k1 * (1.0 - self.b);
        let c1 = if avgdl > 0.0 {
            (f64::from(self.k1) * f64::from(self.b) / avgdl) as f32
        } else {
            0.0
        };

        let term_count = u32::try_from(self.postings.len())
            .map_err(|_| FormatError::SectionMalformed("term_count overflow"))?;
        let min_table = (usize::try_from(term_count)
            .map_err(|_| FormatError::SectionMalformed("table_size overflow"))?)
        .saturating_mul(2)
        .max(1);
        let table_size = min_table.next_power_of_two();
        let table_size_u32 = u32::try_from(table_size)
            .map_err(|_| FormatError::SectionMalformed("table_size u32 overflow"))?;
        let mask = table_size - 1;
        let mut slots = vec![0u32; table_size];

        let mut term_meta_entries = Vec::with_capacity(self.postings.len() * 32);
        let mut term_pool = Vec::new();
        let mut postings_bytes = Vec::new();

        for (term_id, (term, list)) in self.postings.iter().enumerate() {
            let term_bytes = term.as_bytes();
            let term_len = u16::try_from(term_bytes.len())
                .map_err(|_| FormatError::InvalidInput("term exceeds u16::MAX bytes"))?;
            let term_offset = u32::try_from(term_pool.len())
                .map_err(|_| FormatError::SectionMalformed("term_pool offset overflow"))?;
            term_pool.extend_from_slice(term_bytes);

            // Insert into open-addressing hash table
            let h = fmix64_fnv1a64(term_bytes, self.hash_seed);
            let mut idx = (h as usize) & mask;
            loop {
                let slot = slots.get_mut(idx).ok_or(FormatError::SectionMalformed(
                    "dict slot index out of bounds",
                ))?;
                if *slot == 0 {
                    *slot = (term_id as u32) + 1;
                    break;
                }
                idx = (idx + 1) & mask;
            }

            let df = u32::try_from(list.len())
                .map_err(|_| FormatError::SectionMalformed("df overflow"))?;
            let postings_offset = postings_bytes.len() as u64;

            let n_blocks = list.len().div_ceil(BLOCK_SIZE);
            let skip_count = u32::try_from(n_blocks)
                .map_err(|_| FormatError::SectionMalformed("skip_count overflow"))?;

            let mut skip_buf = Vec::with_capacity(n_blocks * 12);
            let mut blocks_buf = Vec::new();
            let mut prev_doc = 0u32;

            for chunk in list.chunks(BLOCK_SIZE) {
                let block_offset = u32::try_from(blocks_buf.len())
                    .map_err(|_| FormatError::SectionMalformed("block_offset overflow"))?;
                let mut deltas = Vec::with_capacity(chunk.len());
                let mut tfs_m1 = Vec::with_capacity(chunk.len());
                let mut max_delta = 0u32;
                let mut max_tf_m1 = 0u32;
                let mut block_max = 0.0f32;
                let mut last_doc = 0u32;

                for &(doc_id, tf) in chunk {
                    let delta = doc_id.saturating_sub(prev_doc);
                    prev_doc = doc_id;
                    last_doc = doc_id;
                    deltas.push(delta);
                    if delta > max_delta {
                        max_delta = delta;
                    }
                    let tf_m1 = tf.saturating_sub(1);
                    tfs_m1.push(tf_m1);
                    if tf_m1 > max_tf_m1 {
                        max_tf_m1 = tf_m1;
                    }
                    let dl = self.doc_lens.get(doc_id as usize).copied().unwrap_or(0) as f32;
                    let tf_f = tf as f32;
                    let norm = tf_f * (self.k1 + 1.0) / (tf_f + c0 + c1 * dl);
                    if norm > block_max {
                        block_max = norm;
                    }
                }

                let dw = bit_width(max_delta);
                let tw = bit_width(max_tf_m1);
                blocks_buf.push(dw);
                bitpack_u32(&deltas, dw, &mut blocks_buf);
                blocks_buf.push(tw);
                bitpack_u32(&tfs_m1, tw, &mut blocks_buf);

                skip_buf.extend_from_slice(&last_doc.to_le_bytes());
                skip_buf.extend_from_slice(&block_offset.to_le_bytes());
                skip_buf.extend_from_slice(&block_max.to_le_bytes());
            }

            postings_bytes.extend_from_slice(&skip_buf);
            postings_bytes.extend_from_slice(&blocks_buf);
            let postings_len = u32::try_from(skip_buf.len() + blocks_buf.len())
                .map_err(|_| FormatError::SectionMalformed("postings_len overflow"))?;

            // TermMetaEntry (32 bytes)
            term_meta_entries.extend_from_slice(&postings_offset.to_le_bytes());
            term_meta_entries.extend_from_slice(&df.to_le_bytes());
            term_meta_entries.extend_from_slice(&postings_len.to_le_bytes());
            term_meta_entries.extend_from_slice(&skip_count.to_le_bytes());
            term_meta_entries.extend_from_slice(&term_offset.to_le_bytes());
            term_meta_entries.extend_from_slice(&term_len.to_le_bytes());
            term_meta_entries.extend_from_slice(&0u16.to_le_bytes());
            term_meta_entries.extend_from_slice(&0u32.to_le_bytes());
        }

        let mut dict_bytes = Vec::with_capacity(16 + table_size * 4);
        dict_bytes.extend_from_slice(&term_count.to_le_bytes());
        dict_bytes.extend_from_slice(&table_size_u32.to_le_bytes());
        dict_bytes.extend_from_slice(&self.hash_seed.to_le_bytes());
        for s in slots {
            dict_bytes.extend_from_slice(&s.to_le_bytes());
        }

        let pool_len = u64::try_from(term_pool.len())
            .map_err(|_| FormatError::SectionMalformed("term_pool len overflow"))?;
        let mut term_meta_bytes = Vec::with_capacity(term_meta_entries.len() + term_pool.len());
        term_meta_bytes.extend_from_slice(&term_meta_entries);
        term_meta_bytes.extend_from_slice(&term_pool);

        Ok(BuiltLexicalSections {
            dict_bytes,
            dict_count: u64::from(term_count),
            dict_aux: u64::from(table_size_u32),
            term_meta_bytes,
            term_meta_count: u64::from(term_count),
            term_meta_aux: pool_len,
            postings_bytes,
            postings_count: u64::from(term_count),
            total_tokens: self.total_tokens,
            avgdl,
        })
    }

    pub fn write_into_segment_builder(&self, sb: &mut SegmentBuilder) -> Result<(), FormatError> {
        let built = self.build_sections()?;
        sb.add_raw_section(
            SEC_DICT,
            0,
            built.dict_count,
            built.dict_aux,
            built.dict_bytes,
        );
        sb.add_raw_section(
            SEC_TERM_META,
            0,
            built.term_meta_count,
            built.term_meta_aux,
            built.term_meta_bytes,
        );
        sb.add_raw_section(
            SEC_POSTINGS,
            0,
            built.postings_count,
            0,
            built.postings_bytes,
        );
        Ok(())
    }
}

#[inline]
fn read_u16_le(b: &[u8], off: usize) -> Result<u16, FormatError> {
    let end = off
        .checked_add(2)
        .ok_or(FormatError::SectionMalformed("u16 offset overflow"))?;
    let s = b
        .get(off..end)
        .ok_or(FormatError::SectionMalformed("truncated u16"))?;
    let arr: [u8; 2] = s
        .try_into()
        .map_err(|_| FormatError::SectionMalformed("truncated u16"))?;
    Ok(u16::from_le_bytes(arr))
}

#[inline]
fn read_u32_le(b: &[u8], off: usize) -> Result<u32, FormatError> {
    let end = off
        .checked_add(4)
        .ok_or(FormatError::SectionMalformed("u32 offset overflow"))?;
    let s = b
        .get(off..end)
        .ok_or(FormatError::SectionMalformed("truncated u32"))?;
    let arr: [u8; 4] = s
        .try_into()
        .map_err(|_| FormatError::SectionMalformed("truncated u32"))?;
    Ok(u32::from_le_bytes(arr))
}

#[inline]
fn read_u64_le(b: &[u8], off: usize) -> Result<u64, FormatError> {
    let end = off
        .checked_add(8)
        .ok_or(FormatError::SectionMalformed("u64 offset overflow"))?;
    let s = b
        .get(off..end)
        .ok_or(FormatError::SectionMalformed("truncated u64"))?;
    let arr: [u8; 8] = s
        .try_into()
        .map_err(|_| FormatError::SectionMalformed("truncated u64"))?;
    Ok(u64::from_le_bytes(arr))
}

#[inline]
fn read_f32_le(b: &[u8], off: usize) -> Result<f32, FormatError> {
    Ok(f32::from_bits(read_u32_le(b, off)?))
}

pub struct LexicalReader<'a> {
    num_chunks: u32,
    term_count: u32,
    table_size: u32,
    hash_seed: u64,
    dict_slots: &'a [u8],
    term_meta_entries: &'a [u8],
    term_pool: &'a [u8],
    postings: &'a [u8],
    doc_lens_bytes: &'a [u8],
    pub k1: f32,
    pub b: f32,
    pub total_tokens: u64,
    pub avgdl: f64,
}

impl<'a> LexicalReader<'a> {
    pub fn from_segment(seg: &'a Segment) -> Result<Self, FormatError> {
        let meta = seg
            .seg_meta()?
            .ok_or(FormatError::MissingSection(SEC_SEG_META))?;
        Self::from_segment_with_bm25(seg, meta.k1, meta.b, meta.total_tokens, meta.avg_dl)
    }

    pub fn from_segment_with_bm25(
        seg: &'a Segment,
        k1: f32,
        b: f32,
        total_tokens: u64,
        avgdl: f64,
    ) -> Result<Self, FormatError> {
        let dict_sec = seg
            .raw_section(SEC_DICT)
            .ok_or(FormatError::MissingSection(SEC_DICT))?;
        let tm_sec = seg
            .raw_section(SEC_TERM_META)
            .ok_or(FormatError::MissingSection(SEC_TERM_META))?;
        let post_sec = seg
            .raw_section(SEC_POSTINGS)
            .ok_or(FormatError::MissingSection(SEC_POSTINGS))?;
        let dl_sec = seg
            .raw_section(SEC_DOC_LEN)
            .ok_or(FormatError::MissingSection(SEC_DOC_LEN))?;

        let db = dict_sec.bytes;
        if db.len() < 16 {
            return Err(FormatError::SectionMalformed("DICT header too short"));
        }
        let term_count = read_u32_le(db, 0)?;
        let table_size = read_u32_le(db, 4)?;
        let hash_seed = read_u64_le(db, 8)?;
        if table_size == 0 || !table_size.is_power_of_two() {
            return Err(FormatError::SectionMalformed(
                "DICT table_size not power of 2",
            ));
        }
        let slots_bytes = usize::try_from(table_size)
            .ok()
            .and_then(|t| t.checked_mul(4))
            .ok_or(FormatError::SectionMalformed("DICT slots overflow"))?;
        let dict_slots = db
            .get(16..16 + slots_bytes)
            .ok_or(FormatError::SectionMalformed("DICT slots truncated"))?;

        let entries_bytes = usize::try_from(term_count)
            .ok()
            .and_then(|t| t.checked_mul(32))
            .ok_or(FormatError::SectionMalformed("TERM_META entries overflow"))?;
        let term_meta_entries = tm_sec
            .bytes
            .get(..entries_bytes)
            .ok_or(FormatError::SectionMalformed("TERM_META entries truncated"))?;
        let term_pool = tm_sec
            .bytes
            .get(entries_bytes..)
            .ok_or(FormatError::SectionMalformed("TERM_META pool truncated"))?;

        let num_chunks = seg.num_chunks();
        let expected_dl = usize::try_from(num_chunks)
            .ok()
            .and_then(|n| n.checked_mul(4))
            .ok_or(FormatError::SectionMalformed("DOC_LEN overflow"))?;
        let doc_lens_bytes = dl_sec
            .bytes
            .get(..expected_dl)
            .ok_or(FormatError::SectionMalformed("DOC_LEN truncated"))?;

        Ok(Self {
            num_chunks,
            term_count,
            table_size,
            hash_seed,
            dict_slots,
            term_meta_entries,
            term_pool,
            postings: post_sec.bytes,
            doc_lens_bytes,
            k1,
            b,
            total_tokens,
            avgdl,
        })
    }

    pub fn num_chunks(&self) -> u32 {
        self.num_chunks
    }

    pub fn term_count(&self) -> u32 {
        self.term_count
    }

    #[inline]
    pub fn doc_len(&self, doc_id: u32) -> u32 {
        let off = (doc_id as usize) * 4;
        read_u32_le(self.doc_lens_bytes, off).unwrap_or(0)
    }

    pub fn fill_doc_lens(&self, out: &mut Vec<u32>) -> Result<(), FormatError> {
        out.clear();
        let n = self.num_chunks as usize;
        if out.capacity() < n {
            out.reserve(n - out.capacity());
        }
        for &arr in self.doc_lens_bytes.as_chunks::<4>().0 {
            out.push(u32::from_le_bytes(arr));
        }
        Ok(())
    }

    pub fn term_skip_entry(
        &self,
        meta: TermMeta,
        block_idx: u32,
    ) -> Result<SkipEntry, FormatError> {
        if block_idx >= meta.skip_count {
            return Err(FormatError::SectionMalformed(
                "skip block_idx out of bounds",
            ));
        }
        let p_off = usize::try_from(meta.postings_offset)
            .map_err(|_| FormatError::SectionMalformed("postings_offset overflow"))?;
        let off = p_off
            .checked_add((block_idx as usize) * 12)
            .ok_or(FormatError::SectionMalformed("skip entry offset overflow"))?;
        Ok(SkipEntry {
            last_doc_id: read_u32_le(self.postings, off)?,
            block_offset: read_u32_le(self.postings, off + 4)?,
            block_max_tf_norm: read_f32_le(self.postings, off + 8)?,
        })
    }

    pub fn term_blocks_slice(&self, meta: TermMeta) -> Result<&'a [u8], FormatError> {
        let p_off = usize::try_from(meta.postings_offset)
            .map_err(|_| FormatError::SectionMalformed("postings_offset overflow"))?;
        let p_end = p_off
            .checked_add(meta.postings_len as usize)
            .ok_or(FormatError::SectionMalformed("postings end overflow"))?;
        let skip_bytes = (meta.skip_count as usize)
            .checked_mul(12)
            .ok_or(FormatError::SectionMalformed("skip_bytes overflow"))?;
        let b_start = p_off
            .checked_add(skip_bytes)
            .ok_or(FormatError::SectionMalformed("blocks start overflow"))?;
        if b_start > p_end {
            return Err(FormatError::SectionMalformed(
                "skip table exceeds postings_len",
            ));
        }
        self.postings
            .get(b_start..p_end)
            .ok_or(FormatError::SectionMalformed(
                "postings blocks out of bounds",
            ))
    }

    pub fn term_meta(&self, term_id: u32) -> Result<TermMeta, FormatError> {
        if term_id >= self.term_count {
            return Err(FormatError::SectionMalformed("term_id out of bounds"));
        }
        let off = (term_id as usize) * 32;
        Ok(TermMeta {
            postings_offset: read_u64_le(self.term_meta_entries, off)?,
            df: read_u32_le(self.term_meta_entries, off + 8)?,
            postings_len: read_u32_le(self.term_meta_entries, off + 12)?,
            skip_count: read_u32_le(self.term_meta_entries, off + 16)?,
            term_offset: read_u32_le(self.term_meta_entries, off + 20)?,
            term_len: read_u16_le(self.term_meta_entries, off + 24)?,
        })
    }

    pub fn term_bytes(&self, meta: TermMeta) -> Result<&'a [u8], FormatError> {
        let start = meta.term_offset as usize;
        let end = start
            .checked_add(meta.term_len as usize)
            .ok_or(FormatError::SectionMalformed("term range overflow"))?;
        self.term_pool
            .get(start..end)
            .ok_or(FormatError::SectionMalformed("term bytes out of bounds"))
    }

    pub fn lookup_term(&self, term: &str) -> Option<TermMeta> {
        if self.term_count == 0 {
            return None;
        }
        let key = term.as_bytes();
        let h = fmix64_fnv1a64(key, self.hash_seed);
        let mask = (self.table_size as usize) - 1;
        let mut idx = (h as usize) & mask;
        for _ in 0..self.table_size {
            let slot = read_u32_le(self.dict_slots, idx * 4).ok()?;
            if slot == 0 {
                return None;
            }
            let tid = slot - 1;
            let meta = self.term_meta(tid).ok()?;
            if self.term_bytes(meta).ok()? == key {
                return Some(meta);
            }
            idx = (idx + 1) & mask;
        }
        None
    }

    pub fn postings_iter(&self, meta: TermMeta) -> Result<PostingsIter<'a>, FormatError> {
        let p_off = usize::try_from(meta.postings_offset)
            .map_err(|_| FormatError::SectionMalformed("postings_offset overflow"))?;
        let p_len = meta.postings_len as usize;
        let p_end = p_off
            .checked_add(p_len)
            .ok_or(FormatError::SectionMalformed("postings end overflow"))?;
        let term_slice = self
            .postings
            .get(p_off..p_end)
            .ok_or(FormatError::SectionMalformed(
                "postings slice out of bounds",
            ))?;
        let skip_bytes = (meta.skip_count as usize)
            .checked_mul(12)
            .ok_or(FormatError::SectionMalformed("skip table overflow"))?;
        let skip_slice = term_slice
            .get(..skip_bytes)
            .ok_or(FormatError::SectionMalformed("skip table truncated"))?;
        let blocks_slice = term_slice
            .get(skip_bytes..)
            .ok_or(FormatError::SectionMalformed("postings blocks truncated"))?;

        let expected_blocks = if meta.df == 0 {
            0
        } else {
            (meta.df as usize).div_ceil(BLOCK_SIZE)
        };
        if (meta.skip_count as usize) != expected_blocks {
            return Err(FormatError::SectionMalformed("skip_count mismatch with df"));
        }

        let mut iter = PostingsIter {
            df: meta.df,
            skip_count: meta.skip_count,
            skip_slice,
            blocks_slice,
            cur_block: 0,
            block_len: 0,
            pos_in_block: 0,
            doc_ids: [0u32; BLOCK_SIZE],
            tfs: [0u32; BLOCK_SIZE],
            cur_block_max: 0.0,
            exhausted: meta.df == 0,
        };
        if !iter.exhausted {
            iter.load_block(0)?;
        }
        Ok(iter)
    }
}

pub struct PostingsIter<'a> {
    df: u32,
    skip_count: u32,
    skip_slice: &'a [u8],
    blocks_slice: &'a [u8],
    cur_block: u32,
    block_len: usize,
    pos_in_block: usize,
    doc_ids: [u32; BLOCK_SIZE],
    tfs: [u32; BLOCK_SIZE],
    cur_block_max: f32,
    exhausted: bool,
}

impl<'a> PostingsIter<'a> {
    pub fn df(&self) -> u32 {
        self.df
    }

    pub fn skip_entry(&self, block_idx: u32) -> Result<SkipEntry, FormatError> {
        if block_idx >= self.skip_count {
            return Err(FormatError::SectionMalformed(
                "skip block_idx out of bounds",
            ));
        }
        let off = (block_idx as usize) * 12;
        Ok(SkipEntry {
            last_doc_id: read_u32_le(self.skip_slice, off)?,
            block_offset: read_u32_le(self.skip_slice, off + 4)?,
            block_max_tf_norm: read_f32_le(self.skip_slice, off + 8)?,
        })
    }

    fn load_block(&mut self, block_idx: u32) -> Result<(), FormatError> {
        if block_idx >= self.skip_count {
            self.exhausted = true;
            return Ok(());
        }
        let entry = self.skip_entry(block_idx)?;
        let prev_last = if block_idx == 0 {
            0
        } else {
            self.skip_entry(block_idx - 1)?.last_doc_id
        };
        let remaining = (self.df as usize).saturating_sub((block_idx as usize) * BLOCK_SIZE);
        let m = remaining.min(BLOCK_SIZE);
        if m == 0 {
            self.exhausted = true;
            return Ok(());
        }

        let b_off = entry.block_offset as usize;
        let block = self
            .blocks_slice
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
        let tw = *block
            .get(tw_off)
            .ok_or(FormatError::SectionMalformed("missing tf_width"))?;
        let t_bytes = (m * usize::from(tw)).div_ceil(8);
        let t_slice = block
            .get(tw_off + 1..tw_off + 1 + t_bytes)
            .ok_or(FormatError::SectionMalformed("truncated tf block"))?;
        decode_block_u32(t_slice, tw, m, &mut self.tfs)?;
        for v in self.tfs.iter_mut().take(m) {
            *v = v.saturating_add(1);
        }

        self.cur_block = block_idx;
        self.block_len = m;
        self.pos_in_block = 0;
        self.cur_block_max = entry.block_max_tf_norm;
        self.exhausted = false;
        Ok(())
    }

    #[inline]
    pub fn cur_doc(&self) -> Option<u32> {
        if self.exhausted {
            None
        } else {
            self.doc_ids.get(self.pos_in_block).copied()
        }
    }

    #[inline]
    pub fn cur_tf(&self) -> u32 {
        self.tfs.get(self.pos_in_block).copied().unwrap_or(0)
    }

    #[inline]
    pub fn cur_block_max_tf_norm(&self) -> f32 {
        self.cur_block_max
    }

    #[inline]
    pub fn advance(&mut self) -> Result<bool, FormatError> {
        if self.exhausted {
            return Ok(false);
        }
        self.pos_in_block += 1;
        if self.pos_in_block < self.block_len {
            return Ok(true);
        }
        if self.cur_block + 1 >= self.skip_count {
            self.exhausted = true;
            return Ok(false);
        }
        self.load_block(self.cur_block + 1)?;
        Ok(!self.exhausted)
    }

    pub fn skip_to(&mut self, target: u32) -> Result<bool, FormatError> {
        if self.exhausted {
            return Ok(false);
        }
        if let Some(cur) = self.cur_doc() {
            if cur >= target {
                return Ok(true);
            }
        }
        // Jump across blocks using skip entries if target > current block's last_doc_id
        let mut blk = self.cur_block;
        let cur_last = self.skip_entry(blk)?.last_doc_id;
        if target > cur_last {
            // Binary search skip_entries[blk+1 .. skip_count] for first last_doc_id >= target
            let mut lo = blk + 1;
            let mut hi = self.skip_count;
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                let last = self.skip_entry(mid)?.last_doc_id;
                if last < target {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            if lo >= self.skip_count {
                self.exhausted = true;
                return Ok(false);
            }
            blk = lo;
            self.load_block(blk)?;
        }

        // Advance within current block (binary search or linear scan over <= 128 items)
        let slice = self
            .doc_ids
            .get(self.pos_in_block..self.block_len)
            .ok_or(FormatError::SectionMalformed("block slice out of bounds"))?;
        let rel = slice.partition_point(|&d| d < target);
        self.pos_in_block += rel;
        if self.pos_in_block >= self.block_len {
            self.exhausted = true;
            return Ok(false);
        }
        Ok(true)
    }
}

#[derive(Debug, Clone)]
pub struct IndexLexicalStats {
    pub n_docs: u64,
    pub total_tokens: u64,
    pub avgdl: f64,
    pub k1: f32,
    pub b: f32,
}

impl IndexLexicalStats {
    pub fn from_readers(readers: &[LexicalReader<'_>]) -> Self {
        let mut n_docs = 0u64;
        let mut total_tokens = 0u64;
        let mut k1 = 1.2f32;
        let mut b = 0.75f32;
        if let Some(first) = readers.first() {
            k1 = first.k1;
            b = first.b;
        }
        for r in readers {
            n_docs = n_docs.saturating_add(u64::from(r.num_chunks()));
            total_tokens = total_tokens.saturating_add(r.total_tokens);
        }
        let avgdl = if n_docs == 0 {
            0.0
        } else {
            (total_tokens as f64) / (n_docs as f64)
        };
        Self {
            n_docs,
            total_tokens,
            avgdl,
            k1,
            b,
        }
    }

    pub fn term_dfs(&self, readers: &[LexicalReader<'_>], terms: &[&str]) -> Vec<u64> {
        let mut dfs = vec![0u64; terms.len()];
        for r in readers {
            for (i, &t) in terms.iter().enumerate() {
                if let Some(meta) = r.lookup_term(t) {
                    if let Some(slot) = dfs.get_mut(i) {
                        *slot = slot.saturating_add(u64::from(meta.df));
                    }
                }
            }
        }
        dfs
    }

    #[inline]
    pub fn bm25_idf(&self, df: u64) -> f32 {
        if self.n_docs == 0 || df == 0 {
            return 0.0;
        }
        let n = self.n_docs as f64;
        let df_f = df as f64;
        (1.0 + (n - df_f + 0.5) / (df_f + 0.5)).ln() as f32
    }
}
