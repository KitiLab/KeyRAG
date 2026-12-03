//! Roaring-style compressed bitmap with Array (<=4096 u16s) and Bitmap (1024 x u64) containers.

use crate::error::FormatError;
use crate::mmap_views::{read_u16_le, read_u32_le, read_u64_le};

const ARRAY_MAX_CARD: usize = 4096;
const BITMAP_WORDS: usize = 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
enum Container {
    Array(Vec<u16>),
    Bitmap(Box<[u64; BITMAP_WORDS]>),
}

impl Container {
    fn cardinality(&self) -> usize {
        match self {
            Self::Array(v) => v.len(),
            Self::Bitmap(b) => b.iter().map(|w| w.count_ones() as usize).sum(),
        }
    }

    fn contains(&self, low: u16) -> bool {
        match self {
            Self::Array(v) => v.binary_search(&low).is_ok(),
            Self::Bitmap(b) => {
                let w = usize::from(low >> 6);
                let bit = u32::from(low & 63);
                b.get(w).is_some_and(|&word| ((word >> bit) & 1) != 0)
            }
        }
    }

    fn to_bitmap(&self) -> Box<[u64; BITMAP_WORDS]> {
        match self {
            Self::Bitmap(b) => b.clone(),
            Self::Array(v) => {
                let mut words = Box::new([0u64; BITMAP_WORDS]);
                for &low in v {
                    let w = usize::from(low >> 6);
                    if let Some(slot) = words.get_mut(w) {
                        *slot |= 1u64 << (low & 63);
                    }
                }
                words
            }
        }
    }

    fn normalize(words: Box<[u64; BITMAP_WORDS]>) -> Option<Self> {
        let card: usize = words.iter().map(|w| w.count_ones() as usize).sum();
        if card == 0 {
            None
        } else if card <= ARRAY_MAX_CARD {
            let mut arr = Vec::with_capacity(card);
            for (wi, &word) in words.iter().enumerate() {
                let mut w = word;
                let base = (wi * 64) as u16;
                while w != 0 {
                    let tz = w.trailing_zeros() as u16;
                    arr.push(base + tz);
                    w &= w - 1;
                }
            }
            Some(Self::Array(arr))
        } else {
            Some(Self::Bitmap(words))
        }
    }

    fn add(&mut self, low: u16) -> bool {
        match self {
            Self::Array(v) => match v.binary_search(&low) {
                Ok(_) => false,
                Err(pos) => {
                    if v.len() < ARRAY_MAX_CARD {
                        v.insert(pos, low);
                        true
                    } else {
                        let mut words = Box::new([0u64; BITMAP_WORDS]);
                        for &item in v.iter() {
                            if let Some(slot) = words.get_mut(usize::from(item >> 6)) {
                                *slot |= 1u64 << (item & 63);
                            }
                        }
                        if let Some(slot) = words.get_mut(usize::from(low >> 6)) {
                            *slot |= 1u64 << (low & 63);
                        }
                        *self = Self::Bitmap(words);
                        true
                    }
                }
            },
            Self::Bitmap(b) => {
                let w = usize::from(low >> 6);
                let mask = 1u64 << (low & 63);
                if let Some(slot) = b.get_mut(w) {
                    let was = (*slot & mask) != 0;
                    *slot |= mask;
                    !was
                } else {
                    false
                }
            }
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RoaringBitmap {
    chunks: Vec<(u16, Container)>,
}

impl RoaringBitmap {
    pub fn new() -> Self {
        Self { chunks: Vec::new() }
    }

    pub fn add(&mut self, val: u32) -> bool {
        let hi = (val >> 16) as u16;
        let lo = (val & 0xFFFF) as u16;
        match self.chunks.binary_search_by_key(&hi, |(k, _)| *k) {
            Ok(idx) => self.chunks.get_mut(idx).is_some_and(|(_, c)| c.add(lo)),
            Err(pos) => {
                self.chunks.insert(pos, (hi, Container::Array(vec![lo])));
                true
            }
        }
    }

    pub fn contains(&self, val: u32) -> bool {
        let hi = (val >> 16) as u16;
        let lo = (val & 0xFFFF) as u16;
        self.chunks
            .binary_search_by_key(&hi, |(k, _)| *k)
            .ok()
            .and_then(|idx| self.chunks.get(idx))
            .is_some_and(|(_, c)| c.contains(lo))
    }

    pub fn cardinality(&self) -> u64 {
        self.chunks
            .iter()
            .map(|(_, c)| c.cardinality() as u64)
            .sum()
    }

    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    pub fn for_each<F: FnMut(u32)>(&self, mut f: F) {
        for (hi, c) in &self.chunks {
            let base = u32::from(*hi) << 16;
            match c {
                Container::Array(v) => {
                    for &lo in v {
                        f(base | u32::from(lo));
                    }
                }
                Container::Bitmap(b) => {
                    for (wi, &word) in b.iter().enumerate() {
                        let mut w = word;
                        let wbase = base | ((wi as u32) * 64);
                        while w != 0 {
                            let tz = w.trailing_zeros();
                            f(wbase + tz);
                            w &= w - 1;
                        }
                    }
                }
            }
        }
    }

    pub fn iter(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.cardinality() as usize);
        self.for_each(|v| out.push(v));
        out
    }

    pub fn and(&self, other: &Self) -> Self {
        let mut out = Vec::new();
        let (mut i, mut j) = (0usize, 0usize);
        while let (Some((ha, ca)), Some((hb, cb))) = (self.chunks.get(i), other.chunks.get(j)) {
            if ha < hb {
                i += 1;
            } else if hb < ha {
                j += 1;
            } else {
                let wa = ca.to_bitmap();
                let wb = cb.to_bitmap();
                let mut res = Box::new([0u64; BITMAP_WORDS]);
                for idx in 0..BITMAP_WORDS {
                    if let (Some(r), Some(&a), Some(&b)) =
                        (res.get_mut(idx), wa.get(idx), wb.get(idx))
                    {
                        *r = a & b;
                    }
                }
                if let Some(c) = Container::normalize(res) {
                    out.push((*ha, c));
                }
                i += 1;
                j += 1;
            }
        }
        Self { chunks: out }
    }

    pub fn or(&self, other: &Self) -> Self {
        let mut out = Vec::new();
        let (mut i, mut j) = (0usize, 0usize);
        while i < self.chunks.len() || j < other.chunks.len() {
            match (self.chunks.get(i), other.chunks.get(j)) {
                (Some((ha, ca)), Some((hb, cb))) if ha == hb => {
                    let wa = ca.to_bitmap();
                    let wb = cb.to_bitmap();
                    let mut res = Box::new([0u64; BITMAP_WORDS]);
                    for idx in 0..BITMAP_WORDS {
                        if let (Some(r), Some(&a), Some(&b)) =
                            (res.get_mut(idx), wa.get(idx), wb.get(idx))
                        {
                            *r = a | b;
                        }
                    }
                    if let Some(c) = Container::normalize(res) {
                        out.push((*ha, c));
                    }
                    i += 1;
                    j += 1;
                }
                (Some((ha, ca)), Some((hb, _))) if ha < hb => {
                    out.push((*ha, ca.clone()));
                    i += 1;
                }
                (_, Some((hb, cb))) => {
                    out.push((*hb, cb.clone()));
                    j += 1;
                }
                (Some((ha, ca)), None) => {
                    out.push((*ha, ca.clone()));
                    i += 1;
                }
                (None, None) => break,
            }
        }
        Self { chunks: out }
    }

    pub fn andnot(&self, other: &Self) -> Self {
        let mut out = Vec::new();
        let (mut i, mut j) = (0usize, 0usize);
        while let Some((ha, ca)) = self.chunks.get(i) {
            match other.chunks.get(j) {
                Some((hb, _)) if hb < ha => {
                    j += 1;
                }
                Some((hb, cb)) if hb == ha => {
                    let wa = ca.to_bitmap();
                    let wb = cb.to_bitmap();
                    let mut res = Box::new([0u64; BITMAP_WORDS]);
                    for idx in 0..BITMAP_WORDS {
                        if let (Some(r), Some(&a), Some(&b)) =
                            (res.get_mut(idx), wa.get(idx), wb.get(idx))
                        {
                            *r = a & !b;
                        }
                    }
                    if let Some(c) = Container::normalize(res) {
                        out.push((*ha, c));
                    }
                    i += 1;
                    j += 1;
                }
                _ => {
                    out.push((*ha, ca.clone()));
                    i += 1;
                }
            }
        }
        Self { chunks: out }
    }

    pub fn to_dense_bitset(&self, num_bits: usize) -> Vec<u64> {
        let n_words = num_bits.div_ceil(64);
        let mut words = vec![0u64; n_words];
        for id in self.iter() {
            let idx = id as usize;
            if idx < num_bits {
                if let Some(slot) = words.get_mut(idx >> 6) {
                    *slot |= 1u64 << (idx & 63);
                }
            }
        }
        words
    }

    pub fn from_dense_bitset(words: &[u64], num_bits: usize) -> Self {
        let mut bm = Self::new();
        for (wi, &word) in words.iter().enumerate() {
            let mut w = word;
            let base = wi * 64;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                let idx = base + tz;
                if idx < num_bits {
                    bm.add(idx as u32);
                }
                w &= w - 1;
            }
        }
        bm
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(self.chunks.len() as u32).to_le_bytes());
        for (hi, c) in &self.chunks {
            let card = c.cardinality();
            let ctype: u8 = match c {
                Container::Array(_) => 1,
                Container::Bitmap(_) => 2,
            };
            out.extend_from_slice(&hi.to_le_bytes());
            out.push(ctype);
            out.push(0);
            out.extend_from_slice(&((card - 1) as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
        }
        for (_, c) in &self.chunks {
            match c {
                Container::Array(v) => {
                    for &lo in v {
                        out.extend_from_slice(&lo.to_le_bytes());
                    }
                }
                Container::Bitmap(b) => {
                    for &w in b.iter() {
                        out.extend_from_slice(&w.to_le_bytes());
                    }
                }
            }
        }
        out
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, FormatError> {
        let n_containers = read_u32_le(data, 0)? as usize;
        let header_bytes = 4usize
            .checked_add(
                n_containers
                    .checked_mul(8)
                    .ok_or(FormatError::SectionMalformed("bitmap header overflow"))?,
            )
            .ok_or(FormatError::SectionMalformed("bitmap header overflow"))?;
        if data.len() < header_bytes {
            return Err(FormatError::SectionMalformed("truncated bitmap header"));
        }

        let mut meta = Vec::with_capacity(n_containers);
        let mut prev_hi: Option<u16> = None;
        let mut cursor = header_bytes;
        for i in 0..n_containers {
            let off = 4 + i * 8;
            let hi = read_u16_le(data, off)?;
            if let Some(phi) = prev_hi {
                if hi <= phi {
                    return Err(FormatError::SectionMalformed(
                        "bitmap high keys not strictly ascending",
                    ));
                }
            }
            prev_hi = Some(hi);
            let ctype = *data
                .get(off + 2)
                .ok_or(FormatError::SectionMalformed("bitmap ctype oob"))?;
            let card = usize::from(read_u16_le(data, off + 4)?) + 1;
            let payload_len = match ctype {
                1 => {
                    if card > ARRAY_MAX_CARD {
                        return Err(FormatError::SectionMalformed(
                            "array container cardinality > 4096",
                        ));
                    }
                    card * 2
                }
                2 => {
                    if card <= ARRAY_MAX_CARD {
                        return Err(FormatError::SectionMalformed(
                            "bitmap container cardinality <= 4096",
                        ));
                    }
                    BITMAP_WORDS * 8
                }
                _ => {
                    return Err(FormatError::SectionMalformed(
                        "unknown bitmap container type",
                    ))
                }
            };
            let next = cursor
                .checked_add(payload_len)
                .ok_or(FormatError::SectionMalformed("bitmap payload overflow"))?;
            if next > data.len() {
                return Err(FormatError::SectionMalformed(
                    "truncated bitmap container payload",
                ));
            }
            meta.push((hi, ctype, card, cursor, next));
            cursor = next;
        }
        if cursor != data.len() {
            return Err(FormatError::SectionMalformed("trailing bytes in bitmap"));
        }

        let mut chunks = Vec::with_capacity(n_containers);
        for (hi, ctype, card, start, _) in meta {
            if ctype == 1 {
                let mut arr = Vec::with_capacity(card);
                let mut prev_lo: Option<u16> = None;
                for k in 0..card {
                    let lo = read_u16_le(data, start + k * 2)?;
                    if let Some(plo) = prev_lo {
                        if lo <= plo {
                            return Err(FormatError::SectionMalformed(
                                "array container values not strictly ascending",
                            ));
                        }
                    }
                    prev_lo = Some(lo);
                    arr.push(lo);
                }
                chunks.push((hi, Container::Array(arr)));
            } else {
                let mut words = Box::new([0u64; BITMAP_WORDS]);
                let mut actual_card = 0usize;
                for wi in 0..BITMAP_WORDS {
                    let w = read_u64_le(data, start + wi * 8)?;
                    actual_card += w.count_ones() as usize;
                    if let Some(slot) = words.get_mut(wi) {
                        *slot = w;
                    }
                }
                if actual_card != card {
                    return Err(FormatError::SectionMalformed(
                        "bitmap container popcount mismatch",
                    ));
                }
                chunks.push((hi, Container::Bitmap(words)));
            }
        }
        Ok(Self { chunks })
    }
}
