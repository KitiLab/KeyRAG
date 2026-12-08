use std::fs;
use std::path::Path;

use kr_format::{crc32c, FormatError, Mmap};

pub const KRM_MAGIC: [u8; 4] = *b"KRM1";
pub const KRM_VERSION: u32 = 1;
pub const KRM_VERSION_2: u32 = 2;
pub const KRM_HEADER_SIZE: usize = 64;
pub const KRM_ENTRY_SIZE: usize = 80;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum DType {
    F32 = 0,
    F16 = 1,
    I8 = 2,
    Bytes = 3,
}

impl DType {
    fn from_u32(v: u32) -> Result<Self, FormatError> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::I8),
            3 => Ok(Self::Bytes),
            _ => Err(FormatError::SectionMalformed("unknown krm dtype")),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorDesc {
    pub name: String,
    pub dtype: DType,
    pub ndim: u32,
    pub dims: [u32; 4],
    pub offset: u64,
    pub length: u64,
    pub crc32c: u32,
}

pub struct KrmWriter {
    version: u32,
    tensors: Vec<(String, DType, Vec<u32>, Vec<u8>)>,
}

impl Default for KrmWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl KrmWriter {
    pub fn new() -> Self {
        Self {
            version: KRM_VERSION,
            tensors: Vec::new(),
        }
    }

    pub fn new_v2() -> Self {
        Self {
            version: KRM_VERSION_2,
            tensors: Vec::new(),
        }
    }

    pub fn add_tensor(
        &mut self,
        name: &str,
        dtype: DType,
        dims: &[u32],
        data: Vec<u8>,
    ) -> Result<(), FormatError> {
        if name.is_empty() || name.len() > 32 {
            return Err(FormatError::InvalidInput(
                "tensor name must be 1..=32 bytes",
            ));
        }
        if dims.is_empty() || dims.len() > 4 {
            return Err(FormatError::InvalidInput("ndim must be 1..=4"));
        }
        self.tensors
            .push((name.to_owned(), dtype, dims.to_vec(), data));
        Ok(())
    }

    pub fn build_to_vec(&self) -> Result<Vec<u8>, FormatError> {
        let count = u32::try_from(self.tensors.len())
            .map_err(|_| FormatError::InvalidInput("too many tensors"))?;
        let table_bytes = (self.tensors.len()) * KRM_ENTRY_SIZE;
        let data_start = (KRM_HEADER_SIZE + table_bytes).div_ceil(64) * 64;

        let mut cur_off = data_start;
        let mut descs = Vec::with_capacity(self.tensors.len());
        for (name, dtype, dims_vec, data) in &self.tensors {
            let offset = cur_off as u64;
            let length = data.len() as u64;
            let crc = crc32c(0, data);
            let mut dims = [0u32; 4];
            for (dst, &v) in dims.iter_mut().zip(dims_vec.iter()) {
                *dst = v;
            }
            descs.push(TensorDesc {
                name: name.clone(),
                dtype: *dtype,
                ndim: dims_vec.len() as u32,
                dims,
                offset,
                length,
                crc32c: crc,
            });
            cur_off = (cur_off + data.len()).div_ceil(64) * 64;
        }

        let mut out = vec![0u8; cur_off];
        out[0..4].copy_from_slice(&KRM_MAGIC);
        out[4..8].copy_from_slice(&self.version.to_le_bytes());
        out[8..12].copy_from_slice(&count.to_le_bytes());
        let hcrc = crc32c(0, &out[0..12]);
        out[12..16].copy_from_slice(&hcrc.to_le_bytes());

        for (i, d) in descs.iter().enumerate() {
            let base = KRM_HEADER_SIZE + i * KRM_ENTRY_SIZE;
            let nb = d.name.as_bytes();
            out[base..base + nb.len()].copy_from_slice(nb);
            out[base + 32..base + 36].copy_from_slice(&(d.dtype as u32).to_le_bytes());
            out[base + 36..base + 40].copy_from_slice(&d.ndim.to_le_bytes());
            for j in 0..4 {
                out[base + 40 + j * 4..base + 44 + j * 4].copy_from_slice(&d.dims[j].to_le_bytes());
            }
            out[base + 56..base + 64].copy_from_slice(&d.offset.to_le_bytes());
            out[base + 64..base + 72].copy_from_slice(&d.length.to_le_bytes());
            out[base + 72..base + 76].copy_from_slice(&d.crc32c.to_le_bytes());
        }

        for (d, (_, _, _, data)) in descs.iter().zip(self.tensors.iter()) {
            let s = d.offset as usize;
            let e = s + data.len();
            out[s..e].copy_from_slice(data);
        }

        Ok(out)
    }

    pub fn write_to_file(&self, path: &Path) -> Result<(), FormatError> {
        let bytes = self.build_to_vec()?;
        fs::write(path, &bytes)?;
        Ok(())
    }
}

enum KrmBacking {
    Owned(Vec<u8>),
    Mapped(Mmap),
}

impl KrmBacking {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Owned(v) => v,
            Self::Mapped(m) => m,
        }
    }
}

pub struct KrmModel {
    version: u32,
    backing: KrmBacking,
    tensors: Vec<TensorDesc>,
}

fn r_u32(b: &[u8], off: usize) -> Result<u32, FormatError> {
    let end = off
        .checked_add(4)
        .ok_or(FormatError::SectionMalformed("krm u32 overflow"))?;
    let s = b
        .get(off..end)
        .ok_or(FormatError::SectionMalformed("krm truncated u32"))?;
    let arr: [u8; 4] = s
        .try_into()
        .map_err(|_| FormatError::SectionMalformed("krm u32"))?;
    Ok(u32::from_le_bytes(arr))
}

fn r_u64(b: &[u8], off: usize) -> Result<u64, FormatError> {
    let end = off
        .checked_add(8)
        .ok_or(FormatError::SectionMalformed("krm u64 overflow"))?;
    let s = b
        .get(off..end)
        .ok_or(FormatError::SectionMalformed("krm truncated u64"))?;
    let arr: [u8; 8] = s
        .try_into()
        .map_err(|_| FormatError::SectionMalformed("krm u64"))?;
    Ok(u64::from_le_bytes(arr))
}

impl KrmModel {
    pub fn open(path: &Path) -> Result<Self, FormatError> {
        let mmap = Mmap::open(path)?;
        Self::from_backing(KrmBacking::Mapped(mmap))
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FormatError> {
        Self::from_backing(KrmBacking::Owned(bytes.to_vec()))
    }

    fn from_backing(backing: KrmBacking) -> Result<Self, FormatError> {
        let b = backing.as_slice();
        if b.len() < KRM_HEADER_SIZE {
            return Err(FormatError::TooSmall);
        }
        if b.get(0..4) != Some(&KRM_MAGIC) {
            return Err(FormatError::BadMagic);
        }
        let version = r_u32(b, 4)?;
        if version != KRM_VERSION && version != KRM_VERSION_2 {
            return Err(FormatError::UnsupportedVersion(version as u16));
        }
        let count = r_u32(b, 8)? as usize;
        let hcrc = r_u32(b, 12)?;
        if crc32c(0, &b[0..12]) != hcrc {
            return Err(FormatError::HeaderCorrupt("krm header CRC mismatch"));
        }
        let table_end = KRM_HEADER_SIZE
            .checked_add(
                count
                    .checked_mul(KRM_ENTRY_SIZE)
                    .ok_or(FormatError::SectionMalformed("krm table overflow"))?,
            )
            .ok_or(FormatError::SectionMalformed("krm table end overflow"))?;
        if b.len() < table_end {
            return Err(FormatError::TooSmall);
        }

        let mut tensors = Vec::with_capacity(count);
        for i in 0..count {
            let base = KRM_HEADER_SIZE + i * KRM_ENTRY_SIZE;
            let raw_name = b
                .get(base..base + 32)
                .ok_or(FormatError::SectionMalformed("krm name truncated"))?;
            let nul = raw_name.iter().position(|&c| c == 0).unwrap_or(32);
            let name = std::str::from_utf8(&raw_name[..nul])
                .map_err(|_| FormatError::SectionMalformed("krm tensor name invalid UTF-8"))?
                .to_owned();
            let dtype = DType::from_u32(r_u32(b, base + 32)?)?;
            let ndim = r_u32(b, base + 36)?;
            if ndim == 0 || ndim > 4 {
                return Err(FormatError::SectionMalformed("krm invalid ndim"));
            }
            let dims = [
                r_u32(b, base + 40)?,
                r_u32(b, base + 44)?,
                r_u32(b, base + 48)?,
                r_u32(b, base + 52)?,
            ];
            let offset = r_u64(b, base + 56)?;
            let length = r_u64(b, base + 64)?;
            let crc = r_u32(b, base + 72)?;
            let s = usize::try_from(offset)
                .map_err(|_| FormatError::SectionMalformed("krm offset overflow"))?;
            let l = usize::try_from(length)
                .map_err(|_| FormatError::SectionMalformed("krm length overflow"))?;
            let e = s
                .checked_add(l)
                .ok_or(FormatError::SectionMalformed("krm payload overflow"))?;
            if e > b.len() || !s.is_multiple_of(64) {
                return Err(FormatError::SectionMalformed(
                    "krm tensor out of bounds or unaligned",
                ));
            }
            let expected_elems = dims[..ndim as usize]
                .iter()
                .try_fold(1usize, |acc, &d| (d as usize).checked_mul(acc));
            let expected_bytes = expected_elems.and_then(|n| match dtype {
                DType::F32 => n.checked_mul(4),
                DType::F16 => n.checked_mul(2),
                DType::I8 => Some(n),
                DType::Bytes => None,
            });
            if let Some(exp) = expected_bytes {
                if l != exp {
                    return Err(FormatError::SectionMalformed(
                        "krm tensor byte length mismatch",
                    ));
                }
            }
            if tensors.iter().any(|t: &TensorDesc| t.name == name) {
                return Err(FormatError::SectionMalformed("duplicate krm tensor name"));
            }
            if tensors.iter().any(|t: &TensorDesc| {
                let ts = t.offset as usize;
                let te = ts + (t.length as usize);
                s < te && ts < e
            }) {
                return Err(FormatError::SectionMalformed(
                    "overlapping krm tensor payloads",
                ));
            }
            tensors.push(TensorDesc {
                name,
                dtype,
                ndim,
                dims,
                offset,
                length,
                crc32c: crc,
            });
        }

        Ok(Self {
            version,
            backing,
            tensors,
        })
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn verify_all(&self) -> Result<(), FormatError> {
        let b = self.backing.as_slice();
        for (idx, t) in self.tensors.iter().enumerate() {
            let s = t.offset as usize;
            let e = s + (t.length as usize);
            let slice = b
                .get(s..e)
                .ok_or(FormatError::SectionMalformed("krm payload out of bounds"))?;
            if crc32c(0, slice) != t.crc32c {
                return Err(FormatError::SectionCrcMismatch(idx as u32));
            }
        }
        Ok(())
    }

    pub fn tensor(&self, name: &str) -> Option<(&TensorDesc, &[u8])> {
        let b = self.backing.as_slice();
        for t in &self.tensors {
            if t.name == name {
                let s = t.offset as usize;
                let e = s + (t.length as usize);
                return b.get(s..e).map(|slice| (t, slice));
            }
        }
        None
    }
}
