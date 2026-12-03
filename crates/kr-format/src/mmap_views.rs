//! Bounds-checked little-endian primitive readers for untrusted segment bytes.

use crate::error::FormatError;

pub fn slice_at(data: &[u8], offset: usize, len: usize) -> Result<&[u8], FormatError> {
    let end = offset
        .checked_add(len)
        .ok_or(FormatError::SectionMalformed("offset + length overflow"))?;
    data.get(offset..end)
        .ok_or(FormatError::SectionMalformed("slice out of bounds"))
}

pub fn read_u16_le(data: &[u8], offset: usize) -> Result<u16, FormatError> {
    let b = slice_at(data, offset, 2)?;
    let arr: [u8; 2] = b
        .try_into()
        .map_err(|_| FormatError::SectionMalformed("u16"))?;
    Ok(u16::from_le_bytes(arr))
}

pub fn read_u32_le(data: &[u8], offset: usize) -> Result<u32, FormatError> {
    let b = slice_at(data, offset, 4)?;
    let arr: [u8; 4] = b
        .try_into()
        .map_err(|_| FormatError::SectionMalformed("u32"))?;
    Ok(u32::from_le_bytes(arr))
}

pub fn read_u64_le(data: &[u8], offset: usize) -> Result<u64, FormatError> {
    let b = slice_at(data, offset, 8)?;
    let arr: [u8; 8] = b
        .try_into()
        .map_err(|_| FormatError::SectionMalformed("u64"))?;
    Ok(u64::from_le_bytes(arr))
}

pub fn read_i64_le(data: &[u8], offset: usize) -> Result<i64, FormatError> {
    let b = slice_at(data, offset, 8)?;
    let arr: [u8; 8] = b
        .try_into()
        .map_err(|_| FormatError::SectionMalformed("i64"))?;
    Ok(i64::from_le_bytes(arr))
}

pub fn read_f32_le(data: &[u8], offset: usize) -> Result<f32, FormatError> {
    let b = slice_at(data, offset, 4)?;
    let arr: [u8; 4] = b
        .try_into()
        .map_err(|_| FormatError::SectionMalformed("f32"))?;
    Ok(f32::from_le_bytes(arr))
}

pub fn read_f64_le(data: &[u8], offset: usize) -> Result<f64, FormatError> {
    let b = slice_at(data, offset, 8)?;
    let arr: [u8; 8] = b
        .try_into()
        .map_err(|_| FormatError::SectionMalformed("f64"))?;
    Ok(f64::from_le_bytes(arr))
}
