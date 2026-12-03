use std::fmt;
use std::io;

#[derive(Debug)]
pub enum FormatError {
    Io(io::Error),
    TooSmall,
    BadMagic,
    UnsupportedVersion(u16),
    HeaderCorrupt(&'static str),
    FooterCorrupt(&'static str),
    FileCrcMismatch,
    SectionTableInvalid(&'static str),
    SectionCrcMismatch(u32),
    MissingSection(u32),
    SectionMalformed(&'static str),
    InvalidInput(&'static str),
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::TooSmall => write!(f, "segment too small"),
            Self::BadMagic => write!(f, "invalid segment magic"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported format major version: {v}"),
            Self::HeaderCorrupt(msg) => write!(f, "corrupt header: {msg}"),
            Self::FooterCorrupt(msg) => write!(f, "corrupt footer: {msg}"),
            Self::FileCrcMismatch => write!(f, "whole-file CRC32C mismatch"),
            Self::SectionTableInvalid(msg) => write!(f, "invalid section table: {msg}"),
            Self::SectionCrcMismatch(t) => write!(f, "section {t} CRC32C mismatch"),
            Self::MissingSection(t) => write!(f, "missing required section {t}"),
            Self::SectionMalformed(msg) => write!(f, "malformed section: {msg}"),
            Self::InvalidInput(msg) => write!(f, "invalid writer input: {msg}"),
        }
    }
}

impl std::error::Error for FormatError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for FormatError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}
