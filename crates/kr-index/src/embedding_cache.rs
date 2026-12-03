use std::fs;
use std::path::Path;

use kr_format::FormatError;

#[derive(Debug, Clone)]
pub struct EmbeddingCache {
    pub dimension: usize,
    pub doc_ids: Vec<String>,
    pub doc_vectors: Vec<f32>,
    pub query_ids: Vec<String>,
    pub query_vectors: Vec<f32>,
}

fn parse_dimension(meta_json: &str) -> Result<usize, FormatError> {
    let key = "\"dimension\"";
    let idx = meta_json
        .find(key)
        .ok_or(FormatError::SectionMalformed("meta.json missing dimension"))?;
    let rest = meta_json
        .get(idx + key.len()..)
        .ok_or(FormatError::SectionMalformed("meta.json truncated"))?;
    let colon = rest
        .find(':')
        .ok_or(FormatError::SectionMalformed("meta.json missing colon"))?;
    let after = rest
        .get(colon + 1..)
        .ok_or(FormatError::SectionMalformed("meta.json truncated"))?
        .trim_start();
    let end = after
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(after.len());
    after
        .get(..end)
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&d| d > 0)
        .ok_or(FormatError::SectionMalformed(
            "invalid dimension in meta.json",
        ))
}

fn read_ids(path: &Path) -> Result<Vec<String>, FormatError> {
    let text = fs::read_to_string(path)?;
    Ok(text
        .lines()
        .filter(|l| !l.is_empty())
        .map(str::to_owned)
        .collect())
}

fn read_f32le(path: &Path, dim: usize, expected_rows: usize) -> Result<Vec<f32>, FormatError> {
    let bytes = fs::read(path)?;
    let expected_bytes = expected_rows
        .checked_mul(dim)
        .and_then(|v| v.checked_mul(4))
        .ok_or(FormatError::SectionMalformed("f32le size overflow"))?;
    if bytes.len() != expected_bytes {
        return Err(FormatError::SectionMalformed("f32le byte length mismatch"));
    }
    let mut out = Vec::with_capacity(expected_rows * dim);
    for &arr in bytes.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(arr));
    }
    Ok(out)
}

pub fn load_embedding_cache(cache_dir: &Path) -> Result<EmbeddingCache, FormatError> {
    let meta = fs::read_to_string(cache_dir.join("meta.json"))?;
    let dim = parse_dimension(&meta)?;
    let doc_ids = read_ids(&cache_dir.join("ids.txt"))?;
    let doc_vectors = read_f32le(&cache_dir.join("vectors.f32le"), dim, doc_ids.len())?;
    let query_ids = read_ids(&cache_dir.join("query_ids.txt"))?;
    let query_vectors = read_f32le(&cache_dir.join("query_vectors.f32le"), dim, query_ids.len())?;
    Ok(EmbeddingCache {
        dimension: dim,
        doc_ids,
        doc_vectors,
        query_ids,
        query_vectors,
    })
}

pub fn find_dataset_cache(cache_root: &Path, dataset: &str) -> Option<std::path::PathBuf> {
    let prefix = format!("{dataset}-");
    let entries = fs::read_dir(cache_root).ok()?;
    let mut matches: Vec<std::path::PathBuf> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with(&prefix))
        })
        .collect();
    matches.sort();
    matches.into_iter().next()
}
