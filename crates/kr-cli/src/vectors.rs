//! Vector sources for the index and query commands.
//!
//! The CLI can take the vectors of a corpus from three places: an embedding
//! cache directory, a static embedding model, or the corpus records
//! themselves. At most one of the first two may be given.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use kr_index::embedding_cache::load_embedding_cache;
use kr_models::static_embedder::{StaticEmbedScratch, StaticEmbedder};

use crate::CliError;

/// Where the vectors of a corpus come from.
pub enum VectorSource {
    /// Vectors read from an embedding cache directory, matched by document id.
    Cache {
        /// The embedding dimension.
        dim: usize,
        /// Document id to vector.
        by_id: BTreeMap<String, Vec<f32>>,
    },
    /// Vectors produced by a static embedding model.
    Static {
        /// The loaded model.
        embedder: StaticEmbedder,
        /// The embedding dimension.
        dim: usize,
    },
    /// Vectors carried inside the corpus records.
    Inline,
}

impl VectorSource {
    /// Builds the vector source described by the command line.
    pub fn resolve(cache_dir: Option<&str>, model: Option<&str>) -> Result<Self, CliError> {
        match (cache_dir, model) {
            (Some(_), Some(_)) => Err(CliError::Usage(
                "--vectors and --static-model are mutually exclusive".to_string(),
            )),
            (Some(dir), None) => {
                let path = PathBuf::from(dir);
                let cache = load_embedding_cache(&path).map_err(|e| {
                    CliError::Data(format!("cannot read the embedding cache at {dir}: {e}"))
                })?;
                let mut by_id = BTreeMap::new();
                for (i, id) in cache.doc_ids.iter().enumerate() {
                    let start = i * cache.dimension;
                    let end = start + cache.dimension;
                    let vec = match cache.doc_vectors.get(start..end) {
                        Some(v) => v.to_vec(),
                        None => {
                            return Err(CliError::Data(format!(
                                "the embedding cache at {dir} is missing the vector for {id}"
                            )))
                        }
                    };
                    by_id.insert(id.clone(), vec);
                }
                Ok(Self::Cache {
                    dim: cache.dimension,
                    by_id,
                })
            }
            (None, Some(model)) => {
                let embedder = StaticEmbedder::open(Path::new(model)).map_err(|e| {
                    CliError::Data(format!("cannot read the static model at {model}: {e}"))
                })?;
                let dim = embedder.dim();
                Ok(Self::Static { embedder, dim })
            }
            (None, None) => Ok(Self::Inline),
        }
    }

    /// The embedding dimension of this source, when it is known upfront.
    pub fn dimension(&self) -> Option<usize> {
        match self {
            Self::Inline => None,
            Self::Cache { dim, .. } => Some(*dim),
            Self::Static { dim, .. } => Some(*dim),
        }
    }

    /// The vector of a document, when this source has one.
    pub fn vector_for(
        &self,
        id: &str,
        text: &str,
        inline: Option<&[f32]>,
        scratch: &mut StaticEmbedScratch,
        out: &mut Vec<f32>,
    ) -> Result<Option<Vec<f32>>, CliError> {
        match self {
            Self::Inline => Ok(inline.map(|v| v.to_vec())),
            Self::Cache { by_id, .. } => Ok(by_id.get(id).cloned()),
            Self::Static { embedder, dim } => {
                out.resize(*dim, 0.0);
                embedder
                    .embed_f32(text, scratch, out.as_mut_slice())
                    .map_err(|e| CliError::Runtime(format!("static embedding failed: {e}")))?;
                Ok(Some(out.clone()))
            }
        }
    }
}

/// Reads a query vector from a file.
///
/// The file is either a JSON array of numbers or a raw little-endian f32
/// vector. The dimension is taken from the file.
pub fn read_vector_file(path: &Path) -> Result<Vec<f32>, CliError> {
    let bytes = std::fs::read(path)
        .map_err(|e| CliError::Runtime(format!("cannot read {}: {e}", path.display())))?;
    let text = String::from_utf8_lossy(&bytes);
    let trimmed = text.trim();
    if trimmed.starts_with('[') {
        let value = kr_ingest::parse_json(trimmed).map_err(CliError::from)?;
        let items = value
            .as_array()
            .ok_or_else(|| CliError::Data("vector file must hold a JSON array".to_string()))?;
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            let x = item
                .as_f64()
                .ok_or_else(|| CliError::Data("vector file must hold only numbers".to_string()))?;
            out.push(x as f32);
        }
        Ok(out)
    } else {
        if bytes.len() % 4 != 0 {
            return Err(CliError::Data(
                "raw vector file length is not a multiple of four bytes".to_string(),
            ));
        }
        let (chunks, _rest) = bytes.as_chunks::<4>();
        Ok(chunks
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect())
    }
}
