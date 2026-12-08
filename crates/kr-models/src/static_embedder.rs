use std::path::Path;

use kr_format::FormatError;

use crate::krm::{DType, KrmModel};
use crate::wordpiece::{WordPieceScratch, WordPieceTokenizer};

pub struct StaticEmbedScratch {
    wp: WordPieceScratch,
    token_ids: Vec<u32>,
    sum_f32: Vec<f32>,
}

impl StaticEmbedScratch {
    pub fn new(dim: usize) -> Self {
        Self {
            wp: WordPieceScratch::new(),
            token_ids: Vec::with_capacity(512),
            sum_f32: vec![0.0f32; dim],
        }
    }
}

pub struct StaticEmbedder {
    tokenizer: WordPieceTokenizer,
    vocab_size: usize,
    dim: usize,
    embeddings: Vec<i8>,
    scales: Vec<f32>,
    weights: Vec<f32>,
}

impl StaticEmbedder {
    pub fn open(path: &Path) -> Result<Self, FormatError> {
        let model = KrmModel::open(path)?;
        Self::from_krm(&model)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FormatError> {
        let model = KrmModel::from_bytes(bytes)?;
        Self::from_krm(&model)
    }

    pub fn from_krm(model: &KrmModel) -> Result<Self, FormatError> {
        if model.version() != crate::krm::KRM_VERSION {
            return Err(FormatError::UnsupportedVersion(model.version() as u16));
        }
        model.verify_all()?;
        let (_, vocab_bytes) = model
            .tensor("vocab")
            .ok_or(FormatError::MissingSection(0))?;
        let tokenizer = WordPieceTokenizer::from_vocab_tensor(vocab_bytes)?;

        let (emb_desc, emb_bytes) = model
            .tensor("embeddings")
            .ok_or(FormatError::MissingSection(1))?;
        if emb_desc.dtype != DType::I8 || emb_desc.ndim != 2 {
            return Err(FormatError::SectionMalformed(
                "embeddings tensor must be 2D i8",
            ));
        }
        let vocab_size = emb_desc.dims[0] as usize;
        let dim = emb_desc.dims[1] as usize;
        if vocab_size != tokenizer.vocab_size() || emb_bytes.len() != vocab_size * dim {
            return Err(FormatError::SectionMalformed("embeddings shape mismatch"));
        }
        let embeddings: Vec<i8> = emb_bytes.iter().map(|&b| b as i8).collect();

        let (sc_desc, sc_bytes) = model
            .tensor("scales")
            .ok_or(FormatError::MissingSection(2))?;
        if sc_desc.dtype != DType::F32 || sc_bytes.len() != vocab_size * 4 {
            return Err(FormatError::SectionMalformed("scales tensor mismatch"));
        }
        let scales: Vec<f32> = sc_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&a| f32::from_le_bytes(a))
            .collect();

        let weights: Vec<f32> = if let Some((w_desc, w_bytes)) = model.tensor("weights") {
            if w_desc.dtype != DType::F32 || w_bytes.len() != vocab_size * 4 {
                return Err(FormatError::SectionMalformed("weights tensor mismatch"));
            }
            w_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&a| f32::from_le_bytes(a))
                .collect()
        } else {
            vec![1.0f32; vocab_size]
        };

        Ok(Self {
            tokenizer,
            vocab_size,
            dim,
            embeddings,
            scales,
            weights,
        })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn tokenizer(&self) -> &WordPieceTokenizer {
        &self.tokenizer
    }

    /// Embed `text` into `out_f32` (`len == dim`) with zero heap allocation after scratch setup.
    pub fn embed_f32(
        &self,
        text: &str,
        scratch: &mut StaticEmbedScratch,
        out_f32: &mut [f32],
    ) -> Result<(), FormatError> {
        if out_f32.len() < self.dim {
            return Err(FormatError::InvalidInput("out_f32 buffer too small"));
        }
        if scratch.sum_f32.len() < self.dim {
            scratch.sum_f32.resize(self.dim, 0.0);
        }
        scratch.sum_f32[..self.dim].fill(0.0);

        self.tokenizer
            .tokenize_with_scratch(text, &mut scratch.wp, &mut scratch.token_ids);

        let mut total_w = 0.0f32;
        for &tid in &scratch.token_ids {
            let idx = tid as usize;
            if idx >= self.vocab_size {
                continue;
            }
            let factor = self.scales[idx] * self.weights[idx];
            if factor == 0.0 {
                continue;
            }
            let row = &self.embeddings[idx * self.dim..(idx + 1) * self.dim];
            for (acc, &q) in scratch.sum_f32[..self.dim].iter_mut().zip(row.iter()) {
                *acc += (q as f32) * factor;
            }
            total_w += self.weights[idx];
        }

        let dst = &mut out_f32[..self.dim];
        if total_w > 0.0 {
            let mut norm2 = 0.0f32;
            for (d, &s) in dst.iter_mut().zip(scratch.sum_f32[..self.dim].iter()) {
                let v = s / total_w;
                *d = v;
                norm2 += v * v;
            }
            if norm2 > 0.0 {
                let inv = 1.0 / norm2.sqrt();
                for d in dst.iter_mut() {
                    *d *= inv;
                }
            }
        } else {
            dst.fill(0.0);
        }
        Ok(())
    }

    pub fn embed_i8(
        &self,
        text: &str,
        scratch: &mut StaticEmbedScratch,
        out_f32: &mut [f32],
        out_i8: &mut [i8],
    ) -> Result<f32, FormatError> {
        self.embed_f32(text, scratch, out_f32)?;
        let padded_dim = self.dim.div_ceil(64) * 64;
        if out_i8.len() < padded_dim {
            return Err(FormatError::InvalidInput("out_i8 buffer too small"));
        }
        #[cfg(not(miri))]
        {
            kr_kernels::quantize_i8(&out_f32[..self.dim], padded_dim, out_i8)
                .map_err(|_| FormatError::InvalidInput("quantize_i8 failed"))
        }
        #[cfg(miri)]
        {
            let mut max_abs = 0.0f32;
            for &v in &out_f32[..self.dim] {
                let a = v.abs();
                if a.is_finite() && a > max_abs {
                    max_abs = a;
                }
            }
            if max_abs == 0.0 {
                out_i8[..padded_dim].fill(0);
                return Ok(1.0);
            }
            let scale = max_abs / 127.0;
            for (i, dst) in out_i8[..padded_dim].iter_mut().enumerate() {
                let x = out_f32.get(i).copied().unwrap_or(0.0);
                *dst = (x / scale).round().clamp(-127.0, 127.0) as i8;
            }
            Ok(scale)
        }
    }
}
