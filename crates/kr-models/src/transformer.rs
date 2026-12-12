use std::path::Path;

use kr_format::FormatError;
use kr_kernels::{
    f32_gelu_inplace, f32_layernorm, f32_matmul_nt, f32_sdpa, i8_matmul_q, quantize_i8,
    quantize_i8_rows,
};

use crate::krm::{DType, KrmModel, KRM_VERSION_2};
use crate::wordpiece::{WordPieceScratch, WordPieceTokenizer};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantizationMode {
    None,
    Int8PerChannel,
}

#[derive(Debug, Clone)]
pub struct TransformerConfig {
    pub architecture: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub layer_norm_eps: f32,
    pub max_position_embeddings: usize,
    pub max_seq_length: usize,
    pub type_vocab_size: usize,
    pub vocab_size: usize,
    pub pad_token_id: u32,
    pub quantization: QuantizationMode,
}

impl TransformerConfig {
    pub fn from_manifest_bytes(bytes: &[u8]) -> Result<Self, FormatError> {
        let text = std::str::from_utf8(bytes)
            .map_err(|_| FormatError::SectionMalformed("manifest invalid UTF-8"))?;
        let mut format_version: Option<u32> = None;
        let mut architecture: Option<String> = None;
        let mut hidden_size: Option<usize> = None;
        let mut num_hidden_layers: Option<usize> = None;
        let mut num_attention_heads: Option<usize> = None;
        let mut intermediate_size: Option<usize> = None;
        let mut hidden_act: Option<String> = None;
        let mut layer_norm_eps: Option<f32> = None;
        let mut max_position_embeddings: Option<usize> = None;
        let mut max_seq_length: Option<usize> = None;
        let mut type_vocab_size: Option<usize> = None;
        let mut vocab_size: Option<usize> = None;
        let mut pad_token_id: Option<u32> = None;
        let mut pooling: Option<String> = None;
        let mut normalize: Option<String> = None;
        let mut quantization: Option<QuantizationMode> = None;

        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let (k, v) = line
                .split_once('=')
                .ok_or(FormatError::SectionMalformed("manifest line missing '='"))?;
            match k.trim() {
                "format_version" => {
                    format_version =
                        Some(v.trim().parse::<u32>().map_err(|_| {
                            FormatError::SectionMalformed("manifest format_version")
                        })?);
                }
                "architecture" => architecture = Some(v.trim().to_owned()),
                "hidden_size" => {
                    hidden_size = Some(
                        v.trim()
                            .parse::<usize>()
                            .map_err(|_| FormatError::SectionMalformed("manifest hidden_size"))?,
                    );
                }
                "num_hidden_layers" => {
                    num_hidden_layers = Some(v.trim().parse::<usize>().map_err(|_| {
                        FormatError::SectionMalformed("manifest num_hidden_layers")
                    })?);
                }
                "num_attention_heads" => {
                    num_attention_heads = Some(v.trim().parse::<usize>().map_err(|_| {
                        FormatError::SectionMalformed("manifest num_attention_heads")
                    })?);
                }
                "intermediate_size" => {
                    intermediate_size = Some(v.trim().parse::<usize>().map_err(|_| {
                        FormatError::SectionMalformed("manifest intermediate_size")
                    })?);
                }
                "hidden_act" => hidden_act = Some(v.trim().to_owned()),
                "layer_norm_eps" => {
                    layer_norm_eps =
                        Some(v.trim().parse::<f32>().map_err(|_| {
                            FormatError::SectionMalformed("manifest layer_norm_eps")
                        })?);
                }
                "max_position_embeddings" => {
                    max_position_embeddings = Some(v.trim().parse::<usize>().map_err(|_| {
                        FormatError::SectionMalformed("manifest max_position_embeddings")
                    })?);
                }
                "max_seq_length" => {
                    max_seq_length =
                        Some(v.trim().parse::<usize>().map_err(|_| {
                            FormatError::SectionMalformed("manifest max_seq_length")
                        })?);
                }
                "type_vocab_size" => {
                    type_vocab_size =
                        Some(v.trim().parse::<usize>().map_err(|_| {
                            FormatError::SectionMalformed("manifest type_vocab_size")
                        })?);
                }
                "vocab_size" => {
                    vocab_size = Some(
                        v.trim()
                            .parse::<usize>()
                            .map_err(|_| FormatError::SectionMalformed("manifest vocab_size"))?,
                    );
                }
                "pad_token_id" => {
                    pad_token_id = Some(
                        v.trim()
                            .parse::<u32>()
                            .map_err(|_| FormatError::SectionMalformed("manifest pad_token_id"))?,
                    );
                }
                "pooling" => pooling = Some(v.trim().to_owned()),
                "normalize" => normalize = Some(v.trim().to_owned()),
                "quantization" => {
                    quantization = Some(match v.trim() {
                        "none" => QuantizationMode::None,
                        "int8_per_channel" => QuantizationMode::Int8PerChannel,
                        _ => {
                            return Err(FormatError::SectionMalformed(
                                "unsupported quantization mode",
                            ))
                        }
                    });
                }
                _ => {}
            }
        }

        if format_version != Some(2) {
            return Err(FormatError::SectionMalformed(
                "manifest format_version != 2",
            ));
        }
        let architecture =
            architecture.ok_or(FormatError::SectionMalformed("missing architecture"))?;
        if architecture != "bert" {
            return Err(FormatError::SectionMalformed("unsupported architecture"));
        }
        if hidden_act.as_deref() != Some("gelu") {
            return Err(FormatError::SectionMalformed("unsupported hidden_act"));
        }
        if pooling.as_deref() != Some("mean") || normalize.as_deref() != Some("l2") {
            return Err(FormatError::SectionMalformed(
                "unsupported pooling/normalize",
            ));
        }

        let hidden_size =
            hidden_size.ok_or(FormatError::SectionMalformed("missing hidden_size"))?;
        let num_hidden_layers =
            num_hidden_layers.ok_or(FormatError::SectionMalformed("missing num_hidden_layers"))?;
        let num_attention_heads = num_attention_heads
            .ok_or(FormatError::SectionMalformed("missing num_attention_heads"))?;
        let intermediate_size =
            intermediate_size.ok_or(FormatError::SectionMalformed("missing intermediate_size"))?;
        let layer_norm_eps =
            layer_norm_eps.ok_or(FormatError::SectionMalformed("missing layer_norm_eps"))?;
        let max_position_embeddings = max_position_embeddings.ok_or(
            FormatError::SectionMalformed("missing max_position_embeddings"),
        )?;
        let max_seq_length =
            max_seq_length.ok_or(FormatError::SectionMalformed("missing max_seq_length"))?;
        let type_vocab_size =
            type_vocab_size.ok_or(FormatError::SectionMalformed("missing type_vocab_size"))?;
        let vocab_size = vocab_size.ok_or(FormatError::SectionMalformed("missing vocab_size"))?;
        let pad_token_id =
            pad_token_id.ok_or(FormatError::SectionMalformed("missing pad_token_id"))?;
        let quantization =
            quantization.ok_or(FormatError::SectionMalformed("missing quantization"))?;

        if hidden_size == 0
            || num_hidden_layers == 0
            || num_attention_heads == 0
            || !hidden_size.is_multiple_of(num_attention_heads)
            || intermediate_size == 0
            || max_seq_length == 0
            || max_seq_length > max_position_embeddings
            || type_vocab_size == 0
            || vocab_size == 0
            || !layer_norm_eps.is_finite()
            || layer_norm_eps <= 0.0
        {
            return Err(FormatError::SectionMalformed(
                "invalid transformer dimensions",
            ));
        }

        Ok(Self {
            architecture,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            intermediate_size,
            layer_norm_eps,
            max_position_embeddings,
            max_seq_length,
            type_vocab_size,
            vocab_size,
            pad_token_id,
            quantization,
        })
    }
}

enum LinearWeights {
    F32(Vec<f32>),
    I8 { weights: Vec<i8>, scales: Vec<f32> },
}

struct LinearLayer {
    out_dim: usize,
    in_dim: usize,
    weights: LinearWeights,
    bias: Vec<f32>,
}

impl LinearLayer {
    fn load(
        model: &KrmModel,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        quant: QuantizationMode,
    ) -> Result<Self, FormatError> {
        let w_name = format!("{prefix}.w");
        let b_name = format!("{prefix}.b");
        let (w_desc, w_bytes) = model
            .tensor(&w_name)
            .ok_or(FormatError::SectionMalformed("missing linear weight"))?;
        if w_desc.ndim != 2
            || w_desc.dims[0] as usize != out_dim
            || w_desc.dims[1] as usize != in_dim
        {
            return Err(FormatError::SectionMalformed(
                "linear weight shape mismatch",
            ));
        }
        let weights = match quant {
            QuantizationMode::None => {
                if w_desc.dtype != DType::F32 {
                    return Err(FormatError::SectionMalformed("expected f32 linear weight"));
                }
                LinearWeights::F32(bytes_to_f32_vec(w_bytes)?)
            }
            QuantizationMode::Int8PerChannel => {
                if w_desc.dtype != DType::I8 {
                    return Err(FormatError::SectionMalformed("expected i8 linear weight"));
                }
                let mut w = Vec::with_capacity(w_bytes.len());
                for &b in w_bytes {
                    let v = b as i8;
                    if v == -128 {
                        return Err(FormatError::SectionMalformed("forbidden -128 in i8 weight"));
                    }
                    w.push(v);
                }
                let s_name = format!("{prefix}.s");
                let (s_desc, s_bytes) = model
                    .tensor(&s_name)
                    .ok_or(FormatError::SectionMalformed("missing linear scale"))?;
                if s_desc.dtype != DType::F32
                    || s_desc.ndim != 1
                    || s_desc.dims[0] as usize != out_dim
                {
                    return Err(FormatError::SectionMalformed("linear scale shape mismatch"));
                }
                LinearWeights::I8 {
                    weights: w,
                    scales: bytes_to_f32_vec(s_bytes)?,
                }
            }
        };

        let (b_desc, b_bytes) = model
            .tensor(&b_name)
            .ok_or(FormatError::SectionMalformed("missing linear bias"))?;
        if b_desc.dtype != DType::F32 || b_desc.ndim != 1 || b_desc.dims[0] as usize != out_dim {
            return Err(FormatError::SectionMalformed("linear bias shape mismatch"));
        }

        Ok(Self {
            out_dim,
            in_dim,
            weights,
            bias: bytes_to_f32_vec(b_bytes)?,
        })
    }

    fn forward(
        &self,
        x: &[f32],
        rows: usize,
        out: &mut [f32],
        scratch_i8: &mut [i8],
        scratch_scales: &mut [f32],
    ) -> Result<(), FormatError> {
        match &self.weights {
            LinearWeights::F32(w) => {
                f32_matmul_nt(x, w, out, rows, self.out_dim, self.in_dim)
                    .map_err(|_| FormatError::SectionMalformed("f32_matmul_nt failed"))?;
                for r in 0..rows {
                    let row = &mut out[r * self.out_dim..(r + 1) * self.out_dim];
                    for (o, &b) in row.iter_mut().zip(self.bias.iter()) {
                        *o += b;
                    }
                }
            }
            LinearWeights::I8 { weights, scales } => {
                quantize_i8_rows(x, rows, self.in_dim, scratch_i8, scratch_scales)
                    .map_err(|_| FormatError::SectionMalformed("quantize_i8_rows failed"))?;
                i8_matmul_q(
                    scratch_i8,
                    scratch_scales,
                    weights,
                    scales,
                    Some(&self.bias),
                    out,
                    rows,
                    self.out_dim,
                    self.in_dim,
                )
                .map_err(|_| FormatError::SectionMalformed("i8_matmul_q failed"))?;
            }
        }
        Ok(())
    }
}

struct TransformerLayer {
    q: LinearLayer,
    k: LinearLayer,
    v: LinearLayer,
    o: LinearLayer,
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    ff1: LinearLayer,
    ff2: LinearLayer,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
}

pub struct TransformerScratch {
    wp: WordPieceScratch,
    token_ids: Vec<u32>,
    hidden: Vec<f32>,
    residual: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    q_head: Vec<f32>,
    k_head: Vec<f32>,
    v_head: Vec<f32>,
    out_head: Vec<f32>,
    sdpa_scores: Vec<f32>,
    ffn: Vec<f32>,
    quant_i8: Vec<i8>,
    quant_scales: Vec<f32>,
    mask_f32: Vec<f32>,
}

impl TransformerScratch {
    pub fn new(cfg: &TransformerConfig) -> Self {
        let s = cfg.max_seq_length;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let hd = h / cfg.num_attention_heads;
        Self {
            wp: WordPieceScratch::new(),
            token_ids: Vec::with_capacity(s),
            hidden: vec![0.0; s * h],
            residual: vec![0.0; s * h],
            q: vec![0.0; s * h],
            k: vec![0.0; s * h],
            v: vec![0.0; s * h],
            attn_out: vec![0.0; s * h],
            q_head: vec![0.0; s * hd],
            k_head: vec![0.0; s * hd],
            v_head: vec![0.0; s * hd],
            out_head: vec![0.0; s * hd],
            sdpa_scores: vec![0.0; s * s],
            ffn: vec![0.0; s * inter],
            quant_i8: vec![0; s * inter.max(h)],
            quant_scales: vec![0.0; s],
            mask_f32: vec![0.0; s],
        }
    }

    pub fn scratch_bytes(&self) -> usize {
        (self.hidden.len()
            + self.residual.len()
            + self.q.len()
            + self.k.len()
            + self.v.len()
            + self.attn_out.len()
            + self.q_head.len()
            + self.k_head.len()
            + self.v_head.len()
            + self.out_head.len()
            + self.sdpa_scores.len()
            + self.ffn.len()
            + self.quant_scales.len()
            + self.mask_f32.len())
            * 4
            + self.quant_i8.len()
            + self.token_ids.capacity() * 4
    }
}

pub struct SmallTransformerEncoder {
    config: TransformerConfig,
    tokenizer: WordPieceTokenizer,
    emb_word: Vec<f32>,
    emb_pos: Vec<f32>,
    emb_type: Vec<f32>,
    emb_ln_w: Vec<f32>,
    emb_ln_b: Vec<f32>,
    layers: Vec<TransformerLayer>,
}

impl SmallTransformerEncoder {
    pub fn open(path: &Path) -> Result<Self, FormatError> {
        let model = KrmModel::open(path)?;
        Self::from_krm(&model)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FormatError> {
        let model = KrmModel::from_bytes(bytes)?;
        Self::from_krm(&model)
    }

    pub fn from_krm(model: &KrmModel) -> Result<Self, FormatError> {
        if model.version() != KRM_VERSION_2 {
            return Err(FormatError::UnsupportedVersion(model.version() as u16));
        }
        model.verify_all()?;

        let (m_desc, m_bytes) = model
            .tensor("manifest")
            .ok_or(FormatError::SectionMalformed("missing manifest tensor"))?;
        if m_desc.dtype != DType::Bytes {
            return Err(FormatError::SectionMalformed("manifest must be bytes"));
        }
        let config = TransformerConfig::from_manifest_bytes(m_bytes)?;

        let (_, vocab_bytes) = model
            .tensor("vocab")
            .ok_or(FormatError::SectionMalformed("missing vocab tensor"))?;
        let tokenizer = WordPieceTokenizer::from_vocab_tensor(vocab_bytes)?;
        if tokenizer.vocab_size() != config.vocab_size {
            return Err(FormatError::SectionMalformed("vocab size mismatch"));
        }

        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let emb_word = load_f32_tensor(model, "emb.word", &[config.vocab_size, h])?;
        let emb_pos = load_f32_tensor(model, "emb.pos", &[config.max_position_embeddings, h])?;
        let emb_type = load_f32_tensor(model, "emb.type", &[config.type_vocab_size, h])?;
        let emb_ln_w = load_f32_tensor(model, "emb.ln.w", &[h])?;
        let emb_ln_b = load_f32_tensor(model, "emb.ln.b", &[h])?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(TransformerLayer {
                q: LinearLayer::load(model, &format!("l{i}.q"), h, h, config.quantization)?,
                k: LinearLayer::load(model, &format!("l{i}.k"), h, h, config.quantization)?,
                v: LinearLayer::load(model, &format!("l{i}.v"), h, h, config.quantization)?,
                o: LinearLayer::load(model, &format!("l{i}.o"), h, h, config.quantization)?,
                ln1_w: load_f32_tensor(model, &format!("l{i}.ln1.w"), &[h])?,
                ln1_b: load_f32_tensor(model, &format!("l{i}.ln1.b"), &[h])?,
                ff1: LinearLayer::load(model, &format!("l{i}.ff1"), inter, h, config.quantization)?,
                ff2: LinearLayer::load(model, &format!("l{i}.ff2"), h, inter, config.quantization)?,
                ln2_w: load_f32_tensor(model, &format!("l{i}.ln2.w"), &[h])?,
                ln2_b: load_f32_tensor(model, &format!("l{i}.ln2.b"), &[h])?,
            });
        }

        Ok(Self {
            config,
            tokenizer,
            emb_word,
            emb_pos,
            emb_type,
            emb_ln_w,
            emb_ln_b,
            layers,
        })
    }

    pub fn config(&self) -> &TransformerConfig {
        &self.config
    }

    pub fn dim(&self) -> usize {
        self.config.hidden_size
    }

    pub fn tokenizer(&self) -> &WordPieceTokenizer {
        &self.tokenizer
    }

    pub fn new_scratch(&self) -> TransformerScratch {
        TransformerScratch::new(&self.config)
    }

    /// Encode `text` into L2-normalized `out_f32` (`len == hidden_size`) with zero heap allocations.
    pub fn encode_f32(
        &self,
        text: &str,
        scratch: &mut TransformerScratch,
        out_f32: &mut [f32],
    ) -> Result<(), FormatError> {
        let mut ids = std::mem::take(&mut scratch.token_ids);
        self.tokenizer.encode_with_cls_sep(
            text,
            self.config.max_seq_length,
            &mut scratch.wp,
            &mut ids,
        );
        let res = self.encode_ids_inner(&ids, None, scratch, out_f32);
        scratch.token_ids = ids;
        res
    }

    /// Encode `text` and quantize to symmetric int8 (`-127..=127`). Returns quantization scale.
    pub fn encode_i8(
        &self,
        text: &str,
        scratch: &mut TransformerScratch,
        out_f32: &mut [f32],
        out_i8: &mut [i8],
    ) -> Result<f32, FormatError> {
        self.encode_f32(text, scratch, out_f32)?;
        quantize_i8(out_f32, out_i8.len(), out_i8)
            .map_err(|_| FormatError::SectionMalformed("quantize_i8 failed"))
    }

    /// Encode pre-tokenized `input_ids` with optional `attention_mask` (`1` = keep, `0` = pad).
    pub fn encode_token_ids(
        &self,
        input_ids: &[u32],
        attention_mask: Option<&[u8]>,
        scratch: &mut TransformerScratch,
        out_f32: &mut [f32],
    ) -> Result<(), FormatError> {
        self.encode_ids_inner(input_ids, attention_mask, scratch, out_f32)
    }

    /// Encode `text` into per-token final hidden-state vectors (`out_f32`, capacity >= `max_tokens * hidden_size`).
    ///
    /// - Padding tokens are never emitted.
    /// - When `include_special_tokens == false`, `[CLS]` (index 0) and trailing `[SEP]` are excluded.
    /// - At most `max_tokens` vectors are written deterministically in token order; returns the count written.
    /// - When `normalize_tokens == true`, each token vector is individually L2-normalized; otherwise raw hidden states are returned.
    /// - Zero heap allocations after `TransformerScratch` warm-up.
    ///
    /// Note: `all-MiniLM-L6-v2` was trained for mean-pooled sentence embeddings, not late interaction;
    /// token-level outputs are experimental until evaluated in Brief 205.
    pub fn encode_token_vectors_f32(
        &self,
        text: &str,
        max_tokens: usize,
        include_special_tokens: bool,
        normalize_tokens: bool,
        scratch: &mut TransformerScratch,
        out_f32: &mut [f32],
    ) -> Result<usize, FormatError> {
        let mut ids = std::mem::take(&mut scratch.token_ids);
        self.tokenizer.encode_with_cls_sep(
            text,
            self.config.max_seq_length,
            &mut scratch.wp,
            &mut ids,
        );
        let res = self.encode_token_ids_vectors_inner(
            &ids,
            None,
            max_tokens,
            include_special_tokens,
            normalize_tokens,
            scratch,
            out_f32,
        );
        scratch.token_ids = ids;
        res
    }

    /// Encode pre-tokenized `input_ids` with optional `attention_mask` (`1` = valid, `0` = pad) into
    /// per-token final hidden states (`out_f32`, capacity >= `max_tokens * hidden_size`).
    /// Padding positions (`attention_mask[t] == 0`) are never returned.
    pub fn encode_token_ids_vectors_f32(
        &self,
        input_ids: &[u32],
        attention_mask: Option<&[u8]>,
        max_tokens: usize,
        normalize_tokens: bool,
        scratch: &mut TransformerScratch,
        out_f32: &mut [f32],
    ) -> Result<usize, FormatError> {
        self.encode_token_ids_vectors_f32_with_specials(
            input_ids,
            attention_mask,
            max_tokens,
            true,
            normalize_tokens,
            scratch,
            out_f32,
        )
    }

    /// Same as [`Self::encode_token_ids_vectors_f32`] but with an explicit
    /// `include_special_tokens` policy. Brief 205-B requires `false` so that
    /// `[CLS]`/`[SEP]` do not consume configured query/document token caps.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_token_ids_vectors_f32_with_specials(
        &self,
        input_ids: &[u32],
        attention_mask: Option<&[u8]>,
        max_tokens: usize,
        include_special_tokens: bool,
        normalize_tokens: bool,
        scratch: &mut TransformerScratch,
        out_f32: &mut [f32],
    ) -> Result<usize, FormatError> {
        self.encode_token_ids_vectors_inner(
            input_ids,
            attention_mask,
            max_tokens,
            include_special_tokens,
            normalize_tokens,
            scratch,
            out_f32,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_token_ids_vectors_inner(
        &self,
        input_ids: &[u32],
        attention_mask: Option<&[u8]>,
        max_tokens: usize,
        include_special_tokens: bool,
        normalize_tokens: bool,
        scratch: &mut TransformerScratch,
        out_f32: &mut [f32],
    ) -> Result<usize, FormatError> {
        let h = self.config.hidden_size;
        let needed = max_tokens.checked_mul(h).ok_or(FormatError::InvalidInput(
            "max_tokens * hidden_size overflow",
        ))?;
        if out_f32.len() < needed {
            return Err(FormatError::InvalidInput(
                "out_f32 length < max_tokens * hidden_size",
            ));
        }
        let seq_len = self.run_layers_into_scratch(input_ids, attention_mask, scratch)?;
        if max_tokens == 0 {
            return Ok(0);
        }
        let (start_t, end_t) = if !include_special_tokens && seq_len >= 2 {
            (1usize, seq_len - 1)
        } else {
            (0usize, seq_len)
        };
        let mut written = 0usize;
        for t in start_t..end_t {
            if written >= max_tokens {
                break;
            }
            if let Some(m) = attention_mask {
                if m[t] == 0 {
                    continue;
                }
            }
            let src = &scratch.hidden[t * h..(t + 1) * h];
            let dst = &mut out_f32[written * h..(written + 1) * h];
            dst.copy_from_slice(src);
            if normalize_tokens {
                let norm_sq: f32 = dst.iter().map(|&v| v * v).sum();
                let inv_norm = 1.0f32 / norm_sq.sqrt().max(1e-12);
                for o in dst.iter_mut() {
                    *o *= inv_norm;
                }
            }
            written += 1;
        }
        Ok(written)
    }

    fn encode_ids_inner(
        &self,
        input_ids: &[u32],
        attention_mask: Option<&[u8]>,
        scratch: &mut TransformerScratch,
        out_f32: &mut [f32],
    ) -> Result<(), FormatError> {
        let h = self.config.hidden_size;
        if out_f32.len() != h {
            return Err(FormatError::InvalidInput("out_f32 length != hidden_size"));
        }
        let seq_len = self.run_layers_into_scratch(input_ids, attention_mask, scratch)?;

        // 3. Mean pooling over valid tokens
        out_f32.fill(0.0);
        let mut valid_count = 0.0f32;
        for t in 0..seq_len {
            if let Some(m) = attention_mask {
                if m[t] == 0 {
                    continue;
                }
            }
            valid_count += 1.0;
            let row = &scratch.hidden[t * h..(t + 1) * h];
            for (o, &v) in out_f32.iter_mut().zip(row.iter()) {
                *o += v;
            }
        }
        if valid_count > 0.0 {
            let inv = 1.0 / valid_count;
            for o in out_f32.iter_mut() {
                *o *= inv;
            }
        }

        // 4. L2 normalization
        let norm_sq: f32 = out_f32.iter().map(|&v| v * v).sum();
        let inv_norm = 1.0f32 / norm_sq.sqrt().max(1e-12);
        for o in out_f32.iter_mut() {
            *o *= inv_norm;
        }
        Ok(())
    }

    fn run_layers_into_scratch(
        &self,
        input_ids: &[u32],
        attention_mask: Option<&[u8]>,
        scratch: &mut TransformerScratch,
    ) -> Result<usize, FormatError> {
        let h = self.config.hidden_size;
        let seq_len = input_ids.len();
        if seq_len == 0 || seq_len > self.config.max_seq_length {
            return Err(FormatError::InvalidInput(
                "sequence length must be 1..=max_seq_length",
            ));
        }
        if let Some(m) = attention_mask {
            if m.len() != seq_len {
                return Err(FormatError::InvalidInput("attention_mask length mismatch"));
            }
        }

        // 1. Embeddings: word + pos + type(0), then LayerNorm
        for (t, &tid) in input_ids.iter().enumerate() {
            let wid = if (tid as usize) < self.config.vocab_size {
                tid as usize
            } else {
                self.tokenizer.unk_id() as usize
            };
            let w_slice = &self.emb_word[wid * h..(wid + 1) * h];
            let p_slice = &self.emb_pos[t * h..(t + 1) * h];
            let ty_slice = &self.emb_type[0..h];
            let dst = &mut scratch.residual[t * h..(t + 1) * h];
            for j in 0..h {
                dst[j] = w_slice[j] + p_slice[j] + ty_slice[j];
            }
        }
        f32_layernorm(
            &scratch.residual[..seq_len * h],
            Some(&self.emb_ln_w),
            Some(&self.emb_ln_b),
            &mut scratch.hidden[..seq_len * h],
            seq_len,
            h,
            self.config.layer_norm_eps,
        )
        .map_err(|_| FormatError::SectionMalformed("emb layernorm failed"))?;

        // Prepare optional additive mask for SDPA
        let sdpa_mask = if let Some(m) = attention_mask {
            for (j, &keep) in m.iter().enumerate() {
                scratch.mask_f32[j] = if keep != 0 { 0.0 } else { -1e9 };
            }
            Some((&scratch.mask_f32[..seq_len], 0usize))
        } else {
            None
        };

        let n_heads = self.config.num_attention_heads;
        let hd = h / n_heads;
        let sdpa_scale = 1.0f32 / (hd as f32).sqrt();
        let inter = self.config.intermediate_size;

        // 2. Transformer layers
        for layer in &self.layers {
            let x_slice = &scratch.hidden[..seq_len * h];
            layer.q.forward(
                x_slice,
                seq_len,
                &mut scratch.q[..seq_len * h],
                &mut scratch.quant_i8,
                &mut scratch.quant_scales,
            )?;
            layer.k.forward(
                x_slice,
                seq_len,
                &mut scratch.k[..seq_len * h],
                &mut scratch.quant_i8,
                &mut scratch.quant_scales,
            )?;
            layer.v.forward(
                x_slice,
                seq_len,
                &mut scratch.v[..seq_len * h],
                &mut scratch.quant_i8,
                &mut scratch.quant_scales,
            )?;

            // Multi-head SDPA
            for head in 0..n_heads {
                let off = head * hd;
                for t in 0..seq_len {
                    scratch.q_head[t * hd..(t + 1) * hd]
                        .copy_from_slice(&scratch.q[t * h + off..t * h + off + hd]);
                    scratch.k_head[t * hd..(t + 1) * hd]
                        .copy_from_slice(&scratch.k[t * h + off..t * h + off + hd]);
                    scratch.v_head[t * hd..(t + 1) * hd]
                        .copy_from_slice(&scratch.v[t * h + off..t * h + off + hd]);
                }
                f32_sdpa(
                    &scratch.q_head[..seq_len * hd],
                    &scratch.k_head[..seq_len * hd],
                    &scratch.v_head[..seq_len * hd],
                    sdpa_mask,
                    &mut scratch.out_head[..seq_len * hd],
                    &mut scratch.sdpa_scores[..seq_len * seq_len],
                    seq_len,
                    seq_len,
                    hd,
                    sdpa_scale,
                )
                .map_err(|_| FormatError::SectionMalformed("sdpa failed"))?;
                for t in 0..seq_len {
                    scratch.attn_out[t * h + off..t * h + off + hd]
                        .copy_from_slice(&scratch.out_head[t * hd..(t + 1) * hd]);
                }
            }

            // Attention output projection + residual + LayerNorm 1
            layer.o.forward(
                &scratch.attn_out[..seq_len * h],
                seq_len,
                &mut scratch.residual[..seq_len * h],
                &mut scratch.quant_i8,
                &mut scratch.quant_scales,
            )?;
            for (r, &x) in scratch.residual[..seq_len * h]
                .iter_mut()
                .zip(scratch.hidden[..seq_len * h].iter())
            {
                *r += x;
            }
            f32_layernorm(
                &scratch.residual[..seq_len * h],
                Some(&layer.ln1_w),
                Some(&layer.ln1_b),
                &mut scratch.hidden[..seq_len * h],
                seq_len,
                h,
                self.config.layer_norm_eps,
            )
            .map_err(|_| FormatError::SectionMalformed("ln1 failed"))?;

            // FFN: ff1 -> GELU -> ff2 + residual + LayerNorm 2
            layer.ff1.forward(
                &scratch.hidden[..seq_len * h],
                seq_len,
                &mut scratch.ffn[..seq_len * inter],
                &mut scratch.quant_i8,
                &mut scratch.quant_scales,
            )?;
            f32_gelu_inplace(&mut scratch.ffn[..seq_len * inter]);
            layer.ff2.forward(
                &scratch.ffn[..seq_len * inter],
                seq_len,
                &mut scratch.residual[..seq_len * h],
                &mut scratch.quant_i8,
                &mut scratch.quant_scales,
            )?;
            for (r, &x) in scratch.residual[..seq_len * h]
                .iter_mut()
                .zip(scratch.hidden[..seq_len * h].iter())
            {
                *r += x;
            }
            f32_layernorm(
                &scratch.residual[..seq_len * h],
                Some(&layer.ln2_w),
                Some(&layer.ln2_b),
                &mut scratch.hidden[..seq_len * h],
                seq_len,
                h,
                self.config.layer_norm_eps,
            )
            .map_err(|_| FormatError::SectionMalformed("ln2 failed"))?;
        }

        Ok(seq_len)
    }
}

fn bytes_to_f32_vec(bytes: &[u8]) -> Result<Vec<f32>, FormatError> {
    if !bytes.len().is_multiple_of(4) {
        return Err(FormatError::SectionMalformed("f32 tensor length not /4"));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&a| f32::from_le_bytes(a))
        .collect())
}

fn load_f32_tensor(
    model: &KrmModel,
    name: &str,
    expected_dims: &[usize],
) -> Result<Vec<f32>, FormatError> {
    let (desc, bytes) = model
        .tensor(name)
        .ok_or(FormatError::SectionMalformed("missing required f32 tensor"))?;
    if desc.dtype != DType::F32 || desc.ndim as usize != expected_dims.len() {
        return Err(FormatError::SectionMalformed(
            "f32 tensor dtype/ndim mismatch",
        ));
    }
    for (i, &d) in expected_dims.iter().enumerate() {
        if desc.dims[i] as usize != d {
            return Err(FormatError::SectionMalformed("f32 tensor dims mismatch"));
        }
    }
    bytes_to_f32_vec(bytes)
}
