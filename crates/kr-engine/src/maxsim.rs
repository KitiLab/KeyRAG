//! Opt-in experimental MaxSim late-interaction reranker (Brief 205-B, Work A/B).
//!
//! This module does **not** change the default `Engine::query` ranking. Callers first run
//! the unchanged Phase 1 hybrid query, then pass the returned [`QueryHit`] slice here.
//!
//! SPEC: `KR-Q03` (pluggable signature/fusion - rerank is a separate stage),
//! `KR-M05` (late-interaction reranker), `KR-K02`/`KR-K03` (int8 MaxSim kernel and
//! scalar reference), `KR-F05`/`KR-F08` (unknown sections skipped, malformed input rejected).
//!
//! Provenance policy (ADR-0011, PROPOSED): section-33 `version = 1` is **unprovenanced**.
//! A context is only prepared when the caller sets `allow_unprovenanced = true` for an
//! offline ablation. This guard never treats matching dimensions as proof of model
//! compatibility.

use std::fmt;
use std::path::Path;

use kr_format::{FormatError, MultiVecView};
use kr_kernels::KernelError;
use kr_models::{SmallTransformerEncoder, TransformerScratch, WordPieceScratch};

use crate::{Engine, QueryHit};

/// Fixed evaluation sequence length cap (Brief 205-B §2).
pub const MAXSIM_MAX_SEQ_LEN: usize = 128;
/// Maximum query tokens kept by this reranker.
pub const MAXSIM_MAX_QUERY_TOKENS: usize = 32;
/// Maximum shortlist the scratch buffers are sized for.
pub const MAXSIM_MAX_SHORTLIST: usize = 100;
/// Maximum document tokens kept by this reranker.
pub const MAXSIM_MAX_DOC_TOKENS: usize = 32;
/// Section-33 sub-header version produced by Brief 201 (unprovenanced).
pub const MULTI_VEC_VERSION_UNPROVENANCED: u16 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaxSimRerankConfig {
    /// Query token vectors kept per query (`first_k`, `1..=32`).
    pub query_token_cap: usize,
    /// Document token vectors used per candidate (`first_k`, `1..=32`).
    pub doc_token_cap: usize,
    /// Bounded candidate shortlist to rerank (`1..=100`).
    pub shortlist: usize,
    /// Per-token L2 normalization at encode time.
    pub normalize_tokens: bool,
    /// Explicit opt-in for offline ablations over unprovenanced section-33 v1 data.
    pub allow_unprovenanced: bool,
}

impl Default for MaxSimRerankConfig {
    fn default() -> Self {
        Self {
            query_token_cap: 16,
            doc_token_cap: 16,
            shortlist: 50,
            normalize_tokens: true,
            allow_unprovenanced: false,
        }
    }
}

#[derive(Debug)]
pub enum MaxSimRerankError {
    Format(FormatError),
    Kernel(KernelError),
    InvalidConfig(&'static str),
    /// Section-33 version 1 without an explicit offline-ablation opt-in.
    Unprovenanced {
        segment: usize,
    },
    /// A section-33 version this build does not know.
    UnknownVersion {
        segment: usize,
        version: u16,
    },
    DimensionMismatch {
        segment: usize,
        doc_dim: usize,
        encoder_dim: usize,
    },
    /// At least one shortlist candidate has no multi-vector data; baseline order is kept.
    Unavailable {
        segment: usize,
        local_id: u32,
    },
    /// No query token vectors were prepared.
    EmptyQuery,
}

impl fmt::Display for MaxSimRerankError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Format(e) => write!(f, "format error: {e}"),
            Self::Kernel(e) => write!(f, "kernel error: {e}"),
            Self::InvalidConfig(m) => write!(f, "invalid MaxSim rerank config: {m}"),
            Self::Unprovenanced { segment } => write!(
                f,
                "segment {segment} has unprovenanced section-33 v1; set allow_unprovenanced for offline ablation"
            ),
            Self::UnknownVersion { segment, version } => write!(
                f,
                "segment {segment} has unsupported section-33 version {version}"
            ),
            Self::DimensionMismatch {
                segment,
                doc_dim,
                encoder_dim,
            } => write!(
                f,
                "segment {segment} doc token dim {doc_dim} != encoder dim {encoder_dim}"
            ),
            Self::Unavailable { segment, local_id } => write!(
                f,
                "segment {segment} chunk {local_id} has no multi-vector data; baseline order kept"
            ),
            Self::EmptyQuery => write!(f, "no query token vectors prepared"),
        }
    }
}

impl std::error::Error for MaxSimRerankError {}

impl From<FormatError> for MaxSimRerankError {
    fn from(e: FormatError) -> Self {
        Self::Format(e)
    }
}

impl From<KernelError> for MaxSimRerankError {
    fn from(e: KernelError) -> Self {
        Self::Kernel(e)
    }
}

/// Preallocated per-thread scratch. After warm-up, `rerank` performs no heap allocation.
pub struct MaxSimRerankScratch {
    encoder: Option<TransformerScratch>,
    wp: WordPieceScratch,
    ids: Vec<u32>,
    q_f32: Vec<f32>,
    q_i8: Vec<i8>,
    q_scales: Vec<f32>,
    d_scales: Vec<f32>,
    scores: Vec<f32>,
    order: Vec<usize>,
    n_q: usize,
    padded_dim: usize,
    dim: usize,
}

impl MaxSimRerankScratch {
    pub fn n_query_tokens(&self) -> usize {
        self.n_q
    }

    pub fn padded_dim(&self) -> usize {
        self.padded_dim
    }

    /// Quantized query token vectors written by the last `encode_query`.
    pub fn query_tokens_i8(&self) -> &[i8] {
        &self.q_i8
    }

    /// Per-token query quantization scales from the last `encode_query`.
    pub fn query_scales(&self) -> &[f32] {
        &self.q_scales
    }

    /// Installs precomputed quantized query token vectors (for example from a cache).
    /// The normal path is [`MaxSimReranker::encode_query`]; this exists so a cached
    /// encoding can be reused across rerank configurations.
    ///
    /// Returns an error instead of panicking when `n_q` exceeds the configured cap or
    /// the supplied buffers are too short.
    pub fn set_query_tokens(
        &mut self,
        q_i8: &[i8],
        q_scales: &[f32],
        n_q: usize,
    ) -> Result<(), MaxSimRerankError> {
        if n_q > MAXSIM_MAX_QUERY_TOKENS {
            return Err(MaxSimRerankError::InvalidConfig(
                "n_q exceeds MAXSIM_MAX_QUERY_TOKENS",
            ));
        }
        let need = n_q
            .checked_mul(self.padded_dim)
            .ok_or(MaxSimRerankError::InvalidConfig(
                "query token size overflow",
            ))?;
        if q_i8.len() < need || q_scales.len() < n_q {
            return Err(MaxSimRerankError::InvalidConfig(
                "query token buffers too small",
            ));
        }
        let dst_i8 = self
            .q_i8
            .get_mut(..need)
            .ok_or(MaxSimRerankError::InvalidConfig("q_i8 buffer too small"))?;
        let src_i8 = q_i8.get(..need).ok_or(MaxSimRerankError::InvalidConfig(
            "query token buffers too small",
        ))?;
        dst_i8.copy_from_slice(src_i8);
        let dst_scales = self
            .q_scales
            .get_mut(..n_q)
            .ok_or(MaxSimRerankError::InvalidConfig(
                "q_scales buffer too small",
            ))?;
        let src_scales = q_scales.get(..n_q).ok_or(MaxSimRerankError::InvalidConfig(
            "query token buffers too small",
        ))?;
        dst_scales.copy_from_slice(src_scales);
        self.n_q = n_q;
        Ok(())
    }

    /// Test-only constructor that needs no model file. Not intended for production use.
    #[doc(hidden)]
    pub fn for_tests(
        dim: usize,
        padded_dim: usize,
        max_query_tokens: usize,
        max_shortlist: usize,
    ) -> Self {
        Self {
            encoder: None,
            wp: WordPieceScratch::new(),
            ids: Vec::with_capacity(MAXSIM_MAX_SEQ_LEN),
            q_f32: vec![0.0; max_query_tokens * dim],
            q_i8: vec![0; max_query_tokens * padded_dim],
            q_scales: vec![0.0; max_query_tokens],
            d_scales: vec![0.0; MAXSIM_MAX_DOC_TOKENS],
            scores: vec![0.0; max_shortlist],
            order: vec![0; max_shortlist],
            n_q: 0,
            padded_dim,
            dim,
        }
    }
}

/// Prepared, validated per-segment multi-vector views. Prepare once per engine snapshot.
#[derive(Debug)]
pub struct MaxSimContext<'a> {
    views: Vec<Option<MultiVecView<'a>>>,
    dim: usize,
    padded_dim: usize,
}

impl<'a> MaxSimContext<'a> {
    /// Validates provenance, dimension and padded dimension for every live segment.
    pub fn prepare(
        engine: &'a Engine,
        encoder_dim: usize,
        allow_unprovenanced: bool,
    ) -> Result<Self, MaxSimRerankError> {
        if encoder_dim == 0 {
            return Err(MaxSimRerankError::InvalidConfig("encoder dim must be > 0"));
        }
        let padded_dim = encoder_dim
            .checked_add(63)
            .map(|v| (v / 64) * 64)
            .ok_or(MaxSimRerankError::InvalidConfig("encoder dim overflow"))?;
        if padded_dim > kr_kernels::MAX_MAXSIM_DIM {
            return Err(MaxSimRerankError::InvalidConfig(
                "encoder dim exceeds MAX_MAXSIM_DIM",
            ));
        }
        let mut views = Vec::with_capacity(engine.segments().len());
        for (seg_idx, seg) in engine.segments().iter().enumerate() {
            let view = seg.multi_vec_view()?;
            if let Some(ref mv) = view {
                let hdr = mv.header();
                if hdr.version != MULTI_VEC_VERSION_UNPROVENANCED {
                    return Err(MaxSimRerankError::UnknownVersion {
                        segment: seg_idx,
                        version: hdr.version,
                    });
                }
                if !allow_unprovenanced {
                    return Err(MaxSimRerankError::Unprovenanced { segment: seg_idx });
                }
                if hdr.dim as usize != encoder_dim {
                    return Err(MaxSimRerankError::DimensionMismatch {
                        segment: seg_idx,
                        doc_dim: hdr.dim as usize,
                        encoder_dim,
                    });
                }
                if hdr.padded_dim as usize != padded_dim {
                    return Err(MaxSimRerankError::DimensionMismatch {
                        segment: seg_idx,
                        doc_dim: hdr.padded_dim as usize,
                        encoder_dim,
                    });
                }
            }
            views.push(view);
        }
        Ok(Self {
            views,
            dim: encoder_dim,
            padded_dim,
        })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn padded_dim(&self) -> usize {
        self.padded_dim
    }

    /// Number of segments that carry section-33 multi-vector data.
    pub fn segment_count(&self) -> usize {
        self.views.iter().filter(|v| v.is_some()).count()
    }
}

/// Reranks the top `shortlist` hits with MaxSim. `hits[..n]` must be the unchanged
/// Phase 1 hybrid result. Candidates outside the shortlist keep their baseline order.
///
/// Deterministic tie-break: MaxSim score desc, then `segment_idx` asc, then `local_id` asc
/// (identical to `Engine::query`). On any error the hit buffer is left untouched and the
/// caller keeps the baseline ranking.
pub fn rerank_maxsim(
    ctx: &MaxSimContext<'_>,
    hits: &mut [QueryHit],
    n: usize,
    cfg: &MaxSimRerankConfig,
    scratch: &mut MaxSimRerankScratch,
) -> Result<usize, MaxSimRerankError> {
    if cfg.shortlist == 0 || cfg.shortlist > MAXSIM_MAX_SHORTLIST {
        return Err(MaxSimRerankError::InvalidConfig(
            "shortlist must be in 1..=100",
        ));
    }
    if cfg.doc_token_cap == 0 || cfg.doc_token_cap > MAXSIM_MAX_DOC_TOKENS {
        return Err(MaxSimRerankError::InvalidConfig(
            "doc_token_cap must be in 1..=32",
        ));
    }
    if n > hits.len() {
        return Err(MaxSimRerankError::InvalidConfig(
            "n exceeds hit buffer length",
        ));
    }
    let n_q = scratch.n_q;
    if n_q == 0 || n_q > MAXSIM_MAX_QUERY_TOKENS {
        return Err(MaxSimRerankError::EmptyQuery);
    }
    let padded_dim = ctx.padded_dim;
    let q_need = n_q
        .checked_mul(padded_dim)
        .ok_or(MaxSimRerankError::InvalidConfig(
            "n_q * padded_dim overflow",
        ))?;
    if scratch.q_i8.len() < q_need || scratch.q_scales.len() < n_q {
        return Err(MaxSimRerankError::InvalidConfig(
            "query token buffers too small",
        ));
    }
    if scratch.scores.len() < cfg.shortlist || scratch.order.len() < cfg.shortlist {
        return Err(MaxSimRerankError::InvalidConfig(
            "scratch not sized for shortlist",
        ));
    }
    if scratch.d_scales.len() < cfg.doc_token_cap {
        return Err(MaxSimRerankError::InvalidConfig(
            "scratch doc scales too small",
        ));
    }

    let n_short = cfg.shortlist.min(n);
    if n_short == 0 {
        return Ok(0);
    }

    // Score into scratch first so an error leaves `hits` untouched.
    for i in 0..n_short {
        let hit = match hits.get(i) {
            Some(h) => h,
            None => break,
        };
        let seg_idx = hit.segment_idx;
        let local_id = hit.local_id;
        let view = ctx.views.get(seg_idx).and_then(Option::as_ref).ok_or(
            MaxSimRerankError::Unavailable {
                segment: seg_idx,
                local_id,
            },
        )?;
        let (start, end) = view.doc_token_range(local_id)?;
        let avail = end.saturating_sub(start);
        let nt = avail.min(cfg.doc_token_cap);
        if nt == 0 {
            return Err(MaxSimRerankError::Unavailable {
                segment: seg_idx,
                local_id,
            });
        }
        let vec_bytes = view.doc_vecs_bytes(local_id)?;
        let need = nt
            .checked_mul(padded_dim)
            .ok_or(MaxSimRerankError::InvalidConfig("token bytes overflow"))?;
        let doc_bytes = vec_bytes
            .get(..need)
            .ok_or(MaxSimRerankError::Unavailable {
                segment: seg_idx,
                local_id,
            })?;
        for j in 0..nt {
            let scale = view.token_scale(start.saturating_add(j))?;
            if let Some(slot) = scratch.d_scales.get_mut(j) {
                *slot = scale;
            }
        }
        let score = kr_kernels::i8_maxsim_bytes(
            &scratch.q_i8,
            &scratch.q_scales,
            n_q,
            doc_bytes,
            scratch.d_scales.get(..nt).unwrap_or(&[]),
            nt,
            padded_dim,
        )?;
        if let Some(slot) = scratch.scores.get_mut(i) {
            *slot = score;
        }
    }

    // order[i] = original index of the i-th best shortlist candidate.
    let MaxSimRerankScratch { scores, order, .. } = scratch;
    for (i, slot) in order.iter_mut().take(n_short).enumerate() {
        *slot = i;
    }
    let short_slice = order.get_mut(..n_short).unwrap_or(&mut []);
    short_slice.sort_unstable_by(|&a, &b| {
        let sa = scores.get(a).copied().unwrap_or(0.0);
        let sb = scores.get(b).copied().unwrap_or(0.0);
        sb.total_cmp(&sa)
            .then_with(|| match (hits.get(a), hits.get(b)) {
                (Some(x), Some(y)) => x
                    .segment_idx
                    .cmp(&y.segment_idx)
                    .then_with(|| x.local_id.cmp(&y.local_id)),
                _ => std::cmp::Ordering::Equal,
            })
    });

    // Attach each score to the hit it was computed for before reordering.
    for i in 0..n_short {
        let src = order.get(i).copied().unwrap_or(i);
        let score = scores.get(src).copied().unwrap_or(0.0);
        if let Some(hit) = hits.get_mut(src) {
            hit.score = score;
        }
    }

    // Apply `order` in place without allocating: after this loop
    // `hits[i]` is the candidate that was at `order[i]` when the loop started.
    let order = order.get_mut(..n_short).unwrap_or(&mut []);
    for i in 0..n_short {
        if order.get(i).copied().unwrap_or(i) == i {
            continue;
        }
        let mut j = i;
        loop {
            let k = match order.get(j).copied() {
                Some(k) if k < n_short => k,
                _ => break,
            };
            if k == i {
                if let Some(slot) = order.get_mut(j) {
                    *slot = j;
                }
                break;
            }
            hits.swap(j, k);
            if let Some(slot) = order.get_mut(j) {
                *slot = j;
            }
            j = k;
        }
    }

    Ok(n_short)
}

/// Encoder-backed MaxSim reranker. Holds the experimental token encoder and its config.
pub struct MaxSimReranker {
    encoder: SmallTransformerEncoder,
    config: MaxSimRerankConfig,
}

impl MaxSimReranker {
    pub fn open(krm: &Path, config: MaxSimRerankConfig) -> Result<Self, MaxSimRerankError> {
        if config.doc_token_cap == 0 || config.doc_token_cap > MAXSIM_MAX_DOC_TOKENS {
            return Err(MaxSimRerankError::InvalidConfig(
                "doc_token_cap must be in 1..=32",
            ));
        }
        if config.query_token_cap == 0 || config.query_token_cap > MAXSIM_MAX_QUERY_TOKENS {
            return Err(MaxSimRerankError::InvalidConfig(
                "query_token_cap must be in 1..=32",
            ));
        }
        if config.shortlist == 0 || config.shortlist > MAXSIM_MAX_SHORTLIST {
            return Err(MaxSimRerankError::InvalidConfig(
                "shortlist must be in 1..=100",
            ));
        }
        let encoder = SmallTransformerEncoder::open(krm)?;
        let padded = encoder
            .dim()
            .checked_add(63)
            .map(|v| (v / 64) * 64)
            .ok_or(MaxSimRerankError::InvalidConfig("encoder dim overflow"))?;
        if padded > kr_kernels::MAX_MAXSIM_DIM {
            return Err(MaxSimRerankError::InvalidConfig(
                "encoder dim exceeds MAX_MAXSIM_DIM",
            ));
        }
        Ok(Self { encoder, config })
    }

    pub fn config(&self) -> &MaxSimRerankConfig {
        &self.config
    }

    pub fn dim(&self) -> usize {
        self.encoder.dim()
    }

    pub fn new_scratch(&self) -> MaxSimRerankScratch {
        let dim = self.encoder.dim();
        let padded_dim = dim.div_ceil(64) * 64;
        MaxSimRerankScratch {
            encoder: Some(self.encoder.new_scratch()),
            wp: WordPieceScratch::new(),
            ids: Vec::with_capacity(MAXSIM_MAX_SEQ_LEN),
            q_f32: vec![0.0; MAXSIM_MAX_QUERY_TOKENS * dim],
            q_i8: vec![0; MAXSIM_MAX_QUERY_TOKENS * padded_dim],
            q_scales: vec![0.0; MAXSIM_MAX_QUERY_TOKENS],
            d_scales: vec![0.0; MAXSIM_MAX_DOC_TOKENS],
            scores: vec![0.0; MAXSIM_MAX_SHORTLIST],
            order: vec![0; MAXSIM_MAX_SHORTLIST],
            n_q: 0,
            padded_dim,
            dim,
        }
    }

    /// Encodes `text` into `query_token_cap` int8 query token vectors over a 128-token
    /// WordPiece sequence (special/padding tokens excluded). Returns the token count.
    pub fn encode_query(
        &self,
        text: &str,
        query_token_cap: usize,
        scratch: &mut MaxSimRerankScratch,
    ) -> Result<usize, MaxSimRerankError> {
        self.encode_query_inner(text, query_token_cap, scratch, false)
    }

    /// Same as [`Self::encode_query`] but skips the per-token quantization step.
    /// Available for offline ablations that need f32 token vectors; the reranker
    /// query path never calls this.
    pub fn encode_query_f32_only(
        &self,
        text: &str,
        query_token_cap: usize,
        scratch: &mut MaxSimRerankScratch,
    ) -> Result<usize, MaxSimRerankError> {
        self.encode_query_inner(text, query_token_cap, scratch, true)
    }

    fn encode_query_inner(
        &self,
        text: &str,
        query_token_cap: usize,
        scratch: &mut MaxSimRerankScratch,
        skip_quantize: bool,
    ) -> Result<usize, MaxSimRerankError> {
        if query_token_cap == 0 || query_token_cap > MAXSIM_MAX_QUERY_TOKENS {
            return Err(MaxSimRerankError::InvalidConfig(
                "query_token_cap must be in 1..=32",
            ));
        }
        let dim = scratch.dim;
        let padded = scratch.padded_dim;
        if dim != self.encoder.dim() {
            return Err(MaxSimRerankError::InvalidConfig(
                "scratch encoder dim mismatch",
            ));
        }
        scratch.ids.clear();
        self.encoder.tokenizer().encode_with_cls_sep(
            text,
            MAXSIM_MAX_SEQ_LEN,
            &mut scratch.wp,
            &mut scratch.ids,
        );
        let need = query_token_cap
            .checked_mul(dim)
            .ok_or(MaxSimRerankError::InvalidConfig("token buffer overflow"))?;
        let buf = scratch
            .q_f32
            .get_mut(..need)
            .ok_or(MaxSimRerankError::InvalidConfig(
                "query token buffer too small",
            ))?;
        let encoder_scratch = scratch
            .encoder
            .as_mut()
            .ok_or(MaxSimRerankError::InvalidConfig(
                "scratch has no transformer scratch (test-only)",
            ))?;
        let n_tok = self.encoder.encode_token_ids_vectors_f32_with_specials(
            &scratch.ids,
            None,
            query_token_cap,
            false,
            self.config.normalize_tokens,
            encoder_scratch,
            buf,
        )?;
        if skip_quantize {
            scratch.n_q = n_tok;
            return Ok(n_tok);
        }
        for t in 0..n_tok {
            let src = buf
                .get(t * dim..(t + 1) * dim)
                .ok_or(MaxSimRerankError::InvalidConfig("token slice bounds"))?;
            let dst_start = t * padded;
            let dst_end = dst_start
                .checked_add(padded)
                .ok_or(MaxSimRerankError::InvalidConfig("q_i8 bounds"))?;
            let dst = scratch
                .q_i8
                .get_mut(dst_start..dst_end)
                .ok_or(MaxSimRerankError::InvalidConfig("q_i8 bounds"))?;
            let mut scale = kr_kernels::quantize_i8(src, padded, dst)?;
            if !scale.is_finite() || scale <= 0.0 {
                dst.fill(0);
                scale = 1.0;
            }
            if let Some(slot) = scratch.q_scales.get_mut(t) {
                *slot = scale;
            }
        }
        scratch.n_q = n_tok;
        Ok(n_tok)
    }

    /// Reranks `hits[..n]` using the query token vectors in `scratch`.
    pub fn rerank(
        &self,
        ctx: &MaxSimContext<'_>,
        hits: &mut [QueryHit],
        n: usize,
        scratch: &mut MaxSimRerankScratch,
    ) -> Result<usize, MaxSimRerankError> {
        rerank_maxsim(ctx, hits, n, &self.config, scratch)
    }
}

/// `first_k` document token selection helper used by the offline builder.
pub fn selected_doc_tokens(stored_tokens: usize, cap: usize) -> usize {
    stored_tokens.min(cap)
}
