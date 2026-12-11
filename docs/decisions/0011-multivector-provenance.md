# ADR-0011: Multi-Vector Model Provenance Contract

- **Status:** Proposed (Brief 205-A; evidence updated by Brief 205-B, 2026-12-11; not Accepted)
- **Date:** 2026-12-10
- **Spec IDs:** `KR-F05`, `KR-F08`, `KR-M05`

## Context

Brief 201 introduced optional segment section `33` (`SEC_MULTI_VEC`, sub-header `version = 1`) and token-level encoder output (`SmallTransformerEncoder::encode_token_vectors_f32`). Before enabling a MaxSim reranker, query-time token vectors and persisted document token vectors must be verified compatible.

## Gap Analysis of Existing `SEG_META` + Section 33 (`version = 1`)

Existing `SEG_META` (section `13`) records `k1`, `b`, `total_tokens`, `avg_dl`, `dimension`, `analyzer_id`, `analyzer_ver`, `model_name`, and `model_rev`, which is **insufficient** for multi-vector compatibility:

1. **Optional & default-empty:** Raw segments may omit `SEG_META`, and `SegmentBuilder::new` defaults `model_name = "none"`, `model_rev = "0"`.
2. **No immutable hashes:** `SEG_META` has no SHA-256 digest for the `.krm` model weights or WordPiece vocabulary/tokenizer configuration.
3. **Missing token-vector policy:** Neither `SEG_META` nor section-33 `version = 1` records:
   - whether token vectors are individually L2-normalized (`normalize_tokens`),
   - whether special tokens (`[CLS]`, `[SEP]`) are included (`include_special_tokens`),
   - the deterministic token-selection / truncation policy (e.g., `first_k_content_tokens`).
4. **Reserved fields frozen:** Section-33 `version = 1` reserved bytes (`reserved0`, `reserved1`, `reserved2`) MUST remain zero and MUST NOT be silently repurposed.

## Proposal: Section 33 `version = 2` Sub-Header

When provenance enforcement is enabled in Brief 205-B+:

- Keep `SEC_MULTI_VEC` (`33`) and segment header `minor >= 2`.
- Bump section-33 sub-header `version` from `1` to `2` with an explicit provenance block appended after the 64-byte base sub-header (before `doc_offsets`):
  - `mv_flags: u16` (`bit 0 = NORMALIZED_TOKENS`, `bit 1 = INCLUDES_SPECIAL_TOKENS`; unknown bits rejected).
  - `selection_policy: u16` (`1 = first_k_tokens`).
  - `model_sha256: [u8; 32]`, `vocab_sha256: [u8; 32]`.
  - `model_id_len: u16`, `model_rev_len: u16`, `model_id: [u8]`, `model_rev: [u8]` (UTF-8).

## Evidence Update (Brief 205-B, 2026-12-11)

Brief 205-B implemented the query-time guard in `crates/kr-engine/src/maxsim.rs`:

- `MaxSimContext::prepare` rejects section-33 `version = 1` unless the caller sets
  `allow_unprovenanced = true` (offline ablation only), and rejects any other version.
- It also rejects a document token dimension or padded dimension that differs from the active
  query encoder. Matching dimensions alone are never treated as compatibility proof.
- The qualification run used `allow_unprovenanced = true` and is therefore labelled an
  offline ablation over unprovenanced data.

Section-33 `version = 2` provenance is **not implemented** in this brief: the experiment did not
require it, and the format change needs its own review. This ADR remains **Proposed**. It must not
be marked Accepted until a version-2 reader/writer with model and vocabulary hash checks exists and
the owner approves the format change.

Qualification outcome (see [BRIEF-205B-QUALIFICATION.md](../BRIEF-205B-QUALIFICATION.md) §5): every
one of `144` MaxSim configurations lost `nDCG@10` against the Phase 1 hybrid baseline
(`scifact` best `-0.1300`, `nfcorpus` best `-0.0384`). No reranker is shipped by default.

## Compatibility Rules

- **Backward compatibility:** Readers continue to accept section-33 `version = 1` payloads as **unprovenanced** (`MultiVecView`).
- **Query-time guard:** A production reranker MUST reject `version = 1` (unless explicitly enabled for offline ablation) and MUST reject any `version = 2` segment whose `dim`, `mv_flags`, `selection_policy`, `model_sha256`, or `vocab_sha256` differs from the active query encoder.
- **No implicit compatibility:** Mismatched segments fail with `FormatError` / query error rather than comparing incompatible spaces.
