//! Differential and contract tests for the opt-in MaxSim reranker (Brief 205-B, Work A/B).
#![cfg(not(miri))]

#[global_allocator]
static GLOBAL: kr_kernels::CountingAlloc = kr_kernels::CountingAlloc;

use kr_engine::maxsim::{
    rerank_maxsim, MaxSimContext, MaxSimRerankConfig, MaxSimRerankError, MaxSimRerankScratch,
    MAXSIM_MAX_QUERY_TOKENS, MAXSIM_MAX_SHORTLIST,
};
use kr_engine::{Engine, QueryHit, QueryScratch, QuerySpec, SearchMode};
use kr_format::{ChunkInput, Segment, SegmentBuilder};

const DIM: usize = 64;

/// Builds a segment with `n_docs` chunks; `doc_values[i]` gives the constant value
/// used for every token vector of document `i`. `tokens_per_doc` is the stored count.
fn build_engine(doc_values: &[f32], tokens_per_doc: usize, with_multi: bool) -> Engine {
    let mut b = SegmentBuilder::new(DIM).fixed_time(1).fixed_id(1);
    if with_multi {
        b = b.with_multi_vectors(DIM, tokens_per_doc as u32).unwrap();
    }
    for (i, &value) in doc_values.iter().enumerate() {
        let single = vec![value; DIM];
        b.add_chunk(ChunkInput {
            external_id: &format!("doc{i}"),
            text: "",
            title: None,
            token_count: 1,
            vector: Some(&single),
            group_ids: &[],
            is_public: true,
            tombstoned: false,
            columns: &[],
        })
        .unwrap();
        if with_multi {
            let flat = vec![value; tokens_per_doc * DIM];
            b.add_doc_multi_vectors(&flat, tokens_per_doc).unwrap();
        }
    }
    let bytes = b.build_to_vec().unwrap();
    let seg = Segment::from_bytes(&bytes).unwrap();
    Engine::new(vec![seg], true).unwrap()
}

fn run_dense(engine: &Engine, k: usize) -> Vec<QueryHit> {
    let mut scratch = QueryScratch::for_engine(engine);
    let mut out = vec![QueryHit::with_capacity(16); k];
    let qv = vec![1.0f32; DIM];
    let n = engine
        .query(
            &QuerySpec {
                text: "",
                query_vector: Some(&qv),
                k,
                mode: SearchMode::Dense,
                ..Default::default()
            },
            &mut scratch,
            &mut out,
        )
        .unwrap();
    out.truncate(n);
    out
}

fn scratch_for(dim: usize) -> MaxSimRerankScratch {
    let padded = dim.div_ceil(64) * 64;
    // Test-only construction mirrors `MaxSimReranker::new_scratch` without a model file.
    MaxSimRerankScratch::for_tests(dim, padded, MAXSIM_MAX_QUERY_TOKENS, MAXSIM_MAX_SHORTLIST)
}

#[test]
fn provenance_guard_rejects_unprovenanced_v1_without_opt_in() {
    let engine = build_engine(&[1.0, 0.5], 4, true);
    match MaxSimContext::prepare(&engine, DIM, false) {
        Err(MaxSimRerankError::Unprovenanced { segment: 0 }) => {}
        other => panic!("expected Unprovenanced, got {other:?}"),
    }
    let ctx = MaxSimContext::prepare(&engine, DIM, true).unwrap();
    assert_eq!(ctx.segment_count(), 1);
    assert_eq!(ctx.dim(), DIM);
    assert_eq!(ctx.padded_dim(), 64);
}

#[test]
fn provenance_guard_rejects_dimension_mismatch() {
    let engine = build_engine(&[1.0], 4, true);
    match MaxSimContext::prepare(&engine, 128, true) {
        Err(MaxSimRerankError::DimensionMismatch {
            segment: 0,
            doc_dim: 64,
            encoder_dim: 128,
        }) => {}
        other => panic!("expected DimensionMismatch, got {other:?}"),
    }
}

#[test]
fn missing_multi_vector_data_falls_back_to_baseline() {
    let engine = build_engine(&[1.0, 0.5, 0.1], 4, false);
    let ctx = MaxSimContext::prepare(&engine, DIM, true).unwrap();
    assert_eq!(ctx.segment_count(), 0);
    let baseline = run_dense(&engine, 3);
    let mut hits = baseline.clone();
    let mut scratch = scratch_for(DIM);
    let q = vec![127i8; DIM];
    scratch.set_query_tokens(&q, &[1.0f32], 1).unwrap();
    let cfg = MaxSimRerankConfig::default();
    let err = rerank_maxsim(&ctx, &mut hits, 3, &cfg, &mut scratch).unwrap_err();
    assert!(matches!(err, MaxSimRerankError::Unavailable { .. }));
    assert_eq!(
        hits, baseline,
        "failed rerank must leave the baseline order"
    );
}

#[test]
fn maxsim_reranks_shortlist_and_keeps_tail() {
    // doc0 matches the query direction, doc1 is orthogonal-ish, doc2 is opposite.
    let engine = build_engine(&[1.0, 0.1, -1.0, 0.9], 4, true);
    let ctx = MaxSimContext::prepare(&engine, DIM, true).unwrap();
    let baseline = run_dense(&engine, 4);
    let mut hits = baseline.clone();
    let mut scratch = scratch_for(DIM);
    let q = vec![127i8; DIM];
    let cfg = MaxSimRerankConfig {
        doc_token_cap: 4,
        shortlist: 3,
        ..Default::default()
    };
    scratch.set_query_tokens(&q, &[1.0f32], 1).unwrap();
    let n = rerank_maxsim(&ctx, &mut hits, 4, &cfg, &mut scratch).unwrap();
    assert_eq!(n, 3);
    assert_eq!(hits[0].external_id, "doc0");
    assert_eq!(hits[1].external_id, "doc3");
    assert_eq!(hits[2].external_id, "doc1");
    // The candidate outside the shortlist keeps its baseline position.
    assert_eq!(hits[3].external_id, baseline[3].external_id);
    assert_eq!(hits[3].score, baseline[3].score);
    assert!(hits[0].score > hits[1].score);
    assert!(hits[1].score > hits[2].score);
}

#[test]
fn deterministic_tie_break_uses_segment_and_local_id() {
    // Identical token vectors -> identical MaxSim scores -> local_id ascending.
    let engine = build_engine(&[1.0, 1.0, 1.0], 4, true);
    let ctx = MaxSimContext::prepare(&engine, DIM, true).unwrap();
    let mut hits = run_dense(&engine, 3);
    // Reverse the baseline order to prove rerank applies the tie-break.
    hits.reverse();
    let mut scratch = scratch_for(DIM);
    let q = vec![127i8; DIM];
    let cfg = MaxSimRerankConfig {
        doc_token_cap: 4,
        shortlist: 3,
        ..Default::default()
    };
    scratch.set_query_tokens(&q, &[1.0f32], 1).unwrap();
    rerank_maxsim(&ctx, &mut hits, 3, &cfg, &mut scratch).unwrap();
    let ids: Vec<&str> = hits.iter().map(|h| h.external_id.as_str()).collect();
    assert_eq!(ids, vec!["doc0", "doc1", "doc2"]);
}

#[test]
fn rerank_applies_non_involutive_permutation_and_scores() {
    // MaxSim order is doc1 > doc2 > doc0 > doc3, while the input hits are
    // doc0..doc3. Applying the inverse permutation (the old bug) would produce
    // doc2, doc0, doc1, doc3, so this is a regression test for the cycle walk.
    let engine = build_engine(&[0.5, 1.0, 0.8, 0.2], 4, true);
    let ctx = MaxSimContext::prepare(&engine, DIM, true).unwrap();
    let mut hits = run_dense(&engine, 4);
    hits.sort_by(|a, b| a.external_id.cmp(&b.external_id));
    let mut scratch = scratch_for(DIM);
    let q = vec![127i8; DIM];
    let cfg = MaxSimRerankConfig {
        doc_token_cap: 4,
        shortlist: 4,
        ..Default::default()
    };
    scratch.set_query_tokens(&q, &[1.0f32], 1).unwrap();
    rerank_maxsim(&ctx, &mut hits, 4, &cfg, &mut scratch).unwrap();
    let ids: Vec<&str> = hits.iter().map(|h| h.external_id.as_str()).collect();
    assert_eq!(ids, vec!["doc1", "doc2", "doc0", "doc3"]);
    for pair in hits.windows(2) {
        assert!(
            pair[0].score > pair[1].score,
            "scores must stay attached to their reranked hits"
        );
    }
}

#[test]
fn set_query_tokens_rejects_short_buffers() {
    let mut scratch = scratch_for(DIM);
    assert!(scratch.set_query_tokens(&[], &[], 1).is_err());
}

#[test]
fn warmed_rerank_is_allocation_free() {
    let engine = build_engine(&[1.0, 0.5, 0.1, -0.4], 8, true);
    let ctx = MaxSimContext::prepare(&engine, DIM, true).unwrap();
    let baseline = run_dense(&engine, 4);
    let mut hits = baseline.clone();
    let mut scratch = scratch_for(DIM);
    let q = vec![127i8; DIM];
    let cfg = MaxSimRerankConfig {
        doc_token_cap: 8,
        shortlist: 4,
        ..Default::default()
    };
    scratch.set_query_tokens(&q, &[1.0f32], 1).unwrap();
    // Warm up.
    for _ in 0..3 {
        rerank_maxsim(&ctx, &mut hits, 4, &cfg, &mut scratch).unwrap();
    }
    kr_kernels::CountingAlloc::reset();
    kr_kernels::CountingAlloc::set_counting_thread(true);
    for _ in 0..50 {
        rerank_maxsim(&ctx, &mut hits, 4, &cfg, &mut scratch).unwrap();
    }
    kr_kernels::CountingAlloc::set_counting_thread(false);
    assert_eq!(
        kr_kernels::CountingAlloc::count(),
        0,
        "warmed MaxSim rerank allocated on the heap"
    );
}
