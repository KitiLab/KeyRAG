use std::collections::BTreeMap;

use kr_engine::{Engine, Filter, QueryError, QueryHit, QueryScratch, QuerySpec, SearchMode};
use kr_format::{ChunkInput, ColumnValue, Segment, SegmentBuilder};
use kr_index::lexical::LexicalBuilder;

#[cfg(not(miri))]
#[global_allocator]
static GLOBAL: kr_kernels::CountingAlloc = kr_kernels::CountingAlloc;

struct Xr64(u64);
impl Xr64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn range(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next() as usize) % n
        }
    }
    fn next_f32(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }
}

#[derive(Clone)]
struct SynthDoc {
    ext_id: String,
    text: String,
    tokens: Vec<String>,
    vec: Vec<f32>,
    groups: Vec<u64>,
    is_public: bool,
    tombstoned: bool,
    rank_val: i64,
    cat_val: String,
}

fn build_segment_from_docs(docs: &[SynthDoc], dim: usize) -> Segment {
    let mut sb = SegmentBuilder::new(dim).fixed_time(1).fixed_id(1);
    let mut lb = LexicalBuilder::default();
    for (i, d) in docs.iter().enumerate() {
        lb.add_chunk_tokens(i as u32, &d.tokens).unwrap();
        let cols = [
            ("rank", ColumnValue::I64(d.rank_val)),
            ("cat", ColumnValue::Categorical(d.cat_val.clone())),
        ];
        sb.add_chunk(ChunkInput {
            external_id: &d.ext_id,
            title: None,
            text: &d.text,
            vector: Some(&d.vec),
            group_ids: &d.groups,
            is_public: d.is_public,
            tombstoned: d.tombstoned,
            columns: &cols,
            token_count: d.tokens.len() as u32,
        })
        .unwrap();
    }
    lb.write_into_segment_builder(&mut sb).unwrap();
    let bytes = sb.build_to_vec().unwrap();
    Segment::from_bytes(&bytes).unwrap()
}

fn gen_docs(rng: &mut Xr64, n: usize, dim: usize) -> Vec<SynthDoc> {
    let cats = ["alpha", "beta", "gamma"];
    (0..n)
        .map(|i| {
            let ntok = 1 + rng.range(8);
            let tokens: Vec<String> = (0..ntok).map(|_| format!("w{}", rng.range(10))).collect();
            let text = tokens.join(" ");
            let mut vec: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
            let norm = vec.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
            for x in &mut vec {
                *x /= norm;
            }
            let ng = rng.range(3);
            let mut groups: Vec<u64> = (0..ng).map(|_| 1 + rng.range(6) as u64).collect();
            groups.sort_unstable();
            groups.dedup();
            SynthDoc {
                ext_id: format!("doc-{i:04}"),
                text,
                tokens,
                vec,
                groups,
                is_public: rng.range(5) == 0,
                tombstoned: rng.range(10) == 0,
                rank_val: rng.range(100) as i64,
                cat_val: cats[rng.range(cats.len())].to_string(),
            }
        })
        .collect()
}

fn brute_force_query(docs: &[SynthDoc], spec: &QuerySpec<'_>, dim: usize) -> Vec<(String, f32)> {
    let n_docs = docs.len() as f64;
    let total_toks: usize = docs.iter().map(|d| d.tokens.len()).sum();
    let avgdl = (total_toks as f64) / (n_docs.max(1.0));
    let k1 = 1.2f32;
    let b = 0.75f32;
    let c0 = k1 * (1.0 - b);
    let c1 = if avgdl > 0.0 {
        (f64::from(k1) * f64::from(b) / avgdl) as f32
    } else {
        0.0
    };

    let allowed: Vec<bool> = docs
        .iter()
        .map(|d| {
            if d.tombstoned {
                return false;
            }
            if let Some(p) = spec.principal {
                if !d.is_public && !d.groups.iter().any(|g| p.contains(g)) {
                    return false;
                }
            }
            for f in spec.filters {
                match f {
                    Filter::I64Eq { value, .. } if d.rank_val != *value => return false,
                    Filter::I64Range { min, max, .. } if d.rank_val < *min || d.rank_val > *max => {
                        return false
                    }
                    Filter::CategoricalEq { value, .. } if d.cat_val != *value => return false,
                    _ => {}
                }
            }
            true
        })
        .collect();

    let mut lex_cands: Vec<(usize, f32)> = Vec::new();
    if matches!(spec.mode, SearchMode::Hybrid | SearchMode::Lexical) && !spec.text.is_empty() {
        let qtoks = kr_models::analyzer::analyze_to_vec(spec.text);
        let mut qmerged: BTreeMap<String, usize> = BTreeMap::new();
        for t in qtoks {
            *qmerged.entry(t).or_insert(0) += 1;
        }
        let mut dfs: BTreeMap<String, usize> = BTreeMap::new();
        for qt in qmerged.keys() {
            let df = docs
                .iter()
                .filter(|d| d.tokens.iter().any(|t| t == qt))
                .count();
            dfs.insert(qt.clone(), df);
        }
        for (idx, d) in docs.iter().enumerate() {
            if !allowed[idx] {
                continue;
            }
            let mut sc = 0.0f64;
            let mut hit = false;
            for (qt, &qtf) in &qmerged {
                let df = dfs[qt];
                if df == 0 {
                    continue;
                }
                let tf = d.tokens.iter().filter(|t| *t == qt).count();
                if tf > 0 {
                    let idf = (1.0 + (n_docs - df as f64 + 0.5) / (df as f64 + 0.5)).ln() as f32;
                    let w = (qtf as f32) * idf * (k1 + 1.0);
                    let tf_f = tf as f32;
                    let dl_f = d.tokens.len() as f32;
                    sc += f64::from(w * tf_f / (tf_f + c0 + c1 * dl_f));
                    hit = true;
                }
            }
            if hit {
                lex_cands.push((idx, sc as f32));
            }
        }
        lex_cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        lex_cands.truncate(spec.lexical_candidates.max(spec.k));
    }

    let mut dense_cands: Vec<(usize, f32)> = Vec::new();
    if matches!(spec.mode, SearchMode::Hybrid | SearchMode::Dense) {
        if let Some(qv) = spec.query_vector {
            let mut qi8 = vec![0i8; dim];
            let qscale = kr_index::dense::quantize_query_i8(qv, dim, &mut qi8);
            for (idx, d) in docs.iter().enumerate() {
                if !allowed[idx] {
                    continue;
                }
                let mut di8 = vec![0i8; dim];
                let dscale = kr_index::dense::quantize_query_i8(&d.vec, dim, &mut di8);
                let dot: i32 = qi8
                    .iter()
                    .zip(di8.iter())
                    .map(|(&a, &b)| i32::from(a) * i32::from(b))
                    .sum();
                dense_cands.push((idx, (dot as f32) * (qscale * dscale)));
            }
            dense_cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            dense_cands.truncate(spec.dense_candidates.max(spec.k));
        }
    }

    let mut rrf: BTreeMap<usize, f32> = BTreeMap::new();
    for (r, &(idx, _)) in lex_cands.iter().enumerate() {
        *rrf.entry(idx).or_insert(0.0) += 1.0 / (60.0 + (r + 1) as f32);
    }
    for (r, &(idx, _)) in dense_cands.iter().enumerate() {
        *rrf.entry(idx).or_insert(0.0) += 1.0 / (60.0 + (r + 1) as f32);
    }
    let mut fused: Vec<(usize, f32)> = rrf.into_iter().collect();
    fused.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    fused.truncate(spec.k);
    fused
        .into_iter()
        .map(|(i, s)| (docs[i].ext_id.clone(), s))
        .collect()
}

#[test]
fn test_engine_differential_500_random_indexes() {
    let n_iters = if cfg!(miri) { 3 } else { 500 };
    let mut rng = Xr64(0xDEAD_BEEF_1122_3344);
    let dim = if cfg!(miri) { 16usize } else { 64usize };

    for it in 0..n_iters {
        let n = if it == 0 {
            0
        } else {
            1 + rng.range(if cfg!(miri) { 20 } else { 120 })
        };
        let docs = gen_docs(&mut rng, n, dim);
        let seg = build_segment_from_docs(&docs, dim);
        let engine = Engine::new(vec![seg], true).unwrap();
        let mut scratch = QueryScratch::for_engine(&engine);

        let qvec: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
        let qtext = if it % 7 == 0 { "" } else { "w0 w1 w99" };
        let mode = match it % 3 {
            0 => SearchMode::Hybrid,
            1 => SearchMode::Lexical,
            _ => SearchMode::Dense,
        };
        let principal_groups = [1u64, 3u64];
        let principal = if (it & 1) == 0 {
            Some(&principal_groups[..])
        } else {
            None
        };
        let filters = match it % 4 {
            1 => vec![Filter::CategoricalEq {
                column: "cat".into(),
                value: "alpha".into(),
            }],
            2 => vec![Filter::I64Range {
                column: "rank".into(),
                min: 20,
                max: 70,
            }],
            3 => vec![Filter::I64Eq {
                column: "rank".into(),
                value: 42,
            }],
            _ => vec![],
        };
        let k = 1 + rng.range(25);
        let spec = QuerySpec {
            text: qtext,
            query_vector: Some(&qvec),
            filters: &filters,
            principal,
            k,
            mode,
            lexical_candidates: 100,
            dense_candidates: 100,
            w_lexical: 1.0,
            w_dense: 1.0,
            threads: 1,
        };
        let mut out = vec![QueryHit::with_capacity(32); k];
        let got_n = engine.query(&spec, &mut scratch, &mut out).unwrap();
        let exp = brute_force_query(&docs, &spec, dim);

        assert_eq!(got_n, exp.len(), "iter {it} len mismatch");
        for (i, (g, (eid, es))) in out[..got_n].iter().zip(exp.iter()).enumerate() {
            assert_eq!(&g.external_id, eid, "iter {it} pos {i} id mismatch");
            assert!((g.score - *es).abs() < 1e-5, "iter {it} score mismatch");
        }
    }
}

#[test]
fn test_permission_suite_100k_queries() {
    let n_queries = if cfg!(miri) { 10 } else { 100_000 };
    let mut rng = Xr64(0x9876_5432_10FE_DCBA);
    let dim = if cfg!(miri) { 16usize } else { 64usize };
    let docs = gen_docs(&mut rng, if cfg!(miri) { 24 } else { 128 }, dim);
    let seg = build_segment_from_docs(&docs, dim);
    let engine = Engine::new(vec![seg], false).unwrap();
    let mut scratch = QueryScratch::for_engine(&engine);
    let mut out = vec![QueryHit::with_capacity(32); 20];
    let qvec = vec![0.5f32; dim];

    // Principal None rejected when open_mode = false
    let bad = engine.query(
        &QuerySpec {
            text: "w0",
            query_vector: Some(&qvec),
            principal: None,
            k: 5,
            ..Default::default()
        },
        &mut scratch,
        &mut out,
    );
    assert!(matches!(bad, Err(QueryError::MissingPrincipal)));

    for _ in 0..n_queries {
        let g1 = (1 + rng.range(8)) as u64;
        let g2 = (1 + rng.range(8)) as u64;
        let p = [g1, g2];
        let spec = QuerySpec {
            text: "w0 w1",
            query_vector: Some(&qvec),
            principal: Some(&p),
            k: 20,
            mode: SearchMode::Hybrid,
            ..Default::default()
        };
        let cnt = engine.query(&spec, &mut scratch, &mut out).unwrap();
        for h in &out[..cnt] {
            let d = &docs[h.local_id as usize];
            assert!(!d.tombstoned, "tombstoned doc returned");
            assert!(
                d.is_public || d.groups.iter().any(|g| p.contains(g)),
                "unauthorized doc returned: {:?}",
                d.groups
            );
        }
    }
}

#[test]
fn test_multi_segment_equivalence_and_edge_cases() {
    let mut rng = Xr64(0xAAAA_BBBB_CCCC_DDDD);
    let dim = if cfg!(miri) { 16usize } else { 64usize };
    let docs = gen_docs(&mut rng, if cfg!(miri) { 25 } else { 100 }, dim);

    let single = build_segment_from_docs(&docs, dim);
    let eng1 = Engine::new(vec![single], true).unwrap();

    let mut segs5 = Vec::new();
    for chunk in docs.chunks(if cfg!(miri) { 5 } else { 20 }) {
        segs5.push(build_segment_from_docs(chunk, dim));
    }
    let eng5 = Engine::new(segs5, true).unwrap();

    let mut s1 = QueryScratch::for_engine(&eng1);
    let mut s5 = QueryScratch::for_engine(&eng5);
    let qvec: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
    let spec = QuerySpec {
        text: "w0 w2 w3",
        query_vector: Some(&qvec),
        principal: None,
        k: 50,
        mode: SearchMode::Hybrid,
        ..Default::default()
    };
    let mut o1 = vec![QueryHit::with_capacity(32); 50];
    let mut o5 = vec![QueryHit::with_capacity(32); 50];
    let n1 = eng1.query(&spec, &mut s1, &mut o1).unwrap();
    let n5 = eng5.query(&spec, &mut s5, &mut o5).unwrap();
    assert_eq!(n1, n5);
    for (a, b) in o1[..n1].iter().zip(o5[..n5].iter()) {
        assert_eq!(a.external_id, b.external_id);
        assert!((a.score - b.score).abs() < 1e-5);
    }

    // BufferTooSmall returns required size
    let mut tiny = vec![QueryHit::with_capacity(32); 1];
    let err = eng1.query(&spec, &mut s1, &mut tiny);
    assert!(matches!(err, Err(QueryError::BufferTooSmall { required }) if required == n1));
}

#[cfg(not(miri))]
#[test]
fn test_zero_heap_allocations_on_query_hot_path() {
    let mut rng = Xr64(0x5555_6666_7777_8888);
    let dim = 64usize;
    let docs = gen_docs(&mut rng, 200, dim);
    let seg = build_segment_from_docs(&docs, dim);
    let engine = Engine::new(vec![seg], false).unwrap();
    let mut scratch = QueryScratch::for_engine(&engine);
    let mut out = vec![QueryHit::with_capacity(64); 20];
    let qvec: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
    let flts = [Filter::CategoricalEq {
        column: "cat".into(),
        value: "alpha".into(),
    }];
    let spec = QuerySpec {
        text: "w0 w1 w2",
        query_vector: Some(&qvec),
        filters: &flts,
        principal: Some(&[1, 2]),
        k: 20,
        mode: SearchMode::Hybrid,
        ..Default::default()
    };

    // Warmup (also initializes TLS before counting)
    let _ = engine.query(&spec, &mut scratch, &mut out).unwrap();

    kr_kernels::CountingAlloc::reset();
    kr_kernels::CountingAlloc::set_counting_thread(true);
    for _ in 0..100 {
        let _ = engine.query(&spec, &mut scratch, &mut out).unwrap();
    }
    kr_kernels::CountingAlloc::set_counting_thread(false);
    let allocs = kr_kernels::CountingAlloc::count();
    assert_eq!(
        allocs, 0,
        "expected 0 heap allocations on hot query path, got {allocs}"
    );
}

fn brute_force_multisegment_query(
    segs_docs: &[Vec<SynthDoc>],
    spec: &QuerySpec<'_>,
    dim: usize,
) -> Vec<(String, f32)> {
    let n_docs: f64 = segs_docs.iter().map(|d| d.len()).sum::<usize>() as f64;
    let total_toks: usize = segs_docs
        .iter()
        .flat_map(|d| d.iter())
        .map(|d| d.tokens.len())
        .sum();
    let avgdl = total_toks as f64 / n_docs.max(1.0);
    let k1 = 1.2f32;
    let b = 0.75f32;
    let c0 = k1 * (1.0 - b);
    let c1 = if avgdl > 0.0 {
        (f64::from(k1) * f64::from(b) / avgdl) as f32
    } else {
        0.0
    };

    let allowed: Vec<Vec<bool>> = segs_docs
        .iter()
        .map(|docs| {
            docs.iter()
                .map(|d| {
                    if d.tombstoned {
                        return false;
                    }
                    if let Some(p) = spec.principal {
                        if !d.is_public && !d.groups.iter().any(|g| p.contains(g)) {
                            return false;
                        }
                    }
                    for f in spec.filters {
                        match f {
                            Filter::I64Eq { value, .. } if d.rank_val != *value => return false,
                            Filter::I64Range { min, max, .. }
                                if d.rank_val < *min || d.rank_val > *max =>
                            {
                                return false
                            }
                            Filter::CategoricalEq { value, .. } if d.cat_val != *value => {
                                return false
                            }
                            _ => {}
                        }
                    }
                    true
                })
                .collect()
        })
        .collect();

    let lex_cap = spec.lexical_candidates.max(spec.k);
    let mut lex_global: Vec<(usize, usize, f32)> = Vec::new();
    if matches!(spec.mode, SearchMode::Hybrid | SearchMode::Lexical) && !spec.text.is_empty() {
        let qtoks = kr_models::analyzer::analyze_to_vec(spec.text);
        let mut qmerged: BTreeMap<String, usize> = BTreeMap::new();
        for t in qtoks {
            *qmerged.entry(t).or_insert(0) += 1;
        }
        let mut dfs: BTreeMap<String, usize> = BTreeMap::new();
        for qt in qmerged.keys() {
            let df = segs_docs
                .iter()
                .flat_map(|docs| docs.iter())
                .filter(|d| d.tokens.iter().any(|t| t == qt))
                .count();
            dfs.insert(qt.clone(), df);
        }
        for (seg_idx, docs) in segs_docs.iter().enumerate() {
            let mut seg_cands: Vec<(usize, f32)> = Vec::new();
            for (local_id, d) in docs.iter().enumerate() {
                if !allowed[seg_idx][local_id] {
                    continue;
                }
                let mut sc = 0.0f64;
                let mut hit = false;
                for (qt, &qtf) in &qmerged {
                    let df = dfs[qt];
                    if df == 0 {
                        continue;
                    }
                    let tf = d.tokens.iter().filter(|t| *t == qt).count();
                    if tf > 0 {
                        let idf =
                            (1.0 + (n_docs - df as f64 + 0.5) / (df as f64 + 0.5)).ln() as f32;
                        let w = (qtf as f32) * idf * (k1 + 1.0);
                        let tf_f = tf as f32;
                        let dl_f = d.tokens.len() as f32;
                        sc += f64::from(w * tf_f / (tf_f + c0 + c1 * dl_f));
                        hit = true;
                    }
                }
                if hit {
                    seg_cands.push((local_id, sc as f32));
                }
            }
            seg_cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            seg_cands.truncate(lex_cap);
            for (local_id, sc) in seg_cands {
                lex_global.push((seg_idx, local_id, sc));
            }
        }
        lex_global.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        });
        lex_global.truncate(lex_cap);
    }

    let dense_cap = spec.dense_candidates.max(spec.k);
    let mut dense_global: Vec<(usize, usize, f32)> = Vec::new();
    if matches!(spec.mode, SearchMode::Hybrid | SearchMode::Dense) {
        if let Some(qv) = spec.query_vector {
            let mut qi8 = vec![0i8; dim];
            let qscale = kr_index::dense::quantize_query_i8(qv, dim, &mut qi8);
            for (seg_idx, docs) in segs_docs.iter().enumerate() {
                let mut seg_cands: Vec<(usize, f32)> = Vec::new();
                for (local_id, d) in docs.iter().enumerate() {
                    if !allowed[seg_idx][local_id] {
                        continue;
                    }
                    let mut di8 = vec![0i8; dim];
                    let dscale = kr_index::dense::quantize_query_i8(&d.vec, dim, &mut di8);
                    let acc: i32 = qi8
                        .iter()
                        .zip(di8.iter())
                        .map(|(&a, &b)| i32::from(a) * i32::from(b))
                        .sum();
                    seg_cands.push((local_id, (acc as f32) * (qscale * dscale)));
                }
                seg_cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                seg_cands.truncate(dense_cap);
                for (local_id, sc) in seg_cands {
                    dense_global.push((seg_idx, local_id, sc));
                }
            }
            dense_global.sort_by(|a, b| {
                b.2.total_cmp(&a.2)
                    .then_with(|| a.0.cmp(&b.0))
                    .then_with(|| a.1.cmp(&b.1))
            });
            dense_global.truncate(dense_cap);
        }
    }

    let mut rrf: BTreeMap<(usize, usize), f32> = BTreeMap::new();
    for (idx, &(s, l, _)) in lex_global.iter().enumerate() {
        let rank = (idx + 1) as f32;
        *rrf.entry((s, l)).or_insert(0.0) += spec.w_lexical / (60.0 + rank);
    }
    for (idx, &(s, l, _)) in dense_global.iter().enumerate() {
        let rank = (idx + 1) as f32;
        *rrf.entry((s, l)).or_insert(0.0) += spec.w_dense / (60.0 + rank);
    }
    let mut fused: Vec<((usize, usize), f32)> = rrf.into_iter().collect();
    fused.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| a.0 .0.cmp(&b.0 .0))
            .then_with(|| a.0 .1.cmp(&b.0 .1))
    });
    fused.truncate(spec.k);
    fused
        .into_iter()
        .map(|((s, l), sc)| (segs_docs[s][l].ext_id.clone(), sc))
        .collect()
}

#[test]
fn test_multisegment_candidate_merge_and_truncation() {
    let mut rng = Xr64(0x9E37_79B9_7F4A_7C15);
    let dim = 64usize;
    #[cfg(miri)]
    let sizes = [16usize, 32, 20];
    #[cfg(not(miri))]
    let sizes = [30usize, 140, 50];

    let mut segs_docs = Vec::new();
    let mut segs = Vec::new();
    for (si, &n) in sizes.iter().enumerate() {
        let mut docs = gen_docs(&mut rng, n, dim);
        for (li, d) in docs.iter_mut().enumerate() {
            d.ext_id = format!("s{si}-d{li:04}");
            // Contrast segment lengths & plant cross-segment tie-break docs
            if (si == 2 && li < 4) || (si == 0 && li < 2) {
                d.tokens = vec!["tietok".into(), "w0".into()];
                d.text = "tietok w0".into();
                d.is_public = true;
                d.tombstoned = false;
                d.rank_val = 50;
                d.cat_val = "alpha".into();
            } else if si == 2 {
                for _ in 0..8 {
                    d.tokens.push(format!("w{}", rng.range(10)));
                }
                d.text = d.tokens.join(" ");
            }
        }
        segs.push(build_segment_from_docs(&docs, dim));
        segs_docs.push(docs);
    }

    let engine = Engine::new(segs, false).unwrap().with_hnsw_ef(0);
    let mut scratch = QueryScratch::for_engine(&engine);
    let qvec: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
    let flts = [
        Filter::I64Range {
            column: "rank".into(),
            min: 10,
            max: 90,
        },
        Filter::CategoricalEq {
            column: "cat".into(),
            value: "alpha".into(),
        },
    ];

    for (mode, lc, dc, k, use_flt) in [
        (SearchMode::Lexical, 5, 5, 10, false),
        (SearchMode::Hybrid, 5, 6, 10, false),
        (SearchMode::Hybrid, 12, 15, 10, true),
        (SearchMode::Hybrid, 25, 20, 15, false),
    ] {
        let spec = QuerySpec {
            text: "tietok w0 w0 w2",
            query_vector: Some(&qvec),
            filters: if use_flt { &flts } else { &[] },
            principal: Some(&[1, 3]),
            k,
            mode,
            lexical_candidates: lc,
            dense_candidates: dc,
            ..Default::default()
        };
        let mut out = vec![QueryHit::with_capacity(32); k];
        let n = engine.query(&spec, &mut scratch, &mut out).unwrap();
        let expected = brute_force_multisegment_query(&segs_docs, &spec, dim);
        assert_eq!(n, expected.len(), "mode={mode:?} lc={lc} dc={dc} k={k}");
        for (idx, (got, (exp_id, exp_sc))) in out[..n].iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                got.external_id, *exp_id,
                "mode={mode:?} lc={lc} dc={dc} k={k} idx={idx} got_sc={} (lex_r={}, dense_r={}) exp_sc={exp_sc}",
                got.score, got.lexical_rank, got.dense_rank
            );
            assert!(
                (got.score - *exp_sc).abs() < 1e-5,
                "score mismatch for {}: {} vs {}",
                got.external_id,
                got.score,
                exp_sc
            );
        }
    }
}

#[test]
fn test_parallel_vs_sequential_parity_and_concurrency() {
    let mut rng = Xr64(0xABCD_EF01_2345_6789);
    let dim = 64usize;
    let sizes = if cfg!(miri) {
        [12usize, 18, 10]
    } else {
        [40usize, 130, 50]
    };
    let mut segs = Vec::new();
    for (si, &n) in sizes.iter().enumerate() {
        let mut docs = gen_docs(&mut rng, n, dim);
        for (li, d) in docs.iter_mut().enumerate() {
            d.ext_id = format!("p{si}-d{li:04}");
        }
        segs.push(build_segment_from_docs(&docs, dim));
    }

    let engine = Engine::new(segs, false)
        .unwrap()
        .with_hnsw_ef(0)
        .with_parallel_min_chunks(0);
    let mut s1 = QueryScratch::for_engine(&engine);
    let mut s2 = QueryScratch::for_engine(&engine);
    s2.warm_parallel_worker(&engine);

    let qvec: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
    let flts = [Filter::I64Range {
        column: "rank".into(),
        min: 15,
        max: 85,
    }];

    // Invalid threads rejected explicitly
    for bad_t in [0usize, 3] {
        let bad = engine.query(
            &QuerySpec {
                text: "w0 w1",
                query_vector: Some(&qvec),
                principal: Some(&[1]),
                k: 5,
                threads: bad_t,
                ..Default::default()
            },
            &mut s2,
            &mut vec![QueryHit::with_capacity(32); 5],
        );
        assert!(matches!(bad, Err(QueryError::InvalidThreads)));
    }

    // Parity across Hybrid, Lexical-only, Dense-only, empty text, missing vector, filtered
    struct ParityCase<'a>(&'a str, Option<&'a [f32]>, SearchMode, &'a [Filter]);
    let cases = [
        ParityCase("w0 w1 w2", Some(&qvec), SearchMode::Hybrid, &[]),
        ParityCase("w0 w1 w2", Some(&qvec), SearchMode::Hybrid, &flts),
        ParityCase("w0 w1", Some(&qvec), SearchMode::Lexical, &[]),
        ParityCase("w0 w1", None, SearchMode::Hybrid, &[]),
        ParityCase("", Some(&qvec), SearchMode::Hybrid, &[]),
        ParityCase("w0 w1", Some(&qvec), SearchMode::Dense, &[]),
    ];

    let k = 15usize;
    let mut o1 = vec![QueryHit::with_capacity(32); k];
    let mut o2 = vec![QueryHit::with_capacity(32); k];
    let mut o2_repeat = vec![QueryHit::with_capacity(32); k];
    for (ci, ParityCase(text, qv, mode, filters)) in cases.iter().enumerate() {
        let spec1 = QuerySpec {
            text,
            query_vector: *qv,
            filters,
            principal: Some(&[1, 2]),
            k,
            mode: *mode,
            lexical_candidates: 15,
            dense_candidates: 15,
            threads: 1,
            ..Default::default()
        };
        let spec2 = QuerySpec {
            threads: 2,
            ..spec1.clone()
        };
        let n1 = engine.query(&spec1, &mut s1, &mut o1).unwrap();
        assert!(!s1.last_parallel_used());
        let n2 = engine.query(&spec2, &mut s2, &mut o2).unwrap();
        assert_eq!(
            s2.last_parallel_used(),
            matches!(mode, SearchMode::Hybrid) && !text.is_empty() && qv.is_some()
        );
        let n2r = engine.query(&spec2, &mut s2, &mut o2_repeat).unwrap();
        assert_eq!(n1, n2, "case {ci} len mismatch");
        assert_eq!(n2, n2r, "case {ci} repeat len mismatch");
        for i in 0..n1 {
            assert_eq!(o1[i].external_id, o2[i].external_id, "case {ci} idx {i}");
            assert_eq!(o2[i].external_id, o2_repeat[i].external_id);
            assert!((o1[i].score - o2[i].score).abs() < 1e-5);
        }
    }

    // Concurrent independent query calls with separate QueryScratch instances
    let spec_ref = QuerySpec {
        text: "w0 w2 w3",
        query_vector: Some(&qvec),
        filters: &flts,
        principal: Some(&[1, 2]),
        k,
        mode: SearchMode::Hybrid,
        threads: 2,
        ..Default::default()
    };
    let n_exp = engine.query(&spec_ref, &mut s1, &mut o1).unwrap();
    let iters = if cfg!(miri) { 3 } else { 20 };
    std::thread::scope(|scope| {
        let h1 = scope.spawn(|| {
            let mut sc = QueryScratch::for_engine(&engine);
            let mut out = vec![QueryHit::with_capacity(32); k];
            for _ in 0..iters {
                let n = engine.query(&spec_ref, &mut sc, &mut out).unwrap();
                assert_eq!(n, n_exp);
                for i in 0..n {
                    assert_eq!(out[i].external_id, o1[i].external_id);
                }
            }
        });
        let h2 = scope.spawn(|| {
            let mut sc = QueryScratch::for_engine(&engine);
            let mut out = vec![QueryHit::with_capacity(32); k];
            for _ in 0..iters {
                let n = engine.query(&spec_ref, &mut sc, &mut out).unwrap();
                assert_eq!(n, n_exp);
                for i in 0..n {
                    assert_eq!(out[i].external_id, o1[i].external_id);
                }
            }
        });
        h1.join().unwrap();
        h2.join().unwrap();
    });
}

#[cfg(not(miri))]
#[test]
fn test_zero_heap_allocations_parallel_threads2() {
    let mut rng = Xr64(0x7777_8888_9999_AAAA);
    let dim = 64usize;
    let docs = gen_docs(&mut rng, 200, dim);
    let seg = build_segment_from_docs(&docs, dim);
    let engine = Engine::new(vec![seg], false)
        .unwrap()
        .with_parallel_min_chunks(0);
    let mut scratch = QueryScratch::for_engine(&engine);
    scratch.warm_parallel_worker(&engine);
    let mut out = vec![QueryHit::with_capacity(64); 20];
    let qvec: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
    let spec = QuerySpec {
        text: "w0 w1 w2",
        query_vector: Some(&qvec),
        principal: Some(&[1, 2]),
        k: 20,
        mode: SearchMode::Hybrid,
        threads: 2,
        ..Default::default()
    };

    let _ = engine.query(&spec, &mut scratch, &mut out).unwrap();

    kr_kernels::CountingAlloc::reset();
    kr_kernels::CountingAlloc::set_counting_thread(true);
    for _ in 0..50 {
        let _ = engine.query(&spec, &mut scratch, &mut out).unwrap();
    }
    kr_kernels::CountingAlloc::set_counting_thread(false);
    let allocs = kr_kernels::CountingAlloc::count();
    assert_eq!(
        allocs, 0,
        "expected 0 heap allocations on warmed threads=2 path, got {allocs}"
    );
}

#[test]
fn test_last_parallel_used_resets_on_invalid_query() {
    let mut rng = Xr64(0x1122_3344_5566_7788);
    let dim = 64usize;
    let docs = gen_docs(&mut rng, 16, dim);
    let seg = build_segment_from_docs(&docs, dim);
    let engine = Engine::new(vec![seg], false)
        .unwrap()
        .with_parallel_min_chunks(0);
    let mut scratch = QueryScratch::for_engine(&engine);
    let mut out = vec![QueryHit::with_capacity(32); 5];
    let qvec: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();

    let ok_spec = QuerySpec {
        text: "w0 w1",
        query_vector: Some(&qvec),
        principal: Some(&[1, 2]),
        k: 5,
        mode: SearchMode::Hybrid,
        threads: 2,
        ..Default::default()
    };
    let _ = engine.query(&ok_spec, &mut scratch, &mut out).unwrap();
    assert!(scratch.last_parallel_used());

    // Invalid k = 0 must reset last_parallel_used before returning error
    let bad_k = QuerySpec {
        k: 0,
        ..ok_spec.clone()
    };
    assert!(matches!(
        engine.query(&bad_k, &mut scratch, &mut out),
        Err(QueryError::InvalidK)
    ));
    assert!(!scratch.last_parallel_used());

    // Invalid missing principal must also reset last_parallel_used
    let _ = engine.query(&ok_spec, &mut scratch, &mut out).unwrap();
    assert!(scratch.last_parallel_used());
    let bad_p = QuerySpec {
        principal: None,
        ..ok_spec
    };
    assert!(matches!(
        engine.query(&bad_p, &mut scratch, &mut out),
        Err(QueryError::MissingPrincipal)
    ));
    assert!(!scratch.last_parallel_used());
}
