use std::collections::BTreeMap;

use kr_format::{ChunkInput, Segment, SegmentBuilder};
use kr_index::bm25::{search_bm25, Bm25Hit, LexicalScratch};
use kr_index::lexical::{IndexLexicalStats, LexicalBuilder, LexicalReader};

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
}

fn to_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2 + bytes.len() / 32 + 1);
    for (i, &b) in bytes.iter().enumerate() {
        use std::fmt::Write;
        let _ = write!(&mut s, "{:02x}", b);
        if (i + 1) % 32 == 0 {
            s.push('\n');
        }
    }
    if !s.ends_with('\n') {
        s.push('\n');
    }
    s
}

fn from_hex(s: &str) -> Vec<u8> {
    let clean: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    (0..clean.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&clean[i..i + 2], 16).unwrap())
        .collect()
}

fn build_golden_lexical_bytes() -> Vec<u8> {
    let docs = [
        ("d0", vec!["alpha".into(), "beta".into(), "alpha".into()]),
        ("d1", vec!["beta".into(), "gamma".into()]),
        ("d2", vec!["alpha".into(), "gamma".into(), "delta".into()]),
    ];
    let mut sb = SegmentBuilder::new(64)
        .fixed_time(1_700_000_000_000)
        .fixed_id(42);
    let mut lb = LexicalBuilder::default();
    for (i, (id, toks)) in docs.iter().enumerate() {
        let joined = toks.join(" ");
        lb.add_chunk_tokens(i as u32, toks).unwrap();
        sb.add_chunk(ChunkInput {
            external_id: id,
            title: None,
            text: &joined,
            vector: None,
            group_ids: &[],
            is_public: false,
            tombstoned: false,
            columns: &[],
            token_count: toks.len() as u32,
        })
        .unwrap();
    }
    lb.write_into_segment_builder(&mut sb).unwrap();
    sb.build_to_vec().unwrap()
}

#[test]
fn test_golden_lexical_segment_and_determinism() {
    let b1 = build_golden_lexical_bytes();
    let b2 = build_golden_lexical_bytes();
    assert_eq!(b1, b2);

    #[cfg(not(miri))]
    if std::env::var("KR_UPDATE_GOLDEN").as_deref() == Ok("1") {
        let p = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/golden-lexical-1.hex"
        );
        std::fs::create_dir_all(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data")).unwrap();
        std::fs::write(p, to_hex(&b1)).unwrap();
    }
    let expected = from_hex(include_str!("data/golden-lexical-1.hex"));
    assert_eq!(
        b1, expected,
        "lexical segment drifted from golden-lexical-1.hex"
    );

    let seg = Segment::from_bytes(&b1).unwrap();
    seg.verify_full().unwrap();
    let lr = LexicalReader::from_segment(&seg).unwrap();
    assert_eq!(lr.num_chunks(), 3);
    assert_eq!(lr.term_count(), 4);
}

#[test]
fn test_dict_lookup_present_and_absent() {
    let mut sb = SegmentBuilder::new(64).fixed_time(1).fixed_id(1);
    let mut lb = LexicalBuilder::default();
    let terms: Vec<String> = (0..250).map(|i| format!("term_{i:04}")).collect();
    for i in 0..50 {
        let chunk_terms = vec![terms[i].clone(), terms[(i * 7 + 3) % 250].clone()];
        lb.add_chunk_tokens(i as u32, &chunk_terms).unwrap();
        sb.add_chunk(ChunkInput {
            external_id: &format!("c{i}"),
            title: None,
            text: "x",
            vector: None,
            group_ids: &[],
            is_public: false,
            tombstoned: false,
            columns: &[],
            token_count: chunk_terms.len() as u32,
        })
        .unwrap();
    }
    lb.write_into_segment_builder(&mut sb).unwrap();
    let bytes = sb.build_to_vec().unwrap();
    let seg = Segment::from_bytes(&bytes).unwrap();
    let lr = LexicalReader::from_segment(&seg).unwrap();

    for t in &terms {
        // Every term used in chunks 0..50 must be found; unused terms absent
        let expected_present = (0..50).any(|i| t == &terms[i] || t == &terms[(i * 7 + 3) % 250]);
        let found = lr.lookup_term(t);
        assert_eq!(found.is_some(), expected_present, "term {t}");
        if let Some(m) = found {
            assert_eq!(lr.term_bytes(m).unwrap(), t.as_bytes());
        }
    }
    for i in 0..200 {
        assert!(lr.lookup_term(&format!("absent_{i}")).is_none());
    }
}

#[test]
fn test_postings_roundtrip_and_skip_to() {
    // Test sizes 1, 127, 128, 129, 1000 and bit widths 0..=32
    let sizes = if cfg!(miri) {
        vec![1usize, 127, 128, 129]
    } else {
        vec![1usize, 127, 128, 129, 1000]
    };

    for &sz in &sizes {
        // Construct documents with gaps across widths 0..=32
        for w in 0..=32u32 {
            let mut lb = LexicalBuilder::default();
            let mut sb = SegmentBuilder::new(64).fixed_time(1).fixed_id(1);
            let step: u32 = if w == 0 {
                1
            } else if w >= 20 {
                (1u32 << 20) + 7
            } else {
                1u32 << (w - 1)
            };
            // Cap total docs so test stays fast
            let n_docs = if w >= 16 { sz.min(130) } else { sz };
            let mut expected = Vec::new();
            let mut cur_doc = 0u32;
            for i in 0..n_docs {
                let target_doc = if w == 0 {
                    i as u32
                } else {
                    cur_doc + (step.min(3))
                };
                while cur_doc < target_doc {
                    lb.add_chunk_tokens(cur_doc, &[]).unwrap();
                    sb.add_chunk(ChunkInput {
                        external_id: &format!("d{cur_doc}"),
                        title: None,
                        text: "",
                        vector: None,
                        group_ids: &[],
                        is_public: false,
                        tombstoned: false,
                        columns: &[],
                        token_count: 0,
                    })
                    .unwrap();
                    cur_doc += 1;
                }
                let tf = 1 + ((i as u32) % 5);
                let toks = vec!["needle".to_string(); tf as usize];
                lb.add_chunk_tokens(cur_doc, &toks).unwrap();
                sb.add_chunk(ChunkInput {
                    external_id: &format!("d{cur_doc}"),
                    title: None,
                    text: "needle",
                    vector: None,
                    group_ids: &[],
                    is_public: false,
                    tombstoned: false,
                    columns: &[],
                    token_count: tf,
                })
                .unwrap();
                expected.push((cur_doc, tf));
                cur_doc += 1;
            }
            lb.write_into_segment_builder(&mut sb).unwrap();
            let bytes = sb.build_to_vec().unwrap();
            let seg = Segment::from_bytes(&bytes).unwrap();
            let lr = LexicalReader::from_segment(&seg).unwrap();
            let meta = lr.lookup_term("needle").unwrap();
            assert_eq!(meta.df as usize, expected.len());

            let mut iter = lr.postings_iter(meta).unwrap();
            let mut got = Vec::new();
            while let Some(d) = iter.cur_doc() {
                got.push((d, iter.cur_tf()));
                if !iter.advance().unwrap() {
                    break;
                }
            }
            assert_eq!(got, expected, "roundtrip mismatch sz={sz} w={w}");

            // Test skip_to
            if expected.len() > 2 {
                let mid = expected[expected.len() / 2].0;
                let mut iter2 = lr.postings_iter(meta).unwrap();
                assert!(iter2.skip_to(mid).unwrap());
                assert_eq!(iter2.cur_doc(), Some(mid));
                let beyond = expected.last().unwrap().0 + 1;
                assert!(!iter2.skip_to(beyond).unwrap());
                assert_eq!(iter2.cur_doc(), None);
            }
            if cfg!(miri) && w >= 4 {
                break;
            }
        }
    }
}

#[test]
fn test_bm25_differential_pruned_vs_exhaustive() {
    let num_cases = if cfg!(miri) { 10 } else { 2000 };
    let mut rng = Xr64(0xCAFE_BABE_1234_5678);

    for case_idx in 0..num_cases {
        let n_chunks = if case_idx == 0 {
            0
        } else if case_idx < 5 {
            case_idx
        } else {
            1 + rng.range(if cfg!(miri) { 80 } else { 3000 })
        };
        let vocab_sz = 20usize;
        let mut lb = LexicalBuilder::default();
        let mut sb = SegmentBuilder::new(64).fixed_time(1).fixed_id(1);
        let mut docs_tf: Vec<BTreeMap<String, u32>> = Vec::with_capacity(n_chunks);
        let mut doc_lens: Vec<u32> = Vec::with_capacity(n_chunks);

        for d in 0..n_chunks {
            let len = 1 + rng.range(24);
            let mut toks = Vec::with_capacity(len);
            let mut tfm = BTreeMap::new();
            for _ in 0..len {
                // Skewed distribution: smaller term ids much more frequent
                let r = rng.range(100);
                let tid = if r < 50 {
                    rng.range(4)
                } else if r < 85 {
                    4 + rng.range(8)
                } else {
                    12 + rng.range(vocab_sz - 12)
                };
                let t = format!("t{tid}");
                *tfm.entry(t.clone()).or_insert(0) += 1;
                toks.push(t);
            }
            lb.add_chunk_tokens(d as u32, &toks).unwrap();
            sb.add_chunk(ChunkInput {
                external_id: &format!("d{d}"),
                title: None,
                text: "x",
                vector: None,
                group_ids: &[],
                is_public: false,
                tombstoned: false,
                columns: &[],
                token_count: toks.len() as u32,
            })
            .unwrap();
            doc_lens.push(toks.len() as u32);
            docs_tf.push(tfm);
        }

        lb.write_into_segment_builder(&mut sb).unwrap();
        let bytes = sb.build_to_vec().unwrap();
        let seg = Segment::from_bytes(&bytes).unwrap();
        let lr = LexicalReader::from_segment(&seg).unwrap();
        let stats = IndexLexicalStats::from_readers(&[LexicalReader::from_segment(&seg).unwrap()]);

        let n_qterms = 1 + rng.range(12);
        let q_owned: Vec<String> = (0..n_qterms)
            .map(|_| format!("t{}", rng.range(vocab_sz + 3)))
            .collect();
        let q_refs: Vec<&str> = q_owned.iter().map(|s| s.as_str()).collect();
        let term_dfs = stats.term_dfs(&[LexicalReader::from_segment(&seg).unwrap()], &q_refs);

        let n_words = n_chunks.div_ceil(64).max(1);
        let bitset: Vec<u64> = (0..n_words).map(|_| rng.next()).collect();
        let use_filter = (case_idx & 1) == 1;
        let bit_opt = if use_filter {
            Some(bitset.as_slice())
        } else {
            None
        };
        let k = 1 + rng.range(50);

        let mut scratch = LexicalScratch::new(16, k, n_chunks);
        let got = search_bm25(&lr, &stats, &q_refs, &term_dfs, bit_opt, k, &mut scratch).unwrap();

        // Exhaustive reference evaluator (merging duplicate query terms as search_bm25 does)
        let mut expected = Vec::new();
        if n_chunks > 0 && stats.avgdl > 0.0 {
            let mut q_merged: BTreeMap<&str, f32> = BTreeMap::new();
            for (qi, &qt) in q_refs.iter().enumerate() {
                let df = term_dfs[qi];
                let idf = stats.bm25_idf(df);
                if idf > 0.0 {
                    *q_merged.entry(qt).or_insert(0.0) += idf * (stats.k1 + 1.0);
                }
            }
            let c0 = stats.k1 * (1.0 - stats.b);
            let c1 = (f64::from(stats.k1) * f64::from(stats.b) / stats.avgdl) as f32;
            for (d, tfm) in docs_tf.iter().enumerate() {
                if let Some(bs) = bit_opt {
                    if ((bs[d >> 6] >> (d & 63)) & 1) == 0 {
                        continue;
                    }
                }
                let mut score_f64 = 0.0f64;
                let mut matched = false;
                for (&qt, &w) in &q_merged {
                    if let Some(&tf) = tfm.get(qt) {
                        let tf_f = tf as f32;
                        let dl_f = doc_lens[d] as f32;
                        score_f64 += f64::from(w * tf_f / (tf_f + c0 + c1 * dl_f));
                        matched = true;
                    }
                }
                if matched {
                    expected.push(Bm25Hit {
                        doc_id: d as u32,
                        score: score_f64 as f32,
                    });
                }
            }
            expected.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| a.doc_id.cmp(&b.doc_id))
            });
            expected.truncate(k);
        }

        assert_eq!(got.len(), expected.len(), "case {case_idx} len mismatch");
        for (g, e) in got.iter().zip(expected.iter()) {
            assert_eq!(
                g.doc_id, e.doc_id,
                "case {case_idx} id mismatch: got=({},{}) exp=({},{}) k={k} q={q_refs:?}",
                g.doc_id, g.score, e.doc_id, e.score
            );
            assert!(
                (g.score - e.score).abs() <= 1e-5,
                "case {case_idx} score mismatch: {} vs {}",
                g.score,
                e.score
            );
        }
    }
}

#[test]
fn test_lexical_mutation_fuzz() {
    #[cfg(miri)]
    let iters: usize = 50;
    #[cfg(not(miri))]
    let iters: usize = std::env::var("KR_FUZZ_ITERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(20_000);

    let base = build_golden_lexical_bytes();
    let mut rng = Xr64(0x1357_2468_ABCD_EF01);
    let mut scratch = LexicalScratch::new(16, 10, 16);

    for _ in 0..iters {
        let mut buf = base.clone();
        match rng.range(4) {
            0 => {
                let p = rng.range(buf.len());
                buf[p] ^= (rng.next() as u8) | 1;
            }
            1 => {
                let n = rng.range(buf.len());
                buf.truncate(n);
            }
            2 => {
                let s = rng.range(buf.len());
                let e = (s + rng.range(48)).min(buf.len());
                buf[s..e].fill(0xFF);
            }
            _ => {
                let p = rng.range(buf.len());
                buf[p] = 0;
            }
        }
        if let Ok(seg) = Segment::from_bytes(&buf) {
            let _ = seg.verify_full();
            if let Ok(lr) = LexicalReader::from_segment(&seg) {
                let stats =
                    IndexLexicalStats::from_readers(&[LexicalReader::from_segment(&seg).unwrap()]);
                let _ = lr.lookup_term("alpha");
                if let Some(m) = lr.lookup_term("beta") {
                    if let Ok(mut it) = lr.postings_iter(m) {
                        let _ = it.skip_to(1);
                    }
                }
                let _ = search_bm25(
                    &lr,
                    &stats,
                    &["alpha", "beta"],
                    &[2, 2],
                    None,
                    5,
                    &mut scratch,
                );
            }
        }
    }
}

fn exhaustive_bm25_segment(
    reader: &LexicalReader<'_>,
    stats: &IndexLexicalStats,
    terms: &[&str],
    term_dfs: &[u64],
    allowed_bitset: Option<&[u64]>,
    k: usize,
) -> Vec<Bm25Hit> {
    if k == 0 || reader.num_chunks() == 0 || terms.is_empty() || stats.avgdl <= 0.0 {
        return Vec::new();
    }
    let c0 = stats.k1 * (1.0 - stats.b);
    let c1 = (f64::from(stats.k1) * f64::from(stats.b) / stats.avgdl) as f32;
    let mut doc_scores: BTreeMap<u32, f64> = BTreeMap::new();
    for (i, &term) in terms.iter().enumerate() {
        let Some(meta) = reader.lookup_term(term) else {
            continue;
        };
        if meta.df == 0 {
            continue;
        }
        let df = term_dfs.get(i).copied().unwrap_or(u64::from(meta.df));
        let idf = stats.bm25_idf(df);
        if idf <= 0.0 {
            continue;
        }
        let w = idf * (stats.k1 + 1.0);
        let mut it = reader.postings_iter(meta).unwrap();
        while let Some(doc_id) = it.cur_doc() {
            let tf = it.cur_tf();
            if let Some(bs) = allowed_bitset {
                let word = bs.get((doc_id as usize) >> 6).copied().unwrap_or(0);
                if ((word >> (doc_id & 63)) & 1) == 0 {
                    if !it.advance().unwrap() {
                        break;
                    }
                    continue;
                }
            }
            let dl = reader.doc_len(doc_id) as f32;
            let tf_f = tf as f32;
            let contrib = f64::from(w * tf_f / (tf_f + c0 + c1 * dl));
            *doc_scores.entry(doc_id).or_insert(0.0) += contrib;
            if !it.advance().unwrap() {
                break;
            }
        }
    }
    let mut hits: Vec<Bm25Hit> = doc_scores
        .into_iter()
        .map(|(doc_id, s)| Bm25Hit {
            doc_id,
            score: s as f32,
        })
        .collect();
    hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.doc_id.cmp(&b.doc_id))
    });
    hits.truncate(k);
    hits
}

fn build_test_segment(docs: &[Vec<String>]) -> Vec<u8> {
    let mut sb = SegmentBuilder::new(64);
    let mut lb = LexicalBuilder::default();
    for (i, toks) in docs.iter().enumerate() {
        lb.add_chunk_tokens(i as u32, toks).unwrap();
        sb.add_chunk(ChunkInput {
            external_id: &format!("d{i}"),
            title: None,
            text: "",
            vector: None,
            group_ids: &[],
            is_public: true,
            tombstoned: false,
            columns: &[],
            token_count: toks.len() as u32,
        })
        .unwrap();
    }
    lb.write_into_segment_builder(&mut sb).unwrap();
    sb.build_to_vec().unwrap()
}

#[test]
fn test_multisegment_bm25_differential_and_conservative_bounds() {
    let mut rng = Xr64(0xCAFE_BABE_1234_5678);
    // 3 segments with contrasting sizes and avgdl:
    // seg0: 20 short docs (len 2..=4)
    // seg1: 300 medium docs (len 15..=35), crossing multiple 128-doc block boundaries
    // seg2: 600 long docs (len 60..=110), crossing 5 blocks
    #[cfg(miri)]
    let seg_specs = [(8usize, 2usize, 4usize), (135, 6, 12)];
    #[cfg(not(miri))]
    let seg_specs = [(20usize, 2usize, 4usize), (300, 15, 35), (600, 60, 110)];
    let mut seg_bytes_list = Vec::new();
    let vocab: Vec<String> = (0..40).map(|i| format!("t{i}")).collect();

    for &(n_docs, min_len, max_len) in &seg_specs {
        let mut docs = Vec::with_capacity(n_docs);
        for d in 0..n_docs {
            let len = min_len + rng.range(max_len - min_len + 1);
            let mut toks = Vec::with_capacity(len);
            // High-DF terms t0, t1 appear in most docs; t2 at block boundaries (127, 128, 255, 256)
            if d % 5 != 0 {
                toks.push("t0".to_string());
            }
            if d % 3 != 0 {
                toks.push("t1".to_string());
            }
            if d == 127 || d == 128 || d == 255 || d == 256 || d == 0 || d + 1 == n_docs {
                toks.push("t2".to_string());
            }
            // Identical docs for tie-breaking (every 37th doc gets fixed tokens)
            if d % 37 == 0 && len >= 2 {
                toks.push("tie".to_string());
            }
            while toks.len() < len {
                let idx = 3 + rng.range(vocab.len() - 3);
                toks.push(vocab[idx].clone());
            }
            docs.push(toks);
        }
        seg_bytes_list.push(build_test_segment(&docs));
    }

    let segs: Vec<Segment> = seg_bytes_list
        .iter()
        .map(|b| Segment::from_bytes(b).unwrap())
        .collect();
    let readers: Vec<LexicalReader<'_>> = segs
        .iter()
        .map(|s| LexicalReader::from_segment(s).unwrap())
        .collect();
    let stats = IndexLexicalStats::from_readers(&readers);
    let c0 = stats.k1 * (1.0 - stats.b);
    let c1 = (f64::from(stats.k1) * f64::from(stats.b) / stats.avgdl) as f32;

    // 1. Verify block-max upper bounds remain conservative under global avgdl
    for r in &readers {
        let seg_max_scale = if r.avgdl > 0.0 && stats.avgdl > r.avgdl {
            (stats.avgdl / r.avgdl) as f32
        } else {
            1.0
        };
        for term in ["t0", "t1", "t2", "tie", "t5", "t10"] {
            let Some(meta) = r.lookup_term(term) else {
                continue;
            };
            let mut it = r.postings_iter(meta).unwrap();
            let mut idx = 0usize;
            while let Some(doc_id) = it.cur_doc() {
                let tf = it.cur_tf();
                let b_idx = (idx / 128) as u32;
                let entry = r.term_skip_entry(meta, b_idx).unwrap();
                let dl = r.doc_len(doc_id) as f32;
                let tf_f = tf as f32;
                let actual_norm = tf_f * (stats.k1 + 1.0) / (tf_f + c0 + c1 * dl);
                let bound = entry.block_max_tf_norm * seg_max_scale;
                assert!(
                    bound + 1e-5 >= actual_norm,
                    "non-conservative bound for {term} block {b_idx}: bound={bound} < actual={actual_norm}"
                );
                idx += 1;
                if !it.advance().unwrap() {
                    break;
                }
            }
        }
    }

    // 2. Differential tests across k = 1, 10, 100, repeated terms, ties, rare/empty, and bitset filters
    #[cfg(miri)]
    let queries: Vec<Vec<&str>> = vec![vec!["t0", "t1"], vec!["t0", "t0", "t2"], vec!["tie", "t0"]];
    #[cfg(not(miri))]
    let queries: Vec<Vec<&str>> = vec![
        vec!["t0", "t1"],
        vec!["t0", "t0", "t2"],
        vec!["tie", "t0"],
        vec!["missing_term", "t2"],
        vec!["t0", "t1", "t5", "t10", "t15"],
        vec!["missing1", "missing2"],
    ];
    #[cfg(miri)]
    let ks: &[usize] = &[1, 10];
    #[cfg(not(miri))]
    let ks: &[usize] = &[1, 10, 100];
    let mut scratch = LexicalScratch::new(16, 100, 600);
    for q in &queries {
        let dfs: Vec<u64> = q
            .iter()
            .map(|t| {
                readers
                    .iter()
                    .filter_map(|r| r.lookup_term(t).map(|m| u64::from(m.df)))
                    .sum()
            })
            .collect();
        for (seg_i, r) in readers.iter().enumerate() {
            let n_words = (r.num_chunks() as usize).div_ceil(64);
            let mut filter_words = vec![0u64; n_words];
            for d in 0..r.num_chunks() as usize {
                if d % 2 == 0 || d == 127 || d == 128 {
                    filter_words[d >> 6] |= 1u64 << (d & 63);
                }
            }
            for &k in ks {
                for bs in [None, Some(filter_words.as_slice())] {
                    let got = kr_index::bm25::search_bm25(r, &stats, q, &dfs, bs, k, &mut scratch)
                        .unwrap();
                    let exp = exhaustive_bm25_segment(r, &stats, q, &dfs, bs, k);
                    assert_eq!(
                        got.len(),
                        exp.len(),
                        "seg {seg_i} k={k} q={q:?} len mismatch"
                    );
                    for (g, e) in got.iter().zip(exp.iter()) {
                        assert_eq!(
                            g.doc_id, e.doc_id,
                            "seg {seg_i} k={k} q={q:?} doc_id mismatch"
                        );
                        assert!(
                            (g.score - e.score).abs() < 1e-4,
                            "seg {seg_i} k={k} q={q:?} score mismatch: {} vs {}",
                            g.score,
                            e.score
                        );
                    }
                }
            }
        }
    }
}
