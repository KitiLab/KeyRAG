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
