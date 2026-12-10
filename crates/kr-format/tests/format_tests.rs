#[cfg(not(miri))]
use kr_format::crc32c;
use kr_format::{ChunkInput, ColumnValue, RoaringBitmap, Segment, SegmentBuilder};
use std::time::Instant;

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
    fn range(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next() as usize) % bound
        }
    }
}

fn build_golden_bytes() -> Vec<u8> {
    let mut b = SegmentBuilder::new(64)
        .fixed_time(1_700_000_000_000)
        .fixed_id(0x0102_0304_0506_0708)
        .write_f32_copy(true)
        .analyzer("en_stem", "1")
        .vector_model("golden", "1");
    let v0 = vec![1.0f32; 64];
    let mut v1 = vec![0.0f32; 64];
    v1[0] = -2.0;
    v1[63] = 3.5;
    b.add_chunk(ChunkInput {
        external_id: "doc-0",
        text: "hello keyrag",
        title: Some("Title Zero"),
        token_count: 2,
        vector: Some(&v0),
        group_ids: &[10],
        is_public: true,
        tombstoned: false,
        columns: &[
            ("rank", ColumnValue::I64(1)),
            ("tag", ColumnValue::Categorical("alpha".into())),
        ],
    })
    .unwrap();
    b.add_chunk(ChunkInput {
        external_id: "doc-1",
        text: "second passage",
        title: None,
        token_count: 2,
        vector: Some(&v1),
        group_ids: &[20],
        is_public: false,
        tombstoned: true,
        columns: &[
            ("rank", ColumnValue::I64(2)),
            ("tag", ColumnValue::Categorical("beta".into())),
        ],
    })
    .unwrap();
    b.build_to_vec().unwrap()
}

fn to_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2 + bytes.len() / 32);
    for (i, b) in bytes.iter().enumerate() {
        use std::fmt::Write;
        let _ = write!(s, "{b:02x}");
        if (i + 1) % 32 == 0 {
            s.push('\n');
        }
    }
    if !s.ends_with('\n') {
        s.push('\n');
    }
    s
}

fn from_hex(hex: &str) -> Vec<u8> {
    let clean: Vec<u8> = hex.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    assert_eq!(clean.len() % 2, 0);
    clean
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}

#[test]
fn test_golden_segment_and_determinism() {
    let bytes1 = build_golden_bytes();
    let bytes2 = build_golden_bytes();
    assert_eq!(bytes1, bytes2, "writer must be deterministic");

    #[cfg(not(miri))]
    if std::env::var("KR_UPDATE_GOLDEN").as_deref() == Ok("1") {
        let golden_path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/golden-1.hex");
        std::fs::create_dir_all(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data")).unwrap();
        std::fs::write(golden_path, to_hex(&bytes1)).unwrap();
    }
    let expected = from_hex(include_str!("data/golden-1.hex"));
    assert_eq!(bytes1, expected, "segment bytes drifted from golden-1.hex");

    let seg = Segment::from_bytes(&bytes1).unwrap();
    seg.verify_full().unwrap();
    assert_eq!(seg.num_chunks(), 2);
    assert_eq!(seg.doc_id(0).unwrap(), "doc-0");
    assert_eq!(seg.text(1).unwrap(), "second passage");
}

#[test]
fn test_byte_flip_100_percent_detection() {
    let base = build_golden_bytes();
    let step = if cfg!(miri) { 64 } else { 1 };
    for pos in (0..base.len()).step_by(step) {
        let mut mutated = base.clone();
        mutated[pos] ^= 0x01;
        let detected = match Segment::from_bytes(&mutated) {
            Err(_) => true,
            Ok(seg) => seg.verify_full().is_err(),
        };
        assert!(
            detected,
            "byte flip at position {pos}/{} was not detected",
            base.len()
        );
    }
}

#[test]
fn test_round_trip_random_segments() {
    let count = if cfg!(miri) { 3 } else { 2000 };
    let mut rng = Xr64(0xDEAD_BEEF_CAFE_BABE);
    let dims = [64usize, 100, 384];

    for iter in 0..count {
        let dim = dims[iter % dims.len()];
        let n_chunks = if iter == 0 {
            0
        } else if iter == 1 {
            1
        } else if !cfg!(miri) && iter == 2 {
            2000
        } else {
            1 + rng.range(16)
        };
        let with_vecs = (iter % 2) == 0;
        let with_f32 = with_vecs && (iter % 4 == 0);
        let with_titles = (iter % 3) == 0;

        let mut b = SegmentBuilder::new(dim)
            .fixed_time(iter as u64)
            .fixed_id(iter as u64 + 1)
            .write_f32_copy(with_f32);

        let mut expected_ids = Vec::with_capacity(n_chunks);
        let mut expected_texts = Vec::with_capacity(n_chunks);
        let mut expected_titles = Vec::with_capacity(n_chunks);
        let mut expected_vecs = Vec::with_capacity(n_chunks);

        for c in 0..n_chunks {
            let eid = format!("id-{iter}-{c}");
            let txt = format!("text payload {} {}", c, rng.next() % 1000);
            let ttl = if with_titles && (c % 2 == 0) {
                Some(format!("Title {c}"))
            } else {
                None
            };
            let vec_opt = if with_vecs {
                let mut v = vec![0.0f32; dim];
                for x in &mut v {
                    *x = ((rng.next() % 200) as f32 - 100.0) * 0.01;
                }
                Some(v)
            } else {
                None
            };
            let gid = (c % 3) as u64 + 1;
            let tomb = (c % 5) == 1;
            let score_col = ColumnValue::I64(c as i64 * 10);
            let cat_col = ColumnValue::Categorical(if c % 2 == 0 {
                "even".into()
            } else {
                "odd".into()
            });
            b.add_chunk(ChunkInput {
                external_id: &eid,
                text: &txt,
                title: ttl.as_deref(),
                token_count: (c as u32) + 1,
                vector: vec_opt.as_deref(),
                group_ids: &[gid],
                is_public: c % 4 == 0,
                tombstoned: tomb,
                columns: &[("score", score_col), ("parity", cat_col)],
            })
            .unwrap();

            expected_ids.push(eid);
            expected_texts.push(txt);
            expected_titles.push(ttl);
            expected_vecs.push(vec_opt);
        }

        let raw = b.build_to_vec().unwrap();
        let seg = Segment::from_bytes(&raw).unwrap();
        seg.verify_full().unwrap();
        assert_eq!(seg.num_chunks() as usize, n_chunks);

        let check_n = n_chunks.min(8);
        for c in 0..check_n {
            let ci = c as u32;
            assert_eq!(seg.doc_id(ci).unwrap(), expected_ids[c]);
            assert_eq!(seg.text(ci).unwrap(), expected_texts[c]);
            assert_eq!(seg.doc_len(ci).unwrap(), Some(ci + 1));
            assert_eq!(
                seg.column_value("score", ci).unwrap(),
                Some(ColumnValue::I64(c as i64 * 10))
            );
            if with_vecs {
                assert!(seg.vec_i8_row(ci).unwrap().is_some());
                assert!(seg.vec_bin_row(ci).unwrap().is_some());
                if with_f32 {
                    assert_eq!(
                        seg.vec_f32_row(ci).unwrap().as_deref(),
                        expected_vecs[c].as_deref()
                    );
                }
            }
        }
        if n_chunks > 0 {
            let _ = seg.tombstones().unwrap();
            let _ = seg.perms_group(1).unwrap();
            let _ = seg.perms_public().unwrap();
            assert!(seg.seg_meta().unwrap().is_some());
        }
    }
}

#[test]
fn test_bitmap_against_vec_bool_model() {
    let mut rng = Xr64(0x1234_5678_9ABC_DEF0);
    let universe = 12_000usize;
    let mut model_a = vec![false; universe];
    let mut model_b = vec![false; universe];
    let mut bm_a = RoaringBitmap::new();
    let mut bm_b = RoaringBitmap::new();

    // Insert > 4096 into bm_a to trigger Array -> Bitmap container transition
    for i in 0..5000u32 {
        let v = i * 2;
        model_a[v as usize] = true;
        bm_a.add(v);
    }
    for _ in 0..2000 {
        let v = rng.range(universe) as u32;
        model_b[v as usize] = true;
        bm_b.add(v);
    }

    let ser_a = bm_a.to_bytes();
    let rt_a = RoaringBitmap::from_bytes(&ser_a).unwrap();
    assert_eq!(rt_a, bm_a);

    let dense = bm_a.to_dense_bitset(universe);
    assert_eq!(RoaringBitmap::from_dense_bitset(&dense, universe), bm_a);

    let bm_and = bm_a.and(&bm_b);
    let bm_or = bm_a.or(&bm_b);
    let bm_andnot = bm_a.andnot(&bm_b);
    for i in 0..universe {
        assert_eq!(bm_and.contains(i as u32), model_a[i] && model_b[i]);
        assert_eq!(bm_or.contains(i as u32), model_a[i] || model_b[i]);
        assert_eq!(bm_andnot.contains(i as u32), model_a[i] && !model_b[i]);
    }
    // Bitmap -> Array transition via andnot
    let empty_check = bm_a.andnot(&bm_a);
    assert!(empty_check.is_empty());
    assert_eq!(
        RoaringBitmap::from_bytes(&bm_and.to_bytes()).unwrap(),
        bm_and
    );
}

#[test]
fn test_mutation_fuzz() {
    #[cfg(miri)]
    let iters: usize = 50;
    #[cfg(not(miri))]
    let iters: usize = std::env::var("KR_FUZZ_ITERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(20_000);

    let base = build_golden_bytes();
    let mut rng = Xr64(0xF00D_FACE_1234_5678);

    for _ in 0..iters {
        #[cfg(not(miri))]
        let t0 = Instant::now();
        let mut buf = base.clone();
        match rng.range(5) {
            0 => {
                let p = rng.range(buf.len());
                buf[p] ^= (rng.next() as u8) | 1;
            }
            1 => {
                let new_len = rng.range(buf.len());
                buf.truncate(new_len);
            }
            2 => {
                let extra = rng.range(128);
                buf.resize(buf.len() + extra, (rng.next() & 0xFF) as u8);
            }
            3 => {
                let s = rng.range(buf.len());
                let e = (s + rng.range(64)).min(buf.len());
                buf[s..e].fill(0);
            }
            _ => {
                // Corrupt section table fields / huge offsets
                if buf.len() > 176 {
                    let off = 128 + rng.range(48);
                    buf[off] = 0xFF;
                    let idx = off.min(buf.len() - 1);
                    buf[idx] ^= 0xFF;
                }
            }
        }
        if let Ok(seg) = Segment::from_bytes(&buf) {
            let _ = seg.verify_full();
            let _ = seg.seg_meta();
            let _ = seg.tombstones();
            let _ = seg.perms_public();
            let _ = seg.perms_group(10);
            let _ = seg.vec_i8_header();
            let _ = seg.multi_vec_view();
            for idx in 0..seg.num_chunks().min(4) {
                let _ = seg.doc_id(idx);
                let _ = seg.text(idx);
                let _ = seg.title(idx);
                let _ = seg.doc_len(idx);
                let _ = seg.vec_i8_scale(idx);
                let _ = seg.vec_i8_row(idx);
                let _ = seg.vec_bin_row(idx);
                let _ = seg.vec_f32_row(idx);
                let _ = seg.column_value("rank", idx);
                let _ = seg.column_value("tag", idx);
            }
        }
        #[cfg(not(miri))]
        assert!(t0.elapsed().as_secs() < 2, "fuzz iteration hung");
    }
}

#[cfg(not(miri))]
#[test]
fn test_mmap_real_and_truncated_file() {
    let dir = std::env::temp_dir().join("kr-format-mmap-test");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("test.seg");
    let mut b = SegmentBuilder::new(64).fixed_time(1).fixed_id(1);
    b.add_chunk(ChunkInput {
        external_id: "d0",
        text: "mmap body",
        title: None,
        token_count: 2,
        vector: None,
        group_ids: &[],
        is_public: false,
        tombstoned: false,
        columns: &[],
    })
    .unwrap();
    b.write_to_file(&path).unwrap();

    let seg = Segment::open(&path).unwrap();
    seg.verify_full().unwrap();
    assert_eq!(seg.doc_id(0).unwrap(), "d0");
    assert_eq!(seg.text(0).unwrap(), "mmap body");

    let trunc_path = dir.join("trunc.seg");
    let full = std::fs::read(&path).unwrap();
    std::fs::write(&trunc_path, &full[..full.len() / 2]).unwrap();
    assert!(Segment::open(&trunc_path).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(not(miri))]
#[test]
fn test_crc32c_matches_c_kernel() {
    let mut rng = Xr64(0xABCD_EF01_2345_6789);
    for len in [0usize, 1, 7, 8, 9, 63, 64, 513] {
        let mut buf = vec![0u8; len];
        for b in &mut buf {
            *b = rng.next() as u8;
        }
        assert_eq!(crc32c(0, &buf), kr_kernels::crc32c(0, &buf));
    }
}

#[test]
fn test_raw_section_v1_1_roundtrip_and_fuzz() {
    let mut b = SegmentBuilder::new(8).fixed_time(7).fixed_id(9);
    b.add_chunk(ChunkInput {
        external_id: "d0",
        text: "alpha",
        title: None,
        token_count: 1,
        vector: None,
        group_ids: &[],
        is_public: true,
        tombstoned: false,
        columns: &[],
    })
    .unwrap();
    let payload = vec![1u8, 2, 3, 4, 5, 6];
    b.add_raw_section(kr_format::SEC_HNSW, 0, 1, 32, payload.clone());
    let bytes = b.build_to_vec().unwrap();
    let seg = Segment::from_bytes(&bytes).unwrap();
    seg.verify_full().unwrap();
    assert_eq!(seg.header().minor, 1);
    let raw = seg.raw_section(kr_format::SEC_HNSW).unwrap();
    assert_eq!(raw.bytes, payload.as_slice());

    // Mutating any byte inside SEC_HNSW must fail verify_full()
    let off = seg
        .sections()
        .iter()
        .find(|e| e.sec_type == kr_format::SEC_HNSW)
        .unwrap()
        .offset as usize;
    let mut bad = bytes.clone();
    bad[off] ^= 0xFF;
    let seg_bad = Segment::from_bytes(&bad).unwrap();
    assert!(seg_bad.verify_full().is_err());
}

#[test]
fn test_multi_vec_section_33_roundtrip_compat_and_malformed() {
    let build_mv = |with_hnsw: bool| {
        let mut b = SegmentBuilder::new(8)
            .fixed_time(7)
            .fixed_id(9)
            .with_multi_vectors(384, 16)
            .unwrap();
        let d0: Vec<f32> = (0..384 * 3).map(|i| (i % 7) as f32 * 0.1 - 0.3).collect();
        let d1: Vec<f32> = Vec::new(); // empty document
        let d2: Vec<f32> = vec![0.0f32; 384]; // all-zero token vector
        for (idx, (vecs, nt)) in [(&d0[..], 3usize), (&d1[..], 0usize), (&d2[..], 1usize)]
            .into_iter()
            .enumerate()
        {
            b.add_chunk(ChunkInput {
                external_id: &format!("d{idx}"),
                text: "body",
                title: None,
                token_count: nt as u32,
                vector: None,
                group_ids: &[],
                is_public: true,
                tombstoned: false,
                columns: &[],
            })
            .unwrap();
            b.add_doc_multi_vectors(vecs, nt).unwrap();
        }
        if with_hnsw {
            b.add_raw_section(kr_format::SEC_HNSW, 0, 3, 16, vec![1, 2, 3, 4]);
        }
        b.build_to_vec().unwrap()
    };

    // Deterministic serialization
    let b1 = build_mv(false);
    let b2 = build_mv(false);
    assert_eq!(b1, b2);

    let seg = Segment::from_bytes(&b1).unwrap();
    seg.verify_full().unwrap();
    assert_eq!(seg.header().minor, 2);
    let mv = seg.multi_vec_view().unwrap().unwrap();
    assert_eq!(mv.header().version, 1);
    assert_eq!(mv.header().dim, 384);
    assert_eq!(mv.header().padded_dim, 384);
    assert_eq!(mv.header().max_tokens_per_doc, 16);
    assert_eq!(mv.header().num_chunks, 3);
    assert_eq!(mv.header().total_tokens, 4);
    assert_eq!(mv.doc_token_range(0).unwrap(), (0, 3));
    assert_eq!(mv.doc_token_range(1).unwrap(), (3, 3));
    assert_eq!(mv.doc_token_range(2).unwrap(), (3, 4));
    assert_eq!(mv.doc_vecs_bytes(1).unwrap().len(), 0);
    assert_eq!(mv.doc_vecs_bytes(0).unwrap().len(), 3 * 384);
    assert!(mv.token_scale(3).unwrap() > 0.0);

    // Combined HNSW (32) + MULTI_VEC (33) -> minor = 2
    let b_both = build_mv(true);
    let seg_both = Segment::from_bytes(&b_both).unwrap();
    seg_both.verify_full().unwrap();
    assert_eq!(seg_both.header().minor, 2);
    assert!(seg_both.raw_section(kr_format::SEC_HNSW).is_some());
    assert!(seg_both.multi_vec_view().unwrap().is_some());

    // Malformed minor version (< 2 with SEC_MULTI_VEC) rejected
    let mv_off = seg
        .sections()
        .iter()
        .find(|e| e.sec_type == kr_format::SEC_MULTI_VEC)
        .unwrap()
        .offset as usize;

    let mut bad_minor = b1.clone();
    bad_minor[10] = 1;
    bad_minor[11] = 0;
    let hcrc = kr_format::crc32c(0, &bad_minor[..56]);
    bad_minor[56..60].copy_from_slice(&hcrc.to_le_bytes());
    assert!(Segment::from_bytes(&bad_minor).is_err());

    // Malformed payloads: -128 component, NaN/0 scale, non-monotonic offsets, truncated
    let mut bad_i8 = b1.clone();
    let vecs_rel = 64 + 4 * 8 + 4 * 4;
    bad_i8[mv_off + vecs_rel] = (-128i8) as u8;
    let seg_bi8 = Segment::from_bytes(&bad_i8).unwrap();
    assert!(seg_bi8.multi_vec_view().is_err());

    let mut bad_scale = b1.clone();
    let scales_rel = 64 + 4 * 8;
    bad_scale[mv_off + scales_rel..mv_off + scales_rel + 4].copy_from_slice(&0.0f32.to_le_bytes());
    let seg_bs = Segment::from_bytes(&bad_scale).unwrap();
    assert!(seg_bs.multi_vec_view().is_err());

    let mut bad_off = b1.clone();
    bad_off[mv_off + 64 + 8..mv_off + 64 + 16].copy_from_slice(&5u64.to_le_bytes());
    let seg_bo = Segment::from_bytes(&bad_off).unwrap();
    assert!(seg_bo.multi_vec_view().is_err());

    // Unknown optional section (e.g. type 34) skipped cleanly by Segment reader
    let mut b_unk = SegmentBuilder::new(8).fixed_time(1).fixed_id(1);
    b_unk
        .add_chunk(ChunkInput {
            external_id: "u0",
            text: "t",
            title: None,
            token_count: 1,
            vector: None,
            group_ids: &[],
            is_public: true,
            tombstoned: false,
            columns: &[],
        })
        .unwrap();
    b_unk.add_raw_section(34, 0, 0, 0, vec![9, 9, 9]);
    let seg_unk = Segment::from_bytes(&b_unk.build_to_vec().unwrap()).unwrap();
    seg_unk.verify_full().unwrap();
    assert!(seg_unk.multi_vec_view().unwrap().is_none());
}
