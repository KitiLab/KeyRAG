use kr_format::{ChunkInput, Segment, SegmentBuilder};
use kr_index::dense::{
    quantize_query_i8, search_exact, search_prefilter, sign_bits_query, DenseHit, DenseScratch,
    DenseView, HnswIndex, IvfIndex,
};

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
    fn next_f32(&mut self) -> f32 {
        let u = (self.next() >> 40) as f32 / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }
}

fn build_dense_segment(vecs: &[Vec<f32>], dim: usize) -> Vec<u8> {
    let mut sb = SegmentBuilder::new(dim).fixed_time(1).fixed_id(1);
    for (i, v) in vecs.iter().enumerate() {
        sb.add_chunk(ChunkInput {
            external_id: &format!("d{i}"),
            title: None,
            text: "x",
            vector: Some(v),
            group_ids: &[],
            is_public: false,
            tombstoned: false,
            columns: &[],
            token_count: 1,
        })
        .unwrap();
    }
    sb.build_to_vec().unwrap()
}

fn brute_force_i8(
    dense: &DenseView<'_>,
    q_i8: &[i8],
    qscale: f32,
    allowed: Option<&[u64]>,
    k: usize,
) -> Vec<DenseHit> {
    let mut hits = Vec::new();
    for r in 0..dense.n_rows {
        if let Some(bs) = allowed {
            if ((bs[r >> 6] >> (r & 63)) & 1) == 0 {
                continue;
            }
        }
        let row = &dense.rows_i8[r * dense.padded_dim..(r + 1) * dense.padded_dim];
        let dot: i32 = q_i8
            .iter()
            .zip(row.iter())
            .map(|(&a, &b)| i32::from(a) * i32::from(b))
            .sum();
        hits.push(DenseHit {
            doc_id: r as u32,
            score: (dot as f32) * (qscale * dense.scales[r]),
        });
    }
    hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.doc_id.cmp(&b.doc_id))
    });
    hits.truncate(k);
    hits
}

#[test]
fn test_dense_candidates_against_brute_force_and_filtering() {
    let dim = 64usize;
    let n = if cfg!(miri) { 24usize } else { 300usize };
    let mut rng = Xr64(0x1122_3344_5566_7788);
    let vecs: Vec<Vec<f32>> = (0..n)
        .map(|_| {
            let mut v: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
            for x in &mut v {
                *x /= norm;
            }
            v
        })
        .collect();

    let bytes = build_dense_segment(&vecs, dim);
    let seg = Segment::from_bytes(&bytes).unwrap();
    let dense = DenseView::from_segment(&seg).unwrap();

    let ivf1 = IvfIndex::build(&dense, 8, 10, 1234, false);
    let ivf2 = IvfIndex::build(&dense, 8, 10, 1234, true);
    assert_eq!(ivf1.list_ids, ivf2.list_ids);
    assert_eq!(ivf1.centroids, ivf2.centroids);

    let ivf1_b = IvfIndex::build(&dense, 8, 10, 1234, false);
    assert_eq!(ivf1.list_offsets, ivf1_b.list_offsets);
    assert_eq!(ivf1.list_ids, ivf1_b.list_ids);

    let hnsw_a = HnswIndex::build(&dense, 16, 64, 1234);
    let hnsw_b = HnswIndex::build(&dense, 16, 64, 1234);
    assert_eq!(hnsw_a.level_offsets, hnsw_b.level_offsets);
    assert_eq!(hnsw_a.level_neighbors, hnsw_b.level_neighbors);

    let mut scratch = DenseScratch::new(dense.padded_dim, dense.bin_stride, n, n);
    let nwords = n.div_ceil(64);
    let allowed: Vec<u64> = (0..nwords).map(|_| rng.next()).collect();

    for qi in 0..5 {
        let mut q = vecs[qi * 3].clone();
        q[0] += 0.05;
        let qscale = quantize_query_i8(&q, dense.padded_dim, &mut scratch.q_i8);
        sign_bits_query(&q, dense.bin_stride, &mut scratch.q_bits);
        let q_i8 = scratch.q_i8.clone();
        let q_bits = scratch.q_bits.clone();

        for bit_opt in [None, Some(allowed.as_slice())] {
            let k = 10usize;
            let bf = brute_force_i8(&dense, &q_i8, qscale, bit_opt, k);
            let res_a = search_exact(&dense, &q_i8, qscale, bit_opt, k, &mut scratch);
            assert_eq!(res_a, bf, "candidate A must match brute force");

            // B with oversample large enough to cover n equals exact
            let res_b_full =
                search_prefilter(&dense, &q_bits, &q_i8, qscale, n, bit_opt, k, &mut scratch);
            assert_eq!(
                res_b_full, bf,
                "candidate B full oversample must match exact"
            );

            let res_c1 = ivf1.search(&dense, &q, &q_i8, qscale, 8, bit_opt, k, &mut scratch);
            assert_eq!(res_c1, bf, "IVF C1 probing all lists must match exact");

            let res_c2 = ivf2.search(&dense, &q, &q_i8, qscale, 8, bit_opt, k, &mut scratch);
            assert_eq!(res_c2, bf, "IVF C2 probing all lists must match exact");

            let res_d = hnsw_a.search(&dense, &q_i8, qscale, 64, bit_opt, k, &mut scratch);
            assert!(!res_d.is_empty() || bf.is_empty());
            for hit in &res_d {
                if let Some(bs) = bit_opt {
                    assert_ne!((bs[hit.doc_id as usize >> 6] >> (hit.doc_id & 63)) & 1, 0);
                }
            }
        }
    }
}

#[test]
fn test_dense_edge_cases() {
    let dim = 64usize;
    for n in [0usize, 1, 2] {
        let vecs: Vec<Vec<f32>> = (0..n)
            .map(|i| {
                let mut v = vec![0.0f32; dim];
                v[i % dim] = 1.0;
                v
            })
            .collect();
        let bytes = build_dense_segment(&vecs, dim);
        let seg = Segment::from_bytes(&bytes).unwrap();
        let dense = DenseView::from_segment(&seg).unwrap();
        let ivf = IvfIndex::build(&dense, 4, 5, 1, false);
        let hnsw = HnswIndex::build(&dense, 8, 16, 1);
        let mut scratch = DenseScratch::new(dense.padded_dim, dense.bin_stride, 16, n);
        let q = vec![1.0f32; dim];
        let qscale = quantize_query_i8(&q, dense.padded_dim, &mut scratch.q_i8);
        sign_bits_query(&q, dense.bin_stride, &mut scratch.q_bits);
        let q_i8 = scratch.q_i8.clone();
        let q_bits = scratch.q_bits.clone();

        // k > n
        assert_eq!(
            search_exact(&dense, &q_i8, qscale, None, 10, &mut scratch).len(),
            n
        );
        assert_eq!(
            search_prefilter(&dense, &q_bits, &q_i8, qscale, 5, None, 10, &mut scratch).len(),
            n
        );
        assert_eq!(
            ivf.search(&dense, &q, &q_i8, qscale, 4, None, 10, &mut scratch)
                .len(),
            n
        );
        assert_eq!(
            hnsw.search(&dense, &q_i8, qscale, 16, None, 10, &mut scratch)
                .len(),
            n
        );

        // all rows filtered out
        let zeros = [0u64; 1];
        assert!(search_exact(&dense, &q_i8, qscale, Some(&zeros), 10, &mut scratch).is_empty());
        assert!(search_prefilter(
            &dense,
            &q_bits,
            &q_i8,
            qscale,
            5,
            Some(&zeros),
            10,
            &mut scratch
        )
        .is_empty());
        assert!(ivf
            .search(&dense, &q, &q_i8, qscale, 4, Some(&zeros), 10, &mut scratch)
            .is_empty());
        assert!(hnsw
            .search(&dense, &q_i8, qscale, 16, Some(&zeros), 10, &mut scratch)
            .is_empty());
    }
}

#[test]
fn test_hnsw_clustered_copies_connectivity_and_recall() {
    if cfg!(miri) {
        return;
    }
    let dim = 64usize;
    let n_bases = 32usize;
    let copies = 40usize;
    let n = n_bases * copies;
    let mut rng = Xr64(0xCAFE_BABE_1234_5678);
    let mut bases = Vec::with_capacity(n_bases);
    for _ in 0..n_bases {
        let mut v: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        for x in &mut v {
            *x /= norm;
        }
        bases.push(v);
    }
    let mut vecs = Vec::with_capacity(n);
    for base in &bases {
        for _ in 0..copies {
            let mut v: Vec<f32> = base.iter().map(|&x| x + 0.03 * rng.next_f32()).collect();
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
            for x in &mut v {
                *x /= norm;
            }
            vecs.push(v);
        }
    }
    let bytes = build_dense_segment(&vecs, dim);
    let seg = Segment::from_bytes(&bytes).unwrap();
    let dense = DenseView::from_segment(&seg).unwrap();
    let hnsw = HnswIndex::build(&dense, 8, 32, 1234);

    // Level-0 connectivity from entry_point
    let entry = hnsw.entry_point.unwrap();
    let mut visited = vec![false; n];
    let mut stack = vec![entry];
    visited[entry as usize] = true;
    let mut reached = 0usize;
    while let Some(u) = stack.pop() {
        reached += 1;
        let offs = &hnsw.level_offsets[0];
        let nbrs =
            &hnsw.level_neighbors[0][offs[u as usize] as usize..offs[u as usize + 1] as usize];
        for &nb in nbrs {
            if !visited[nb as usize] {
                visited[nb as usize] = true;
                stack.push(nb);
            }
        }
    }
    assert_eq!(reached, n, "HNSW level-0 graph disconnected: {reached}/{n}");

    // Recall@10 over 32 cluster queries must be >= 0.90
    let mut scratch = DenseScratch::new(dense.padded_dim, dense.bin_stride, 64, n);
    let mut rec_sum = 0.0f64;
    for q in &bases {
        let qscale = quantize_query_i8(q, dense.padded_dim, &mut scratch.q_i8);
        let q_i8 = scratch.q_i8.clone();
        let truth = brute_force_i8(&dense, &q_i8, qscale, None, 10);
        let got = hnsw.search(&dense, &q_i8, qscale, 64, None, 10, &mut scratch);
        let tset: std::collections::HashSet<u32> = truth.iter().map(|h| h.doc_id).collect();
        let hits = got.iter().filter(|h| tset.contains(&h.doc_id)).count();
        rec_sum += (hits as f64) / 10.0;
    }
    let rec10 = rec_sum / (n_bases as f64);
    assert!(
        rec10 >= 0.90,
        "HNSW recall@10 on clustered copies too low: {rec10:.4}"
    );
}

#[test]
fn test_hnsw_segment_roundtrip_and_search() {
    let dim = if cfg!(miri) { 16usize } else { 64usize };
    let n = if cfg!(miri) { 8usize } else { 40usize };
    let efc = if cfg!(miri) { 16usize } else { 64usize };
    let m = if cfg!(miri) { 8usize } else { 16usize };
    let mut rng = Xr64(0x1122_3344_5566_7788);
    let mut sb = kr_format::SegmentBuilder::new(dim)
        .fixed_time(1)
        .fixed_id(2);
    for i in 0..n {
        let mut v: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        for x in &mut v {
            *x /= norm;
        }
        sb.add_chunk(kr_format::ChunkInput {
            external_id: &format!("doc-{i}"),
            text: "vec",
            title: None,
            token_count: 1,
            vector: Some(&v),
            group_ids: &[],
            is_public: true,
            tombstoned: false,
            columns: &[],
        })
        .unwrap();
    }
    let tmp = sb.build_to_vec().unwrap();
    let seg_tmp = Segment::from_bytes(&tmp).unwrap();
    let dense = DenseView::from_segment(&seg_tmp).unwrap();
    let hnsw = HnswIndex::build(&dense, m, efc, 42);
    let raw = hnsw.to_bytes();
    assert!(HnswIndex::from_bytes(&raw[..raw.len().min(10)]).is_err());
    sb.add_raw_section(kr_format::SEC_HNSW, 0, n as u64, m as u64, raw);
    let bytes = sb.build_to_vec().unwrap();
    let seg = Segment::from_bytes(&bytes).unwrap();
    assert_eq!(seg.header().minor, 1);
    let decoded = HnswIndex::from_segment(&seg).unwrap().unwrap();
    let ef = if cfg!(miri) { 16usize } else { 32usize };
    let mut s1 = DenseScratch::new(dense.padded_dim, dense.bin_stride, ef, n);
    let mut s2 = DenseScratch::new(dense.padded_dim, dense.bin_stride, ef, n);
    let q = vec![0.5f32; dim];
    let qscale = quantize_query_i8(&q, dense.padded_dim, &mut s1.q_i8);
    let q_i8 = s1.q_i8.clone();
    let h1 = hnsw.search(&dense, &q_i8, qscale, ef, None, 10, &mut s1);
    let h2 = decoded.search(&dense, &q_i8, qscale, ef, None, 10, &mut s2);
    assert_eq!(h1, h2);
}
