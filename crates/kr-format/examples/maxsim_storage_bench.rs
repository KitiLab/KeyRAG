use std::time::Instant;

use kr_format::{ChunkInput, Segment, SegmentBuilder, SEC_MULTI_VEC};

fn pct(sorted: &[u64], num: usize, den: usize) -> f64 {
    sorted[((sorted.len() - 1) * num) / den] as f64 / 1_000.0
}

fn build_measured_segment(
    n_docs: usize,
    dim: usize,
    mv_cap: Option<u32>,
    fixed_toks: usize,
) -> (usize, usize) {
    let mut b = SegmentBuilder::new(dim).fixed_time(1).fixed_id(1);
    if let Some(cap) = mv_cap {
        b = b.with_multi_vectors(dim, cap).unwrap();
    }
    let single_vec = vec![0.1f32; dim];
    let mv_vecs = vec![0.05f32; fixed_toks * dim];
    for i in 0..n_docs {
        b.add_chunk(ChunkInput {
            external_id: &format!("d{i}"),
            text: "sample document text",
            title: None,
            token_count: fixed_toks as u32,
            vector: Some(&single_vec),
            group_ids: &[],
            is_public: true,
            tombstoned: false,
            columns: &[],
        })
        .unwrap();
        if mv_cap.is_some() {
            b.add_doc_multi_vectors(&mv_vecs, fixed_toks).unwrap();
        }
    }
    let bytes = b.build_to_vec().unwrap();
    let seg = Segment::from_bytes(&bytes).unwrap();
    let mv_bytes = seg
        .raw_section(SEC_MULTI_VEC)
        .map(|s| s.bytes.len())
        .unwrap_or(0);
    (bytes.len(), mv_bytes)
}

fn main() {
    let dim = 384usize;
    println!("=== Multi-vector Storage Measurements (dim={dim}, padded_dim=384) ===");
    let (base_10k, _) = build_measured_segment(10_000, dim, None, 16);
    println!(
        "ACTUAL 10k baseline (no sec 33): total={base_10k} B ({:.2} B/doc)",
        base_10k as f64 / 10_000.0
    );
    for &tok in &[8usize, 16, 32] {
        let (tot, mv) = build_measured_segment(10_000, dim, Some(tok as u32), tok);
        let pct_over = 100.0 * (tot - base_10k) as f64 / base_10k as f64;
        println!(
            "ACTUAL 10k max_tok={tok:2}: total={tot} B mv_sec={mv} B overhead=+{:.2}% ({:.1} B/doc, {:.2} B/tok)",
            pct_over,
            mv as f64 / 10_000.0,
            mv as f64 / (10_000.0 * tok as f64)
        );
    }

    let (base_100k, _) = build_measured_segment(100_000, dim, None, 16);
    let (tot_100k_16, mv_100k_16) = build_measured_segment(100_000, dim, Some(16), 16);
    println!(
        "ACTUAL 100k baseline: total={base_100k} B | max_tok=16: total={tot_100k_16} B mv_sec={mv_100k_16} B overhead=+{:.2}% ({:.1} B/doc)",
        100.0 * (tot_100k_16 - base_100k) as f64 / base_100k as f64,
        mv_100k_16 as f64 / 100_000.0
    );

    // Arithmetic extrapolations from exact section-33 formula:
    // mv_bytes(N, T) = 64 + (N + 1)*8 + N*T*4 + N*T*384 = 72 + N*(8 + 388*T)
    for &n in &[100_000usize, 1_000_000] {
        let base_est = (base_100k as f64) * (n as f64 / 100_000.0);
        for &tok in &[8usize, 16, 32] {
            let mv = 64 + (n + 1) * 8 + n * tok * (4 + 384);
            println!(
                "EXTRAPOLATED {n:7} docs max_tok={tok:2}: mv_sec={mv} B ({:.2} GiB), ~+{:.1}% over ~{:.2} GiB base ({:.1} B/doc)",
                mv as f64 / (1024.0 * 1024.0 * 1024.0),
                100.0 * mv as f64 / base_est,
                base_est / (1024.0 * 1024.0 * 1024.0),
                mv as f64 / n as f64
            );
        }
    }

    println!(
        "=== MaxSim Kernel Microbenchmark (dim={dim}, ISA={:?}) ===",
        kr_kernels::active_isa()
    );
    for &(nq, nd) in &[(16usize, 16usize), (16, 32), (32, 32)] {
        let q: Vec<i8> = (0..nq * dim).map(|i| ((i * 13) % 127) as i8).collect();
        let qs = vec![0.02f32; nq];
        let d: Vec<i8> = (0..nd * dim).map(|i| ((i * 29) % 127) as i8).collect();
        let ds = vec![0.03f32; nd];
        let mut lat = Vec::with_capacity(2000);
        let mut sink = 0.0f32;
        for _ in 0..200 {
            sink += kr_kernels::i8_maxsim(&q, &qs, nq, &d, &ds, nd, dim).unwrap();
        }
        for _ in 0..2000 {
            let t0 = Instant::now();
            sink += kr_kernels::i8_maxsim(&q, &qs, nq, &d, &ds, nd, dim).unwrap();
            lat.push(t0.elapsed().as_nanos().max(1) as u64);
        }
        std::hint::black_box(sink);
        lat.sort_unstable();
        let ref_sc = kr_kernels::i8_maxsim_scalar_ref(&q, &qs, nq, &d, &ds, nd, dim).unwrap();
        let got_sc = kr_kernels::i8_maxsim(&q, &qs, nq, &d, &ds, nd, dim).unwrap();
        println!(
            "nq={nq:2} nd={nd:2} dim={dim}: p50={:6.2}us p95={:6.2}us p99={:6.2}us | parity_diff={:.2e}",
            pct(&lat, 50, 100),
            pct(&lat, 95, 100),
            pct(&lat, 99, 100),
            (got_sc - ref_sc).abs()
        );
    }
}
