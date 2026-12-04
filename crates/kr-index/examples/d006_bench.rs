use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use kr_format::{ChunkInput, Segment, SegmentBuilder};
use kr_index::dense::{
    quantize_query_i8, search_exact, search_prefilter, sign_bits_query, DenseHit, DenseScratch,
    DenseView, HnswIndex, IvfIndex,
};
use kr_index::embedding_cache::{find_dataset_cache, load_embedding_cache};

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
    fn next_f64(&mut self) -> f64 {
        ((self.next() >> 11) as f64 / ((1u64 << 53) as f64)).max(1e-12)
    }
    fn next_normal(&mut self) -> f32 {
        let u1 = self.next_f64();
        let u2 = self.next_f64();
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
    fn range(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next() as usize) % n
        }
    }
}

fn build_synthetic_scale(
    base_vecs: &[Vec<f32>],
    n: usize,
    seed: u64,
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let dim = base_vecs[0].len();
    let sigma = 0.0247f32; // cos(x, x + N(0, sigma^2 I)) ~ 0.90 for d=384
    let mut rng = Xr64(seed);
    let mut corpus = Vec::with_capacity(n);
    for _ in 0..n {
        let src = &base_vecs[rng.range(base_vecs.len())];
        let mut v = Vec::with_capacity(dim);
        let mut n2 = 0.0f32;
        for &x in src {
            let y = x + sigma * rng.next_normal();
            n2 += y * y;
            v.push(y);
        }
        let inv = 1.0 / n2.sqrt().max(1e-12);
        for y in &mut v {
            *y *= inv;
        }
        corpus.push(v);
    }
    let mut queries = Vec::with_capacity(1000);
    for _ in 0..1000 {
        let src = &corpus[rng.range(corpus.len())];
        let mut v = Vec::with_capacity(dim);
        let mut n2 = 0.0f32;
        for &x in src {
            let y = x + sigma * rng.next_normal();
            n2 += y * y;
            v.push(y);
        }
        let inv = 1.0 / n2.sqrt().max(1e-12);
        for y in &mut v {
            *y *= inv;
        }
        queries.push(v);
    }
    (corpus, queries)
}

fn build_seg(vecs: &[Vec<f32>], dim: usize) -> Vec<u8> {
    let mut sb = SegmentBuilder::new(dim).fixed_time(1).fixed_id(1);
    for (i, v) in vecs.iter().enumerate() {
        sb.add_chunk(ChunkInput {
            external_id: &format!("d{i}"),
            title: None,
            text: "",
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

fn recall_at_k(truth: &[Vec<DenseHit>], preds: &[Vec<DenseHit>], k: usize) -> f64 {
    let mut sum = 0.0;
    for (t, p) in truth.iter().zip(preds.iter()) {
        let tset: HashSet<u32> = t.iter().take(k).map(|h| h.doc_id).collect();
        if tset.is_empty() {
            continue;
        }
        let hits = p
            .iter()
            .take(k)
            .filter(|h| tset.contains(&h.doc_id))
            .count();
        sum += (hits as f64) / (tset.len() as f64);
    }
    sum / (truth.len().max(1) as f64)
}

fn percentile_ms(sorted_ns: &[u64], pct: f64) -> f64 {
    if sorted_ns.is_empty() {
        return 0.0;
    }
    let idx = ((pct / 100.0) * (sorted_ns.len() as f64)).ceil() as usize;
    let i = idx.saturating_sub(1).min(sorted_ns.len() - 1);
    (sorted_ns[i] as f64) / 1e6
}

fn bench_queries<F: FnMut(usize) -> Vec<DenseHit>>(
    n_queries: usize,
    mut f: F,
) -> (Vec<Vec<DenseHit>>, f64, f64) {
    // 1 warmup pass
    for qi in 0..n_queries {
        let _ = f(qi);
    }
    // 5 timed passes
    let mut all_ns = Vec::with_capacity(n_queries * 5);
    let mut first_hits = Vec::with_capacity(n_queries);
    for pass in 0..5 {
        for qi in 0..n_queries {
            let t0 = Instant::now();
            let hits = f(qi);
            let dt = t0.elapsed().as_nanos() as u64;
            all_ns.push(dt);
            if pass == 0 {
                first_hits.push(hits);
            }
        }
    }
    all_ns.sort_unstable();
    (
        first_hits,
        percentile_ms(&all_ns, 50.0),
        percentile_ms(&all_ns, 99.0),
    )
}

fn write_trec(path: &Path, qids: &[String], doc_ids: &[String], results: &[Vec<DenseHit>]) {
    let f = File::create(path).unwrap();
    let mut w = BufWriter::new(f);
    for (qid, hits) in qids.iter().zip(results.iter()) {
        for (rank, h) in hits.iter().enumerate() {
            writeln!(
                w,
                "{qid}\tQ0\t{}\t{}\t{:.6}\tkeyrag-dense",
                doc_ids[h.doc_id as usize],
                rank + 1,
                h.score
            )
            .unwrap();
        }
    }
    w.flush().unwrap();
}

fn load_test_qids(qrels_path: &Path) -> HashSet<String> {
    let mut set = HashSet::new();
    let f = File::open(qrels_path).unwrap();
    for (i, line) in BufReader::new(f).lines().enumerate() {
        let line = line.unwrap();
        if i == 0 && line.starts_with("query-id") {
            continue;
        }
        if let Some(q) = line.split('\t').next() {
            if !q.is_empty() {
                set.insert(q.to_string());
            }
        }
    }
    set
}

fn run_dataset(
    name: &str,
    vecs: &[Vec<f32>],
    queries: &[Vec<f32>],
    qids: Option<&[String]>,
    doc_ids: Option<&[String]>,
    trec_dir: Option<&Path>,
    only_1m: bool,
) {
    let n = vecs.len();
    let dim = vecs[0].len();
    let seg_bytes = build_seg(vecs, dim);
    let seg = Segment::from_bytes(&seg_bytes).unwrap();
    let dense = DenseView::from_segment(&seg).unwrap();
    let mut scratch = DenseScratch::new(dense.padded_dim, dense.bin_stride, 100 * 64, n);

    let mut q_i8s = Vec::with_capacity(queries.len());
    let mut q_scales = Vec::with_capacity(queries.len());
    let mut q_bits = Vec::with_capacity(queries.len());
    for q in queries {
        let mut qi8 = vec![0i8; dense.padded_dim];
        let qs = quantize_query_i8(q, dense.padded_dim, &mut qi8);
        let mut qb = vec![0u8; dense.bin_stride];
        sign_bits_query(q, dense.bin_stride, &mut qb);
        q_i8s.push(qi8);
        q_scales.push(qs);
        q_bits.push(qb);
    }

    // A: exact
    let (truth, p50_a, p99_a) = bench_queries(queries.len(), |qi| {
        search_exact(&dense, &q_i8s[qi], q_scales[qi], None, 100, &mut scratch)
    });
    println!("| {name} | A-exact | - | 1.0000 | 1.0000 | {p50_a:.4} | {p99_a:.4} | 0.00 | 0 |");
    if let (Some(td), Some(qids), Some(dids)) = (trec_dir, qids, doc_ids) {
        write_trec(&td.join(format!("{name}_A.trec")), qids, dids, &truth);
    }

    // B: prefilter oversample 3, 5, 10, 20
    for os in [3usize, 5, 10, 20] {
        let (hits, p50, p99) = bench_queries(queries.len(), |qi| {
            search_prefilter(
                &dense,
                &q_bits[qi],
                &q_i8s[qi],
                q_scales[qi],
                os,
                None,
                100,
                &mut scratch,
            )
        });
        let rec10 = recall_at_k(&truth, &hits, 10);
        let rec = recall_at_k(&truth, &hits, 100);
        println!("| {name} | B-prefilter | os={os} | {rec10:.4} | {rec:.4} | {p50:.4} | {p99:.4} | 0.00 | 0 |");
        if let (Some(td), Some(qids), Some(dids)) = (trec_dir, qids, doc_ids) {
            if os == 20 {
                write_trec(&td.join(format!("{name}_B20.trec")), qids, dids, &hits);
            }
        }
    }

    // C: IVF
    if !only_1m {
        let base_nlist = ((2.0 * (n as f64).sqrt()).round() as usize).max(4);
        for &mult in &[1usize, 2] {
            let nlist = base_nlist * mult;
            let t_b = Instant::now();
            let ivf_c1 = IvfIndex::build(&dense, nlist, 15, 1234, false);
            let b_c1 = t_b.elapsed().as_secs_f64();
            let extra_c1 = ivf_c1.extra_bytes();

            let t_b2 = Instant::now();
            let ivf_c2 = IvfIndex::build(&dense, nlist, 15, 1234, true);
            let b_c2 = t_b2.elapsed().as_secs_f64();
            let extra_c2 = ivf_c2.extra_bytes();

            for nprobe in [16usize, 32, 64, 128] {
                if nprobe > nlist {
                    continue;
                }
                let (h1, p50_1, p99_1) = bench_queries(queries.len(), |qi| {
                    ivf_c1.search(
                        &dense,
                        &queries[qi],
                        &q_i8s[qi],
                        q_scales[qi],
                        nprobe,
                        None,
                        100,
                        &mut scratch,
                    )
                });
                let r1_10 = recall_at_k(&truth, &h1, 10);
                let r1 = recall_at_k(&truth, &h1, 100);
                println!(
                    "| {name} | C1-IVF | nlist={nlist},nprobe={nprobe} | {r1_10:.4} | {r1:.4} | {p50_1:.4} | {p99_1:.4} | {b_c1:.2} | {extra_c1} |"
                );
                if let (Some(td), Some(qids), Some(dids)) = (trec_dir, qids, doc_ids) {
                    if nprobe == 128 {
                        write_trec(&td.join(format!("{name}_C1.trec")), qids, dids, &h1);
                    }
                }

                let (h2, p50_2, p99_2) = bench_queries(queries.len(), |qi| {
                    ivf_c2.search(
                        &dense,
                        &queries[qi],
                        &q_i8s[qi],
                        q_scales[qi],
                        nprobe,
                        None,
                        100,
                        &mut scratch,
                    )
                });
                let r2_10 = recall_at_k(&truth, &h2, 10);
                let r2 = recall_at_k(&truth, &h2, 100);
                println!(
                    "| {name} | C2-IVF-contig | nlist={nlist},nprobe={nprobe} | {r2_10:.4} | {r2:.4} | {p50_2:.4} | {p99_2:.4} | {b_c2:.2} | {extra_c2} |"
                );
            }
        }
    }

    // D: HNSW
    let hnsw_cfgs: &[(usize, usize)] = if only_1m {
        &[(16, 100)]
    } else {
        &[(16, 100), (32, 200)]
    };
    for &(m, efc) in hnsw_cfgs {
        let t_b = Instant::now();
        let hnsw = HnswIndex::build(&dense, m, efc, 1234);
        let b_s = t_b.elapsed().as_secs_f64();
        let extra = hnsw.extra_bytes();
        for efs in [32usize, 64, 128, 256, 400] {
            let (hits, p50, p99) = bench_queries(queries.len(), |qi| {
                hnsw.search(
                    &dense,
                    &q_i8s[qi],
                    q_scales[qi],
                    efs,
                    None,
                    100,
                    &mut scratch,
                )
            });
            let rec10 = recall_at_k(&truth, &hits, 10);
            let rec = recall_at_k(&truth, &hits, 100);
            println!(
                    "| {name} | D-HNSW | M={m},efc={efc},ef={efs} | {rec10:.4} | {rec:.4} | {p50:.4} | {p99:.4} | {b_s:.2} | {extra} |"
                );
            if let (Some(td), Some(qids), Some(dids)) = (trec_dir, qids, doc_ids) {
                if m == 16 && efc == 100 && efs == 128 {
                    write_trec(&td.join(format!("{name}_D16_128.trec")), qids, dids, &hits);
                }
                if m == 32 && efc == 200 && efs == 256 {
                    write_trec(&td.join(format!("{name}_D32_256.trec")), qids, dids, &hits);
                }
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let trec_dir = args.get(1).map(PathBuf::from);
    if let Some(ref d) = trec_dir {
        std::fs::create_dir_all(d).unwrap();
    }
    let cache_root = Path::new("bench/baselines/.cache/embeddings");

    let mut scale_source = Vec::new();
    println!("| Dataset | Candidate | Config | Recall@10 | Recall@100 | p50 (ms) | p99 (ms) | Build (s) | Extra Bytes |");
    println!("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |");

    let only_1m = std::env::var("KR_ONLY_1M").as_deref() == Ok("1");
    for ds in ["scifact", "nfcorpus", "fiqa"] {
        let Some(cdir) = find_dataset_cache(cache_root, ds) else {
            eprintln!("WARN: missing cache for {ds}");
            continue;
        };
        let cache = load_embedding_cache(&cdir).unwrap();
        let dim = cache.dimension;
        let doc_vecs: Vec<Vec<f32>> = cache
            .doc_vectors
            .chunks_exact(dim)
            .map(|c| c.to_vec())
            .collect();
        if ds == "fiqa" || scale_source.is_empty() {
            scale_source = doc_vecs.clone();
        }

        if only_1m {
            continue;
        }
        let test_qids = load_test_qids(&Path::new("bench/datasets").join(ds).join("qrels.tsv"));
        let mut q_vecs = Vec::new();
        let mut q_ids = Vec::new();
        for (qid, qv) in cache
            .query_ids
            .iter()
            .zip(cache.query_vectors.chunks_exact(dim))
        {
            if test_qids.contains(qid) {
                q_ids.push(qid.clone());
                q_vecs.push(qv.to_vec());
            }
        }
        run_dataset(
            ds,
            &doc_vecs,
            &q_vecs,
            Some(&q_ids),
            Some(&cache.doc_ids),
            trec_dir.as_deref(),
            false,
        );
    }

    if !scale_source.is_empty() {
        if !only_1m {
            let (v100k, q100k) = build_synthetic_scale(&scale_source, 100_000, 0x100_000);
            run_dataset("scale-100k", &v100k, &q100k, None, None, None, false);
        }

        if std::env::var("KR_SKIP_1M").as_deref() != Ok("1") {
            let (v1m, q1m) = build_synthetic_scale(&scale_source, 1_000_000, 0x1_000_000);
            run_dataset("scale-1M", &v1m, &q1m, None, None, None, true);
        }
    }
}
