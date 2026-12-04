use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use kr_engine::{Engine, QueryHit, QueryScratch, QuerySpec, SearchMode, TraceEvent, TraceStage};
use kr_format::{ChunkInput, Segment, SegmentBuilder};
use kr_index::dense::{DenseView, HnswIndex};
use kr_index::embedding_cache::{find_dataset_cache, load_embedding_cache};
use kr_index::lexical::LexicalBuilder;
use kr_models::analyzer::analyze_to_vec;
use kr_models::{StaticEmbedScratch, StaticEmbedder};

fn extract_json_str(line: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let idx = line.find(&pat)?;
    let rest = &line[idx + pat.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    if !after.starts_with('"') {
        return None;
    }
    let mut out = String::new();
    let mut chars = after[1..].chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => return Some(out),
            '\\' => match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'b' => out.push('\u{0008}'),
                'f' => out.push('\u{000C}'),
                'u' => {
                    let hex: String = chars.by_ref().take(4).collect();
                    if let Ok(code) = u32::from_str_radix(&hex, 16) {
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                }
                other => out.push(other),
            },
            other => out.push(other),
        }
    }
    None
}

fn load_test_qids(qrels_path: &Path) -> HashSet<String> {
    let mut qids = HashSet::new();
    let f = File::open(qrels_path).unwrap();
    for (i, line) in BufReader::new(f).lines().enumerate() {
        let line = line.unwrap();
        if i == 0 && line.starts_with("query-id") {
            continue;
        }
        if let Some(q) = line.split('\t').next() {
            if !q.is_empty() {
                qids.insert(q.to_string());
            }
        }
    }
    qids
}

fn pct_ms(sorted_ns: &[u64], pct: f64) -> f64 {
    pct_us(sorted_ns, pct) / 1e3
}

fn pct_us(sorted_ns: &[u64], pct: f64) -> f64 {
    if sorted_ns.is_empty() {
        return 0.0;
    }
    let idx = ((pct / 100.0) * (sorted_ns.len() as f64)).ceil() as usize;
    let i = idx.saturating_sub(1).min(sorted_ns.len() - 1);
    (sorted_ns[i] as f64) / 1e3
}

fn bench_mode(
    eng: &Engine,
    sc: &mut QueryScratch,
    out_hits: &mut [QueryHit],
    queries: &[(String, String, Vec<f32>)],
    mode: SearchMode,
    collect_stages: bool,
) -> (f64, f64, [[f64; 2]; 6]) {
    for (_, qt, qv) in queries.iter().take(queries.len().min(50)) {
        let _ = eng.query(
            &QuerySpec {
                text: qt,
                query_vector: Some(qv),
                k: 100,
                mode,
                ..Default::default()
            },
            sc,
            out_hits,
        );
    }
    let mut lat_ns = Vec::with_capacity(5000);
    let mut stage_ns: [Vec<u64>; 6] = std::array::from_fn(|_| Vec::with_capacity(5000));
    let mut trace_buf: Vec<TraceEvent> = Vec::with_capacity(32);

    for _pass in 0..5 {
        for i in 0..1000 {
            let (_, qt, qv) = &queries[i % queries.len()];
            sc.trace.clear();
            let t0 = Instant::now();
            let _ = eng.query(
                &QuerySpec {
                    text: qt,
                    query_vector: Some(qv),
                    k: 100,
                    mode,
                    ..Default::default()
                },
                sc,
                out_hits,
            );
            lat_ns.push(t0.elapsed().as_nanos() as u64);
            if collect_stages {
                sc.trace.recent(&mut trace_buf);
                let mut prev = trace_buf.first().map(|e| e.timestamp_ns).unwrap_or(0);
                let mut allowed_ns = 0u64;
                let mut analyze_ns = 0u64;
                let mut lexical_ns = 0u64;
                let mut dense_ns = 0u64;
                let mut fusion_ns = 0u64;
                let mut pack_ns = 0u64;
                for ev in &trace_buf {
                    let dt = ev.timestamp_ns.saturating_sub(prev);
                    if ev.stage == TraceStage::QueryStart as u16 {
                        prev = ev.timestamp_ns;
                    } else if ev.stage == TraceStage::AllowedSet as u16 {
                        allowed_ns += dt;
                        prev = ev.timestamp_ns;
                    } else if ev.stage == TraceStage::Analyze as u16 {
                        analyze_ns += dt;
                        prev = ev.timestamp_ns;
                    } else if ev.stage == TraceStage::Lexical as u16 {
                        lexical_ns += dt;
                        prev = ev.timestamp_ns;
                    } else if ev.stage == TraceStage::Dense as u16 {
                        dense_ns += dt;
                        prev = ev.timestamp_ns;
                    } else if ev.stage == TraceStage::Fusion as u16 {
                        fusion_ns += dt;
                        prev = ev.timestamp_ns;
                    } else if ev.stage == TraceStage::Pack as u16 {
                        pack_ns += dt;
                        prev = ev.timestamp_ns;
                    }
                }
                stage_ns[0].push(allowed_ns);
                stage_ns[1].push(analyze_ns);
                stage_ns[2].push(lexical_ns);
                stage_ns[3].push(dense_ns);
                stage_ns[4].push(fusion_ns);
                stage_ns[5].push(pack_ns);
            }
        }
    }
    lat_ns.sort_unstable();
    let mut stages_out = [[0.0f64; 2]; 6];
    if collect_stages {
        for s in 0..6 {
            stage_ns[s].sort_unstable();
            stages_out[s] = [pct_us(&stage_ns[s], 50.0), pct_us(&stage_ns[s], 99.0)];
        }
    }
    (pct_ms(&lat_ns, 50.0), pct_ms(&lat_ns, 99.0), stages_out)
}

fn eval_dataset(
    ds: &str,
    krm_path: Option<&Path>,
    out_dir: &Path,
    hnsw_m: usize,
    hnsw_efc: usize,
    hnsw_ef: usize,
) {
    let ds_dir = Path::new("bench/datasets").join(ds);
    let cache_dir = find_dataset_cache(Path::new("bench/baselines/.cache/embeddings"), ds).unwrap();
    let cache = load_embedding_cache(&cache_dir).unwrap();
    let dim = cache.dimension;

    let mut vec_map: std::collections::HashMap<&str, &[f32]> = std::collections::HashMap::new();
    for (id, v) in cache
        .doc_ids
        .iter()
        .zip(cache.doc_vectors.chunks_exact(dim))
    {
        vec_map.insert(id.as_str(), v);
    }

    let mut sb_bge = SegmentBuilder::new(dim).fixed_time(1).fixed_id(1);
    let mut lb_bge = LexicalBuilder::default();

    let static_emb = krm_path.map(|p| StaticEmbedder::open(p).unwrap());
    let mut sb_st = SegmentBuilder::new(dim).fixed_time(1).fixed_id(1);
    let mut lb_st = LexicalBuilder::default();
    let mut st_scratch = StaticEmbedScratch::new(dim);
    let mut st_fbuf = vec![0.0f32; dim];

    let cf = File::open(ds_dir.join("corpus.jsonl")).unwrap();
    for (idx, line) in BufReader::new(cf).lines().enumerate() {
        let line = line.unwrap();
        let id = extract_json_str(&line, "_id").unwrap();
        let title = extract_json_str(&line, "title").unwrap_or_default();
        let text = extract_json_str(&line, "text").unwrap_or_default();
        let combined = format!("{title} {text}");
        let toks = analyze_to_vec(&combined);
        let dl = toks.len() as u32;

        lb_bge.add_chunk_tokens(idx as u32, &toks).unwrap();
        let v_bge = vec_map.get(id.as_str()).copied();
        sb_bge
            .add_chunk(ChunkInput {
                external_id: &id,
                title: None,
                text: "",
                vector: v_bge,
                group_ids: &[],
                is_public: false,
                tombstoned: false,
                columns: &[],
                token_count: dl,
            })
            .unwrap();

        if let Some(ref emb) = static_emb {
            lb_st.add_chunk_tokens(idx as u32, &toks).unwrap();
            emb.embed_f32(&combined, &mut st_scratch, &mut st_fbuf)
                .unwrap();
            sb_st
                .add_chunk(ChunkInput {
                    external_id: &id,
                    title: None,
                    text: "",
                    vector: Some(&st_fbuf),
                    group_ids: &[],
                    is_public: false,
                    tombstoned: false,
                    columns: &[],
                    token_count: dl,
                })
                .unwrap();
        }
    }

    lb_bge.write_into_segment_builder(&mut sb_bge).unwrap();
    let seg_raw = sb_bge.build_to_vec().unwrap();
    let seg_bge = if hnsw_ef > 0 {
        let seg0 = Segment::from_bytes(&seg_raw).unwrap();
        let dv = DenseView::from_segment(&seg0).unwrap();
        let hnsw = HnswIndex::build(&dv, hnsw_m, hnsw_efc, 1234);
        hnsw.write_into_segment_builder(&mut sb_bge).unwrap();
        Segment::from_bytes(&sb_bge.build_to_vec().unwrap()).unwrap()
    } else {
        Segment::from_bytes(&seg_raw).unwrap()
    };
    let eng_bge = Engine::new(vec![seg_bge], true)
        .unwrap()
        .with_hnsw_ef(hnsw_ef);
    let mut sc_bge = QueryScratch::for_engine(&eng_bge);

    let test_qids = load_test_qids(&ds_dir.join("qrels.tsv"));
    let mut q_text_map: std::collections::HashMap<String, String> =
        std::collections::HashMap::new();
    for line in BufReader::new(File::open(ds_dir.join("queries.jsonl")).unwrap()).lines() {
        let line = line.unwrap();
        let qid = extract_json_str(&line, "_id").unwrap();
        if test_qids.contains(&qid) {
            q_text_map.insert(qid, extract_json_str(&line, "text").unwrap_or_default());
        }
    }
    let mut queries: Vec<(String, String, Vec<f32>)> = Vec::new();
    for (qid, qv) in cache
        .query_ids
        .iter()
        .zip(cache.query_vectors.chunks_exact(dim))
    {
        if let Some(qt) = q_text_map.get(qid) {
            queries.push((qid.clone(), qt.clone(), qv.to_vec()));
        }
    }

    let mut out_hits = vec![QueryHit::with_capacity(64); 100];
    for (mode, tag) in [
        (SearchMode::Hybrid, "hybrid"),
        (SearchMode::Dense, "dense"),
        (SearchMode::Lexical, "lexical"),
    ] {
        let mut w =
            BufWriter::new(File::create(out_dir.join(format!("{ds}_bge_{tag}.trec"))).unwrap());
        for (qid, qt, qv) in &queries {
            let cnt = eng_bge
                .query(
                    &QuerySpec {
                        text: qt,
                        query_vector: Some(qv),
                        k: 100,
                        mode,
                        ..Default::default()
                    },
                    &mut sc_bge,
                    &mut out_hits,
                )
                .unwrap();
            for (r, h) in out_hits[..cnt].iter().enumerate() {
                writeln!(
                    w,
                    "{qid}\tQ0\t{}\t{}\t{:.6}\tkeyrag-{tag}",
                    h.external_id,
                    r + 1,
                    h.score
                )
                .unwrap();
            }
        }
        w.flush().unwrap();
    }

    // Indicative speed: 1,000 queries x 5 passes, hot path with precomputed vectors
    let (lex_p50, _, _) = bench_mode(
        &eng_bge,
        &mut sc_bge,
        &mut out_hits,
        &queries,
        SearchMode::Lexical,
        false,
    );
    let (den_p50, _, _) = bench_mode(
        &eng_bge,
        &mut sc_bge,
        &mut out_hits,
        &queries,
        SearchMode::Dense,
        false,
    );
    let (p50, p99, stages) = bench_mode(
        &eng_bge,
        &mut sc_bge,
        &mut out_hits,
        &queries,
        SearchMode::Hybrid,
        true,
    );

    // Measure trace ring overhead per event
    sc_bge.trace.enabled = true;
    let t_tr0 = Instant::now();
    for i in 0..10_000u32 {
        sc_bge.trace.record(kr_engine::TraceStage::Lexical, i, i);
    }
    let trace_ns = (t_tr0.elapsed().as_nanos() as f64) / 10_000.0;

    println!("{ds} hot-path (1000x5): lexical_p50={lex_p50:.4}ms dense_p50={den_p50:.4}ms hybrid_p50={p50:.4}ms hybrid_p99={p99:.4}ms trace_ns_per_event={trace_ns:.2}ns");
    println!("{ds} stages_us (p50/p99): allowed_set={:.2}/{:.2} analyze={:.2}/{:.2} lexical={:.2}/{:.2} dense={:.2}/{:.2} fusion={:.2}/{:.2} pack={:.2}/{:.2}",
        stages[0][0], stages[0][1],
        stages[1][0], stages[1][1],
        stages[2][0], stages[2][1],
        stages[3][0], stages[3][1],
        stages[4][0], stages[4][1],
        stages[5][0], stages[5][1],
    );

    if let Some(ref emb) = static_emb {
        lb_st.write_into_segment_builder(&mut sb_st).unwrap();
        let seg_st = Segment::from_bytes(&sb_st.build_to_vec().unwrap()).unwrap();
        let eng_st = Engine::new(vec![seg_st], true).unwrap();
        let mut sc_st = QueryScratch::for_engine(&eng_st);

        let mut w =
            BufWriter::new(File::create(out_dir.join(format!("{ds}_static_hybrid.trec"))).unwrap());
        let mut emb_ns = Vec::with_capacity(1000);
        for (i, (qid, qt, _)) in queries.iter().enumerate() {
            let t0 = Instant::now();
            emb.embed_f32(qt, &mut st_scratch, &mut st_fbuf).unwrap();
            let dt = t0.elapsed().as_nanos() as u64;
            if i < 1000 {
                emb_ns.push(dt);
            }
            let cnt = eng_st
                .query(
                    &QuerySpec {
                        text: qt,
                        query_vector: Some(&st_fbuf),
                        k: 100,
                        mode: SearchMode::Hybrid,
                        ..Default::default()
                    },
                    &mut sc_st,
                    &mut out_hits,
                )
                .unwrap();
            for (r, h) in out_hits[..cnt].iter().enumerate() {
                writeln!(
                    w,
                    "{qid}\tQ0\t{}\t{}\t{:.6}\tkeyrag-static-hybrid",
                    h.external_id,
                    r + 1,
                    h.score
                )
                .unwrap();
            }
        }
        w.flush().unwrap();
        emb_ns.sort_unstable();
        let emb_p50_ms = (emb_ns[emb_ns.len() / 2] as f64) / 1e6;
        println!(
            "{ds} static_embed_p50={emb_p50_ms:.4}ms combined_p50={:.4}ms",
            p50 + emb_p50_ms
        );
    }
}

fn eval_fusion_sweep(ds: &str, krm_path: &Path, out_dir: &Path) {
    let ds_dir = Path::new("bench/datasets").join(ds);
    let cache_dir = find_dataset_cache(Path::new("bench/baselines/.cache/embeddings"), ds).unwrap();
    let cache = load_embedding_cache(&cache_dir).unwrap();
    let dim = cache.dimension;
    let mut vec_map: std::collections::HashMap<&str, &[f32]> = std::collections::HashMap::new();
    for (id, v) in cache
        .doc_ids
        .iter()
        .zip(cache.doc_vectors.chunks_exact(dim))
    {
        vec_map.insert(id.as_str(), v);
    }

    let emb = StaticEmbedder::open(krm_path).unwrap();
    let mut st_scratch = StaticEmbedScratch::new(dim);
    let mut st_fbuf = vec![0.0f32; dim];

    let mut sb_bge = SegmentBuilder::new(dim).fixed_time(1).fixed_id(1);
    let mut lb_bge = LexicalBuilder::default();
    let mut sb_st = SegmentBuilder::new(dim).fixed_time(1).fixed_id(1);
    let mut lb_st = LexicalBuilder::default();

    let cf = File::open(ds_dir.join("corpus.jsonl")).unwrap();
    for (idx, line) in BufReader::new(cf).lines().enumerate() {
        let line = line.unwrap();
        let id = extract_json_str(&line, "_id").unwrap();
        let title = extract_json_str(&line, "title").unwrap_or_default();
        let text = extract_json_str(&line, "text").unwrap_or_default();
        let combined = format!("{title} {text}");
        let toks = analyze_to_vec(&combined);
        let dl = toks.len() as u32;
        lb_bge.add_chunk_tokens(idx as u32, &toks).unwrap();
        sb_bge
            .add_chunk(ChunkInput {
                external_id: &id,
                title: None,
                text: "",
                vector: vec_map.get(id.as_str()).copied(),
                group_ids: &[],
                is_public: false,
                tombstoned: false,
                columns: &[],
                token_count: dl,
            })
            .unwrap();
        lb_st.add_chunk_tokens(idx as u32, &toks).unwrap();
        emb.embed_f32(&combined, &mut st_scratch, &mut st_fbuf)
            .unwrap();
        sb_st
            .add_chunk(ChunkInput {
                external_id: &id,
                title: None,
                text: "",
                vector: Some(&st_fbuf),
                group_ids: &[],
                is_public: false,
                tombstoned: false,
                columns: &[],
                token_count: dl,
            })
            .unwrap();
    }
    lb_bge.write_into_segment_builder(&mut sb_bge).unwrap();
    let eng_bge = Engine::new(
        vec![Segment::from_bytes(&sb_bge.build_to_vec().unwrap()).unwrap()],
        true,
    )
    .unwrap();
    let mut sc_bge = QueryScratch::for_engine(&eng_bge);

    lb_st.write_into_segment_builder(&mut sb_st).unwrap();
    let eng_st = Engine::new(
        vec![Segment::from_bytes(&sb_st.build_to_vec().unwrap()).unwrap()],
        true,
    )
    .unwrap();
    let mut sc_st = QueryScratch::for_engine(&eng_st);

    let test_qids = load_test_qids(&ds_dir.join("qrels.tsv"));
    let mut q_text_map = std::collections::HashMap::new();
    for line in BufReader::new(File::open(ds_dir.join("queries.jsonl")).unwrap()).lines() {
        let line = line.unwrap();
        let qid = extract_json_str(&line, "_id").unwrap();
        if test_qids.contains(&qid) {
            q_text_map.insert(qid, extract_json_str(&line, "text").unwrap_or_default());
        }
    }
    let mut queries = Vec::new();
    for (qid, qv) in cache
        .query_ids
        .iter()
        .zip(cache.query_vectors.chunks_exact(dim))
    {
        if let Some(qt) = q_text_map.get(qid) {
            queries.push((qid.clone(), qt.clone(), qv.to_vec()));
        }
    }

    let mut out_hits = vec![QueryHit::with_capacity(64); 100];
    for wd in [0.0f32, 0.1, 0.25, 0.5, 1.0] {
        let tag = format!("{wd:.2}").replace('.', "");
        let mut w_b =
            BufWriter::new(File::create(out_dir.join(format!("{ds}_bge_w{tag}.trec"))).unwrap());
        let mut w_s =
            BufWriter::new(File::create(out_dir.join(format!("{ds}_static_w{tag}.trec"))).unwrap());
        for (qid, qt, qv) in &queries {
            let cnt = eng_bge
                .query(
                    &QuerySpec {
                        text: qt,
                        query_vector: Some(qv),
                        k: 100,
                        mode: SearchMode::Hybrid,
                        w_lexical: 1.0,
                        w_dense: wd,
                        ..Default::default()
                    },
                    &mut sc_bge,
                    &mut out_hits,
                )
                .unwrap();
            for (r, h) in out_hits[..cnt].iter().enumerate() {
                writeln!(
                    w_b,
                    "{qid}\tQ0\t{}\t{}\t{:.6}\tkeyrag",
                    h.external_id,
                    r + 1,
                    h.score
                )
                .unwrap();
            }
            emb.embed_f32(qt, &mut st_scratch, &mut st_fbuf).unwrap();
            let cnt2 = eng_st
                .query(
                    &QuerySpec {
                        text: qt,
                        query_vector: Some(&st_fbuf),
                        k: 100,
                        mode: SearchMode::Hybrid,
                        w_lexical: 1.0,
                        w_dense: wd,
                        ..Default::default()
                    },
                    &mut sc_st,
                    &mut out_hits,
                )
                .unwrap();
            for (r, h) in out_hits[..cnt2].iter().enumerate() {
                writeln!(
                    w_s,
                    "{qid}\tQ0\t{}\t{}\t{:.6}\tkeyrag",
                    h.external_id,
                    r + 1,
                    h.score
                )
                .unwrap();
            }
        }
        w_b.flush().unwrap();
        w_s.flush().unwrap();
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: evaluate <out_dir> [static_model.krm] [--sweep]");
        std::process::exit(2);
    }
    let out_dir = PathBuf::from(&args[1]);
    std::fs::create_dir_all(&out_dir).unwrap();
    let krm_path = args
        .get(2)
        .filter(|s| !s.starts_with("--"))
        .map(PathBuf::from);
    let hnsw_m = args
        .iter()
        .position(|a| a == "--hnsw-m")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(16);
    let hnsw_efc = args
        .iter()
        .position(|a| a == "--hnsw-efc")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(100);
    let hnsw_ef = args
        .iter()
        .position(|a| a == "--hnsw-ef")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(64);
    if args.iter().any(|a| a == "--sweep") {
        let krm = krm_path.expect("krm required for --sweep");
        for ds in ["scifact", "nfcorpus", "fiqa"] {
            eval_fusion_sweep(ds, &krm, &out_dir);
        }
        return;
    }
    for ds in ["scifact", "nfcorpus", "fiqa"] {
        eval_dataset(ds, krm_path.as_deref(), &out_dir, hnsw_m, hnsw_efc, hnsw_ef);
    }
}
