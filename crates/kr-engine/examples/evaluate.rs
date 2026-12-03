use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use kr_engine::{Engine, QueryHit, QueryScratch, QuerySpec, SearchMode};
use kr_format::{ChunkInput, Segment, SegmentBuilder};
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
    let idx = ((pct / 100.0) * (sorted_ns.len() as f64)).ceil() as usize;
    let i = idx.saturating_sub(1).min(sorted_ns.len() - 1);
    (sorted_ns[i] as f64) / 1e6
}

fn eval_dataset(ds: &str, krm_path: Option<&Path>, out_dir: &Path) {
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
    let seg_bge = Segment::from_bytes(&sb_bge.build_to_vec().unwrap()).unwrap();
    let eng_bge = Engine::new(vec![seg_bge], true).unwrap();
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
    for (_, qt, qv) in &queries {
        let _ = eng_bge.query(
            &QuerySpec {
                text: qt,
                query_vector: Some(qv),
                k: 100,
                mode: SearchMode::Hybrid,
                ..Default::default()
            },
            &mut sc_bge,
            &mut out_hits,
        );
    }
    let mut lat_ns = Vec::with_capacity(5000);
    for _pass in 0..5 {
        for i in 0..1000 {
            let (_, qt, qv) = &queries[i % queries.len()];
            let t0 = Instant::now();
            let _ = eng_bge.query(
                &QuerySpec {
                    text: qt,
                    query_vector: Some(qv),
                    k: 100,
                    mode: SearchMode::Hybrid,
                    ..Default::default()
                },
                &mut sc_bge,
                &mut out_hits,
            );
            lat_ns.push(t0.elapsed().as_nanos() as u64);
        }
    }
    lat_ns.sort_unstable();
    let p50 = pct_ms(&lat_ns, 50.0);
    let p99 = pct_ms(&lat_ns, 99.0);

    // Measure trace ring overhead per event
    sc_bge.trace.enabled = true;
    let t_tr0 = Instant::now();
    for i in 0..10_000u32 {
        sc_bge.trace.record(kr_engine::TraceStage::Lexical, i, i);
    }
    let trace_ns = (t_tr0.elapsed().as_nanos() as f64) / 10_000.0;

    println!("{ds} hot-path hybrid (1000x5): p50={p50:.4}ms p99={p99:.4}ms trace_ns_per_event={trace_ns:.2}ns");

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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: evaluate <out_dir> [static_model.krm]");
        std::process::exit(2);
    }
    let out_dir = PathBuf::from(&args[1]);
    std::fs::create_dir_all(&out_dir).unwrap();
    let krm_path = args.get(2).map(PathBuf::from);
    for ds in ["scifact", "nfcorpus"] {
        eval_dataset(ds, krm_path.as_deref(), &out_dir);
    }
}
