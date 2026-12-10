use std::collections::HashMap;
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

use kr_engine::lifecycle::{AddDoc, IndexHandle, LifecycleConfig};
use kr_engine::{QueryHit, QueryScratch, QuerySpec, SearchMode, TraceEvent, TraceStage};
use kr_index::embedding_cache::load_embedding_cache;

fn extract_json_str(line: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\":");
    let pos = line.find(&pat)?;
    let rest = line[pos + pat.len()..].trim_start();
    if !rest.starts_with('"') {
        return None;
    }
    let mut out = String::new();
    let mut chars = rest[1..].chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => return Some(out),
            '\\' => match chars.next()? {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                other => out.push(other),
            },
            other => out.push(other),
        }
    }
    None
}

fn load_jsonl_docs(path: &Path) -> Vec<(String, Option<String>, String)> {
    let f = File::open(path).expect("open corpus");
    let mut out = Vec::new();
    for line in BufReader::new(f).lines().map_while(Result::ok) {
        if line.trim().is_empty() {
            continue;
        }
        let id = extract_json_str(&line, "_id")
            .or_else(|| extract_json_str(&line, "id"))
            .expect("doc id");
        let title = extract_json_str(&line, "title");
        let text = extract_json_str(&line, "text").unwrap_or_default();
        out.push((id, title, text));
    }
    out
}

fn load_jsonl_queries(path: &Path) -> Vec<(String, String)> {
    let f = File::open(path).expect("open queries");
    let mut out = Vec::new();
    for line in BufReader::new(f).lines().map_while(Result::ok) {
        if line.trim().is_empty() {
            continue;
        }
        let id = extract_json_str(&line, "_id")
            .or_else(|| extract_json_str(&line, "id"))
            .expect("query id");
        let text = extract_json_str(&line, "text").unwrap_or_default();
        out.push((id, text));
    }
    out
}

fn pct(sorted: &[u64], num: usize, den: usize) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) * num) / den;
    sorted[idx] as f64 / 1_000.0
}

struct ProfileRun<'a> {
    label: &'a str,
    mode: SearchMode,
    k: usize,
    lex_cands: usize,
    dense_cands: usize,
    warmup: usize,
    reps: usize,
}

fn run_bench_mode(
    cfg: &ProfileRun<'_>,
    engine: &kr_engine::Engine,
    queries: &[(String, String)],
    qvecs: &[Vec<f32>],
) {
    let ProfileRun {
        label,
        mode,
        k,
        lex_cands,
        dense_cands,
        warmup,
        reps,
    } = *cfg;
    let mut scratch = QueryScratch::for_engine(engine);
    let mut hits: Vec<QueryHit> = (0..k).map(|_| QueryHit::default()).collect();
    let mut events: Vec<TraceEvent> = Vec::with_capacity(32);

    let total_samples = reps * queries.len();
    let mut tot_ns = Vec::with_capacity(total_samples);
    let mut allowed_ns = Vec::with_capacity(total_samples);
    let mut analyze_ns = Vec::with_capacity(total_samples);
    let mut lex_ns = Vec::with_capacity(total_samples);
    let mut dense_ns = Vec::with_capacity(total_samples);
    let mut merge_ns = Vec::with_capacity(total_samples);
    let mut rrf_ns = Vec::with_capacity(total_samples);
    let mut pack_ns = Vec::with_capacity(total_samples);
    let mut cand_lex_sum = 0u64;
    let mut cand_dense_sum = 0u64;

    for pass in 0..(warmup + reps) {
        for (qi, (_qid, qtext)) in queries.iter().enumerate() {
            scratch.trace.clear();
            let qv = if mode == SearchMode::Lexical {
                None
            } else {
                Some(qvecs[qi].as_slice())
            };
            let spec = QuerySpec {
                text: qtext,
                query_vector: qv,
                principal: None,
                k,
                mode,
                lexical_candidates: lex_cands,
                dense_candidates: dense_cands,
                ..Default::default()
            };
            let t0 = Instant::now();
            let _n = engine.query(&spec, &mut scratch, &mut hits).expect("query");
            let dt = t0.elapsed().as_nanos().max(1) as u64;
            if pass >= warmup {
                tot_ns.push(dt);
                scratch.trace.recent(&mut events);
                let mut prev = 0u64;
                let mut a_ns = 0u64;
                let mut an_ns = 0u64;
                let mut l_ns = 0u64;
                let mut d_ns = 0u64;
                let mut m_ns = 0u64;
                let mut f_ns = 0u64;
                let mut p_ns = 0u64;
                for ev in &events {
                    let s = ev.stage;
                    if s == TraceStage::QueryStart as u16 {
                        prev = ev.timestamp_ns;
                    } else if s == TraceStage::AllowedSet as u16 {
                        a_ns += ev.timestamp_ns.saturating_sub(prev);
                        prev = ev.timestamp_ns;
                    } else if s == TraceStage::Analyze as u16 {
                        an_ns += ev.timestamp_ns.saturating_sub(prev);
                        prev = ev.timestamp_ns;
                    } else if s == TraceStage::Lexical as u16 {
                        l_ns += ev.timestamp_ns.saturating_sub(prev);
                        prev = ev.timestamp_ns;
                        if pass == warmup {
                            cand_lex_sum += u64::from(ev.b);
                        }
                    } else if s == TraceStage::Dense as u16 {
                        d_ns += ev.timestamp_ns.saturating_sub(prev);
                        prev = ev.timestamp_ns;
                        if pass == warmup {
                            cand_dense_sum += u64::from(ev.b);
                        }
                    } else if s == 7 {
                        // CandidateMerge (present in WPB-02+)
                        m_ns += ev.timestamp_ns.saturating_sub(prev);
                        prev = ev.timestamp_ns;
                    } else if s == TraceStage::Fusion as u16 {
                        f_ns += ev.timestamp_ns.saturating_sub(prev);
                        prev = ev.timestamp_ns;
                    } else if s == TraceStage::Pack as u16 {
                        p_ns += ev.timestamp_ns.saturating_sub(prev);
                        prev = ev.timestamp_ns;
                    }
                }
                allowed_ns.push(a_ns);
                analyze_ns.push(an_ns);
                lex_ns.push(l_ns);
                dense_ns.push(d_ns);
                merge_ns.push(m_ns);
                rrf_ns.push(f_ns);
                pack_ns.push(p_ns);
            }
        }
    }

    for v in [
        &mut tot_ns,
        &mut allowed_ns,
        &mut analyze_ns,
        &mut lex_ns,
        &mut dense_ns,
        &mut merge_ns,
        &mut rrf_ns,
        &mut pack_ns,
    ] {
        v.sort_unstable();
    }

    let nq = queries.len() as f64;
    println!(
        "{label:22} | tot p50={:6.2}us p95={:6.2}us p99={:6.2}us | allow={:5.2} ana={:4.2} lex={:6.2} dense={:6.2} merge={:5.2} rrf={:5.2} pack={:4.2} (p50 us) | avg_cands lex={:.1} dense={:.1}",
        pct(&tot_ns, 50, 100),
        pct(&tot_ns, 95, 100),
        pct(&tot_ns, 99, 100),
        pct(&allowed_ns, 50, 100),
        pct(&analyze_ns, 50, 100),
        pct(&lex_ns, 50, 100),
        pct(&dense_ns, 50, 100),
        pct(&merge_ns, 50, 100),
        pct(&rrf_ns, 50, 100),
        pct(&pack_ns, 50, 100),
        cand_lex_sum as f64 / nq,
        cand_dense_sum as f64 / nq,
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let ds = args.get(1).map(String::as_str).unwrap_or("nfcorpus");
    let reps: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(30);
    let warmup: usize = 3;

    let ds_dir = Path::new("bench/datasets").join(ds);
    let cache_dir = match ds {
        "nfcorpus" => Path::new("bench/baselines/.cache/embeddings/nfcorpus-aa8f8b060edb"),
        "scifact" => Path::new("bench/baselines/.cache/embeddings/scifact-aa8f8b060edb"),
        other => panic!("unsupported dataset {other}"),
    };

    let docs = load_jsonl_docs(&ds_dir.join("corpus.jsonl"));
    let queries = load_jsonl_queries(&ds_dir.join("queries.jsonl"));
    let cache = load_embedding_cache(cache_dir).expect("load embedding cache");

    let mut doc_vecs = HashMap::with_capacity(cache.doc_ids.len());
    for (i, id) in cache.doc_ids.iter().enumerate() {
        let s = i * cache.dimension;
        doc_vecs.insert(
            id.clone(),
            cache.doc_vectors[s..s + cache.dimension].to_vec(),
        );
    }
    let mut qvec_map = HashMap::with_capacity(cache.query_ids.len());
    for (i, id) in cache.query_ids.iter().enumerate() {
        let s = i * cache.dimension;
        qvec_map.insert(
            id.clone(),
            cache.query_vectors[s..s + cache.dimension].to_vec(),
        );
    }
    let qvecs: Vec<Vec<f32>> = queries
        .iter()
        .map(|(qid, _)| qvec_map.get(qid).expect("qvec").clone())
        .collect();

    let tmp_dir = env::temp_dir().join(format!("kr_stage_profile_{}_{}", ds, std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let lcfg = LifecycleConfig {
        dimension: cache.dimension,
        open_mode: true,
        buffer_limit: docs.len().max(1),
        build_hnsw: true,
        ..Default::default()
    };
    let handle = IndexHandle::open_or_create(&tmp_dir, lcfg).expect("open index");
    for (id, title, text) in &docs {
        handle
            .add(AddDoc {
                external_id: id.clone(),
                title: title.clone(),
                text: text.clone(),
                vector: Some(doc_vecs.get(id).expect("dvec").clone()),
                group_ids: Vec::new(),
                is_public: true,
                columns: Vec::new(),
            })
            .expect("add doc");
    }
    handle.flush().expect("flush");
    let engine = IndexHandle::open_read_only(&tmp_dir)
        .expect("reopen")
        .with_hnsw_ef(64);

    println!(
        "=== {ds} (docs={}, queries={}, warmup={warmup}, reps={reps}) ===",
        docs.len(),
        queries.len()
    );
    run_bench_mode(
        &ProfileRun {
            label: "lexical k=100 lc=100",
            mode: SearchMode::Lexical,
            k: 100,
            lex_cands: 100,
            dense_cands: 100,
            warmup,
            reps,
        },
        &engine,
        &queries,
        &qvecs,
    );
    run_bench_mode(
        &ProfileRun {
            label: "dense   k=100 dc=100",
            mode: SearchMode::Dense,
            k: 100,
            lex_cands: 100,
            dense_cands: 100,
            warmup,
            reps,
        },
        &engine,
        &queries,
        &qvecs,
    );
    for lc in [100usize, 125, 150, 200, 400] {
        let label = format!("hybrid  k=100 lc={lc}");
        run_bench_mode(
            &ProfileRun {
                label: &label,
                mode: SearchMode::Hybrid,
                k: 100,
                lex_cands: lc,
                dense_cands: 100,
                warmup,
                reps,
            },
            &engine,
            &queries,
            &qvecs,
        );
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
