//! Brief 205-B qualification harness (Work A/C/D/E).
//!
//! Compares the unchanged Phase 1 hybrid ranking against the same ranking with an
//! opt-in MaxSim rerank of a bounded shortlist. Writes a JSONL matrix and a JSONL
//! storage summary. This example never changes `Engine::query` behavior.
//!
//! Development command (macOS timings are DEVELOPMENT REFERENCE ONLY):
//! `cargo run --release -p kr-engine --example maxsim_qualify --locked -- \
//!    --krm bench/baselines/.cache/minilm-l6-v2-i8.krm \
//!    --datasets scifact,nfcorpus --out /tmp/kr-205b`

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use kr_engine::maxsim::{MaxSimContext, MaxSimRerankConfig, MaxSimReranker, MAXSIM_MAX_DOC_TOKENS};
use kr_engine::{Engine, QueryHit, QueryScratch, QuerySpec, SearchMode};
use kr_format::{ChunkInput, Segment, SegmentBuilder, SEC_MULTI_VEC};
use kr_index::dense::{DenseView, HnswIndex};
use kr_index::embedding_cache::{find_dataset_cache, load_embedding_cache, EmbeddingCache};
use kr_index::lexical::LexicalBuilder;
use kr_models::analyzer::analyze_to_vec;
use kr_models::{SmallTransformerEncoder, WordPieceScratch};

const QUERY_CAPS: [usize; 3] = [8, 16, 32];
const DOC_CAPS: [usize; 4] = [4, 8, 16, 32];
const SHORTLISTS: [usize; 3] = [20, 50, 100];
const K_OUT: usize = 100;
const DOC_SEQ_LEN: usize = 128;
const PASSES: usize = 3;

#[derive(Clone)]
struct Doc {
    id: String,
    combined: String,
}

#[derive(Clone)]
struct Query {
    id: String,
    text: String,
    vector: Vec<f32>,
}

#[derive(Default, Clone, Copy)]
struct Metrics {
    ndcg10: f64,
    recall10: f64,
    recall100: f64,
    scored: usize,
}

#[derive(Default, Clone, Copy)]
struct LatStats {
    p50: f64,
    p95: f64,
    p99: f64,
}

#[derive(Default, Clone, Copy)]
struct StorageStats {
    docs: usize,
    total_tokens: u64,
    min_tokens: usize,
    max_tokens: usize,
    base_bytes: usize,
    mv_section_bytes: [usize; 4],
    mv_total_bytes: [usize; 4],
    eval_total_bytes: usize,
    eval_mv_bytes: usize,
    token_hist: [usize; 6],
}

struct Cfg {
    krm: PathBuf,
    out: PathBuf,
    datasets: Vec<String>,
    limit_docs: Option<usize>,
}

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

type Qrels = HashMap<String, HashMap<String, i32>>;

fn load_dataset(ds: &str, limit: Option<usize>) -> (Vec<Doc>, Vec<Query>, Qrels, EmbeddingCache) {
    let ds_dir = Path::new("bench/datasets").join(ds);
    let cache_dir = find_dataset_cache(Path::new("bench/baselines/.cache/embeddings"), ds).unwrap();
    let cache = load_embedding_cache(&cache_dir).unwrap();

    let mut qrels: HashMap<String, HashMap<String, i32>> = HashMap::new();
    let mut test_qids: Vec<String> = Vec::new();
    for (i, line) in BufReader::new(File::open(ds_dir.join("qrels.tsv")).unwrap())
        .lines()
        .enumerate()
    {
        let line = line.unwrap();
        if i == 0 && line.starts_with("query-id") {
            continue;
        }
        let mut parts = line.split('\t');
        let (Some(qid), Some(docid), Some(gain)) = (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        let Ok(gain) = gain.trim().parse::<i32>() else {
            continue;
        };
        if !qrels.contains_key(qid) {
            test_qids.push(qid.to_string());
        }
        qrels
            .entry(qid.to_string())
            .or_default()
            .insert(docid.to_string(), gain);
    }

    let mut qtext: HashMap<String, String> = HashMap::new();
    for line in BufReader::new(File::open(ds_dir.join("queries.jsonl")).unwrap()).lines() {
        let line = line.unwrap();
        if let (Some(id), Some(text)) = (
            extract_json_str(&line, "_id"),
            extract_json_str(&line, "text"),
        ) {
            qtext.insert(id, text);
        }
    }
    let mut queries: Vec<Query> = Vec::new();
    for (qid, qv) in cache
        .query_ids
        .iter()
        .zip(cache.query_vectors.chunks_exact(cache.dimension))
    {
        if let (Some(text), true) = (qtext.get(qid), qrels.contains_key(qid)) {
            queries.push(Query {
                id: qid.clone(),
                text: text.clone(),
                vector: qv.to_vec(),
            });
        }
    }

    let mut docs: Vec<Doc> = Vec::new();
    for line in BufReader::new(File::open(ds_dir.join("corpus.jsonl")).unwrap()).lines() {
        let line = line.unwrap();
        let id = extract_json_str(&line, "_id").unwrap();
        let title = extract_json_str(&line, "title").unwrap_or_default();
        let text = extract_json_str(&line, "text").unwrap_or_default();
        docs.push(Doc {
            id,
            combined: format!("{title} {text}"),
        });
        if let Some(limit) = limit {
            if docs.len() >= limit {
                break;
            }
        }
    }
    (docs, queries, qrels, cache)
}

fn build_baseline_engine(docs: &[Doc], cache: &EmbeddingCache) -> Engine {
    let dim = cache.dimension;
    let mut vec_map: HashMap<&str, &[f32]> = HashMap::new();
    for (id, v) in cache
        .doc_ids
        .iter()
        .zip(cache.doc_vectors.chunks_exact(dim))
    {
        vec_map.insert(id.as_str(), v);
    }
    let mut sb = SegmentBuilder::new(dim).fixed_time(1).fixed_id(1);
    let mut lb = LexicalBuilder::default();
    for (idx, doc) in docs.iter().enumerate() {
        let toks = analyze_to_vec(&doc.combined);
        let dl = toks.len() as u32;
        lb.add_chunk_tokens(idx as u32, &toks).unwrap();
        sb.add_chunk(ChunkInput {
            external_id: &doc.id,
            title: None,
            text: "",
            vector: vec_map.get(doc.id.as_str()).copied(),
            group_ids: &[],
            is_public: false,
            tombstoned: false,
            columns: &[],
            token_count: dl,
        })
        .unwrap();
    }
    lb.write_into_segment_builder(&mut sb).unwrap();
    let seg0 = Segment::from_bytes(&sb.build_to_vec().unwrap()).unwrap();
    let dv = DenseView::from_segment(&seg0).unwrap();
    let hnsw = HnswIndex::build(&dv, 32, 200, 1234);
    hnsw.write_into_segment_builder(&mut sb).unwrap();
    let seg = Segment::from_bytes(&sb.build_to_vec().unwrap()).unwrap();
    Engine::new(vec![seg], true).unwrap().with_hnsw_ef(64)
}

fn token_hist_bucket(n: usize) -> usize {
    match n {
        0 => 0,
        1..=4 => 1,
        5..=8 => 2,
        9..=16 => 3,
        17..=32 => 4,
        _ => 5,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_mv_engine(
    docs: &[Doc],
    cache: &EmbeddingCache,
    enc: &SmallTransformerEncoder,
    normalize: bool,
    store: bool,
) -> (Engine, StorageStats) {
    let dim = cache.dimension;
    let mut vec_map: HashMap<&str, &[f32]> = HashMap::new();
    for (id, v) in cache
        .doc_ids
        .iter()
        .zip(cache.doc_vectors.chunks_exact(dim))
    {
        vec_map.insert(id.as_str(), v);
    }
    let mut sb = SegmentBuilder::new(dim)
        .fixed_time(1)
        .fixed_id(1)
        .with_multi_vectors(dim, MAXSIM_MAX_DOC_TOKENS as u32)
        .unwrap();
    let mut lb = LexicalBuilder::default();
    let mut sbase = SegmentBuilder::new(dim).fixed_time(1).fixed_id(1);
    let mut scap: Vec<SegmentBuilder> = DOC_CAPS
        .iter()
        .map(|&cap| {
            SegmentBuilder::new(dim)
                .fixed_time(1)
                .fixed_id(1)
                .with_multi_vectors(dim, cap as u32)
                .unwrap()
        })
        .collect();

    let mut escratch = enc.new_scratch();
    let mut wp = WordPieceScratch::new();
    let mut ids: Vec<u32> = Vec::with_capacity(DOC_SEQ_LEN);
    let mut buf = vec![0.0f32; MAXSIM_MAX_DOC_TOKENS * dim];
    let mut stats = StorageStats {
        min_tokens: usize::MAX,
        ..Default::default()
    };

    for (idx, doc) in docs.iter().enumerate() {
        let toks = analyze_to_vec(&doc.combined);
        let dl = toks.len() as u32;
        lb.add_chunk_tokens(idx as u32, &toks).unwrap();
        let vec = vec_map.get(doc.id.as_str()).copied();
        sb.add_chunk(ChunkInput {
            external_id: &doc.id,
            title: None,
            text: "",
            vector: vec,
            group_ids: &[],
            is_public: false,
            tombstoned: false,
            columns: &[],
            token_count: dl,
        })
        .unwrap();

        ids.clear();
        enc.tokenizer()
            .encode_with_cls_sep(&doc.combined, DOC_SEQ_LEN, &mut wp, &mut ids);
        let n_tok = enc
            .encode_token_ids_vectors_f32_with_specials(
                &ids,
                None,
                MAXSIM_MAX_DOC_TOKENS,
                false,
                normalize,
                &mut escratch,
                &mut buf,
            )
            .unwrap();
        let stored = n_tok.min(MAXSIM_MAX_DOC_TOKENS);
        sb.add_doc_multi_vectors(&buf[..stored * dim], stored)
            .unwrap();

        stats.docs += 1;
        stats.total_tokens += stored as u64;
        stats.min_tokens = stats.min_tokens.min(stored);
        stats.max_tokens = stats.max_tokens.max(stored);
        stats.token_hist[token_hist_bucket(stored)] += 1;

        if store {
            sbase
                .add_chunk(ChunkInput {
                    external_id: &doc.id,
                    title: None,
                    text: "",
                    vector: vec,
                    group_ids: &[],
                    is_public: false,
                    tombstoned: false,
                    columns: &[],
                    token_count: dl,
                })
                .unwrap();
            for (j, cap) in DOC_CAPS.iter().enumerate() {
                let take = stored.min(*cap);
                scap[j]
                    .add_chunk(ChunkInput {
                        external_id: &doc.id,
                        title: None,
                        text: "",
                        vector: vec,
                        group_ids: &[],
                        is_public: false,
                        tombstoned: false,
                        columns: &[],
                        token_count: dl,
                    })
                    .unwrap();
                scap[j]
                    .add_doc_multi_vectors(&buf[..take * dim], take)
                    .unwrap();
            }
        }
    }
    if stats.docs == 0 {
        stats.min_tokens = 0;
    }
    lb.write_into_segment_builder(&mut sb).unwrap();
    let seg0 = Segment::from_bytes(&sb.build_to_vec().unwrap()).unwrap();
    let dv = DenseView::from_segment(&seg0).unwrap();
    let hnsw = HnswIndex::build(&dv, 32, 200, 1234);
    hnsw.write_into_segment_builder(&mut sb).unwrap();
    let eval_bytes = sb.build_to_vec().unwrap();
    let seg = Segment::from_bytes(&eval_bytes).unwrap();
    stats.eval_total_bytes = eval_bytes.len();
    stats.eval_mv_bytes = seg
        .raw_section(SEC_MULTI_VEC)
        .map(|s| s.bytes.len())
        .unwrap_or(0);
    let engine = Engine::new(vec![seg], true).unwrap().with_hnsw_ef(64);

    if store {
        stats.base_bytes = sbase.build_to_vec().unwrap().len();
        for (j, builder) in scap.into_iter().enumerate() {
            let bytes = builder.build_to_vec().unwrap();
            let seg = Segment::from_bytes(&bytes).unwrap();
            stats.mv_total_bytes[j] = bytes.len();
            stats.mv_section_bytes[j] = seg
                .raw_section(SEC_MULTI_VEC)
                .map(|s| s.bytes.len())
                .unwrap_or(0);
        }
    }
    (engine, stats)
}

fn pct(sorted: &[u64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p / 100.0) * sorted.len() as f64).ceil() as usize;
    let i = idx.saturating_sub(1).min(sorted.len() - 1);
    sorted[i] as f64 / 1e6
}

fn lat_stats(mut ns: Vec<u64>) -> LatStats {
    ns.sort_unstable();
    LatStats {
        p50: pct(&ns, 50.0),
        p95: pct(&ns, 95.0),
        p99: pct(&ns, 99.0),
    }
}

fn ndcg_at_k(ranked: &[String], rel: &HashMap<String, i32>, k: usize) -> f64 {
    let mut pos: Vec<i32> = rel.values().copied().filter(|&g| g > 0).collect();
    pos.sort_unstable_by(|a, b| b.cmp(a));
    let idcg: f64 = pos
        .iter()
        .take(k)
        .enumerate()
        .map(|(i, &g)| f64::from(g) / ((i as f64) + 2.0).log2())
        .sum();
    if idcg <= 0.0 {
        return 0.0;
    }
    let dcg: f64 = ranked
        .iter()
        .take(k)
        .enumerate()
        .map(|(i, d)| {
            let g = rel.get(d).copied().unwrap_or(0).max(0);
            f64::from(g) / ((i as f64) + 2.0).log2()
        })
        .sum();
    dcg / idcg
}

fn metrics(qrels: &Qrels, queries: &[Query], rankings: &[Vec<String>]) -> Metrics {
    let mut out = Metrics::default();
    for (q, ranked) in queries.iter().zip(rankings.iter()) {
        let Some(rel) = qrels.get(&q.id) else {
            continue;
        };
        let total_rel = rel.values().filter(|&&g| g > 0).count();
        if total_rel == 0 {
            continue;
        }
        out.ndcg10 += ndcg_at_k(ranked, rel, 10);
        out.recall10 += ranked
            .iter()
            .take(10)
            .filter(|d| rel.get(*d).copied().unwrap_or(0) > 0)
            .count() as f64
            / total_rel as f64;
        out.recall100 += ranked
            .iter()
            .take(100)
            .filter(|d| rel.get(*d).copied().unwrap_or(0) > 0)
            .count() as f64
            / total_rel as f64;
        out.scored += 1;
    }
    if out.scored > 0 {
        let n = out.scored as f64;
        out.ndcg10 /= n;
        out.recall10 /= n;
        out.recall100 /= n;
    }
    out
}

fn ids_of(hits: &[QueryHit]) -> Vec<String> {
    hits.iter().map(|h| h.external_id.clone()).collect()
}

fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn main() {
    let mut cfg = Cfg {
        krm: PathBuf::from("bench/baselines/.cache/minilm-l6-v2-i8.krm"),
        out: PathBuf::from("/tmp/kr-205b"),
        datasets: vec!["scifact".to_string(), "nfcorpus".to_string()],
        limit_docs: None,
    };
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--krm" => {
                i += 1;
                cfg.krm = PathBuf::from(args.get(i).unwrap());
            }
            "--out" => {
                i += 1;
                cfg.out = PathBuf::from(args.get(i).unwrap());
            }
            "--datasets" => {
                i += 1;
                cfg.datasets = args
                    .get(i)
                    .unwrap()
                    .split(',')
                    .map(str::to_string)
                    .collect();
            }
            "--limit-docs" => {
                i += 1;
                cfg.limit_docs = args.get(i).and_then(|s| s.parse().ok());
            }
            _ => {}
        }
        i += 1;
    }
    fs::create_dir_all(&cfg.out).unwrap();
    let enc = SmallTransformerEncoder::open(&cfg.krm).expect("open MiniLM .krm");
    let dim = enc.dim();
    let isa = kr_kernels::active_isa();
    let run_id = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    println!(
        "run_id={run_id} krm={} dim={dim} isa={isa:?} docs_seq_len={DOC_SEQ_LEN}",
        cfg.krm.display()
    );

    let mut rows: Vec<String> = Vec::new();
    let mut storage_rows: Vec<String> = Vec::new();

    for ds in &cfg.datasets {
        let (docs, queries, qrels, cache) = load_dataset(ds, cfg.limit_docs);
        println!("== {ds}: {} docs, {} queries ==", docs.len(), queries.len());

        let base_engine = build_baseline_engine(&docs, &cache);
        let mut base_scratch = QueryScratch::for_engine(&base_engine);
        let mut out_hits = vec![QueryHit::with_capacity(32); K_OUT];
        let mut baseline_hits: Vec<Vec<QueryHit>> = Vec::with_capacity(queries.len());
        for q in &queries {
            let n = base_engine
                .query(
                    &QuerySpec {
                        text: &q.text,
                        query_vector: Some(&q.vector),
                        k: K_OUT,
                        mode: SearchMode::Hybrid,
                        threads: 1,
                        ..Default::default()
                    },
                    &mut base_scratch,
                    &mut out_hits,
                )
                .unwrap();
            baseline_hits.push(out_hits[..n].to_vec());
        }
        let base_rankings: Vec<Vec<String>> = baseline_hits.iter().map(|h| ids_of(h)).collect();
        let base_metrics = metrics(&qrels, &queries, &base_rankings);
        let mut base_lat: Vec<u64> = Vec::new();
        for _ in 0..PASSES {
            for q in &queries {
                let t0 = Instant::now();
                let _ = base_engine
                    .query(
                        &QuerySpec {
                            text: &q.text,
                            query_vector: Some(&q.vector),
                            k: K_OUT,
                            mode: SearchMode::Hybrid,
                            threads: 1,
                            ..Default::default()
                        },
                        &mut base_scratch,
                        &mut out_hits,
                    )
                    .unwrap();
                base_lat.push(t0.elapsed().as_nanos() as u64);
            }
        }
        let bl = lat_stats(base_lat);
        println!(
            "baseline {ds}: ndcg@10={:.4} recall@10={:.4} recall@100={:.4} (n={}) | hybrid p50={:.3}ms p95={:.3}ms p99={:.3}ms",
            base_metrics.ndcg10,
            base_metrics.recall10,
            base_metrics.recall100,
            base_metrics.scored,
            bl.p50,
            bl.p95,
            bl.p99
        );

        for &normalize in &[true, false] {
            let (mv_engine, st) = build_mv_engine(&docs, &cache, &enc, normalize, true);
            let ctx = MaxSimContext::prepare(&mv_engine, dim, true).expect("prepare maxsim ctx");
            let ov = st
                .mv_total_bytes
                .map(|b| 100.0 * (b as f64 - st.base_bytes as f64) / st.base_bytes as f64);
            let bpd = st
                .mv_section_bytes
                .map(|b| b as f64 / st.docs.max(1) as f64);
            storage_rows.push(format!(
                "{{\"dataset\":\"{}\",\"normalize_tokens\":{},\"docs\":{},\"avg_tokens_per_doc\":{:.4},\"max_tokens_per_doc\":{},\"min_tokens_per_doc\":{},\"token_hist_le4_le8_le16_le32_gt32\":{:?},\"eval_total_bytes\":{},\"eval_mv_section_bytes\":{},\"baseline_no33_bytes\":{},\"mv_total_bytes_cap4_8_16_32\":{:?},\"mv_section_bytes_cap4_8_16_32\":{:?},\"pct_overhead_cap4_8_16_32\":[{:.4},{:.4},{:.4},{:.4}],\"mv_bytes_per_doc_cap4_8_16_32\":[{:.2},{:.2},{:.2},{:.2}]}}",
                json_escape(ds),
                normalize,
                st.docs,
                st.total_tokens as f64 / st.docs.max(1) as f64,
                st.max_tokens,
                st.min_tokens,
                st.token_hist,
                st.eval_total_bytes,
                st.eval_mv_bytes,
                st.base_bytes,
                st.mv_total_bytes,
                st.mv_section_bytes,
                ov[0], ov[1], ov[2], ov[3],
                bpd[0], bpd[1], bpd[2], bpd[3],
            ));
            println!(
                "storage {ds} normalize={normalize}: docs={} avg_tok={:.2} max_tok={} eval_total={}B mv_sec={}B | cap16 overhead=+{:.2}% ({}B/doc)",
                st.docs,
                st.total_tokens as f64 / st.docs.max(1) as f64,
                st.max_tokens,
                st.eval_total_bytes,
                st.eval_mv_bytes,
                100.0 * (st.mv_total_bytes[2] as f64 - st.base_bytes as f64) / st.base_bytes as f64,
                st.mv_section_bytes[2] / st.docs.max(1),
            );

            for &n_q in &QUERY_CAPS {
                let rcfg = MaxSimRerankConfig {
                    query_token_cap: n_q,
                    doc_token_cap: 16,
                    shortlist: 50,
                    normalize_tokens: normalize,
                    allow_unprovenanced: true,
                };
                let reranker = MaxSimReranker::open(&cfg.krm, rcfg).unwrap();
                let mut scratch = reranker.new_scratch();
                let padded = dim.div_ceil(64) * 64;
                let mut q_store: Vec<(Vec<i8>, Vec<f32>, usize)> =
                    Vec::with_capacity(queries.len());
                let mut enc_lat: Vec<u64> = Vec::new();
                for _ in 0..PASSES {
                    for q in &queries {
                        let t0 = Instant::now();
                        let n = reranker.encode_query(&q.text, n_q, &mut scratch).unwrap();
                        enc_lat.push(t0.elapsed().as_nanos() as u64);
                        if enc_lat.len() <= queries.len() {
                            q_store.push((
                                scratch.query_tokens_i8()[..n * padded].to_vec(),
                                scratch.query_scales()[..n].to_vec(),
                                n,
                            ));
                        }
                    }
                }
                let el = lat_stats(enc_lat);
                let avg_qtok: f64 = q_store.iter().map(|(_, _, n)| *n as f64).sum::<f64>()
                    / q_store.len().max(1) as f64;
                println!(
                    "  encode {ds} norm={normalize} n_q={n_q}: p50={:.3} p95={:.3} p99={:.3} ms, avg_q_tokens={:.2}",
                    el.p50, el.p95, el.p99, avg_qtok
                );

                for &n_d in &DOC_CAPS {
                    for &shortlist in &SHORTLISTS {
                        let qcfg = MaxSimRerankConfig {
                            query_token_cap: n_q,
                            doc_token_cap: n_d,
                            shortlist,
                            normalize_tokens: normalize,
                            allow_unprovenanced: true,
                        };
                        let mut rankings: Vec<Vec<String>> = Vec::with_capacity(queries.len());
                        let mut rerank_lat: Vec<u64> = Vec::new();
                        let mut ret_lat: Vec<u64> = Vec::new();
                        let mut comb_lat: Vec<u64> = Vec::new();
                        let mut scored = 0usize;
                        for (qi, _q) in queries.iter().enumerate() {
                            let mut hits = baseline_hits[qi].clone();
                            let n = hits.len();
                            let (si8, ss, stored_q) = &q_store[qi];
                            scratch.set_query_tokens(si8, ss, *stored_q).unwrap();
                            let t0 = Instant::now();
                            let applied =
                                rerank_maxsim_quiet(&ctx, &mut hits, n, &qcfg, &mut scratch);
                            let dt = t0.elapsed().as_nanos() as u64;
                            rerank_lat.push(dt);
                            scored += applied;
                            rankings.push(ids_of(&hits));
                        }
                        // Timed retrieval + rerank (2 passes).
                        for _ in 0..2 {
                            for (qi, q) in queries.iter().enumerate() {
                                let t0 = Instant::now();
                                let n = mv_engine
                                    .query(
                                        &QuerySpec {
                                            text: &q.text,
                                            query_vector: Some(&q.vector),
                                            k: K_OUT,
                                            mode: SearchMode::Hybrid,
                                            threads: 1,
                                            ..Default::default()
                                        },
                                        &mut base_scratch,
                                        &mut out_hits,
                                    )
                                    .unwrap();
                                let t1 = Instant::now();
                                ret_lat.push((t1 - t0).as_nanos() as u64);
                                let mut hits = out_hits[..n].to_vec();
                                let (si8, ss, stored_q) = &q_store[qi];
                                scratch.set_query_tokens(si8, ss, *stored_q).unwrap();
                                let _ =
                                    rerank_maxsim_quiet(&ctx, &mut hits, n, &qcfg, &mut scratch);
                                comb_lat.push(t0.elapsed().as_nanos() as u64);
                            }
                        }
                        let m = metrics(&qrels, &queries, &rankings);
                        let rl = lat_stats(rerank_lat);
                        let cl = lat_stats(comb_lat);
                        rows.push(format!(
                            "{{\"dataset\":\"{}\",\"normalize_tokens\":{},\"shortlist\":{},\"query_token_cap\":{},\"doc_token_cap\":{},\"ndcg@10\":{:.6},\"recall@10\":{:.6},\"recall@100\":{:.6},\"delta_ndcg@10\":{:.6},\"delta_recall@10\":{:.6},\"delta_recall@100\":{:.6},\"rerank_p50_ms\":{:.4},\"rerank_p95_ms\":{:.4},\"rerank_p99_ms\":{:.4},\"retrieval_p50_ms\":{:.4},\"retrieval_p95_ms\":{:.4},\"retrieval_p99_ms\":{:.4},\"combined_p50_ms\":{:.4},\"combined_p95_ms\":{:.4},\"combined_p99_ms\":{:.4},\"scored_docs_total\":{},\"avg_n_q\":{:.2},\"avg_n_d_stored\":{:.2},\"kernel_isa\":\"{:?}\"}}",
                            json_escape(ds),
                            normalize,
                            shortlist,
                            n_q,
                            n_d,
                            m.ndcg10,
                            m.recall10,
                            m.recall100,
                            m.ndcg10 - base_metrics.ndcg10,
                            m.recall10 - base_metrics.recall10,
                            m.recall100 - base_metrics.recall100,
                            rl.p50,
                            rl.p95,
                            rl.p99,
                            lat_stats(ret_lat.clone()).p50,
                            lat_stats(ret_lat.clone()).p95,
                            lat_stats(ret_lat.clone()).p99,
                            cl.p50,
                            cl.p95,
                            cl.p99,
                            scored,
                            avg_qtok,
                            st.total_tokens as f64 / st.docs.max(1) as f64,
                            isa,
                        ));
                    }
                }
            }
        }
    }

    let matrix_path = cfg.out.join("maxsim-matrix.jsonl");
    let mut w = BufWriter::new(File::create(&matrix_path).unwrap());
    for r in &rows {
        writeln!(w, "{r}").unwrap();
    }
    w.flush().unwrap();
    let storage_path = cfg.out.join("maxsim-storage.jsonl");
    let mut w = BufWriter::new(File::create(&storage_path).unwrap());
    for r in &storage_rows {
        writeln!(w, "{r}").unwrap();
    }
    w.flush().unwrap();
    println!(
        "wrote {} matrix rows to {} and {} storage rows to {}",
        rows.len(),
        matrix_path.display(),
        storage_rows.len(),
        storage_path.display()
    );
}

/// Applies rerank; on `Unavailable` the baseline order is kept and 0 is returned.
fn rerank_maxsim_quiet(
    ctx: &MaxSimContext<'_>,
    hits: &mut [QueryHit],
    n: usize,
    cfg: &MaxSimRerankConfig,
    scratch: &mut kr_engine::MaxSimRerankScratch,
) -> usize {
    kr_engine::rerank_maxsim(ctx, hits, n, cfg, scratch).unwrap_or_default()
}
