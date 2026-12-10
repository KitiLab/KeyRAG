use std::collections::HashMap;
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader};

use kr_format::{ChunkInput, Segment, SegmentBuilder};
use kr_index::bm25::{search_bm25_profiled, Bm25ProfileCounters, LexicalScratch};
use kr_index::lexical::{IndexLexicalStats, LexicalBuilder, LexicalReader};
use kr_models::analyzer::analyze_to_vec;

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

fn profile_dataset(name: &str, corpus_path: &str, queries_path: &str, k: usize) {
    let mut sb = SegmentBuilder::new(64);
    let mut lb = LexicalBuilder::default();
    let f = File::open(corpus_path).expect("open corpus");
    let mut n_docs = 0u32;
    for line in BufReader::new(f).lines().map_while(Result::ok) {
        let title = extract_json_str(&line, "title").unwrap_or_default();
        let text = extract_json_str(&line, "text").unwrap_or_default();
        let mut full = String::with_capacity(title.len() + text.len() + 1);
        full.push_str(&title);
        if !title.is_empty() && !text.is_empty() {
            full.push(' ');
        }
        full.push_str(&text);
        let toks = analyze_to_vec(&full);
        lb.add_chunk_tokens(n_docs, &toks).expect("add tokens");
        sb.add_chunk(ChunkInput {
            external_id: &n_docs.to_string(),
            title: None,
            text: "",
            vector: None,
            group_ids: &[],
            is_public: true,
            tombstoned: false,
            columns: &[],
            token_count: toks.len() as u32,
        })
        .expect("add chunk");
        n_docs += 1;
    }
    lb.write_into_segment_builder(&mut sb).expect("write lex");
    let seg_bytes = sb.build_to_vec().expect("build seg");
    let seg = Segment::from_bytes(&seg_bytes).expect("open seg");
    let lr = LexicalReader::from_segment(&seg).expect("lex reader");
    let stats = IndexLexicalStats {
        n_docs: u64::from(n_docs),
        total_tokens: lr.total_tokens,
        avgdl: lr.avgdl,
        k1: lr.k1,
        b: lr.b,
    };

    let mut queries = Vec::new();
    let qf = File::open(queries_path).expect("open queries");
    for line in BufReader::new(qf).lines().map_while(Result::ok) {
        if let Some(t) = extract_json_str(&line, "text") {
            queries.push(analyze_to_vec(&t));
        }
    }

    let mut scratch = LexicalScratch::new(64, k, n_docs as usize);
    let mut hits = Vec::with_capacity(k);
    let mut totals = Bm25ProfileCounters::default();
    let mut init_list = Vec::with_capacity(queries.len());
    let mut eval_list = Vec::with_capacity(queries.len());
    let mut total_list = Vec::with_capacity(queries.len());

    // Warmup
    for q in queries.iter().take(10) {
        let refs: Vec<&str> = q.iter().map(String::as_str).collect();
        let dfs: Vec<u64> = refs
            .iter()
            .map(|t| lr.lookup_term(t).map_or(0, |m| u64::from(m.df)))
            .collect();
        let _ = search_bm25_profiled(&lr, &stats, &refs, &dfs, None, k, &mut scratch, &mut hits);
    }

    for q in &queries {
        let refs: Vec<&str> = q.iter().map(String::as_str).collect();
        let dfs: Vec<u64> = refs
            .iter()
            .map(|t| lr.lookup_term(t).map_or(0, |m| u64::from(m.df)))
            .collect();
        let c = search_bm25_profiled(&lr, &stats, &refs, &dfs, None, k, &mut scratch, &mut hits)
            .expect("search");
        totals.active_terms += c.active_terms;
        totals.skip_entries_inspected += c.skip_entries_inspected;
        totals.blocks_loaded += c.blocks_loaded;
        totals.blocks_skipped += c.blocks_skipped;
        totals.doc_ids_decoded += c.doc_ids_decoded;
        totals.tf_blocks_decoded += c.tf_blocks_decoded;
        totals.docs_scored_exact += c.docs_scored_exact;
        totals.init_ns += c.init_ns;
        totals.eval_ns += c.eval_ns;
        init_list.push(c.init_ns);
        eval_list.push(c.eval_ns);
        total_list.push(c.init_ns + c.eval_ns);
    }
    init_list.sort_unstable();
    eval_list.sort_unstable();
    total_list.sort_unstable();
    let nq = queries.len().max(1);
    println!("=== {name} (docs={n_docs}, queries={nq}, k={k}) ===");
    println!(
        "active_terms={} skip_entries={} blocks_loaded={} blocks_skipped={} doc_ids_decoded={} tf_blocks_decoded={} docs_scored={}",
        totals.active_terms,
        totals.skip_entries_inspected,
        totals.blocks_loaded,
        totals.blocks_skipped,
        totals.doc_ids_decoded,
        totals.tf_blocks_decoded,
        totals.docs_scored_exact,
    );
    println!(
        "init_p50={:.1}us eval_p50={:.1}us total_p50={:.1}us | total_init_ms={:.2} total_eval_ms={:.2} (init_share={:.1}%)",
        init_list[nq / 2] as f64 / 1000.0,
        eval_list[nq / 2] as f64 / 1000.0,
        total_list[nq / 2] as f64 / 1000.0,
        totals.init_ns as f64 / 1e6,
        totals.eval_ns as f64 / 1e6,
        100.0 * totals.init_ns as f64 / (totals.init_ns + totals.eval_ns).max(1) as f64,
    );
    let _ = HashMap::<String, u64>::new();
}

fn profile_synth_100k(k: usize) {
    let n_docs = 100_000u32;
    let mut sb = SegmentBuilder::new(64);
    let mut lb = LexicalBuilder::default();
    let mut vocab = Vec::with_capacity(500);
    for i in 0..500 {
        vocab.push(format!("tok{i}"));
    }
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_u64 = || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545_f491_4f6c_dd1d)
    };
    let mut toks = Vec::with_capacity(32);
    for doc_id in 0..n_docs {
        toks.clear();
        // Mix high-DF common tokens (tok0..tok4) and rarer tokens
        toks.push(vocab[(next_u64() % 5) as usize].clone());
        toks.push(vocab[(next_u64() % 20) as usize].clone());
        for _ in 0..14 {
            let idx = ((next_u64() % 480) + 20) as usize;
            toks.push(vocab[idx].clone());
        }
        lb.add_chunk_tokens(doc_id, &toks).expect("add");
        sb.add_chunk(ChunkInput {
            external_id: &doc_id.to_string(),
            title: None,
            text: "",
            vector: None,
            group_ids: &[],
            is_public: true,
            tombstoned: false,
            columns: &[],
            token_count: toks.len() as u32,
        })
        .expect("chunk");
    }
    lb.write_into_segment_builder(&mut sb).expect("write");
    let seg_bytes = sb.build_to_vec().expect("build");
    let seg = Segment::from_bytes(&seg_bytes).expect("seg");
    let lr = LexicalReader::from_segment(&seg).expect("lr");
    let stats = IndexLexicalStats {
        n_docs: u64::from(n_docs),
        total_tokens: lr.total_tokens,
        avgdl: lr.avgdl,
        k1: lr.k1,
        b: lr.b,
    };
    let mut scratch = LexicalScratch::new(64, k, n_docs as usize);
    let mut hits = Vec::with_capacity(k);
    let mut totals = Bm25ProfileCounters::default();
    let mut init_list = Vec::with_capacity(200);
    let mut eval_list = Vec::with_capacity(200);
    for qi in 0..200usize {
        let q = [
            vocab[qi % 5].as_str(),
            vocab[5 + (qi % 15)].as_str(),
            vocab[20 + (qi * 7) % 480].as_str(),
            vocab[20 + (qi * 13) % 480].as_str(),
        ];
        let dfs: Vec<u64> = q
            .iter()
            .map(|t| lr.lookup_term(t).map_or(0, |m| u64::from(m.df)))
            .collect();
        let c = search_bm25_profiled(&lr, &stats, &q, &dfs, None, k, &mut scratch, &mut hits)
            .expect("search");
        totals.active_terms += c.active_terms;
        totals.skip_entries_inspected += c.skip_entries_inspected;
        totals.blocks_loaded += c.blocks_loaded;
        totals.blocks_skipped += c.blocks_skipped;
        totals.doc_ids_decoded += c.doc_ids_decoded;
        totals.tf_blocks_decoded += c.tf_blocks_decoded;
        totals.docs_scored_exact += c.docs_scored_exact;
        totals.init_ns += c.init_ns;
        totals.eval_ns += c.eval_ns;
        init_list.push(c.init_ns);
        eval_list.push(c.eval_ns);
    }
    init_list.sort_unstable();
    eval_list.sort_unstable();
    println!("=== synth-100k (docs=100000, queries=200, k={k}) ===");
    println!(
        "active_terms={} skip_entries={} blocks_loaded={} blocks_skipped={} doc_ids_decoded={} tf_blocks_decoded={} docs_scored={}",
        totals.active_terms,
        totals.skip_entries_inspected,
        totals.blocks_loaded,
        totals.blocks_skipped,
        totals.doc_ids_decoded,
        totals.tf_blocks_decoded,
        totals.docs_scored_exact,
    );
    println!(
        "init_p50={:.1}us eval_p50={:.1}us | total_init_ms={:.2} total_eval_ms={:.2} (init_share={:.1}%)",
        init_list[100] as f64 / 1000.0,
        eval_list[100] as f64 / 1000.0,
        totals.init_ns as f64 / 1e6,
        totals.eval_ns as f64 / 1e6,
        100.0 * totals.init_ns as f64 / (totals.init_ns + totals.eval_ns).max(1) as f64,
    );
}

fn main() {
    let k: usize = env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(100);
    profile_dataset(
        "scifact",
        "bench/datasets/scifact/corpus.jsonl",
        "bench/datasets/scifact/queries.jsonl",
        k,
    );
    profile_dataset(
        "nfcorpus",
        "bench/datasets/nfcorpus/corpus.jsonl",
        "bench/datasets/nfcorpus/queries.jsonl",
        k,
    );
    profile_synth_100k(k);
}
