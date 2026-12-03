use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;

use kr_format::{ChunkInput, Segment, SegmentBuilder};
use kr_index::bm25::{search_bm25, LexicalScratch};
use kr_index::lexical::{IndexLexicalStats, LexicalBuilder, LexicalReader};
use kr_models::analyzer::analyze_to_vec;

fn extract_json_str(line: &str, key: &str) -> Option<String> {
    // Simple zero-dep JSON string field extractor for BEIR corpus.jsonl / queries.jsonl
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

fn load_test_qids(qrels_path: &PathBuf) -> std::collections::HashSet<String> {
    let mut qids = std::collections::HashSet::new();
    let f = File::open(qrels_path).expect("open qrels/test.tsv");
    for (i, line) in BufReader::new(f).lines().enumerate() {
        let line = line.expect("read qrels");
        if i == 0 && line.starts_with("query-id") {
            continue;
        }
        if let Some(qid) = line.split('\t').next() {
            if !qid.is_empty() {
                qids.insert(qid.to_string());
            }
        }
    }
    qids
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("Usage: lexical_eval <dataset> <out.trec>");
        std::process::exit(2);
    }
    let ds = &args[1];
    let out_path = PathBuf::from(&args[2]);
    let ds_dir = PathBuf::from("bench/datasets").join(ds);
    let corpus_path = ds_dir.join("corpus.jsonl");
    let queries_path = ds_dir.join("queries.jsonl");
    let qrels_path = ds_dir.join("qrels.tsv");

    let mut sb = SegmentBuilder::new(64).fixed_time(1).fixed_id(1);
    let mut lb = LexicalBuilder::default();
    let mut doc_ids: Vec<String> = Vec::new();

    let cf = File::open(&corpus_path).expect("open corpus.jsonl");
    for (idx, line) in BufReader::new(cf).lines().enumerate() {
        let line = line.expect("read corpus line");
        let id = extract_json_str(&line, "_id").expect("corpus _id");
        let title = extract_json_str(&line, "title").unwrap_or_default();
        let text = extract_json_str(&line, "text").unwrap_or_default();
        let combined = format!("{title} {text}");
        let dl = lb.add_chunk_text(idx as u32, &combined).unwrap();
        sb.add_chunk(ChunkInput {
            external_id: &id,
            title: None,
            text: "",
            vector: None,
            group_ids: &[],
            is_public: false,
            tombstoned: false,
            columns: &[],
            token_count: dl,
        })
        .unwrap();
        doc_ids.push(id);
    }
    lb.write_into_segment_builder(&mut sb).unwrap();
    let seg_bytes = sb.build_to_vec().unwrap();
    let seg = Segment::from_bytes(&seg_bytes).unwrap();
    let lr = LexicalReader::from_segment(&seg).unwrap();
    let stats = IndexLexicalStats::from_readers(&[LexicalReader::from_segment(&seg).unwrap()]);

    let test_qids = load_test_qids(&qrels_path);
    let qf = File::open(&queries_path).expect("open queries.jsonl");
    let mut queries = Vec::new();
    for line in BufReader::new(qf).lines() {
        let line = line.expect("read query");
        let qid = extract_json_str(&line, "_id").expect("query _id");
        if test_qids.contains(&qid) {
            let text = extract_json_str(&line, "text").unwrap_or_default();
            queries.push((qid, text));
        }
    }

    let mut scratch = LexicalScratch::new(64, 100, doc_ids.len());
    let mut df_cache: HashMap<String, u64> = HashMap::new();
    let out_f = File::create(&out_path).expect("create run.trec");
    let mut out = BufWriter::new(out_f);

    for (qid, qtext) in &queries {
        let toks = analyze_to_vec(qtext);
        let refs: Vec<&str> = toks.iter().map(|s| s.as_str()).collect();
        let mut dfs = Vec::with_capacity(refs.len());
        for &t in &refs {
            let df = *df_cache
                .entry(t.to_string())
                .or_insert_with(|| lr.lookup_term(t).map_or(0, |m| u64::from(m.df)));
            dfs.push(df);
        }
        let hits = search_bm25(&lr, &stats, &refs, &dfs, None, 100, &mut scratch).unwrap();
        for (rank, h) in hits.iter().enumerate() {
            let ext_id = &doc_ids[h.doc_id as usize];
            writeln!(
                out,
                "{qid}\tQ0\t{ext_id}\t{}\t{:.6}\tkeyrag-bm25",
                rank + 1,
                h.score
            )
            .unwrap();
        }
    }
    out.flush().unwrap();
    eprintln!(
        "Wrote {} queries for {ds} -> {}",
        queries.len(),
        out_path.display()
    );
}
