use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 4 {
        eprintln!("Usage: static_eval <model.krm> <dataset> <out.trec>");
        std::process::exit(2);
    }
    let emb = StaticEmbedder::open(Path::new(&args[1])).unwrap();
    let ds = &args[2];
    let out_path = PathBuf::from(&args[3]);
    let ds_dir = Path::new("bench/datasets").join(ds);

    let dim = emb.dim();
    let padded_dim = dim.div_ceil(64) * 64;
    let mut scratch = StaticEmbedScratch::new(dim);

    let mut doc_ids = Vec::new();
    let mut doc_rows = Vec::new();
    let mut doc_scales = Vec::new();
    let mut fbuf = vec![0.0f32; dim];
    let mut ibuf = vec![0i8; padded_dim];

    let cf = File::open(ds_dir.join("corpus.jsonl")).unwrap();
    for line in BufReader::new(cf).lines() {
        let line = line.unwrap();
        let id = extract_json_str(&line, "_id").unwrap();
        let title = extract_json_str(&line, "title").unwrap_or_default();
        let text = extract_json_str(&line, "text").unwrap_or_default();
        let combined = format!("{title} {text}");
        let sc = emb
            .embed_i8(&combined, &mut scratch, &mut fbuf, &mut ibuf)
            .unwrap();
        doc_ids.push(id);
        doc_scales.push(sc);
        doc_rows.extend_from_slice(&ibuf);
    }

    let test_qids = load_test_qids(&ds_dir.join("qrels.tsv"));
    let mut queries = Vec::new();
    let qf = File::open(ds_dir.join("queries.jsonl")).unwrap();
    for line in BufReader::new(qf).lines() {
        let line = line.unwrap();
        let qid = extract_json_str(&line, "_id").unwrap();
        if test_qids.contains(&qid) {
            let text = extract_json_str(&line, "text").unwrap_or_default();
            queries.push((qid, text));
        }
    }

    // Measure median query embedding time over 1,000 queries (cycling over queries)
    let mut embed_ns = Vec::with_capacity(1000);
    for i in 0..1000 {
        let qt = &queries[i % queries.len()].1;
        let t0 = Instant::now();
        let _ = emb
            .embed_i8(qt, &mut scratch, &mut fbuf, &mut ibuf)
            .unwrap();
        embed_ns.push(t0.elapsed().as_nanos() as u64);
    }
    embed_ns.sort_unstable();
    let median_us = (embed_ns[499] as f64) / 1000.0;

    let mut out_ids = vec![0u32; 100];
    let mut out_scores = vec![0.0f32; 100];
    let mut out = BufWriter::new(File::create(&out_path).unwrap());

    for (qid, qtext) in &queries {
        let qsc = emb
            .embed_i8(qtext, &mut scratch, &mut fbuf, &mut ibuf)
            .unwrap();
        let cnt = kr_kernels::i8_score_topk(
            &ibuf,
            qsc,
            &doc_rows,
            &doc_scales,
            doc_ids.len(),
            padded_dim,
            None,
            100,
            &mut out_ids,
            &mut out_scores,
        )
        .unwrap();
        for r in 0..cnt {
            writeln!(
                out,
                "{qid}\tQ0\t{}\t{}\t{:.6}\tkeyrag-static",
                doc_ids[out_ids[r] as usize],
                r + 1,
                out_scores[r]
            )
            .unwrap();
        }
    }
    out.flush().unwrap();
    println!(
        "{ds}: median_query_embed_us={median_us:.2} us (n_queries={})",
        queries.len()
    );
}
