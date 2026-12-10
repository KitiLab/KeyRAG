use std::fs::File;
use std::io::{BufRead, BufReader};
use std::time::Instant;

use kr_format::{ChunkInput, Segment, SegmentBuilder};
use kr_index::bm25::{search_bm25_profiled, Bm25ProfileCounters, LexicalScratch};
use kr_index::lexical::{
    IndexLexicalStats, LexicalBuilder, LexicalReader, SEC_DICT, SEC_POSTINGS, SEC_TERM_META,
};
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
    fn range(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next() as usize) % n
        }
    }
}

#[inline]
fn quantize_up_u16(val: f32, max_bound: f32) -> (u16, f32) {
    if val <= 0.0 || max_bound <= 0.0 {
        return (0, 0.0);
    }
    let scale = max_bound / 65535.0;
    let mut q = (val / scale).ceil().clamp(0.0, 65535.0) as u32;
    while q < 65535 && (q as f32) * scale < val {
        q += 1;
    }
    let deq = if q >= 65535 {
        max_bound.max(val)
    } else {
        (q as f32) * scale
    };
    (q as u16, deq)
}

#[inline]
fn quantize_up_u8(val: f32, max_bound: f32) -> (u8, f32) {
    if val <= 0.0 || max_bound <= 0.0 {
        return (0, 0.0);
    }
    let scale = max_bound / 255.0;
    let mut q = (val / scale).ceil().clamp(0.0, 255.0) as u32;
    while q < 255 && (q as f32) * scale < val {
        q += 1;
    }
    let deq = if q >= 255 {
        max_bound.max(val)
    } else {
        (q as f32) * scale
    };
    (q as u8, deq)
}

fn pct(sorted: &[u64], num: usize, den: usize) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[((sorted.len() - 1) * num) / den] as f64 / 1_000.0
}

fn run_corpus(name: &str, docs: &[Vec<String>], queries: &[Vec<String>]) {
    let mut sb = SegmentBuilder::new(64);
    let mut lb = LexicalBuilder::default();
    for (i, toks) in docs.iter().enumerate() {
        lb.add_chunk_tokens(i as u32, toks).unwrap();
        sb.add_chunk(ChunkInput {
            external_id: &i.to_string(),
            title: None,
            text: "",
            vector: None,
            group_ids: &[],
            is_public: true,
            tombstoned: false,
            columns: &[],
            token_count: toks.len() as u32,
        })
        .unwrap();
    }
    lb.write_into_segment_builder(&mut sb).unwrap();
    let seg_bytes = sb.build_to_vec().unwrap();
    let seg = Segment::from_bytes(&seg_bytes).unwrap();
    let lr = LexicalReader::from_segment(&seg).unwrap();
    let stats = IndexLexicalStats {
        n_docs: docs.len() as u64,
        total_tokens: lr.total_tokens,
        avgdl: lr.avgdl,
        k1: lr.k1,
        b: lr.b,
    };

    let dict_bytes = seg
        .raw_section(SEC_DICT)
        .map(|s| s.bytes.len())
        .unwrap_or(0);
    let meta_bytes = seg
        .raw_section(SEC_TERM_META)
        .map(|s| s.bytes.len())
        .unwrap_or(0);
    let post_bytes = seg
        .raw_section(SEC_POSTINGS)
        .map(|s| s.bytes.len())
        .unwrap_or(0);

    let max_bound = stats.k1 + 1.0;
    let mut total_skip_entries = 0u64;
    let mut max_err_u16 = 0.0f32;
    let mut max_err_u8 = 0.0f32;
    let mut violations = 0u64;

    // Verify conservative upward rounding across every skip entry in every term
    for tid in 0..lr.term_count() {
        let meta = lr.term_meta(tid).unwrap();
        total_skip_entries += u64::from(meta.skip_count);
        for b in 0..meta.skip_count {
            let e = lr.term_skip_entry(meta, b).unwrap();
            let (_, d16) = quantize_up_u16(e.block_max_tf_norm, max_bound);
            let (_, d8) = quantize_up_u8(e.block_max_tf_norm, max_bound);
            if d16 < e.block_max_tf_norm || d8 < e.block_max_tf_norm {
                violations += 1;
            }
            max_err_u16 = max_err_u16.max(d16 - e.block_max_tf_norm);
            max_err_u8 = max_err_u8.max(d8 - e.block_max_tf_norm);
        }
    }

    let skip_f32_bytes = total_skip_entries * 12;
    let skip_u16_bytes = total_skip_entries * 10;
    let skip_u8_bytes = total_skip_entries * 9;
    let lex_total = dict_bytes + meta_bytes + post_bytes;

    println!(
        "=== {name} (docs={}, terms={}, skip_entries={total_skip_entries}) ===",
        docs.len(),
        lr.term_count()
    );
    println!(
        "  bytes: seg_total={} lex_total={lex_total} (dict={dict_bytes}, meta={meta_bytes}, postings={post_bytes})",
        seg_bytes.len()
    );
    println!(
        "  skip_table: f32={skip_f32_bytes}B ({:.2}% of postings, {:.2}% of seg) | u16={skip_u16_bytes}B (saves {}B, {:.2}% of seg) | u8={skip_u8_bytes}B (saves {}B, {:.2}% of seg)",
        100.0 * skip_f32_bytes as f64 / post_bytes.max(1) as f64,
        100.0 * skip_f32_bytes as f64 / seg_bytes.len().max(1) as f64,
        skip_f32_bytes - skip_u16_bytes,
        100.0 * (skip_f32_bytes - skip_u16_bytes) as f64 / seg_bytes.len().max(1) as f64,
        skip_f32_bytes - skip_u8_bytes,
        100.0 * (skip_f32_bytes - skip_u8_bytes) as f64 / seg_bytes.len().max(1) as f64,
    );
    println!(
        "  quant_bounds: violations={violations} max_upward_slack_u16={max_err_u16:.6} max_upward_slack_u8={max_err_u8:.6}"
    );

    // Microbenchmark: 12B f32 vs 10B u16+dequant vs 9B u8+dequant skip-entry scan
    let mut buf_f32 = Vec::with_capacity(total_skip_entries as usize * 12);
    let mut buf_u16 = Vec::with_capacity(total_skip_entries as usize * 10);
    let mut buf_u8 = Vec::with_capacity(total_skip_entries as usize * 9);
    for tid in 0..lr.term_count() {
        let meta = lr.term_meta(tid).unwrap();
        for b in 0..meta.skip_count {
            let e = lr.term_skip_entry(meta, b).unwrap();
            buf_f32.extend_from_slice(&e.last_doc_id.to_le_bytes());
            buf_f32.extend_from_slice(&e.block_offset.to_le_bytes());
            buf_f32.extend_from_slice(&e.block_max_tf_norm.to_le_bytes());

            let (q16, _) = quantize_up_u16(e.block_max_tf_norm, max_bound);
            buf_u16.extend_from_slice(&e.last_doc_id.to_le_bytes());
            buf_u16.extend_from_slice(&e.block_offset.to_le_bytes());
            buf_u16.extend_from_slice(&q16.to_le_bytes());

            let (q8, _) = quantize_up_u8(e.block_max_tf_norm, max_bound);
            buf_u8.extend_from_slice(&e.last_doc_id.to_le_bytes());
            buf_u8.extend_from_slice(&e.block_offset.to_le_bytes());
            buf_u8.push(q8);
        }
    }
    let scale16 = max_bound / 65535.0;
    let scale8 = max_bound / 255.0;
    let scan_reps = 200usize;
    let mut sink = 0.0f32;
    let t_f32 = Instant::now();
    for _ in 0..scan_reps {
        let mut s = 0.0f32;
        for c in buf_f32.as_chunks::<12>().0 {
            let v = f32::from_le_bytes([c[8], c[9], c[10], c[11]]);
            if v > s {
                s = v;
            }
        }
        sink += s;
    }
    let ns_f32 = t_f32.elapsed().as_nanos() as f64 / scan_reps as f64;
    let t_u16 = Instant::now();
    for _ in 0..scan_reps {
        let mut s = 0.0f32;
        for c in buf_u16.as_chunks::<10>().0 {
            let q = u16::from_le_bytes([c[8], c[9]]);
            let v = (q as f32) * scale16;
            if v > s {
                s = v;
            }
        }
        sink += s;
    }
    let ns_u16 = t_u16.elapsed().as_nanos() as f64 / scan_reps as f64;
    let t_u8 = Instant::now();
    for _ in 0..scan_reps {
        let mut s = 0.0f32;
        for c in buf_u8.as_chunks::<9>().0 {
            let v = (c[8] as f32) * scale8;
            if v > s {
                s = v;
            }
        }
        sink += s;
    }
    let ns_u8 = t_u8.elapsed().as_nanos() as f64 / scan_reps as f64;
    std::hint::black_box(sink);
    println!(
        "  skip_scan ({total_skip_entries} entries): f32={:.2}us | u16={:.2}us | u8={:.2}us",
        ns_f32 / 1000.0,
        ns_u16 / 1000.0,
        ns_u8 / 1000.0
    );

    for &k in &[10usize, 100] {
        let mut scratch = LexicalScratch::new(64, k, docs.len());
        let mut hits = Vec::with_capacity(k);
        let mut prof = Bm25ProfileCounters::default();
        let mut lat_ns = Vec::with_capacity(queries.len() * 10);
        for pass in 0..11 {
            for q in queries {
                let refs: Vec<&str> = q.iter().map(String::as_str).collect();
                let dfs: Vec<u64> = refs
                    .iter()
                    .map(|t| lr.lookup_term(t).map(|m| u64::from(m.df)).unwrap_or(0))
                    .collect();
                let t0 = Instant::now();
                if pass == 1 {
                    let c = search_bm25_profiled(
                        &lr,
                        &stats,
                        &refs,
                        &dfs,
                        None,
                        k,
                        &mut scratch,
                        &mut hits,
                    )
                    .unwrap();
                    prof.skip_entries_inspected += c.skip_entries_inspected;
                    prof.blocks_loaded += c.blocks_loaded;
                    prof.blocks_skipped += c.blocks_skipped;
                    prof.doc_ids_decoded += c.doc_ids_decoded;
                    prof.docs_scored_exact += c.docs_scored_exact;
                } else {
                    kr_index::bm25::search_bm25_into(
                        &lr,
                        &stats,
                        &refs,
                        &dfs,
                        None,
                        k,
                        &mut scratch,
                        &mut hits,
                    )
                    .unwrap();
                }
                let dt = t0.elapsed().as_nanos().max(1) as u64;
                if pass >= 1 {
                    lat_ns.push(dt);
                }
            }
        }
        lat_ns.sort_unstable();
        println!(
            "  bm25 k={k:3}: p50={:6.2}us p95={:6.2}us p99={:6.2}us | skip_reads={} loaded={} skipped={} skip_rate={:.3}% doc_ids={} scored={}",
            pct(&lat_ns, 50, 100),
            pct(&lat_ns, 95, 100),
            pct(&lat_ns, 99, 100),
            prof.skip_entries_inspected,
            prof.blocks_loaded,
            prof.blocks_skipped,
            100.0 * prof.blocks_skipped as f64 / (prof.blocks_loaded + prof.blocks_skipped).max(1) as f64,
            prof.doc_ids_decoded,
            prof.docs_scored_exact,
        );
    }
}

fn load_corpus_tokens(
    corpus_path: &str,
    queries_path: &str,
) -> (Vec<Vec<String>>, Vec<Vec<String>>) {
    let mut docs = Vec::new();
    for line in BufReader::new(File::open(corpus_path).unwrap())
        .lines()
        .map_while(Result::ok)
    {
        let title = extract_json_str(&line, "title").unwrap_or_default();
        let text = extract_json_str(&line, "text").unwrap_or_default();
        let mut full = String::with_capacity(title.len() + text.len() + 1);
        full.push_str(&title);
        if !title.is_empty() && !text.is_empty() {
            full.push(' ');
        }
        full.push_str(&text);
        docs.push(analyze_to_vec(&full));
    }
    let mut queries = Vec::new();
    for line in BufReader::new(File::open(queries_path).unwrap())
        .lines()
        .map_while(Result::ok)
    {
        if let Some(t) = extract_json_str(&line, "text") {
            queries.push(analyze_to_vec(&t));
        }
    }
    (docs, queries)
}

fn main() {
    let (sc_docs, sc_qs) = load_corpus_tokens(
        "bench/datasets/scifact/corpus.jsonl",
        "bench/datasets/scifact/queries.jsonl",
    );
    run_corpus("scifact", &sc_docs, &sc_qs);

    let (nf_docs, nf_qs) = load_corpus_tokens(
        "bench/datasets/nfcorpus/corpus.jsonl",
        "bench/datasets/nfcorpus/queries.jsonl",
    );
    run_corpus("nfcorpus", &nf_docs, &nf_qs);

    let mut rng = Xr64(0x1234_5678_9ABC_DEF0);
    let mut s_docs = Vec::with_capacity(100_000);
    for _ in 0..100_000 {
        let ntok = 35 + rng.range(50);
        let mut toks = Vec::with_capacity(ntok);
        for _ in 0..ntok {
            let tid = if rng.range(2) == 0 {
                rng.range(20)
            } else {
                20 + rng.range(1980)
            };
            toks.push(format!("t{tid}"));
        }
        s_docs.push(toks);
    }
    let mut s_qs = Vec::with_capacity(200);
    for _ in 0..200 {
        let ntok = 3 + rng.range(4);
        let mut toks = Vec::with_capacity(ntok);
        for t in 0..ntok {
            let tid = if t == 0 {
                rng.range(10)
            } else {
                rng.range(500)
            };
            toks.push(format!("t{tid}"));
        }
        s_qs.push(toks);
    }
    run_corpus("synth-100k", &s_docs, &s_qs);
}
