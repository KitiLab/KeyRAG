use std::env;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

use kr_models::SmallTransformerEncoder;

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut krm_path: Option<PathBuf> = None;
    let mut dump_vecs = false;
    let mut dump_tokens = false;
    let mut bench_iters = 0usize;
    let mut threads = 1usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--krm" => {
                i += 1;
                krm_path = args.get(i).map(PathBuf::from);
            }
            "--dump-f32" => dump_vecs = true,
            "--dump-tokens" => dump_tokens = true,
            "--bench-iters" => {
                i += 1;
                bench_iters = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(0);
            }
            "--threads" => {
                i += 1;
                threads = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(1).max(1);
            }
            _ => {}
        }
        i += 1;
    }

    let path = krm_path
        .expect("usage: encode_bench --krm <path> [--dump-f32] [--bench-iters N] [--threads T]");
    let enc = SmallTransformerEncoder::open(&path).expect("failed to open .krm v2");
    let stdin = io::stdin();
    let texts: Vec<String> = stdin.lock().lines().map_while(Result::ok).collect();

    if dump_tokens {
        let mut wp = kr_models::WordPieceScratch::new();
        let mut ids = Vec::with_capacity(enc.config().max_seq_length);
        let mut stdout = io::stdout().lock();
        for t in &texts {
            enc.tokenizer()
                .encode_with_cls_sep(t, enc.config().max_seq_length, &mut wp, &mut ids);
            let line: Vec<String> = ids.iter().map(|id| id.to_string()).collect();
            writeln!(stdout, "{}", line.join(" ")).expect("write failed");
        }
        stdout.flush().expect("flush failed");
        return;
    }

    if dump_vecs {
        let mut scratch = enc.new_scratch();
        let mut out = vec![0.0f32; enc.dim()];
        let mut stdout = io::stdout().lock();
        for t in &texts {
            enc.encode_f32(t, &mut scratch, &mut out)
                .expect("encode failed");
            for &v in &out {
                stdout.write_all(&v.to_le_bytes()).expect("write failed");
            }
        }
        stdout.flush().expect("flush failed");
        return;
    }

    if bench_iters > 0 && !texts.is_empty() {
        let mut lats_ns: Vec<u64> = Vec::with_capacity(texts.len() * bench_iters);
        if threads == 1 {
            let mut scratch = enc.new_scratch();
            let mut out = vec![0.0f32; enc.dim()];
            for t in texts.iter().take(5) {
                enc.encode_f32(t, &mut scratch, &mut out)
                    .expect("warmup failed");
            }
            for _ in 0..bench_iters {
                for t in &texts {
                    let t0 = Instant::now();
                    enc.encode_f32(t, &mut scratch, &mut out)
                        .expect("encode failed");
                    lats_ns.push(t0.elapsed().as_nanos() as u64);
                }
            }
        } else {
            let chunk_size = texts.len().div_ceil(threads);
            let mut per_thread: Vec<Vec<u64>> = vec![Vec::new(); threads];
            let wall_t0 = Instant::now();
            std::thread::scope(|s| {
                for (tid, out_lats) in per_thread.iter_mut().enumerate() {
                    let start = tid * chunk_size;
                    let end = (start + chunk_size).min(texts.len());
                    if start >= end {
                        continue;
                    }
                    let slice = &texts[start..end];
                    let enc_ref = &enc;
                    s.spawn(move || {
                        let mut scratch = enc_ref.new_scratch();
                        let mut out = vec![0.0f32; enc_ref.dim()];
                        for t in slice.iter().take(5) {
                            enc_ref
                                .encode_f32(t, &mut scratch, &mut out)
                                .expect("warmup failed");
                        }
                        for _ in 0..bench_iters {
                            for t in slice {
                                let t0 = Instant::now();
                                enc_ref
                                    .encode_f32(t, &mut scratch, &mut out)
                                    .expect("encode failed");
                                out_lats.push(t0.elapsed().as_nanos() as u64);
                            }
                        }
                    });
                }
            });
            let wall_ms = wall_t0.elapsed().as_secs_f64() * 1000.0;
            for v in per_thread {
                lats_ns.extend(v);
            }
            lats_ns.sort_unstable();
            let p50 = lats_ns[lats_ns.len() / 2] as f64 / 1e6;
            let p95 = lats_ns[(lats_ns.len() * 95) / 100] as f64 / 1e6;
            let p99 = lats_ns[(lats_ns.len() * 99) / 100] as f64 / 1e6;
            let qps = lats_ns.len() as f64 / (wall_ms / 1000.0);
            println!(
                "{{\"threads\":{threads},\"count\":{},\"p50_ms\":{p50:.3},\"p95_ms\":{p95:.3},\"p99_ms\":{p99:.3},\"qps\":{qps:.1}}}",
                lats_ns.len()
            );
            return;
        }
        lats_ns.sort_unstable();
        let p50 = lats_ns[lats_ns.len() / 2] as f64 / 1e6;
        let p95 = lats_ns[(lats_ns.len() * 95) / 100] as f64 / 1e6;
        let p99 = lats_ns[(lats_ns.len() * 99) / 100] as f64 / 1e6;
        println!(
            "{{\"threads\":1,\"count\":{},\"p50_ms\":{p50:.3},\"p95_ms\":{p95:.3},\"p99_ms\":{p99:.3}}}",
            lats_ns.len()
        );
    }
}
