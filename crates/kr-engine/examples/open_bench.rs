//! Measures how long it takes to open an index with a given number of chunks.
//!
//! Usage:
//!   cargo run --release -p kr-engine --example open_bench -- <dir> <chunks>
//!
//! The index is built once and reused on the next run, so the open time can
//! be measured repeatedly without paying for the build every time.

use std::path::PathBuf;
use std::time::Instant;

use kr_engine::lifecycle::{AddDoc, IndexHandle, LifecycleConfig};

const DIM: usize = 8;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(
        args.get(1)
            .cloned()
            .unwrap_or_else(|| "target/bench-open".to_string()),
    );
    let chunks: usize = args
        .get(2)
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(100_000);

    if !dir.join("CURRENT").exists() {
        let config = LifecycleConfig {
            dimension: DIM,
            open_mode: true,
            ..Default::default()
        };
        let index = IndexHandle::open_or_create(&dir, config).expect("create index");
        let started = Instant::now();
        for i in 0..chunks {
            let text = format!("document {i} about retrieval and indexing with keywords");
            let vector: Vec<f32> = (0..DIM).map(|d| ((i + d) % 97) as f32 / 97.0).collect();
            index
                .add(AddDoc {
                    external_id: format!("doc-{i}"),
                    title: None,
                    text,
                    vector: Some(vector),
                    group_ids: Vec::new(),
                    is_public: true,
                    columns: Vec::new(),
                })
                .expect("add document");
        }
        index.flush().expect("flush");
        eprintln!(
            "built {chunks} chunks in {:.1}s",
            started.elapsed().as_secs_f64()
        );
    }

    let config = LifecycleConfig {
        dimension: DIM,
        open_mode: true,
        ..Default::default()
    };
    let started = Instant::now();
    let index = IndexHandle::open_or_create(&dir, config).expect("open index");
    let open = started.elapsed();
    let stats = index.stats().expect("stats");
    drop(index);

    let started = Instant::now();
    let engine =
        kr_engine::lifecycle::IndexHandle::open_read_only(&dir, true).expect("open read only");
    let read_only = started.elapsed();
    drop(engine);

    let mut bytes = 0u64;
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries.flatten() {
            if let Ok(meta) = entry.metadata() {
                bytes = bytes.saturating_add(meta.len());
            }
        }
    }

    println!(
        "chunks={chunks} open_seconds={:.4} read_only_seconds={:.4} segments={} live={} bytes={bytes}",
        open.as_secs_f64(),
        read_only.as_secs_f64(),
        stats.num_segments,
        stats.num_live
    );
}
