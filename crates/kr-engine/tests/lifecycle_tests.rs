#![cfg(not(miri))]

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use kr_engine::lifecycle::{
    verify_dir, AddDoc, FsyncPolicy, IndexHandle, LifecycleConfig, OwnedColumnValue,
};
use kr_engine::{QueryHit, QueryScratch, QuerySpec, SearchMode};

fn temp_dir(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("kr-lc-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

fn make_doc(id: &str, text: &str, dim: usize, val: f32) -> AddDoc {
    let mut v = vec![0.0f32; dim];
    if !v.is_empty() {
        v[0] = val;
    }
    AddDoc {
        external_id: id.to_string(),
        title: Some(format!("title {id}")),
        text: text.to_string(),
        vector: Some(v),
        group_ids: Vec::new(),
        is_public: true,
        columns: vec![("tag".to_string(), OwnedColumnValue::Categorical("a".into()))],
    }
}

fn query_ids_mode(h: &IndexHandle, q: &str, dim: usize, mode: SearchMode) -> Vec<String> {
    let snap = h.snapshot_arc();
    let mut scratch = QueryScratch::for_engine(&snap);
    let mut out = vec![QueryHit::with_capacity(64); 100];
    let qvec = vec![1.0f32; dim];
    let spec = QuerySpec {
        text: q,
        query_vector: Some(&qvec),
        principal: None,
        k: 100,
        mode,
        ..Default::default()
    };
    let n = snap.query(&spec, &mut scratch, &mut out).unwrap();
    out[..n].iter().map(|hit| hit.external_id.clone()).collect()
}

fn query_ids(h: &IndexHandle, q: &str, dim: usize) -> Vec<String> {
    query_ids_mode(h, q, dim, SearchMode::Hybrid)
}

fn query_ids_principal(h: &IndexHandle, q: &str, principal: &[u64]) -> Vec<String> {
    let snap = h.snapshot_arc();
    let mut scratch = QueryScratch::for_engine(&snap);
    let mut out = vec![QueryHit::with_capacity(64); 100];
    let spec = QuerySpec {
        text: q,
        query_vector: None,
        principal: Some(principal),
        k: 100,
        mode: SearchMode::Lexical,
        ..Default::default()
    };
    let n = snap.query(&spec, &mut scratch, &mut out).unwrap();
    let mut ids: Vec<String> = out[..n].iter().map(|hit| hit.external_id.clone()).collect();
    ids.sort();
    ids
}

fn group_doc(id: &str, text: &str, groups: &[u64]) -> AddDoc {
    AddDoc {
        external_id: id.to_string(),
        title: None,
        text: text.to_string(),
        vector: None,
        group_ids: groups.to_vec(),
        is_public: groups.is_empty(),
        columns: Vec::new(),
    }
}

#[test]
fn groups_survive_wal_flush_merge_reopen_replace_and_delete() {
    let dir = temp_dir("groups");
    let cfg = LifecycleConfig {
        dimension: 8,
        restricted: true,
        open_mode: false,
        auto_merge: false,
        ..Default::default()
    };
    let h = IndexHandle::open_or_create(&dir, cfg.clone()).unwrap();

    // WAL only (not flushed): the ADD record must carry the groups.
    h.add(group_doc("a1", "alpha apple", &[1])).unwrap();
    h.add(group_doc("a2", "alpha banana", &[1])).unwrap();
    h.add(group_doc("b1", "alpha cherry", &[2])).unwrap();
    h.add(group_doc("p1", "alpha public", &[])).unwrap();
    h.refresh().unwrap();
    assert_eq!(
        query_ids_principal(&h, "alpha", &[1]),
        vec!["a1", "a2", "p1"]
    );
    assert_eq!(query_ids_principal(&h, "alpha", &[2]), vec!["b1", "p1"]);
    assert_eq!(query_ids_principal(&h, "alpha", &[]), vec!["p1"]);
    assert_eq!(
        query_ids_principal(&h, "alpha", &[1, 2]),
        vec!["a1", "a2", "b1", "p1"]
    );

    h.flush().unwrap();
    assert_eq!(
        query_ids_principal(&h, "alpha", &[1]),
        vec!["a1", "a2", "p1"]
    );

    // Replace a1 into group 2 and delete a2: the new groups win.
    h.add(group_doc("a1", "alpha apple", &[2])).unwrap();
    h.delete("a2").unwrap();
    h.flush().unwrap();
    assert_eq!(query_ids_principal(&h, "alpha", &[1]), vec!["p1"]);
    assert_eq!(
        query_ids_principal(&h, "alpha", &[2]),
        vec!["a1", "b1", "p1"]
    );
    drop(h);

    let h = IndexHandle::open_or_create(&dir, cfg.clone()).unwrap();
    assert_eq!(query_ids_principal(&h, "alpha", &[1]), vec!["p1"]);
    assert_eq!(
        query_ids_principal(&h, "alpha", &[2]),
        vec!["a1", "b1", "p1"]
    );

    // Force a tiered merge: add 8 flushable segments of grouped documents.
    for seg in 0..8 {
        for doc in 0..2 {
            let id = format!("m{seg}-{doc}");
            let groups = if doc == 0 { &[1u64][..] } else { &[2u64][..] };
            h.add(group_doc(&id, &format!("alpha {id}"), groups))
                .unwrap();
        }
        h.flush().unwrap();
    }
    assert!(h.merge_now().unwrap(), "merge tier must trigger");
    // After merge every surviving document keeps its own groups.
    for seg in 0..8 {
        let one = query_ids_principal(&h, &format!("m{seg}-0 "), &[1]);
        assert!(one.contains(&format!("m{seg}-0")));
        let two = query_ids_principal(&h, &format!("m{seg}-1 "), &[2]);
        assert!(two.contains(&format!("m{seg}-1")));
        assert!(!one.contains(&format!("m{seg}-1")));
        assert!(!two.contains(&format!("m{seg}-0")));
    }
    drop(h);
    assert!(verify_dir(&dir).is_ok());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn grouped_chunk_on_an_open_index_is_rejected() {
    let dir = temp_dir("open-groups");
    let h = IndexHandle::open_or_create(
        &dir,
        LifecycleConfig {
            dimension: 8,
            ..Default::default()
        },
    )
    .unwrap();
    let err = h
        .add(group_doc("g1", "alpha", &[1]))
        .expect_err("grouped chunk on an open index must be rejected");
    assert!(
        err.to_string().contains("open index"),
        "unexpected error: {err}"
    );
    drop(h);
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(not(miri))]
#[test]
fn test_single_writer_lock_rejects_second_writer() {
    let dir = temp_dir("lock");
    let cfg = LifecycleConfig {
        dimension: 8,
        ..Default::default()
    };
    let h1 = IndexHandle::open_or_create(&dir, cfg.clone()).unwrap();
    assert!(
        IndexHandle::open_or_create(&dir, cfg.clone()).is_err(),
        "second concurrent writer must fail LOCK acquisition"
    );
    drop(h1);
    let _h2 = IndexHandle::open_or_create(&dir, cfg).unwrap();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_manifest_and_tombstone_corruption_rejected() {
    let dir = temp_dir("corrupt");
    let cfg = LifecycleConfig {
        dimension: 8,
        ..Default::default()
    };
    {
        let h = IndexHandle::open_or_create(&dir, cfg.clone()).unwrap();
        h.add(make_doc("d1", "alpha beta", 8, 1.0)).unwrap();
        h.flush().unwrap();
    }
    assert!(verify_dir(&dir).is_ok());

    // Corrupt tombstone CRC
    let tomb_path = dir.join("tomb-1.krt");
    let tomb_orig = fs::read(&tomb_path).unwrap();
    let mut tomb_bad = tomb_orig.clone();
    *tomb_bad.last_mut().unwrap() ^= 0xFF;
    fs::write(&tomb_path, &tomb_bad).unwrap();
    assert!(verify_dir(&dir).is_err());
    assert!(IndexHandle::open_or_create(&dir, cfg.clone()).is_err());
    fs::write(&tomb_path, &tomb_orig).unwrap();

    // Corrupt manifest CRC
    let man_path = dir.join("manifest-1.txt");
    let man_orig = fs::read(&man_path).unwrap();
    let mut man_bad = man_orig.clone();
    man_bad[0] ^= 0x01;
    fs::write(&man_path, &man_bad).unwrap();
    assert!(verify_dir(&dir).is_err());
    assert!(IndexHandle::open_or_create(&dir, cfg).is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_refresh_flush_replace_delete_and_tombstones() {
    let dir = temp_dir("basic");
    let cfg = LifecycleConfig {
        dimension: 8,
        auto_merge: false,
        ..Default::default()
    };
    let h = IndexHandle::open_or_create(&dir, cfg.clone()).unwrap();
    h.add(make_doc("d1", "quantum apples", 8, 1.0)).unwrap();
    h.add(make_doc("d2", "quantum bananas", 8, 0.5)).unwrap();
    // Searchable after refresh() before flush()
    h.refresh().unwrap();
    let ids = query_ids(&h, "quantum", 8);
    assert_eq!(ids.len(), 2);
    assert_eq!(h.stats().unwrap().num_segments, 0);

    // flush() writes disk segment
    h.flush().unwrap();
    assert_eq!(h.stats().unwrap().num_segments, 1);

    // Replace d1 & delete d2
    h.add(make_doc("d1", "quantum cherries", 8, 1.0)).unwrap();
    h.delete("d2").unwrap();
    h.flush().unwrap();

    let ids_after = query_ids(&h, "cherries", 8);
    assert_eq!(ids_after, vec!["d1".to_string()]);
    assert!(query_ids_mode(&h, "apples", 8, SearchMode::Lexical).is_empty());
    assert!(query_ids_mode(&h, "bananas", 8, SearchMode::Lexical).is_empty());
    assert_eq!(h.stats().unwrap().num_live, 1);
    drop(h);

    let rep = verify_dir(&dir).unwrap();
    assert_eq!(rep.live_docs, 1);
    let h_reopen = IndexHandle::open_or_create(&dir, cfg).unwrap();
    assert_eq!(query_ids(&h_reopen, "cherries", 8), vec!["d1".to_string()]);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_torn_wal_recovery_every_byte_offset() {
    let dir = temp_dir("torn-wal");
    let cfg = LifecycleConfig {
        dimension: 8,
        auto_merge: false,
        ..Default::default()
    };
    {
        let h = IndexHandle::open_or_create(&dir, cfg.clone()).unwrap();
        h.add(make_doc("base", "committed base", 8, 1.0)).unwrap();
        h.flush().unwrap();
    }

    // Write 2 records into WAL (gen=1) without flushing
    {
        let h = IndexHandle::open_or_create(&dir, cfg.clone()).unwrap();
        h.add(make_doc("w1", "first wal record", 8, 1.0)).unwrap();
        h.add(make_doc("w2", "second wal record", 8, 1.0)).unwrap();
    }
    let wal_path = dir.join("wal-1.log");
    let full_wal = fs::read(&wal_path).unwrap();
    // Length of first record = 8 + payload_len_0
    let rec0_len = 8 + u32::from_le_bytes(full_wal[..4].try_into().unwrap()) as usize;
    assert!(full_wal.len() > rec0_len);

    let offsets: Vec<usize> = if cfg!(miri) {
        vec![rec0_len, rec0_len + 1, rec0_len + 8, full_wal.len() - 1]
    } else {
        (rec0_len..=full_wal.len()).collect()
    };

    for trunc in offsets {
        let sub_dir = temp_dir(&format!("torn-wal-{trunc}"));
        for ent in fs::read_dir(&dir).unwrap() {
            let ent = ent.unwrap();
            let name = ent.file_name();
            if name.to_string_lossy() != "LOCK" {
                fs::copy(ent.path(), sub_dir.join(name)).unwrap();
            }
        }
        fs::write(sub_dir.join("wal-1.log"), &full_wal[..trunc]).unwrap();
        let h = IndexHandle::open_or_create(&sub_dir, cfg.clone()).unwrap();
        let all = query_ids(&h, "committed first second", 8);
        assert!(all.contains(&"base".to_string()));
        assert!(all.contains(&"w1".to_string()));
        if trunc < full_wal.len() {
            assert!(
                !all.contains(&"w2".to_string()),
                "partial rec leaked at {trunc}"
            );
        } else {
            assert!(all.contains(&"w2".to_string()));
        }
        drop(h);
        let _ = fs::remove_dir_all(&sub_dir);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_tiered_merge_8_segments() {
    let dir = temp_dir("merge");
    let cfg = LifecycleConfig {
        dimension: 8,
        auto_merge: false,
        ..Default::default()
    };
    let h = IndexHandle::open_or_create(&dir, cfg.clone()).unwrap();
    let n_segs = 8usize;
    for s in 0..n_segs {
        for d in 0..4 {
            let id = format!("doc-{s}-{d}");
            h.add(make_doc(&id, &format!("commonword term{s}"), 8, 1.0))
                .unwrap();
        }
        h.flush().unwrap();
    }
    // Delete half the docs before merge
    for s in 0..n_segs {
        h.delete(&format!("doc-{s}-0")).unwrap();
        h.delete(&format!("doc-{s}-1")).unwrap();
    }
    h.flush().unwrap();
    assert_eq!(h.stats().unwrap().num_segments, 8);
    let before: HashSet<String> = query_ids(&h, "commonword", 8).into_iter().collect();
    assert_eq!(before.len(), 16);

    assert!(h.merge_now().unwrap());
    assert_eq!(h.stats().unwrap().num_segments, 1);
    let after: HashSet<String> = query_ids(&h, "commonword", 8).into_iter().collect();
    assert_eq!(before, after);
    assert_eq!(h.stats().unwrap().num_chunks, 16);
    drop(h);

    let rep = verify_dir(&dir).unwrap();
    assert_eq!(rep.live_docs, 16);
    assert_eq!(rep.total_chunks, 16);
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(not(miri))]
#[test]
fn test_fault_injection_child_entry() {
    let Ok(dir_str) = std::env::var("KR_FAULT_DIR") else {
        return;
    };
    let dir = Path::new(&dir_str);
    let cfg = LifecycleConfig {
        dimension: 8,
        fsync_policy: FsyncPolicy::PerRecord,
        auto_merge: false,
        ..Default::default()
    };
    let h = IndexHandle::open_or_create(dir, cfg).unwrap();
    h.add(make_doc("d1", "fault replace one", 8, 1.0)).unwrap();
    h.delete("d2").unwrap();
    h.add(make_doc("d4", "fault four", 8, 1.0)).unwrap();
    // Triggers KR_FAULT_AT inside flush()
    h.flush().unwrap();
}

/// Child entry for the kill -9 test: writes grouped documents to the WAL
/// (fsynced per record), signals readiness, then waits to be killed.
#[cfg(not(miri))]
#[test]
fn test_kill9_child_entry() {
    let Ok(dir_str) = std::env::var("KR_KILL_DIR") else {
        return;
    };
    let dir = Path::new(&dir_str);
    let cfg = LifecycleConfig {
        dimension: 8,
        restricted: true,
        open_mode: false,
        fsync_policy: FsyncPolicy::PerRecord,
        auto_merge: false,
        ..Default::default()
    };
    let h = IndexHandle::open_or_create(dir, cfg).unwrap();
    h.add(group_doc("a1", "alpha apple", &[1])).unwrap();
    h.add(group_doc("a2", "alpha banana", &[1])).unwrap();
    h.add(group_doc("b1", "alpha cherry", &[2])).unwrap();
    fs::write(dir.join("READY"), b"1").unwrap();
    std::thread::sleep(Duration::from_secs(60));
}

/// A SIGKILL between WAL writes and the next flush loses nothing that was
/// acknowledged: the ADD records replay with their groups intact.
#[cfg(not(miri))]
#[test]
fn test_kill9_preserves_groups_in_wal_replay() {
    let dir = temp_dir("kill9");
    let exe = std::env::current_exe().unwrap();
    let mut child = std::process::Command::new(&exe)
        .args(["--exact", "test_kill9_child_entry", "--nocapture"])
        .env("KR_KILL_DIR", &dir)
        .spawn()
        .unwrap();

    let ready = dir.join("READY");
    let start = Instant::now();
    while !ready.exists() {
        assert!(
            start.elapsed() < Duration::from_secs(20),
            "child did not signal readiness"
        );
        std::thread::sleep(Duration::from_millis(10));
    }

    let status = std::process::Command::new("kill")
        .args(["-9", &child.id().to_string()])
        .status()
        .unwrap();
    assert!(status.success(), "kill -9 must succeed");
    let _ = child.wait();

    let cfg = LifecycleConfig {
        dimension: 8,
        restricted: true,
        open_mode: false,
        auto_merge: false,
        ..Default::default()
    };
    let h = IndexHandle::open_or_create(&dir, cfg).unwrap();
    assert_eq!(query_ids_principal(&h, "alpha", &[1]), vec!["a1", "a2"]);
    assert_eq!(query_ids_principal(&h, "alpha", &[2]), vec!["b1"]);
    assert!(query_ids_principal(&h, "alpha", &[]).is_empty());
    // The WAL-replayed records were never flushed into a segment.
    assert_eq!(h.stats().unwrap().num_segments, 0);
    drop(h);
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(not(miri))]
#[test]
fn test_fault_injection_steps_1_to_14() {
    let exe = std::env::current_exe().unwrap();
    let cfg = LifecycleConfig {
        dimension: 8,
        fsync_policy: FsyncPolicy::PerRecord,
        auto_merge: false,
        ..Default::default()
    };

    for step in 1u8..=14 {
        let dir = temp_dir(&format!("fault-{step}"));
        let mut model: BTreeMap<String, String> = BTreeMap::new();
        {
            let h = IndexHandle::open_or_create(&dir, cfg.clone()).unwrap();
            h.add(make_doc("d1", "initial one", 8, 1.0)).unwrap();
            h.add(make_doc("d2", "initial two", 8, 1.0)).unwrap();
            h.add(make_doc("d3", "initial three", 8, 1.0)).unwrap();
            h.flush().unwrap();
        }
        model.insert("d1".into(), "fault replace one".into());
        model.insert("d3".into(), "initial three".into());
        model.insert("d4".into(), "fault four".into());

        let status = std::process::Command::new(&exe)
            .args(["--exact", "test_fault_injection_child_entry", "--nocapture"])
            .env("KR_FAULT_DIR", &dir)
            .env("KR_FAULT_AT", step.to_string())
            .status()
            .unwrap();
        assert!(!status.success(), "step {step} child did not abort");

        // Reopen recovers WAL / committed state cleanly and strips orphans
        let h = IndexHandle::open_or_create(&dir, cfg.clone()).unwrap();
        let got: HashSet<String> = query_ids(&h, "initial fault one three four", 8)
            .into_iter()
            .collect();
        let exp: HashSet<String> = model.keys().cloned().collect();
        assert_eq!(got, exp, "step {step} recovered doc set mismatch");
        assert!(!got.contains("d2"), "d2 must stay deleted");
        assert!(query_ids_mode(&h, "two", 8, SearchMode::Lexical).is_empty());
        drop(h);

        // No .tmp orphans left behind
        for ent in fs::read_dir(&dir).unwrap() {
            let name = ent.unwrap().file_name().to_string_lossy().into_owned();
            assert!(!name.ends_with(".tmp"), "step {step} left orphan {name}");
        }
        assert!(verify_dir(&dir).is_ok(), "step {step} verify_dir failed");
        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
fn test_concurrency_4_readers_1_writer() {
    let dir = temp_dir("conc");
    let cfg = LifecycleConfig {
        dimension: 8,
        auto_merge: true,
        ..Default::default()
    };
    let handle = Arc::new(IndexHandle::open_or_create(&dir, cfg).unwrap());
    for i in 0..8 {
        handle
            .add(make_doc(&format!("seed-{i}"), "concurrent signal", 8, 1.0))
            .unwrap();
    }
    handle.flush().unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    let mut readers = Vec::new();
    let n_readers = if cfg!(miri) { 1 } else { 4 };
    for _ in 0..n_readers {
        let h = Arc::clone(&handle);
        let st = Arc::clone(&stop);
        readers.push(std::thread::spawn(move || {
            let snap0 = h.snapshot_arc();
            let mut cap_segs = snap0.num_segments();
            let mut scratch = QueryScratch::for_engine(&snap0);
            let mut out = vec![QueryHit::with_capacity(64); 20];
            let qvec = vec![1.0f32; 8];
            let spec = QuerySpec {
                text: "concurrent signal",
                query_vector: Some(&qvec),
                principal: None,
                k: 20,
                mode: SearchMode::Hybrid,
                ..Default::default()
            };
            let mut ops = 0usize;
            while !st.load(Ordering::Relaxed) {
                let snap = h.snapshot_arc();
                if snap.num_segments() > cap_segs {
                    scratch = QueryScratch::for_engine(&snap);
                    cap_segs = snap.num_segments();
                }
                let _ = snap.query(&spec, &mut scratch, &mut out);
                ops += 1;
                if cfg!(miri) && ops >= 4 {
                    break;
                }
            }
        }));
    }

    let dur = if cfg!(miri) {
        Duration::from_millis(1)
    } else if std::env::var("CI").is_ok() {
        Duration::from_secs(2)
    } else {
        Duration::from_secs(20)
    };
    let start = Instant::now();
    let mut seq = 0usize;
    while start.elapsed() < dur {
        handle
            .add(make_doc(
                &format!("live-{}", seq % 32),
                "concurrent update",
                8,
                1.0,
            ))
            .unwrap();
        if seq.is_multiple_of(4) {
            handle.refresh().unwrap();
        }
        if seq.is_multiple_of(12) {
            handle.flush().unwrap();
        }
        seq += 1;
        if cfg!(miri) && seq >= 4 {
            break;
        }
    }
    stop.store(true, Ordering::Relaxed);
    for r in readers {
        r.join().unwrap();
    }
    handle.flush().unwrap();
    drop(handle);
    assert!(verify_dir(&dir).is_ok());
    let _ = fs::remove_dir_all(&dir);
}
