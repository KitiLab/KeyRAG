use kr_capi::{kr_close, kr_open, kr_version, KR_ABI_VERSION_MAJOR, KR_ABI_VERSION_MINOR, KR_ABI_VERSION_PATCH, KrStatus};

#[test]
fn test_capi_version_and_null_checks() {
    let (mut maj, mut min, mut pat) = (0, 0, 0);
    kr_version(&mut maj, &mut min, &mut pat);
    assert_eq!(maj, KR_ABI_VERSION_MAJOR);
    assert_eq!(min, KR_ABI_VERSION_MINOR);
    assert_eq!(pat, KR_ABI_VERSION_PATCH);

    assert_eq!(
        kr_open(std::ptr::null(), 4, 1, std::ptr::null_mut()),
        KrStatus::Null
    );
    kr_close(std::ptr::null_mut());
}

#[cfg(not(miri))]
#[test]
fn test_c_smoke_program_compiles_and_passes() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    let staticlib = workspace_root.join("target/debug/libkr_capi.a");
    if !staticlib.exists() {
        let status = std::process::Command::new("cargo")
            .args(["build", "-p", "kr-capi", "--locked"])
            .current_dir(workspace_root)
            .status()
            .unwrap();
        assert!(status.success(), "cargo build -p kr-capi failed");
    }
    let out_dir = std::env::temp_dir().join(format!("kr-csmoke-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out_dir);
    std::fs::create_dir_all(&out_dir).unwrap();
    let exe = out_dir.join("c_smoke");
    let idx_dir = out_dir.join("idx");

    let c_src = manifest_dir.join("tests/c_smoke.c");
    let inc_dir = manifest_dir.join("include");
    let cc_status = std::process::Command::new("cc")
        .args(["-std=c11", "-Wall", "-Wextra", "-Werror", "-I"])
        .arg(&inc_dir)
        .arg(&c_src)
        .arg(&staticlib)
        .args(["-lpthread", "-ldl", "-lm", "-o"])
        .arg(&exe)
        .status()
        .unwrap();
    assert!(cc_status.success(), "c_smoke.c failed to compile/link");

    let run_status = std::process::Command::new(&exe)
        .arg(&idx_dir)
        .status()
        .unwrap();
    assert!(run_status.success(), "c_smoke failed at runtime");
    let _ = std::fs::remove_dir_all(&out_dir);
}
