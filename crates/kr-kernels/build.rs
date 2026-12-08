use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn compile_c(cc: &str, src: &Path, obj: &Path, include_dir: &Path, src_dir: &Path, extra: &[&str]) {
    let mut cmd = Command::new(cc);
    cmd.args([
        "-std=c11",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-ffp-contract=off",
    ])
    .arg(format!("-I{}", include_dir.display()))
    .arg(format!("-I{}", src_dir.display()))
    .args(extra)
    .arg("-c")
    .arg(src)
    .arg("-o")
    .arg(obj);

    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke {cc}: {e}"));
    assert!(
        status.success(),
        "C compilation failed for {}",
        src.display()
    );
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let kernels_dir = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .join("kernels");
    let include_dir = kernels_dir.join("include");
    let ref_dir = kernels_dir.join("ref");
    let src_dir = kernels_dir.join("src");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));

    println!(
        "cargo:rerun-if-changed={}",
        include_dir.join("kr_kernels.h").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        src_dir.join("kr_kernels_internal.h").display()
    );

    let cc = env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let ar = env::var("AR").unwrap_or_else(|_| "ar".to_string());

    let sources: &[(&PathBuf, &str, &[&str])] = &[
        (&ref_dir, "dense_ref.c", &[]),
        (&ref_dir, "lexical_ref.c", &[]),
        (&ref_dir, "bitmap_crc_ref.c", &[]),
        (&ref_dir, "tensor_ref.c", &[]),
        (&src_dir, "dense_avx2.c", &["-mavx2", "-mfma", "-mbmi2"]),
        (&src_dir, "lexical_avx2.c", &["-mavx2", "-mfma", "-mbmi2"]),
        (&src_dir, "bitmap_avx2.c", &["-mavx2", "-mfma", "-mbmi2"]),
        (&src_dir, "tensor_avx2.c", &["-mavx2", "-mfma", "-mbmi2"]),
        (&src_dir, "crc32c_sse42.c", &["-msse4.2"]),
        (&src_dir, "dispatch.c", &[]),
    ];

    let mut objs = Vec::with_capacity(sources.len());
    for (dir, file, extra) in sources {
        let src_path = dir.join(file);
        println!("cargo:rerun-if-changed={}", src_path.display());
        let obj_path = out_dir.join(file.replace(".c", ".o"));
        compile_c(&cc, &src_path, &obj_path, &include_dir, &src_dir, extra);
        objs.push(obj_path);
    }

    let lib_path = out_dir.join("libkr_kernels.a");
    let status = Command::new(&ar)
        .arg("rcs")
        .arg(&lib_path)
        .args(&objs)
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke {ar}: {e}"));
    assert!(
        status.success(),
        "ar failed creating {}",
        lib_path.display()
    );

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=kr_kernels");
}
