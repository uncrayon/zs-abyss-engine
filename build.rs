use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_hipcc() -> Option<PathBuf> {
    if let Ok(p) = env::var("HIPCC") {
        let path = PathBuf::from(p);
        if path.exists() {
            return Some(path);
        }
    }
    let candidates = [
        "/opt/rocm-7.2.2/bin/hipcc",
        "/opt/rocm/bin/hipcc",
        "/usr/bin/hipcc",
    ];
    for c in candidates {
        let p = Path::new(c);
        if p.exists() {
            return Some(p.to_path_buf());
        }
    }
    None
}

fn main() {
    println!("cargo::rustc-check-cfg=cfg(abyss_rocm)");
    let kernels = [
        ("abyss_gfx1151", true),
        ("abyss_turboquant", false),
        ("abyss_exact_q8_prefill", true),
        ("abyss_dflash2_fast_verify", true),
        ("abyss_dflash2_fast_draft", false),
        ("abyss_dflash2_tree_attention", true),
        ("qwen38_gemm", true),
        ("qwen38_ops", true),
        ("qwen38_dflash2", true),
        ("qwen38_turbo4", false),
        ("qwen4exp_quant", true),
        ("qwen4exp_ops", true),
        ("qwen4exp_dflash2", true),
        ("qwen4exp_turbo4", false),
        ("qwen4exp_native_quant", true),
        ("inkling_quant", true),
        ("inkling_ops", true),
        ("inkling_dflash2", true),
        ("inkling_turbo4", false),
        ("qwen4_ops", true),
        ("qwen4_turbo4", false),
        ("qwen4_q8_moe", true),
        ("qwen4_dflash2", true),
    ];
    for (kernel, _) in kernels {
        println!("cargo:rerun-if-changed=kernels/{kernel}.hip");
    }
    println!("cargo:rerun-if-changed=kernels/qwen38_gemm.h");
    println!("cargo:rerun-if-changed=kernels/qwen38_ops.h");
    println!("cargo:rerun-if-changed=kernels/qwen38_turbo4.h");
    println!("cargo:rerun-if-changed=kernels/qwen4exp_quant.h");
    println!("cargo:rerun-if-changed=kernels/qwen4exp_ops.h");
    println!("cargo:rerun-if-changed=kernels/qwen4exp_dflash2.h");
    println!("cargo:rerun-if-changed=kernels/qwen4exp_turbo4.h");
    println!("cargo:rerun-if-changed=kernels/qwen4exp_native_quant.h");
    println!("cargo:rerun-if-changed=kernels/inkling_quant.h");
    println!("cargo:rerun-if-changed=kernels/inkling_ops.h");
    println!("cargo:rerun-if-changed=kernels/inkling_dflash2.h");
    println!("cargo:rerun-if-changed=kernels/inkling_turbo4.h");
    println!("cargo:rerun-if-changed=kernels/qwen4_ops.h");
    println!("cargo:rerun-if-changed=kernels/qwen4_turbo4.h");
    println!("cargo:rerun-if-changed=kernels/qwen4_q8_moe.h");
    println!("cargo:rerun-if-changed=kernels/qwen4_dflash2.h");
    println!("cargo:rerun-if-env-changed=ABYSS_GPU_ARCH");
    println!("cargo:rerun-if-env-changed=HIPCC");
    println!("cargo:rerun-if-env-changed=ABYSS_FORCE_CPU");

    let force_cpu = env::var("ABYSS_FORCE_CPU").map(|v| v == "1").unwrap_or(false);
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();

    if !force_cpu && target_os == "linux" {
        if let Some(hipcc) = find_hipcc() {
            let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
            let lib_path = out_dir.join("libabyss_gfx1151.a");
            let arch = env::var("ABYSS_GPU_ARCH").unwrap_or_else(|_| "gfx1151".to_string());
            let mut objects = Vec::with_capacity(kernels.len());
            for (kernel, fast_math) in kernels {
                let obj_path = out_dir.join(format!("{kernel}.o"));
                let source = format!("kernels/{kernel}.hip");
                let mut compile = Command::new(&hipcc);
                compile
                    .arg("-c")
                    .arg(&source)
                    .arg("-o")
                    .arg(&obj_path)
                    .arg("-O3")
                    .arg(format!("--offload-arch={arch}"))
                    .arg("-std=c++17")
                    .arg("-fPIC");
                if arch == "gfx1151" {
                    compile.arg("-DABYSS_BUILD_GFX1151");
                }
                if fast_math {
                    compile.arg("-ffast-math");
                } else {
                    compile.arg("-fno-fast-math").arg("-ffp-contract=off");
                }
                let status = compile.status().expect("Failed to invoke hipcc");
                assert!(status.success(), "hipcc failed to compile {source}");
                objects.push(obj_path);
            }
            let ar_status = Command::new("ar")
                .arg("rcs")
                .arg(&lib_path)
                .args(objects)
                .status()
                .expect("Failed to invoke ar");

            if !ar_status.success() {
                panic!("ar failed to archive libabyss_gfx1151.a");
            }

            println!("cargo:rustc-link-search=native={}", out_dir.display());
            println!("cargo:rustc-link-lib=static=abyss_gfx1151");

            for rocm_lib in [
                "/opt/rocm-7.2.2/lib",
                "/opt/rocm/lib",
                "/usr/lib/x86_64-linux-gnu",
            ] {
                if Path::new(rocm_lib).exists() {
                    println!("cargo:rustc-link-search=native={}", rocm_lib);
                }
            }
            println!("cargo:rustc-link-lib=dylib=amdhip64");
            println!("cargo:rustc-link-lib=dylib=stdc++");
            println!("cargo:rustc-cfg=abyss_rocm");
        }
    }
}
