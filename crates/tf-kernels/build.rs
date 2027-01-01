//! Builds the engine's CUDA fatbins with nvcc, with the flags the Zig build gives each kernel (`zig/build/cuda.zig`).
//!
//! `NVCC` picks the compiler (default `nvcc`, then `/usr/local/cuda/bin/nvcc`); `TF_KERNEL_SMS` picks the SASS targets
//! (comma separated, default `121`, the GB10).

use std::env;
use std::path::PathBuf;
use std::process::Command;

const TORCH_FLAGS: &[&str] = &[
    "-D__CUDA_NO_HALF_OPERATORS__",
    "-D__CUDA_NO_HALF_CONVERSIONS__",
    "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-D__CUDA_NO_HALF2_OPERATORS__",
    "--expt-relaxed-constexpr",
    "-std=c++20",
];

const TORCH_OPS: &[&str] = &["-O3", "--fmad=false", "--ftz=false"];

struct Kernel {
    name: &'static str,
    source: &'static str,
    flags: &'static [&'static str],
    include: Option<&'static str>,
    arch_specific: bool,
}

const KERNELS: &[Kernel] = &[
    Kernel {
        name: "torch_pointwise",
        source: "cuda/torch_ops/pointwise.cu",
        flags: TORCH_OPS,
        include: Some("cuda/torch_ops"),
        arch_specific: false,
    },
    Kernel {
        name: "torch_movement",
        source: "cuda/torch_ops/movement.cu",
        flags: TORCH_OPS,
        include: Some("cuda/torch_ops"),
        arch_specific: false,
    },
    Kernel {
        name: "dsv41_ops",
        source: "cuda/dsv41_ops.cu",
        flags: TORCH_OPS,
        include: None,
        arch_specific: false,
    },
    Kernel {
        name: "dsv41_torch",
        source: "cuda/dsv41_torch.cu",
        flags: TORCH_OPS,
        include: None,
        arch_specific: false,
    },
    Kernel {
        name: "dsv41_rdma",
        source: "cuda/dsv41/rdma_gather.cu",
        flags: &["-O3"],
        include: None,
        arch_specific: false,
    },
    Kernel {
        name: "dsv41_experts_par",
        source: "cuda/dsv41/experts_par.cu",
        flags: &["-O3", "-lineinfo"],
        include: None,
        arch_specific: true,
    },
    Kernel {
        name: "pfdense_k8",
        source: "cuda/exl3_block/pfdense_k8.cu",
        flags: &["-O3"],
        include: Some("cuda"),
        arch_specific: false,
    },
    Kernel {
        name: "pfdense_k10",
        source: "cuda/exl3_block/pfdense_k10.cu",
        flags: &["-O3"],
        include: Some("cuda"),
        arch_specific: false,
    },
    Kernel {
        name: "pfdense_k12",
        source: "cuda/exl3_block/pfdense_k12.cu",
        flags: &["-O3"],
        include: Some("cuda"),
        arch_specific: false,
    },
    Kernel {
        name: "pfdense_k16",
        source: "cuda/exl3_block/pfdense_k16.cu",
        flags: &["-O3"],
        include: Some("cuda"),
        arch_specific: false,
    },
    Kernel {
        name: "x3gm",
        source: "cuda/exl3_block/x3gm.cu",
        flags: &["-O3"],
        include: Some("cuda"),
        arch_specific: false,
    },
    Kernel {
        name: "x3gm3",
        source: "cuda/exl3_block/x3gm3.cu",
        flags: &["-O3"],
        include: Some("cuda"),
        arch_specific: false,
    },
    Kernel {
        name: "x3gm_plan",
        source: "cuda/exl3_block/x3gm_plan.cu",
        flags: &["-O3"],
        include: Some("cuda"),
        arch_specific: false,
    },
    Kernel {
        name: "prefill_glue",
        source: "cuda/deepseek_v41/prefill_glue.cu",
        flags: &["-O3", "--fmad=false"],
        include: Some("cuda"),
        arch_specific: false,
    },
    Kernel {
        name: "x3ld",
        source: "cuda/exl3_block/x3ld.cu",
        flags: &["-O3"],
        include: Some("cuda"),
        arch_specific: false,
    },
    Kernel {
        name: "x3ld_epi",
        source: "cuda/exl3_block/x3ld_epi.cu",
        flags: &["-O3"],
        include: Some("cuda"),
        arch_specific: false,
    },
    Kernel {
        name: "sampling",
        source: "cuda/deepseek_v41/sampling.cu",
        flags: &["-O3", "--fmad=false"],
        include: None,
        arch_specific: false,
    },
    Kernel {
        name: "glue",
        source: "cuda/deepseek_v41/glue.cu",
        flags: &["-O3", "--fmad=false"],
        include: None,
        arch_specific: false,
    },
    Kernel {
        name: "l2pf",
        source: "cuda/deepseek_v41/l2pf.cu",
        flags: &["-O3"],
        include: Some("cuda"),
        arch_specific: false,
    },
    Kernel {
        name: "l2pace",
        source: "cuda/deepseek_v41/l2pace.cu",
        flags: &["-O3"],
        include: Some("cuda"),
        arch_specific: false,
    },
    Kernel {
        name: "router_gemv",
        source: "cuda/deepseek_v41/router_gemv.cu",
        flags: &["-O3"],
        include: Some("cuda"),
        arch_specific: false,
    },
];

fn nvcc() -> String {
    if let Ok(path) = env::var("NVCC") {
        if !path.is_empty() {
            return path;
        }
    }
    let cuda = "/usr/local/cuda/bin/nvcc";
    if std::path::Path::new(cuda).exists() {
        return cuda.to_string();
    }
    "nvcc".to_string()
}

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let sms: Vec<String> = env::var("TF_KERNEL_SMS")
        .unwrap_or_else(|_| "121".to_string())
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if sms.is_empty() {
        panic!("TF_KERNEL_SMS names no SASS targets");
    }
    let compiler = nvcc();
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=TF_KERNEL_SMS");
    println!("cargo:rerun-if-changed=build.rs");
    for k in KERNELS {
        let src = manifest.join(k.source);
        println!("cargo:rerun-if-changed={}", src.display());
        let dst = out.join(format!("{}.fatbin", k.name));
        let mut cmd = Command::new(&compiler);
        cmd.arg("-fatbin").args(TORCH_FLAGS).args(k.flags);
        for sm in &sms {
            let sm_num: u32 = sm.parse().unwrap_or(0);
            let arch = if k.arch_specific && sm_num >= 120 { "a" } else { "" };
            cmd.arg(format!("-gencode=arch=compute_{sm}{arch},code=sm_{sm}{arch}"));
        }
        if let Some(inc) = k.include {
            cmd.arg("-I").arg(manifest.join(inc));
        }
        cmd.arg("-o").arg(&dst).arg(&src);
        let status = cmd.status().unwrap_or_else(|e| {
            panic!("failed to run nvcc ({compiler}) for {}: {e}", k.name);
        });
        if !status.success() {
            panic!("nvcc failed for {} ({})", k.name, k.source);
        }
    }
}
