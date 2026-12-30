//! The CUDA composition catalog: resolved symbols with their launch geometry maxima.
//! Mirrors the pure host parts of `catalog.zig`, `catalog_geometry.zig` and `cuda/exl3.zig`.

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Entry {
    pub image: String,
    pub name: String,
    pub shared: u32,
    pub threads: u32,
    pub cluster: u32,
    pub optional_shared: bool,
    pub available: bool,
    pub opt_in: bool,
}

impl Entry {
    pub fn new(image: &str, name: &str) -> Self {
        Self {
            image: image.to_string(),
            name: name.to_string(),
            shared: 0,
            threads: 0,
            cluster: 1,
            optional_shared: false,
            available: true,
            opt_in: false,
        }
    }
}

pub const IMAGES: [&str; 38] = [
    "dsv41_exl3_experts",
    "dsv41_x3ld",
    "dsv41_x3pf",
    "dsv41_x3gm",
    "dsv41_linear",
    "dsv41_x3seg",
    "dsv41_dense3",
    "dsv41_attn",
    "dsv41_topk",
    "dsv41_mhc",
    "dsv41_mhc_pf",
    "dsv41_router_gemv",
    "dsv41_pfdense_k8",
    "dsv41_pfdense_k10",
    "dsv41_pfdense_k12",
    "dsv41_pfdense_k16",
    "dsv41_engram_gate",
    "dsv41_l2pace",
    "dsv41_l2pf",
    "dsv41_x3gm_plan",
    "dsv41_topk_keys",
    "dsv41_pointwise",
    "dsv41_kvsplit",
    "dsv41_glue",
    "dsv41_x3gm3",
    "dsv41_pfglue",
    "dsv41_router_glue",
    "dsv41_kv_glue",
    "dsv41_x3ld_epi",
    "dsv41_topk_b",
    "dsv41_lin2",
    "dsv41_sampling",
    "exl3_linear",
    "exl3_experts",
    "exl3_candidate",
    "dsv41_rel",
    "dsv41_rel_glue",
    "dsv41_rel_ex",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codebook {
    Inst3 = 0,
    Mcg = 1,
    Mul1 = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Variant {
    pub halves: u32,
    pub codebook: Codebook,
    pub warps: u32,
}

/// Every instantiation of exl3_linear.cu: every width, 2, 4 and 8 warps (the 4- and 8-warp indices stay as they were).
pub fn variants() -> Vec<Variant> {
    let mut vs = Vec::with_capacity(90);
    for warps in [4u32, 8, 2] {
        for cbi in [2u32, 1, 0] {
            let cb = match cbi {
                2 => Codebook::Mul1,
                1 => Codebook::Mcg,
                _ => Codebook::Inst3,
            };
            let mut halves = 2u32;
            while halves <= 16 {
                vs.push(Variant {
                    halves,
                    codebook: cb,
                    warps,
                });
                halves += 2;
            }
            if !matches!(cb, Codebook::Mul1) {
                continue;
            }
            let mut halves = 3u32;
            while halves <= 13 {
                vs.push(Variant {
                    halves,
                    codebook: cb,
                    warps,
                });
                halves += 2;
            }
        }
    }
    vs
}

/// The kernel's extern "C" name for an instantiation (linear.cu's TF_EXL3_LINEAR macro).
pub fn symbol(halves: u32, codebook: Codebook, warps: u32) -> String {
    format!(
        "tf_exl3_linear_{}_{}_{}",
        halves, codebook as u32, warps
    )
}

pub const ROT_IN_SYMBOL: &str = "tf_exl3_rot_in";

/// The `note` helper: maxima from binding launch sites and public shape tables.
pub fn note(entries: &mut [Entry], image: &str, name: &str, threads: u32, shared: u32, cluster: u32) {
    for e in entries.iter_mut() {
        if e.image == image && e.name == name {
            e.threads = e.threads.max(threads);
            e.shared = e.shared.max(shared);
            e.cluster = e.cluster.max(cluster);
        }
    }
}

/// The base geometry of the common EXL3 operator images (`catalog_geometry.base`).
pub fn base(entries: &mut [Entry], image: &str, sym: &str) {
    if image == "exl3_linear" {
        if sym == ROT_IN_SYMBOL {
            note(entries, image, sym, 128, 0, 1);
        }
        for v in variants() {
            if sym == symbol(v.halves, v.codebook, v.warps) {
                note(
                    entries,
                    image,
                    sym,
                    32 * v.warps,
                    4096 * v.warps,
                    1,
                );
            }
        }
    } else if image == "exl3_candidate" {
        let threads = if sym.starts_with("tf_exl3_rotate") || sym == "tf_exl3_unpack" {
            32
        } else {
            256
        };
        note(entries, image, sym, threads, 0, 1);
    } else if image == "exl3_experts" {
        let threads = if sym == "tf_exl3_group" || sym == "tf_exl3_down_combine" {
            1024
        } else if sym.starts_with("tf_exl3_grouped_") {
            128
        } else {
            32
        };
        let shared = if sym == "tf_exl3_group" { 49152 } else { 0 };
        note(entries, image, sym, threads, shared, 1);
    }
}
