//! x3gm: the routed EXL3 prompt experts (gate/up and down) with the trellis decoded inside the kernel, bit-identical
//! to the old Triton `mma` / `rows` path, plus its v2/v3 launch shapes (`TF_DSV41_GM_V2`, `TF_DSV41_GM_V3`).
//! Mirrors `src/cuda/exl3_block_x3gm.zig` and `src/families/deepseek_v41/gm2pf.zig` (the non-FP8 paths: the served
//! environment runs `TF_DSV41_PF_MOE_FP8=0`).
//!
//! The kernels are the served `exl3_block` images: `x3gm.cu` (`gm_kernel`, `gm2_kernel`, `rot_kernel`,
//! `dequant_kernel`), `x3gm3.cu` (`gm3_kernel`, the GU2 `gm2_kernel`), `x3gm_plan.cu` (`plan_kernel`) and
//! `deepseek_v41/prefill_glue.cu` (`gm_picks_kernel`, `width_mask_kernel`). The final slot combine is
//! `exl3_experts::combine` (the served `combine_kernel`).

use std::ffi::c_int;

use crate::cuda_abi::{Dim3, FunctionAttribute};
use crate::cuda_driver::{CudaError, Driver};
use crate::cuda_launch::{Args as LaunchArgs, Config};
use crate::cuda_runtime::{shared_fits, Module, Stream};
use crate::exl3_experts;
use crate::exl3_linear::DType;
use crate::weights::Experts;

/// x3gm's widths (x3gm.cu K2S) and tile tables (MTL, NG, KS, NSA, NGR) by configuration id (GM_GU* / GM_DN*).
pub const GM_K2S: [u32; 7] = [3, 4, 5, 6, 7, 8, 10];
pub const GU_TILES: [[u32; 5]; 6] = [
    [2, 8, 4, 3, 4],
    [2, 8, 2, 4, 4],
    [1, 16, 2, 4, 4],
    [1, 16, 4, 3, 4],
    [2, 16, 2, 3, 4],
    [2, 8, 2, 6, 4],
];
pub const DN_TILES: [[u32; 5]; 5] = [
    [2, 8, 4, 4, 8],
    [1, 8, 4, 4, 8],
    [1, 16, 4, 4, 8],
    [1, 16, 2, 6, 8],
    [2, 16, 4, 3, 16],
];
/// sm_121's opt-in dynamic shared memory a CTA (x3gm.SMEM_MAX).
pub const GM_SMEM_MAX: usize = 101376;

/// x3gm v2 (gm2_kernel): the tiles it is built at (V2_GU / V2_DN).
pub const V2_GU: [usize; 2] = [0, 1];
/// gate / up's 128-member tile (GU_TILES[2], NG 16) that x3gm3.cu builds gm2_kernel at, two inputs only.
pub const GU2_CFG: usize = 2;
pub const V2_DN: [usize; 1] = [0];

/// x3gm v3 (x3gm3.cu's gm3_kernel): v2 plus next-item read-ahead and LEAN reads; variants in its instance order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V3 {
    pub mats: u32,
    pub xm: u32,
    pub t: [u32; 5],
    pub lean: u32,
}

pub const V3_VARIANTS: [V3; 11] = [
    V3 { mats: 2, xm: 2, t: [2, 8, 2, 4, 4], lean: 0 }, // v2's GU1 + claim-ahead
    V3 { mats: 2, xm: 2, t: [2, 8, 2, 4, 4], lean: 1 },
    V3 { mats: 2, xm: 2, t: [1, 8, 2, 4, 4], lean: 1 }, // 16-warp CTAs
    V3 { mats: 2, xm: 2, t: [1, 8, 4, 3, 4], lean: 1 },
    V3 { mats: 2, xm: 1, t: [2, 8, 4, 3, 4], lean: 1 }, // v2's GU0 (one input) + claim-ahead + LEAN
    V3 { mats: 2, xm: 1, t: [1, 8, 4, 3, 4], lean: 1 },
    V3 { mats: 1, xm: 1, t: [2, 8, 4, 4, 8], lean: 0 }, // v2's DN0 + claim-ahead
    V3 { mats: 1, xm: 1, t: [2, 8, 4, 4, 8], lean: 1 },
    V3 { mats: 1, xm: 1, t: [1, 8, 4, 4, 8], lean: 0 }, // 8-warp CTAs: 16 warps an SM
    V3 { mats: 1, xm: 1, t: [1, 8, 4, 4, 8], lean: 1 },
    V3 { mats: 1, xm: 1, t: [1, 8, 2, 6, 8], lean: 1 },
];

/// v3's default variant of a projection (from per-shape timing): `gu[shx]` (false: two inputs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V3Default {
    pub gu: [usize; 2],
    pub dn: usize,
}
pub const V3_DEFAULT: V3Default = V3Default { gu: [4, 1], dn: 9 };

/// x3gm_plan.cu takes E < 512 experts.
pub const PLAN_MAX_EXPERTS: usize = 512;

/// x3gm.MAX_WIDTHS: the ticket's down half starts there.
pub const MAX_WIDTHS: usize = 7;
/// x3gm.BM: members a pass of gm2_kernel's tiles (V2_GU 0 / 1, V2_DN 0).
pub const BM: usize = 64;
/// x3gm.tuned2(shx false) without TF_DSV41_GM_CFG.
pub const CFG_GU: usize = 1;
/// TF_DSV41_GM_GU2: gate / up at x3gm.cu's GU2 (128-member passes, kernels_exl3.gu2_cfg) over a plan of bm2.
pub const CFG_GU2: usize = 2;
pub const BM2: usize = 128;
/// GU2 runs where passes fill: a 4,096-row segment's block (~64 members an expert).
pub const GU2_ROWS: usize = 4096;
pub const CFG_DN: usize = 0;

/// x3gm.K2S: the widths gm2_kernel dispatches (x3gm.supported refuses a block with any other).
pub const GM_K2S_MASK: u32 =
    (1 << 3) | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 10);

/// TF_DSV41_GM_V2 (gm2pf.zig): prefill's routed experts on x3gm v2; off: v1. The same bits either way.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GmMode {
    /// TF_DSV41_GM_V2=0: x3gm v1 (gm_kernel, per-width plans).
    Off,
    /// TF_DSV41_GM_V2=1: one plan for every width (gm2_kernel / gm3_kernel dispatch each expert's K2).
    #[default]
    One,
    /// TF_DSV41_GM_V2=split: one plan and launch per width present.
    Split,
}

impl GmMode {
    /// The Zig rule: `(env or default).strip()` one of "0", "1", "split" (blank: the served default, one).
    pub fn parse(raw: Option<&str>) -> Option<GmMode> {
        match raw.map(str::trim) {
            None | Some("") | Some("1") | Some("one") => Some(GmMode::One),
            Some("0") | Some("off") => Some(GmMode::Off),
            Some("split") => Some(GmMode::Split),
            Some(_) => None,
        }
    }
}

#[derive(thiserror::Error, Clone, Debug, PartialEq, Eq)]
pub enum X3gmError {
    #[error("x3gm image lacks the kernel {name}")]
    MissingKernel { name: String },
    #[error("unsupported width or configuration")]
    Unsupported,
    #[error("bad shape")]
    Shape,
    #[error("CUDA error: {0:?}")]
    Cuda(#[from] CudaError),
    #[error("combine: {0}")]
    Combine(#[from] exl3_experts::ExpertsError),
}

pub fn gm_k2_index(k2: u32) -> Option<usize> {
    GM_K2S.iter().position(|&w| w == k2)
}

/// x3gm.cu Cfg<MATS, XM, K2, MTL, NG, KS, NSA, NGR>: threads and dynamic shared memory of one instance.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GmShape {
    pub threads: u32,
    pub smem: u32,
}

impl GmShape {
    pub fn of(mats: u32, xm: u32, k2: u32, t: [u32; 5]) -> GmShape {
        let [mtl, ng, ks, nsa, ngr] = t;
        let bm = ng as usize * 8;
        let w = mats * (8 / mtl);
        let a_bytes = xm as usize * bm * (ks as usize * 16) * 2;
        let w_bytes = mats as usize * ks as usize * 8 * (4 * k2 as usize) * 4;
        let ring = nsa as usize * (a_bytes + w_bytes);
        let epi = mats as usize * (ngr as usize * 8) * 132 * 4;
        GmShape {
            threads: w * 32,
            smem: ring.max(epi) as u32,
        }
    }
}

/// x3gm.cu Smem2<MATS, XM, tile>: the widest width's dynamic shared memory; rings cut (Ring2) to keep 2 CTAs an SM.
pub fn gm2_shape(mats: u32, xm: u32, t: [u32; 5]) -> GmShape {
    let [mtl, ng, ks, nsa, ngr] = t;
    let four = GmShape::of(mats, xm, 4, t);
    let two_ctas = 2 * (four.smem as usize + 1536) <= 102400
        && four.threads <= 256
        && mtl * ng <= 16;
    let mut smem: u32 = 0;
    for k2 in GM_K2S {
        let stage = xm as usize * (ng as usize * 8) * (ks as usize * 16) * 2
            + mats as usize * ks as usize * 8 * (4 * k2 as usize) * 4;
        let mut ring: u32 = nsa;
        if two_ctas {
            while ring > 2 && 2 * (stage * ring as usize + 1536) > 102400 {
                ring -= 1;
            }
        }
        smem = smem.max(GmShape::of(mats, xm, k2, [mtl, ng, ks, ring, ngr]).smem);
    }
    GmShape {
        threads: four.threads,
        smem,
    }
}

/// x3gm.smem_bytes: Cfg::SMEM plus the static rows / item words.
pub fn gm_smem_bytes(t: [u32; 5], mats: u32, xm: u32, k2: u32) -> usize {
    GmShape::of(mats, xm, k2, t).smem as usize + 4 * 8 * t[1] as usize + 4
}

/// x3gm.plan's table length: P / bm + E + 1 passes at most.
pub fn plan_passes(pairs: usize, experts: usize, bm: usize) -> usize {
    pairs / bm + experts + 1
}

/// The two projections x3gm serves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GmKind {
    Gu,
    Dn,
}

/// x3gm.fits: whether a configuration builds a CTA at this width (gate/up: `xm` rotated inputs) on sm_121.
pub fn gm_fits(kind: GmKind, cfg: usize, k2: u32, xm: u32) -> bool {
    match kind {
        GmKind::Gu => {
            cfg < GU_TILES.len() && gm_smem_bytes(GU_TILES[cfg], 2, xm, k2) <= GM_SMEM_MAX
        }
        GmKind::Dn => cfg < DN_TILES.len() && gm_smem_bytes(DN_TILES[cfg], 1, 1, k2) <= GM_SMEM_MAX,
    }
}

/// x3gm.bm_of: members a pass of a configuration.
pub fn gm_members(kind: GmKind, cfg: usize) -> u32 {
    let t = match kind {
        GmKind::Gu => GU_TILES[cfg],
        GmKind::Dn => DN_TILES[cfg],
    };
    8 * t[1]
}

/// x3gm's per-launch checks (launch<>): K in whole stages, N in 128-column Hadamard blocks.
pub fn gm_check(kind: GmKind, cfg: usize, k: usize, n: usize) -> Result<(), X3gmError> {
    let t = match kind {
        GmKind::Gu => GU_TILES.get(cfg),
        GmKind::Dn => DN_TILES.get(cfg),
    }
    .ok_or(X3gmError::Unsupported)?;
    let ks = t[2] as usize;
    if (k / 16) % ks != 0 || n % 128 != 0 {
        return Err(X3gmError::Shape);
    }
    Ok(())
}

pub fn gm3_symbol(v: &V3) -> String {
    format!(
        "_ZN10dsv41_x3gm10gm3_kernelILi{}ELi{}ELi{}ELi{}ELi{}ELi{}ELi{}ELi{}EEEvNS_4ArgsE",
        v.mats, v.xm, v.t[0], v.t[1], v.t[2], v.t[3], v.t[4], v.lean
    )
}

/// v3's variants for one projection: gate / up at one or two inputs (xm), or down.
pub fn v3_of(mats: u32, xm: u32) -> Vec<usize> {
    V3_VARIANTS
        .iter()
        .enumerate()
        .filter(|(_, v)| v.mats == mats && v.xm == xm)
        .map(|(i, _)| i)
        .collect()
}

pub fn gm2_gu_symbol(xm: u32, cfg: usize) -> String {
    let t = GU_TILES[cfg];
    format!(
        "_ZN10dsv41_x3gm10gm2_kernelILi2ELi{}ELi{}ELi{}ELi{}ELi{}ELi{}EEEvNS_4ArgsE",
        xm, t[0], t[1], t[2], t[3], t[4]
    )
}

pub fn gm2_dn_symbol(cfg: usize) -> String {
    let t = DN_TILES[cfg];
    format!(
        "_ZN10dsv41_x3gm10gm2_kernelILi1ELi1ELi{}ELi{}ELi{}ELi{}ELi{}EEEvNS_4ArgsE",
        t[0], t[1], t[2], t[3], t[4]
    )
}

pub fn gm_gu_symbol(xm: u32, k2: u32, cfg: usize) -> String {
    let t = GU_TILES[cfg];
    format!(
        "_ZN10dsv41_x3gm9gm_kernelILi2ELi{}ELi{}ELi{}ELi{}ELi{}ELi{}ELi{}EEEvNS_4ArgsE",
        xm, k2, t[0], t[1], t[2], t[3], t[4]
    )
}

pub fn gm_dn_symbol(k2: u32, cfg: usize) -> String {
    let t = DN_TILES[cfg];
    format!(
        "_ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi{}ELi{}ELi{}ELi{}ELi{}ELi{}EEEvNS_4ArgsE",
        k2, t[0], t[1], t[2], t[3], t[4]
    )
}

pub fn gm_dequant_symbol(k2: u32) -> String {
    format!("_ZN10dsv41_x3gm14dequant_kernelILi{k2}EEEvPKjP6__halfi")
}

/// `rot_kernel<TIN, MATS>`: bf16 or fp16 input rows.
pub fn rot_symbol(bf16: bool, mats: usize) -> String {
    if bf16 {
        format!(
            "_ZN10dsv41_x3gm10rot_kernelI13__nv_bfloat16Li{mats}EEEvPKT_iPKiPK6__halfS9_PS7_SA_iii"
        )
    } else {
        format!(
            "_ZN10dsv41_x3gm10rot_kernelI6__halfLi{mats}EEEvPKT_iPKiPKS1_S8_PS1_S9_iii"
        )
    }
}

pub const GM_PLAN_SYMBOL: &str = "_ZN15dsv41_x3gm_plan11plan_kernelEPKiiiiPiS2_S2_S2_S2_";
pub const GM_PICKS_SYMBOL: &str = "_ZN12dsv41_pfglue15gm_picks_kernelEPKiPKfiiiPiPf";
pub const WIDTH_MASK_SYMBOL: &str = "_ZN12dsv41_pfglue17width_mask_kernelEPKixS1_iiPi";

/// x3gm.cu's Args, passed by value.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GmArgs {
    pub x0: u64,
    pub x1: u64,
    pub t0: u64,
    pub t1: u64,
    pub tp0: u64,
    pub tp1: u64,
    /// int32 [E] each expert's K2 (gm2_kernel / gm3_kernel; gm_kernel ignores it)
    pub k2e: u64,
    pub order: u64,
    pub pe: u64,
    pub poff: u64,
    pub pcnt: u64,
    pub npass: u64,
    pub ticket: u64,
    pub sv0: u64,
    pub sv1: u64,
    pub sd: u64,
    pub xd: u64,
    pub y: u64,
    pub k: c_int,
    pub n: c_int,
    pub limit: f32,
}

const _: () = {
    assert!(std::mem::size_of::<GmArgs>() == 160);
    assert!(std::mem::offset_of!(GmArgs, k2e) == 48);
    assert!(std::mem::offset_of!(GmArgs, k) == 144);
    assert!(std::mem::offset_of!(GmArgs, limit) == 152);
};

/// One loaded x3gm kernel instance: its launch geometry and how many CTAs an SM holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gm {
    pub threads: u32,
    pub smem: u32,
    pub per_sm: u32,
}

/// The x3gm scratch the prompt chunk's buffers provide. `pk` / `w6` are the routed picks and fp16-rounded weights
/// [rows * slots]; `ticket` is int32 [2 * MAX_WIDTHS], zeroed before every layer's launches; `masked` is the width
/// mask's int32 [rows * slots]; the two plan sets are (order [P], pe / poff / pcnt [plan_passes], npass [1]) at
/// bm 64 and bm 128; xg / xu / xd are fp16 [P, D] / [P, D] / [P, I] and y fp32 [P, D].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scratch {
    pub pk: u64,
    pub w6: u64,
    pub ticket: u64,
    pub masked: u64,
    pub order: u64,
    pub pe: u64,
    pub poff: u64,
    pub pcnt: u64,
    pub npass: u64,
    pub order2: u64,
    pub pe2: u64,
    pub poff2: u64,
    pub pcnt2: u64,
    pub npass2: u64,
    pub xg: u64,
    pub xu: u64,
    pub xd: u64,
    pub y: u64,
}

/// The x3gm images: the v1/v2 `gm_kernel` / `gm2_kernel` / `rot_kernel` / `dequant_kernel` instances (x3gm.cu), the
/// v3 `gm3_kernel` and GU2 `gm2_kernel` instances (x3gm3.cu), `plan_kernel` (x3gm_plan.cu) and the prefill glue's
/// `gm_picks_kernel` / `width_mask_kernel`. A kernel whose dynamic shared memory does not fit this GPU is left
/// absent and the caller falls back to the old Triton path.
pub struct Kernels<'a> {
    d: &'a Driver,
    sms: u32,
    m_x3gm: Module<'a>,
    m_x3gm3: Module<'a>,
    m_plan: Module<'a>,
    m_pfglue: Module<'a>,
    gm_gu: [[[Option<Gm>; 6]; 2]; 7], // [k2][xm - 1][cfg]
    gm_dn: [[Option<Gm>; 5]; 7],      // [k2][cfg]
    gm_rot: [[String; 2]; 2],         // [bf16, f16][mats - 1]
    gm_dequant: [String; 7],
    gm_plan: String,
    gm_picks: String,
    width_mask: String,
    gm2_gu: [[Option<Gm>; 2]; 2], // [xm - 1][cfg in V2_GU]
    gm2_dn: Option<Gm>,
    gm2_gu2: Option<Gm>,
    gm3: [Option<Gm>; 11],
}

/// Loads an instance the way Zig's `gmResolve` does: refuses a variant whose static + dynamic shared memory exceeds
/// the device's opt-in limit *before* opting it in (`fitShared`), so no `cuFuncSetAttribute` error is raised.
fn load_gm(
    m: &Module<'_>,
    name: &str,
    shape: GmShape,
    optin: u32,
) -> Result<Option<Gm>, X3gmError> {
    let f = m
        .function(name)
        .map_err(|_| X3gmError::MissingKernel {
            name: name.to_string(),
        })?;
    if shape.smem > 0 {
        let static_bytes = f.attribute(FunctionAttribute::SharedSizeBytes)? as u32;
        if !shared_fits(static_bytes, shape.smem, optin) {
            eprintln!(
                "dsv41 kernel refused on this GPU ({static_bytes} + {} B shared > {optin}): {name}",
                shape.smem
            );
            return Ok(None);
        }
        if f.allow_dynamic_shared(shape.smem).is_err() {
            return Ok(None);
        }
    }
    let per_sm = f.occupancy(shape.threads, shape.smem as usize)?;
    if per_sm == 0 {
        return Ok(None);
    }
    Ok(Some(Gm {
        threads: shape.threads,
        smem: shape.smem,
        per_sm,
    }))
}

fn require(m: &Module<'_>, name: &str) -> Result<String, X3gmError> {
    m.function(name).map_err(|_| X3gmError::MissingKernel {
        name: name.to_string(),
    })?;
    Ok(name.to_string())
}

impl<'a> Kernels<'a> {
    /// Loads the four images and resolves every instance (a wrong name fails here, not on a rare path).
    pub fn load(
        d: &'a Driver,
        sms: u32,
        optin: u32,
        x3gm: &[u8],
        x3gm3: &[u8],
        x3gm_plan: &[u8],
        prefill_glue: &[u8],
    ) -> Result<Kernels<'a>, X3gmError> {
        let m_x3gm = Module::load(d, x3gm)?;
        let m_x3gm3 = Module::load(d, x3gm3)?;
        let m_plan = Module::load(d, x3gm_plan)?;
        let m_pfglue = Module::load(d, prefill_glue)?;

        let mut gm_gu: [[[Option<Gm>; 6]; 2]; 7] =
            std::array::from_fn(|_| std::array::from_fn(|_| std::array::from_fn(|_| None)));
        let mut gm_dn: [[Option<Gm>; 5]; 7] = std::array::from_fn(|_| std::array::from_fn(|_| None));
        for (ki, &k2) in GM_K2S.iter().enumerate() {
            for xm in 1..=2u32 {
                for cfg in 0..GU_TILES.len() {
                    let name = gm_gu_symbol(xm, k2, cfg);
                    let shape = GmShape::of(2, xm, k2, GU_TILES[cfg]);
                    gm_gu[ki][(xm - 1) as usize][cfg] = load_gm(&m_x3gm, &name, shape, optin)?;
                }
            }
            for cfg in 0..DN_TILES.len() {
                let name = gm_dn_symbol(k2, cfg);
                let shape = GmShape::of(1, 1, k2, DN_TILES[cfg]);
                gm_dn[ki][cfg] = load_gm(&m_x3gm, &name, shape, optin)?;
            }
        }

        let mut gm_rot: [[String; 2]; 2] = std::array::from_fn(|_| std::array::from_fn(|_| String::new()));
        for (bi, bf16) in [true, false].into_iter().enumerate() {
            for mats in 1..=2usize {
                gm_rot[bi][mats - 1] = require(&m_x3gm, &rot_symbol(bf16, mats))?;
            }
        }
        let mut gm_dequant: [String; 7] = std::array::from_fn(|_| String::new());
        for (ki, &k2) in GM_K2S.iter().enumerate() {
            gm_dequant[ki] = require(&m_x3gm, &gm_dequant_symbol(k2))?;
        }

        let mut gm2_gu: [[Option<Gm>; 2]; 2] = Default::default();
        for xm in 1..=2u32 {
            for (ci, &cfg) in V2_GU.iter().enumerate() {
                let name = gm2_gu_symbol(xm, cfg);
                let shape = gm2_shape(2, xm, GU_TILES[cfg]);
                gm2_gu[(xm - 1) as usize][ci] = load_gm(&m_x3gm, &name, shape, optin)?;
            }
        }
        let gm2_dn = load_gm(
            &m_x3gm,
            &gm2_dn_symbol(V2_DN[0]),
            gm2_shape(1, 1, DN_TILES[V2_DN[0]]),
            optin,
        )?;
        let gm2_gu2 = load_gm(
            &m_x3gm3,
            &gm2_gu_symbol(2, GU2_CFG),
            gm2_shape(2, 2, GU_TILES[GU2_CFG]),
            optin,
        )?;
        let mut gm3: [Option<Gm>; 11] = Default::default();
        for (i, v) in V3_VARIANTS.iter().enumerate() {
            let shape = gm2_shape(v.mats, v.xm, v.t);
            gm3[i] = load_gm(&m_x3gm3, &gm3_symbol(v), shape, optin)?;
        }

        let gm_plan = require(&m_plan, GM_PLAN_SYMBOL)?;
        let gm_picks = require(&m_pfglue, GM_PICKS_SYMBOL)?;
        let width_mask = require(&m_pfglue, WIDTH_MASK_SYMBOL)?;

        Ok(Kernels {
            d,
            sms,
            m_x3gm,
            m_x3gm3,
            m_plan,
            m_pfglue,
            gm_gu,
            gm_dn,
            gm_rot,
            gm_dequant,
            gm_plan,
            gm_picks,
            width_mask,
            gm2_gu,
            gm2_dn,
            gm2_gu2,
            gm3,
        })
    }

    /// cuMemsetD8 of the ticket [2 * MAX_WIDTHS] i32 in the stream's order.
    fn zero_ticket(&self, stream: &Stream<'_>, ticket: u64) -> Result<(), X3gmError> {
        let bytes = 2 * MAX_WIDTHS * 4;
        self.d.check(
            unsafe { (self.d.api.cuMemsetD8Async)(ticket, 0, bytes, stream.handle()) },
            "cuMemsetD8Async",
        )?;
        Ok(())
    }
}

fn launch_gm(
    module: &Module<'_>,
    name: &str,
    g: Option<Gm>,
    sms: u32,
    stream: &Stream<'_>,
    mut args: GmArgs,
    use_ticket: bool,
) -> Result<(), X3gmError> {
    let g = g.ok_or(X3gmError::Unsupported)?;
    if !use_ticket {
        args.ticket = 0;
    }
    let mut a = LaunchArgs::new();
    a.add(args);
    let cfg = Config {
        grid: Dim3 {
            x: sms * g.per_sm,
            y: 1,
            z: 1,
        },
        block: Dim3 {
            x: g.threads,
            y: 1,
            z: 1,
        },
        shared: g.smem,
        ..Config::default()
    };
    module.function(name)?.launch(cfg, stream, &mut a)?;
    Ok(())
}

fn pf_grid(n: usize) -> u32 {
    (((n + 255) / 256).clamp(1, 4096)) as u32
}

/// dsv41_x3gm_rot_cuda: out_m[p] = fp16((x[p / slots] * suh_m[e]) H / sqrt 128) for `mats` matrices.
#[allow(clippy::too_many_arguments)]
pub fn gm_rot(
    k: &Kernels<'_>,
    stream: &Stream<'_>,
    input: DType,
    x: u64,
    x_stride: usize,
    pick: u64,
    suh0: u64,
    suh1: u64,
    out0: u64,
    out1: u64,
    k_dim: usize,
    slots: usize,
    pairs: usize,
    mats: usize,
) -> Result<(), X3gmError> {
    if mats != 1 && mats != 2 {
        return Err(X3gmError::Unsupported);
    }
    let items = pairs * (k_dim / 128);
    let bi = if matches!(input, DType::Bf16) { 0 } else { 1 };
    let name = &k.gm_rot[bi][mats - 1];
    let mut a = LaunchArgs::new();
    a.add(x);
    a.add(x_stride as c_int);
    for v in [pick, suh0, suh1, out0, out1] {
        a.add(v);
    }
    for v in [k_dim, slots, items] {
        a.add(v as c_int);
    }
    let cfg = Config {
        grid: Dim3 {
            x: ((items + 7) / 8) as u32,
            y: 1,
            z: 1,
        },
        block: Dim3 {
            x: 256,
            y: 1,
            z: 1,
        },
        ..Config::default()
    };
    k.m_x3gm.function(name)?.launch(cfg, stream, &mut a)?;
    Ok(())
}

/// dsv41_x3gm_gateup_cuda: Xd of every pass's members; `tables`: tg / tu are int64 pointer tables (ragged).
#[allow(clippy::too_many_arguments)]
pub fn gm_gateup(
    k: &Kernels<'_>,
    stream: &Stream<'_>,
    xg: u64,
    xu: u64,
    tg: u64,
    tu: u64,
    order: u64,
    pe: u64,
    poff: u64,
    pcnt: u64,
    npass: u64,
    ticket: u64,
    svh_g: u64,
    svh_u: u64,
    suh_d: u64,
    xd: u64,
    k_dim: usize,
    n: usize,
    k2: u32,
    shx: bool,
    cfg: usize,
    use_ticket: bool,
    limit: f32,
    tables: bool,
) -> Result<(), X3gmError> {
    let ki = gm_k2_index(k2).ok_or(X3gmError::Unsupported)?;
    if cfg >= GU_TILES.len() {
        return Err(X3gmError::Unsupported);
    }
    gm_check(GmKind::Gu, cfg, k_dim, n)?;
    let mut a = GmArgs {
        x0: xg,
        x1: xu,
        order,
        pe,
        poff,
        pcnt,
        npass,
        ticket,
        sv0: svh_g,
        sv1: svh_u,
        sd: suh_d,
        xd,
        k: k_dim as c_int,
        n: n as c_int,
        limit,
        ..GmArgs::default()
    };
    if tables {
        a.tp0 = tg;
        a.tp1 = tu;
    } else {
        a.t0 = tg;
        a.t1 = tu;
    }
    let xm = if shx { 1 } else { 2 };
    launch_gm(
        &k.m_x3gm,
        &gm_gu_symbol(xm, k2, cfg),
        k.gm_gu[ki][(xm - 1) as usize][cfg],
        k.sms,
        stream,
        a,
        use_ticket,
    )
}

/// dsv41_x3gm_down_cuda: Y (fp32) of every pass's members.
#[allow(clippy::too_many_arguments)]
pub fn gm_down(
    k: &Kernels<'_>,
    stream: &Stream<'_>,
    xd: u64,
    td: u64,
    order: u64,
    pe: u64,
    poff: u64,
    pcnt: u64,
    npass: u64,
    ticket: u64,
    svh_d: u64,
    y: u64,
    k_dim: usize,
    n: usize,
    k2: u32,
    cfg: usize,
    use_ticket: bool,
    tables: bool,
) -> Result<(), X3gmError> {
    let ki = gm_k2_index(k2).ok_or(X3gmError::Unsupported)?;
    if cfg >= DN_TILES.len() {
        return Err(X3gmError::Unsupported);
    }
    gm_check(GmKind::Dn, cfg, k_dim, n)?;
    let mut a = GmArgs {
        x0: xd,
        x1: xd,
        order,
        pe,
        poff,
        pcnt,
        npass,
        ticket,
        sv0: svh_d,
        y,
        k: k_dim as c_int,
        n: n as c_int,
        ..GmArgs::default()
    };
    if tables {
        a.tp0 = td;
        a.tp1 = td;
    } else {
        a.t0 = td;
        a.t1 = td;
    }
    launch_gm(
        &k.m_x3gm,
        &gm_dn_symbol(k2, cfg),
        k.gm_dn[ki][cfg],
        k.sms,
        stream,
        a,
        use_ticket,
    )
}

/// dsv41_x3gm_gateup2_cuda (x3gm v2): Xd of every pass of every width in one launch; `tables`: ragged pointers.
#[allow(clippy::too_many_arguments)]
pub fn gm2_gateup(
    k: &Kernels<'_>,
    stream: &Stream<'_>,
    xg: u64,
    xu: u64,
    tg: u64,
    tu: u64,
    k2e: u64,
    order: u64,
    pe: u64,
    poff: u64,
    pcnt: u64,
    npass: u64,
    ticket: u64,
    svh_g: u64,
    svh_u: u64,
    suh_d: u64,
    xd: u64,
    k_dim: usize,
    n: usize,
    shx: bool,
    cfg: usize,
    use_ticket: bool,
    limit: f32,
    tables: bool,
) -> Result<(), X3gmError> {
    let gu2 = cfg == GU2_CFG && !shx;
    let ci = if gu2 {
        None
    } else {
        Some(
            V2_GU
                .iter()
                .position(|&c| c == cfg)
                .ok_or(X3gmError::Unsupported)?,
        )
    };
    gm_check(GmKind::Gu, cfg, k_dim, n)?;
    let mut a = GmArgs {
        x0: xg,
        x1: xu,
        k2e,
        order,
        pe,
        poff,
        pcnt,
        npass,
        ticket,
        sv0: svh_g,
        sv1: svh_u,
        sd: suh_d,
        xd,
        k: k_dim as c_int,
        n: n as c_int,
        limit,
        ..GmArgs::default()
    };
    if tables {
        a.tp0 = tg;
        a.tp1 = tu;
    } else {
        a.t0 = tg;
        a.t1 = tu;
    }
    if gu2 {
        launch_gm(
            &k.m_x3gm3,
            &gm2_gu_symbol(2, cfg),
            k.gm2_gu2,
            k.sms,
            stream,
            a,
            use_ticket,
        )
    } else {
        let xm = if shx { 1 } else { 2 };
        launch_gm(
            &k.m_x3gm,
            &gm2_gu_symbol(xm, cfg),
            k.gm2_gu[(xm - 1) as usize][ci.unwrap()],
            k.sms,
            stream,
            a,
            use_ticket,
        )
    }
}

/// dsv41_x3gm_down2_cuda (x3gm v2): Y of every pass of every width in one launch; `k2e` the experts' down widths.
#[allow(clippy::too_many_arguments)]
pub fn gm2_down(
    k: &Kernels<'_>,
    stream: &Stream<'_>,
    xd: u64,
    td: u64,
    k2e: u64,
    order: u64,
    pe: u64,
    poff: u64,
    pcnt: u64,
    npass: u64,
    ticket: u64,
    svh_d: u64,
    y: u64,
    k_dim: usize,
    n: usize,
    cfg: usize,
    use_ticket: bool,
    tables: bool,
) -> Result<(), X3gmError> {
    if !V2_DN.contains(&cfg) {
        return Err(X3gmError::Unsupported);
    }
    gm_check(GmKind::Dn, cfg, k_dim, n)?;
    let mut a = GmArgs {
        x0: xd,
        x1: xd,
        k2e,
        order,
        pe,
        poff,
        pcnt,
        npass,
        ticket,
        sv0: svh_d,
        y,
        k: k_dim as c_int,
        n: n as c_int,
        ..GmArgs::default()
    };
    if tables {
        a.tp0 = td;
        a.tp1 = td;
    } else {
        a.t0 = td;
        a.t1 = td;
    }
    launch_gm(
        &k.m_x3gm,
        &gm2_dn_symbol(cfg),
        k.gm2_dn,
        k.sms,
        stream,
        a,
        use_ticket,
    )
}

/// x3gm v3 gate/up (gm3_kernel), variant `v` of V3_VARIANTS (mats 2, its xm): gm2Gateup's arguments and bits.
#[allow(clippy::too_many_arguments)]
pub fn gm3_gateup(
    k: &Kernels<'_>,
    stream: &Stream<'_>,
    v: usize,
    xg: u64,
    xu: u64,
    tg: u64,
    tu: u64,
    k2e: u64,
    order: u64,
    pe: u64,
    poff: u64,
    pcnt: u64,
    npass: u64,
    ticket: u64,
    svh_g: u64,
    svh_u: u64,
    suh_d: u64,
    xd: u64,
    k_dim: usize,
    n: usize,
    shx: bool,
    use_ticket: bool,
    limit: f32,
    tables: bool,
) -> Result<(), X3gmError> {
    let vv = *V3_VARIANTS.get(v).ok_or(X3gmError::Unsupported)?;
    if vv.mats != 2 || vv.xm != if shx { 1 } else { 2 } {
        return Err(X3gmError::Unsupported);
    }
    if (k_dim / 16) % vv.t[2] as usize != 0 || n % 128 != 0 {
        return Err(X3gmError::Shape);
    }
    let mut a = GmArgs {
        x0: xg,
        x1: xu,
        k2e,
        order,
        pe,
        poff,
        pcnt,
        npass,
        ticket,
        sv0: svh_g,
        sv1: svh_u,
        sd: suh_d,
        xd,
        k: k_dim as c_int,
        n: n as c_int,
        limit,
        ..GmArgs::default()
    };
    if tables {
        a.tp0 = tg;
        a.tp1 = tu;
    } else {
        a.t0 = tg;
        a.t1 = tu;
    }
    launch_gm(
        &k.m_x3gm3,
        &gm3_symbol(&vv),
        k.gm3[v],
        k.sms,
        stream,
        a,
        use_ticket,
    )
}

/// x3gm v3 down (gm3_kernel), variant `v` (mats 1): gm2Down's arguments and bits.
#[allow(clippy::too_many_arguments)]
pub fn gm3_down(
    k: &Kernels<'_>,
    stream: &Stream<'_>,
    v: usize,
    xd: u64,
    td: u64,
    k2e: u64,
    order: u64,
    pe: u64,
    poff: u64,
    pcnt: u64,
    npass: u64,
    ticket: u64,
    svh_d: u64,
    y: u64,
    k_dim: usize,
    n: usize,
    use_ticket: bool,
    tables: bool,
) -> Result<(), X3gmError> {
    let vv = *V3_VARIANTS.get(v).ok_or(X3gmError::Unsupported)?;
    if vv.mats != 1 {
        return Err(X3gmError::Unsupported);
    }
    if (k_dim / 16) % vv.t[2] as usize != 0 || n % 128 != 0 {
        return Err(X3gmError::Shape);
    }
    let mut a = GmArgs {
        x0: xd,
        x1: xd,
        k2e,
        order,
        pe,
        poff,
        pcnt,
        npass,
        ticket,
        sv0: svh_d,
        y,
        k: k_dim as c_int,
        n: n as c_int,
        ..GmArgs::default()
    };
    if tables {
        a.tp0 = td;
        a.tp1 = td;
    } else {
        a.t0 = td;
        a.t1 = td;
    }
    launch_gm(
        &k.m_x3gm3,
        &gm3_symbol(&vv),
        k.gm3[v],
        k.sms,
        stream,
        a,
        use_ticket,
    )
}

/// x3gm.plan on the device (x3gm_plan.cu): order [pairs], pe / poff / pcnt [plan_passes], npass [1] in `bm` members.
#[allow(clippy::too_many_arguments)]
pub fn gm_plan(
    k: &Kernels<'_>,
    stream: &Stream<'_>,
    pick: u64,
    pairs: usize,
    e: usize,
    bm: usize,
    order: u64,
    pe: u64,
    poff: u64,
    pcnt: u64,
    npass: u64,
) -> Result<(), X3gmError> {
    if e < 1 || e >= PLAN_MAX_EXPERTS || bm < 1 || pairs < 1 {
        return Err(X3gmError::Shape);
    }
    let mut a = LaunchArgs::new();
    a.add(pick);
    for v in [pairs, e, bm] {
        a.add(v as c_int);
    }
    for v in [order, pe, poff, pcnt, npass] {
        a.add(v);
    }
    let cfg = Config {
        grid: Dim3 { x: 1, y: 1, z: 1 },
        block: Dim3 {
            x: 512,
            y: 1,
            z: 1,
        },
        ..Config::default()
    };
    k.m_plan.function(&k.gm_plan)?.launch(cfg, stream, &mut a)?;
    Ok(())
}

/// dsv41_x3gm_dequant_cuda: W_q [K, N] fp16 through the gm kernels' decode_a (tests).
pub fn gm_dequant(
    k: &Kernels<'_>,
    stream: &Stream<'_>,
    t: u64,
    out: u64,
    k_dim: usize,
    n: usize,
    k2: u32,
) -> Result<(), X3gmError> {
    let ki = gm_k2_index(k2).ok_or(X3gmError::Unsupported)?;
    let mut a = LaunchArgs::new();
    a.add(t);
    a.add(out);
    a.add(n as c_int);
    let cfg = Config {
        grid: Dim3 {
            x: (k_dim / 16) as u32,
            y: (n / 16) as u32,
            z: 1,
        },
        block: Dim3 { x: 32, y: 1, z: 1 },
        ..Config::default()
    };
    k.m_x3gm
        .function(&k.gm_dequant[ki])?
        .launch(cfg, stream, &mut a)?;
    Ok(())
}

/// Routed picks: pk int32 [n, routed] = pick[:, :routed], w6 fp32 = f32(f16(wts[:, :routed])).
pub fn gm_picks(
    k: &Kernels<'_>,
    stream: &Stream<'_>,
    pick: u64,
    wts: u64,
    ld: usize,
    routed: usize,
    n: usize,
    pk: u64,
    w6: u64,
) -> Result<(), X3gmError> {
    let total = n * routed;
    if total == 0 {
        return Ok(());
    }
    let mut a = LaunchArgs::new();
    a.add(pick);
    a.add(wts);
    for v in [ld, routed, n] {
        a.add(v as c_int);
    }
    a.add(pk);
    a.add(w6);
    let cfg = Config {
        grid: Dim3 {
            x: pf_grid(total),
            y: 1,
            z: 1,
        },
        block: Dim3 {
            x: 256,
            y: 1,
            z: 1,
        },
        ..Config::default()
    };
    k.m_pfglue
        .function(&k.gm_picks)?
        .launch(cfg, stream, &mut a)?;
    Ok(())
}

/// One width's picks: out[p] = k2tab[pick[p]] == k2 ? pick[p] : E (the input of gm_plan).
pub fn width_mask(
    k: &Kernels<'_>,
    stream: &Stream<'_>,
    pick: u64,
    p: usize,
    k2tab: u64,
    e: usize,
    k2: u32,
    out: u64,
) -> Result<(), X3gmError> {
    if p == 0 {
        return Ok(());
    }
    let mut a = LaunchArgs::new();
    a.add(pick);
    a.add(p as i64);
    a.add(k2tab);
    a.add(e as c_int);
    a.add(k2 as c_int);
    a.add(out);
    let cfg = Config {
        grid: Dim3 {
            x: pf_grid(p),
            y: 1,
            z: 1,
        },
        block: Dim3 {
            x: 256,
            y: 1,
            z: 1,
        },
        ..Config::default()
    };
    k.m_pfglue
        .function(&k.width_mask)?
        .launch(cfg, stream, &mut a)?;
    Ok(())
}

/// Every expert's width (gate/up and down) must be one gm_kernel / gm2_kernel dispatches, and both present.
pub fn widths_ok(w: [u32; 2]) -> bool {
    w[0] != 0 && w[1] != 0 && (w[0] | w[1]) & !GM_K2S_MASK == 0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GuKernel {
    V1 { k2: u32 },
    Gm2 { cfg: usize, gu2: bool },
    Gm3 { v: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DnKernel {
    V1 { k2: u32 },
    Gm2,
    Gm3 { v: usize },
}

impl GuKernel {
    fn available(self, k: &Kernels<'_>) -> bool {
        match self {
            GuKernel::V1 { k2 } => gm_k2_index(k2).is_some_and(|ki| k.gm_gu[ki][1][CFG_GU].is_some()),
            GuKernel::Gm2 { cfg, gu2 } => {
                if gu2 {
                    k.gm2_gu2.is_some()
                } else {
                    V2_GU
                        .iter()
                        .position(|&c| c == cfg)
                        .is_some_and(|ci| k.gm2_gu[1][ci].is_some())
                }
            }
            GuKernel::Gm3 { v } => k.gm3.get(v).is_some_and(|g| g.is_some()),
        }
    }
}

impl DnKernel {
    fn available(self, k: &Kernels<'_>) -> bool {
        match self {
            DnKernel::V1 { k2 } => gm_k2_index(k2).is_some_and(|ki| k.gm_dn[ki][CFG_DN].is_some()),
            DnKernel::Gm2 => k.gm2_dn.is_some(),
            DnKernel::Gm3 { v } => k.gm3.get(v).is_some_and(|g| g.is_some()),
        }
    }
}

/// The MoE prefill's routed experts through x3gm: gm_picks, rot, ticket zeroing, the plan(s) and the gate/up and down
/// launches of the mode (v1 / v2 / v3), then the slot combine into `out` fp32 [r, D]. Returns true when it ran; false
/// when the shape, widths or loaded kernels do not serve x3gm and the caller runs the old Triton path.
///
/// The Rust prompt routes the shared expert as the last slot of `pick` / `wts` (expert id count - 1, in the same
/// tables and width tables as the routed experts), so `E = ex.count` and `slots = topk + 1` here, unlike the Zig
/// prefill which runs the shared expert as a separate dense projection.
#[allow(clippy::too_many_arguments)]
pub fn prompt(
    k: &Kernels<'_>,
    exk: &exl3_experts::Kernels<'_>,
    stream: &Stream<'_>,
    ex: &Experts,
    sc: &Scratch,
    x: u64,
    x_stride: usize,
    pick: u64,
    wts: u64,
    out: u64,
    r: usize,
    slots: usize,
    limit: f32,
    mode: GmMode,
    v3: bool,
    gu2: bool,
) -> Result<bool, X3gmError> {
    let d = ex.dims as usize;
    let i = ex.width as usize;
    let e = ex.count as usize;
    if r == 0 || slots == 0 || slots > 32 || ex.rest.is_some() || e == 0 || e >= PLAN_MAX_EXPERTS {
        return Ok(false);
    }
    if !ex.gm_gu_same {
        return Ok(false);
    }
    let w = ex.gm_widths;
    if !widths_ok(w) {
        return Ok(false);
    }
    let gu2_on = mode == GmMode::One && gu2 && r >= GU2_ROWS;
    let gu_cfg = if gu2_on { CFG_GU2 } else { CFG_GU };
    if gm_check(GmKind::Gu, gu_cfg, d, i).is_err() || gm_check(GmKind::Dn, CFG_DN, i, d).is_err() {
        return Ok(false);
    }

    // choose and verify the kernels before any launch touches the scratch
    let gu = match mode {
        GmMode::Off => None,
        GmMode::One => {
            if gu2_on {
                Some(GuKernel::Gm2 {
                    cfg: CFG_GU2,
                    gu2: true,
                })
            } else if v3 {
                Some(GuKernel::Gm3 {
                    v: V3_DEFAULT.gu[1],
                })
            } else {
                Some(GuKernel::Gm2 {
                    cfg: CFG_GU,
                    gu2: false,
                })
            }
        }
        GmMode::Split => {
            if v3 {
                Some(GuKernel::Gm3 {
                    v: V3_DEFAULT.gu[1],
                })
            } else {
                Some(GuKernel::Gm2 {
                    cfg: CFG_GU,
                    gu2: false,
                })
            }
        }
    };
    let dn = match mode {
        GmMode::Off => None,
        GmMode::One | GmMode::Split => {
            if v3 {
                Some(DnKernel::Gm3 { v: V3_DEFAULT.dn })
            } else {
                Some(DnKernel::Gm2)
            }
        }
    };
    if let (Some(gu), Some(dn)) = (gu, dn) {
        if !gu.available(k) || !dn.available(k) {
            return Ok(false);
        }
    } else {
        // v1: every width present needs its gm_kernel instance
        for down in 0..2 {
            let mut wd = w[down];
            while wd != 0 {
                let kk = wd.trailing_zeros();
                wd &= wd - 1;
                let ok = if down == 0 {
                    GuKernel::V1 { k2: kk }.available(k)
                } else {
                    DnKernel::V1 { k2: kk }.available(k)
                };
                if !ok {
                    return Ok(false);
                }
            }
        }
    }

    let p = r * slots;
    // gm_picks: pk = pick, w6 = f32(f16(wts)) for the routed slots
    gm_picks(k, stream, pick, wts, slots, slots, r, sc.pk, sc.w6)?;
    // rot: xg / xu [P, D] fp16
    gm_rot(
        k,
        stream,
        DType::Bf16,
        x,
        x_stride,
        sc.pk,
        ex.suh_g,
        ex.suh_u,
        sc.xg,
        sc.xu,
        d,
        slots,
        p,
        2,
    )?;
    k.zero_ticket(stream, sc.ticket)?;

    match mode {
        GmMode::Off => {
            let mut j = 0usize;
            for down in 0..2 {
                let mut wd = w[down];
                while wd != 0 {
                    let k2 = wd.trailing_zeros();
                    wd &= wd - 1;
                    let k2tab = if down == 0 { ex.gate_k2 } else { ex.down_k2 };
                    width_mask(k, stream, sc.pk, p, k2tab, e, k2, sc.masked)?;
                    gm_plan(
                        k,
                        stream,
                        sc.masked,
                        p,
                        e,
                        BM,
                        sc.order,
                        sc.pe,
                        sc.poff,
                        sc.pcnt,
                        sc.npass,
                    )?;
                    let ticket =
                        sc.ticket + (j + if down == 1 { MAX_WIDTHS } else { 0 }) as u64 * 4;
                    if down == 0 {
                        gm_gateup(
                            k,
                            stream,
                            sc.xg,
                            sc.xu,
                            ex.gate_ptr,
                            ex.up_ptr,
                            sc.order,
                            sc.pe,
                            sc.poff,
                            sc.pcnt,
                            sc.npass,
                            ticket,
                            ex.svh_g,
                            ex.svh_u,
                            ex.suh_d,
                            sc.xd,
                            d,
                            i,
                            k2,
                            false,
                            CFG_GU,
                            true,
                            limit,
                            true,
                        )?;
                    } else {
                        gm_down(
                            k,
                            stream,
                            sc.xd,
                            ex.down_ptr,
                            sc.order,
                            sc.pe,
                            sc.poff,
                            sc.pcnt,
                            sc.npass,
                            ticket,
                            ex.svh_d,
                            sc.y,
                            i,
                            d,
                            k2,
                            CFG_DN,
                            true,
                            true,
                        )?;
                    }
                    j += 1;
                }
            }
        }
        GmMode::One => {
            gm_plan(
                k,
                stream,
                sc.pk,
                p,
                e,
                BM,
                sc.order,
                sc.pe,
                sc.poff,
                sc.pcnt,
                sc.npass,
            )?;
            let ticket_gu = sc.ticket;
            let ticket_dn = sc.ticket + MAX_WIDTHS as u64 * 4;
            if gu2_on {
                gm_plan(
                    k,
                    stream,
                    sc.pk,
                    p,
                    e,
                    BM2,
                    sc.order2,
                    sc.pe2,
                    sc.poff2,
                    sc.pcnt2,
                    sc.npass2,
                )?;
                gm2_gateup(
                    k,
                    stream,
                    sc.xg,
                    sc.xu,
                    ex.gate_ptr,
                    ex.up_ptr,
                    ex.gate_k2,
                    sc.order2,
                    sc.pe2,
                    sc.poff2,
                    sc.pcnt2,
                    sc.npass2,
                    ticket_gu,
                    ex.svh_g,
                    ex.svh_u,
                    ex.suh_d,
                    sc.xd,
                    d,
                    i,
                    false,
                    CFG_GU2,
                    true,
                    limit,
                    true,
                )?;
            } else if v3 {
                gm3_gateup(
                    k,
                    stream,
                    V3_DEFAULT.gu[1],
                    sc.xg,
                    sc.xu,
                    ex.gate_ptr,
                    ex.up_ptr,
                    ex.gate_k2,
                    sc.order,
                    sc.pe,
                    sc.poff,
                    sc.pcnt,
                    sc.npass,
                    ticket_gu,
                    ex.svh_g,
                    ex.svh_u,
                    ex.suh_d,
                    sc.xd,
                    d,
                    i,
                    false,
                    true,
                    limit,
                    true,
                )?;
            } else {
                gm2_gateup(
                    k,
                    stream,
                    sc.xg,
                    sc.xu,
                    ex.gate_ptr,
                    ex.up_ptr,
                    ex.gate_k2,
                    sc.order,
                    sc.pe,
                    sc.poff,
                    sc.pcnt,
                    sc.npass,
                    ticket_gu,
                    ex.svh_g,
                    ex.svh_u,
                    ex.suh_d,
                    sc.xd,
                    d,
                    i,
                    false,
                    CFG_GU,
                    true,
                    limit,
                    true,
                )?;
            }
            if v3 {
                gm3_down(
                    k,
                    stream,
                    V3_DEFAULT.dn,
                    sc.xd,
                    ex.down_ptr,
                    ex.down_k2,
                    sc.order,
                    sc.pe,
                    sc.poff,
                    sc.pcnt,
                    sc.npass,
                    ticket_dn,
                    ex.svh_d,
                    sc.y,
                    i,
                    d,
                    true,
                    true,
                )?;
            } else {
                gm2_down(
                    k,
                    stream,
                    sc.xd,
                    ex.down_ptr,
                    ex.down_k2,
                    sc.order,
                    sc.pe,
                    sc.poff,
                    sc.pcnt,
                    sc.npass,
                    ticket_dn,
                    ex.svh_d,
                    sc.y,
                    i,
                    d,
                    CFG_DN,
                    true,
                    true,
                )?;
            }
        }
        GmMode::Split => {
            let mut j = 0usize;
            for down in 0..2 {
                let mut wd = w[down];
                while wd != 0 {
                    let k2 = wd.trailing_zeros();
                    wd &= wd - 1;
                    let k2tab = if down == 0 { ex.gate_k2 } else { ex.down_k2 };
                    width_mask(k, stream, sc.pk, p, k2tab, e, k2, sc.masked)?;
                    gm_plan(
                        k,
                        stream,
                        sc.masked,
                        p,
                        e,
                        BM,
                        sc.order,
                        sc.pe,
                        sc.poff,
                        sc.pcnt,
                        sc.npass,
                    )?;
                    let ticket =
                        sc.ticket + (j + if down == 1 { MAX_WIDTHS } else { 0 }) as u64 * 4;
                    if down == 0 {
                        if v3 {
                            gm3_gateup(
                                k,
                                stream,
                                V3_DEFAULT.gu[1],
                                sc.xg,
                                sc.xu,
                                ex.gate_ptr,
                                ex.up_ptr,
                                ex.gate_k2,
                                sc.order,
                                sc.pe,
                                sc.poff,
                                sc.pcnt,
                                sc.npass,
                                ticket,
                                ex.svh_g,
                                ex.svh_u,
                                ex.suh_d,
                                sc.xd,
                                d,
                                i,
                                false,
                                true,
                                limit,
                                true,
                            )?;
                        } else {
                            gm2_gateup(
                                k,
                                stream,
                                sc.xg,
                                sc.xu,
                                ex.gate_ptr,
                                ex.up_ptr,
                                ex.gate_k2,
                                sc.order,
                                sc.pe,
                                sc.poff,
                                sc.pcnt,
                                sc.npass,
                                ticket,
                                ex.svh_g,
                                ex.svh_u,
                                ex.suh_d,
                                sc.xd,
                                d,
                                i,
                                false,
                                CFG_GU,
                                true,
                                limit,
                                true,
                            )?;
                        }
                    } else if v3 {
                        gm3_down(
                            k,
                            stream,
                            V3_DEFAULT.dn,
                            sc.xd,
                            ex.down_ptr,
                            ex.down_k2,
                            sc.order,
                            sc.pe,
                            sc.poff,
                            sc.pcnt,
                            sc.npass,
                            ticket,
                            ex.svh_d,
                            sc.y,
                            i,
                            d,
                            true,
                            true,
                        )?;
                    } else {
                        gm2_down(
                            k,
                            stream,
                            sc.xd,
                            ex.down_ptr,
                            ex.down_k2,
                            sc.order,
                            sc.pe,
                            sc.poff,
                            sc.pcnt,
                            sc.npass,
                            ticket,
                            ex.svh_d,
                            sc.y,
                            i,
                            d,
                            CFG_DN,
                            true,
                            true,
                        )?;
                    }
                    j += 1;
                }
            }
        }
    }

    exl3_experts::combine(exk, stream, sc.y, sc.w6, out, r, d, slots)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn x3gm_args_layout_matches_the_kernel_struct() {
        assert_eq!(std::mem::size_of::<GmArgs>(), 160);
        assert_eq!(std::mem::offset_of!(GmArgs, k2e), 48);
        assert_eq!(std::mem::offset_of!(GmArgs, k), 144);
        assert_eq!(std::mem::offset_of!(GmArgs, limit), 152);
        let a = GmArgs::default();
        assert_eq!((a.x0, a.k, a.n, a.limit), (0, 0, 0, 0.0));
    }

    #[test]
    fn x3gm_shapes_match_the_laid_out_ring() {
        // G6 gate/up cfg 0 at K2 6, one input: 3 x (64 x 64 x 2 + 2 x 4 x 8 x 24 x 4), 256 threads
        let s = GmShape::of(2, 1, 6, GU_TILES[0]);
        assert_eq!(s.threads, 256);
        assert_eq!(s.smem, 3 * (64 * 64 * 2 + 2 * 4 * 8 * 24 * 4));
        assert_eq!(GmShape::of(2, 2, 10, GU_TILES[1]).threads, 256);
        // v2: gate/up cfg 0 one input keeps two CTAs an SM inside sm_121's budget
        let s = gm2_shape(2, 1, GU_TILES[0]);
        assert_eq!(s.threads, 256);
        assert!(2 * (s.smem as usize + 1536) <= 102400);
        // v2 GU2: 512 threads, every width's ring inside sm_121's opt-in memory (with its static rows)
        let s = gm2_shape(2, 2, GU_TILES[GU2_CFG]);
        assert_eq!(s.threads, 512);
        assert!(s.smem > 0 && gm_smem_bytes(GU_TILES[GU2_CFG], 2, 2, 10) <= GM_SMEM_MAX);
        // v3 variants: all inside the opt-in budget
        for v in V3_VARIANTS {
            let s = gm2_shape(v.mats, v.xm, v.t);
            assert!(s.threads > 0 && s.smem > 0);
            assert!((s.smem as usize) < GM_SMEM_MAX);
        }
    }

    #[test]
    fn x3gm_symbols_mangle_like_the_compiled_kernels() {
        assert_eq!(
            gm2_gu_symbol(2, GU2_CFG),
            "_ZN10dsv41_x3gm10gm2_kernelILi2ELi2ELi1ELi16ELi2ELi4ELi4EEEvNS_4ArgsE"
        );
        assert_eq!(
            gm2_gu_symbol(2, 1),
            "_ZN10dsv41_x3gm10gm2_kernelILi2ELi2ELi2ELi8ELi2ELi4ELi4EEEvNS_4ArgsE"
        );
        assert_eq!(
            gm2_dn_symbol(0),
            "_ZN10dsv41_x3gm10gm2_kernelILi1ELi1ELi2ELi8ELi4ELi4ELi8EEEvNS_4ArgsE"
        );
        assert_eq!(
            gm3_symbol(&V3_VARIANTS[1]),
            "_ZN10dsv41_x3gm10gm3_kernelILi2ELi2ELi2ELi8ELi2ELi4ELi4ELi1EEEvNS_4ArgsE"
        );
        assert_eq!(
            gm3_symbol(&V3_VARIANTS[9]),
            "_ZN10dsv41_x3gm10gm3_kernelILi1ELi1ELi1ELi8ELi4ELi4ELi8ELi1EEEvNS_4ArgsE"
        );
        assert_eq!(
            gm_gu_symbol(2, 6, 1),
            "_ZN10dsv41_x3gm9gm_kernelILi2ELi2ELi6ELi2ELi8ELi2ELi4ELi4EEEvNS_4ArgsE"
        );
        assert_eq!(
            gm_dn_symbol(10, 0),
            "_ZN10dsv41_x3gm9gm_kernelILi1ELi1ELi10ELi2ELi8ELi4ELi4ELi8EEEvNS_4ArgsE"
        );
        assert_eq!(
            gm_dequant_symbol(6),
            "_ZN10dsv41_x3gm14dequant_kernelILi6EEEvPKjP6__halfi"
        );
        assert_eq!(
            rot_symbol(true, 2),
            "_ZN10dsv41_x3gm10rot_kernelI13__nv_bfloat16Li2EEEvPKT_iPKiPK6__halfS9_PS7_SA_iii"
        );
        assert_eq!(
            rot_symbol(false, 1),
            "_ZN10dsv41_x3gm10rot_kernelI6__halfLi1EEEvPKT_iPKiPKS1_S8_PS1_S9_iii"
        );
        assert_eq!(
            GM_PLAN_SYMBOL,
            "_ZN15dsv41_x3gm_plan11plan_kernelEPKiiiiPiS2_S2_S2_S2_"
        );
        assert_eq!(
            GM_PICKS_SYMBOL,
            "_ZN12dsv41_pfglue15gm_picks_kernelEPKiPKfiiiPiPf"
        );
        assert_eq!(
            WIDTH_MASK_SYMBOL,
            "_ZN12dsv41_pfglue17width_mask_kernelEPKixS1_iiPi"
        );
    }

    #[test]
    fn x3gm_v3_variants_and_tables() {
        assert_eq!(v3_of(2, 2), vec![0, 1, 2, 3]);
        assert_eq!(v3_of(2, 1), vec![4, 5]);
        assert_eq!(v3_of(1, 1), vec![6, 7, 8, 9, 10]);
        assert!(v3_of(1, 2).is_empty());
        assert_eq!(V3_DEFAULT.gu, [4, 1]);
        assert_eq!(V3_DEFAULT.dn, 9);
        // the served default variants match the projection's xm
        assert_eq!(V3_VARIANTS[V3_DEFAULT.gu[1]].mats, 2);
        assert_eq!(V3_VARIANTS[V3_DEFAULT.gu[1]].xm, 2);
        assert_eq!(V3_VARIANTS[V3_DEFAULT.dn].mats, 1);
        assert_eq!(gm_k2_index(10), Some(6));
        assert_eq!(gm_k2_index(9), None);
    }

    #[test]
    fn x3gm_checks_shapes_fits_and_passes() {
        // TP2 DeepSeek-V4.1: D 5120, I 1152, 385 experts (the shared one last), 7 slots
        assert_eq!(gm_check(GmKind::Gu, CFG_GU, 5120, 1152), Ok(()));
        assert_eq!(gm_check(GmKind::Gu, CFG_GU2, 5120, 1152), Ok(()));
        assert_eq!(gm_check(GmKind::Dn, CFG_DN, 1152, 5120), Ok(()));
        assert_eq!(gm_check(GmKind::Gu, CFG_GU, 5120 + 16, 1152), Err(X3gmError::Shape));
        assert_eq!(gm_check(GmKind::Gu, CFG_GU, 5120, 1152 - 64), Err(X3gmError::Shape));
        assert_eq!(gm_check(GmKind::Dn, CFG_DN, 1152 - 16, 5120), Err(X3gmError::Shape));
        assert_eq!(gm_check(GmKind::Gu, 99, 5120, 1152), Err(X3gmError::Unsupported));
        assert!(gm_fits(GmKind::Gu, 0, 10, 1));
        assert!(!gm_fits(GmKind::Gu, 3, 10, 2));
        assert_eq!(gm_members(GmKind::Dn, 2), 128);
        assert_eq!(gm_members(GmKind::Gu, 0), 64);
        // plan table lengths: 2048 rows x 7 slots = 14336 pairs over 385 experts
        assert_eq!(plan_passes(14336, 385, BM), 14336 / 64 + 385 + 1);
        assert_eq!(plan_passes(14336, 385, BM2), 14336 / 128 + 385 + 1);
        assert_eq!(plan_passes(0, 385, BM), 386);
    }

    #[test]
    fn x3gm_widths_bitmask_and_mode_parse() {
        // layer 0's experts: K2 6 and 8 routed, shared 10 (from the checkpoint's trellis widths)
        let w = [(1u32 << 6) | (1 << 8) | (1 << 10), (1 << 6) | (1 << 8) | (1 << 10)];
        assert!(widths_ok(w));
        assert!(widths_ok([1 << 6, 1 << 10]));
        // width 2 or 9 is not a gm width; a missing projection refuses
        assert!(!widths_ok([1 << 2, 1 << 10]));
        assert!(!widths_ok([1 << 6, 1 << 9]));
        assert!(!widths_ok([0, 1 << 6]));
        assert!(!widths_ok([1 << 6, 0]));
        assert_eq!(GmMode::parse(None), Some(GmMode::One));
        assert_eq!(GmMode::parse(Some("1")), Some(GmMode::One));
        assert_eq!(GmMode::parse(Some(" 0 ")), Some(GmMode::Off));
        assert_eq!(GmMode::parse(Some("")), Some(GmMode::One));
        assert_eq!(GmMode::parse(Some("split")), Some(GmMode::Split));
        assert_eq!(GmMode::parse(Some("2")), None);
        assert_eq!(GmMode::default(), GmMode::One);
    }
}
