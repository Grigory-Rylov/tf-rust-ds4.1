//! The native CUDA MoE router (`deepseek_v41/router_gemv.cu`, the served Zig's `dsv41_router_gemv` image): the gate
//! GEMV + bias + top-K + the folded top-p prune in one launch, with the narrow kernel for up to 16 rows and the
//! tiled `gemv_kernel` beyond.
//!
//! Mirrors `router_gemv.cu`'s `Args` / `Prune`, `select_row`, `prune_row`, `prune_pass`, `routerCfg` and the
//! instantiations its `dispatch()` launches. The kernel expects the gate weight in **bf16** (`widen8` widens bf16 to
//! fp32 exactly), while the Rust engine's Triton router reads the fp16 gate (`weights::Layer::gate_w`); the model
//! builds `gate_w_bf16` (fp16 -> fp32 -> bf16 round-to-nearest-even, as the Zig named pack does) for this path.
//!
//! The pure parts (ABI layouts, config selection, the prune and selection rules) are testable without a device.

use crate::cuda_abi::Dim3;
use crate::cuda_driver::{CudaError, Driver};
use crate::cuda_launch::{Args as LaunchArgs, Config};
use crate::cuda_runtime::{Module, Stream};

/// The gate's width: `D = 32 * 8 * NV` with `NV = 20` (the kernel's `D`).
pub const D: usize = 5120;
/// The kernel's `EPL * 32`: at most 512 experts (16 per lane).
pub const E_MAX: usize = 512;
/// The kernel's `KMAX`: top-k at most 8.
pub const K_MAX: usize = 8;
/// The kernel's `GE_MAX`: table entries the folded grouping takes (unused here: `group = 0`).
pub const GE_MAX: usize = 512;
/// The decode window's rows at most (`round::MAX_ROWS`): beyond it the caller keeps the Triton route.
pub const MAX_ROWS: usize = 64;
/// The kernel's `PICKS_MAX = 16 * (KMAX + 1)`: the tail's picks.
pub const PICKS_MAX: usize = 16 * (K_MAX + 1);
/// The kernel's `GROUP_INTS`: the narrow kernel's shared-memory union size.
pub const GROUP_INTS: usize = PICKS_MAX + 2 * GE_MAX + PICKS_MAX + 8;
/// `cnt` entries the engine allocates (`s.router.cnt` in the Zig: 128 int32, 0 between launches).
pub const CNT_MAX: usize = 128;

/// `router_gemv.cu`'s `Prune` (32 bytes): the top-p prune rule folded into the selection (`on = 0`: off).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Prune {
    pub min_w: f32,
    pub topp: f32,
    pub scale: f32,
    pub min_k: i32,
    pub orig: i32,
    pub drop: i32,
    pub dup: i32,
    pub on: i32,
}

/// `router_gemv.cu`'s `Args` (168 bytes), passed to the kernel by value.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Args {
    pub x: u64,
    pub xs: i64,
    pub w: u64,
    pub bias: u64,
    pub pick: u64,
    pub wts: u64,
    pub lg: u64,
    pub cnt: u64,
    pub r: i32,
    pub e: i32,
    pub k: i32,
    pub slots: i32,
    pub select: i32,
    pub scale: f32,
    pub kit: i32,
    pub anchor_stride: i32,
    pub gid: u64,
    pub gcnt: u64,
    pub gmem: u64,
    pub ge: i32,
    pub maxm: i32,
    pub group: i32,
    pub prune: Prune,
    pub eps: f32,
}

const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(size_of::<Prune>() == 32);
    assert!(align_of::<Prune>() == 4);
    assert!(offset_of!(Prune, min_w) == 0);
    assert!(offset_of!(Prune, topp) == 4);
    assert!(offset_of!(Prune, scale) == 8);
    assert!(offset_of!(Prune, min_k) == 12);
    assert!(offset_of!(Prune, orig) == 16);
    assert!(offset_of!(Prune, drop) == 20);
    assert!(offset_of!(Prune, dup) == 24);
    assert!(offset_of!(Prune, on) == 28);

    assert!(size_of::<Args>() == 168);
    assert!(align_of::<Args>() == 8);
    assert!(offset_of!(Args, x) == 0);
    assert!(offset_of!(Args, xs) == 8);
    assert!(offset_of!(Args, w) == 16);
    assert!(offset_of!(Args, bias) == 24);
    assert!(offset_of!(Args, pick) == 32);
    assert!(offset_of!(Args, wts) == 40);
    assert!(offset_of!(Args, lg) == 48);
    assert!(offset_of!(Args, cnt) == 56);
    assert!(offset_of!(Args, r) == 64);
    assert!(offset_of!(Args, e) == 68);
    assert!(offset_of!(Args, k) == 72);
    assert!(offset_of!(Args, slots) == 76);
    assert!(offset_of!(Args, select) == 80);
    assert!(offset_of!(Args, scale) == 84);
    assert!(offset_of!(Args, kit) == 88);
    assert!(offset_of!(Args, anchor_stride) == 92);
    assert!(offset_of!(Args, gid) == 96);
    assert!(offset_of!(Args, gcnt) == 104);
    assert!(offset_of!(Args, gmem) == 112);
    assert!(offset_of!(Args, ge) == 120);
    assert!(offset_of!(Args, maxm) == 124);
    assert!(offset_of!(Args, group) == 128);
    assert!(offset_of!(Args, prune) == 132);
    assert!(offset_of!(Args, eps) == 164);
};

/// `TF_DSV41_ROUTER` (gemv | triton | auto): the decode MoE's router. `auto` follows the default below (and always
/// takes gemv when the top-p prune is requested, since the Triton route has no prune).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RouterMode {
    #[default]
    Auto,
    Triton,
    Gemv,
}

impl RouterMode {
    pub fn parse(raw: Option<&str>) -> Option<RouterMode> {
        match raw.map(str::trim) {
            None | Some("") | Some("auto") => Some(RouterMode::Auto),
            Some("gemv") => Some(RouterMode::Gemv),
            Some("triton") => Some(RouterMode::Triton),
            _ => None,
        }
    }
}

/// The no-prune default of `TF_DSV41_ROUTER` unset: true takes the native gemv router, false the Triton
/// `rowmm_gate` + `route` path. False: the gemv router is at parity in picks (`tests/router_parity.rs`: 1332 rows
/// over nine layers' real gate weights, 0 pick differences, max |wts diff| 1.2e-7) but costs twice the Triton
/// route's `m_rt` (2.55 vs 1.27 ms/round at C=4, measured `PROFILE=2`), so `auto` takes Triton unless the top-p
/// prune is requested (the prune lives in the gemv kernel). `TF_DSV41_ROUTER=gemv` forces it.
pub const DEFAULT_GEMV: bool = false;

/// Whether the decode MoE takes the native router: explicit gemv, never explicit triton, and `auto` when the default
/// is gemv or the prune is requested (the Triton route has no prune).
pub fn use_gemv(mode: RouterMode, default_gemv: bool, prune_requested: bool) -> bool {
    match mode {
        RouterMode::Gemv => true,
        RouterMode::Triton => false,
        RouterMode::Auto => default_gemv || prune_requested,
    }
}

/// `routerCfg(n)` of `block_wide.zig`: (row tile, warps, experts a warp); narrow (ew = 0) up to 16 rows, the
/// prefill config beyond.
pub fn router_cfg(n: usize) -> [u32; 3] {
    if n > 16 {
        return [16, 8, 2];
    }
    match n {
        1 => [1, 4, 0],
        2 => [2, 4, 0],
        3 => [3, 4, 0],
        4 => [4, 8, 0],
        5 => [5, 8, 0],
        6 => [6, 8, 0],
        7 | 8 => [8, 8, 0],
        9 => [9, 2, 0],
        10 => [10, 2, 0],
        11 | 12 => [12, 2, 0],
        _ => [16, 2, 0],
    }
}

/// The mangled kernel symbols of the `(rt, nw, ew)` configurations `router_cfg` selects, as `cuobjdump --list-text`
/// shows them in the built fatbin.
pub const KERNEL_NAMES: [&str; 12] = [
    "_ZN8dsv41_rg13narrow_kernelILi1ELi4EEEvNS_4ArgsE",
    "_ZN8dsv41_rg13narrow_kernelILi2ELi4EEEvNS_4ArgsE",
    "_ZN8dsv41_rg13narrow_kernelILi3ELi4EEEvNS_4ArgsE",
    "_ZN8dsv41_rg13narrow_kernelILi4ELi8EEEvNS_4ArgsE",
    "_ZN8dsv41_rg13narrow_kernelILi5ELi8EEEvNS_4ArgsE",
    "_ZN8dsv41_rg13narrow_kernelILi6ELi8EEEvNS_4ArgsE",
    "_ZN8dsv41_rg13narrow_kernelILi8ELi8EEEvNS_4ArgsE",
    "_ZN8dsv41_rg13narrow_kernelILi9ELi2EEEvNS_4ArgsE",
    "_ZN8dsv41_rg13narrow_kernelILi10ELi2EEEvNS_4ArgsE",
    "_ZN8dsv41_rg13narrow_kernelILi12ELi2EEEvNS_4ArgsE",
    "_ZN8dsv41_rg13narrow_kernelILi16ELi2EEEvNS_4ArgsE",
    "_ZN8dsv41_rg11gemv_kernelILi16ELi8ELi2EEEvNS_4ArgsE",
];

/// The mangled symbol of one `(rt, nw, ew)` instance.
pub fn kernel_name(rt: u32, nw: u32, ew: u32) -> Option<&'static str> {
    let name = match (rt, nw, ew) {
        (1, 4, 0) => KERNEL_NAMES[0],
        (2, 4, 0) => KERNEL_NAMES[1],
        (3, 4, 0) => KERNEL_NAMES[2],
        (4, 8, 0) => KERNEL_NAMES[3],
        (5, 8, 0) => KERNEL_NAMES[4],
        (6, 8, 0) => KERNEL_NAMES[5],
        (8, 8, 0) => KERNEL_NAMES[6],
        (9, 2, 0) => KERNEL_NAMES[7],
        (10, 2, 0) => KERNEL_NAMES[8],
        (12, 2, 0) => KERNEL_NAMES[9],
        (16, 2, 0) => KERNEL_NAMES[10],
        (16, 8, 2) => KERNEL_NAMES[11],
        _ => return None,
    };
    Some(name)
}

/// The kernel's grid: `(ceil(E / (NW * EW)), ceil(R / RT))` with `EW = 0` narrow (one expert a warp).
pub fn launch_grid(rows: usize, experts: usize, rt: u32, nw: u32, ew: u32) -> (u32, u32) {
    let per = if ew == 0 { nw } else { nw * ew };
    let gx = (experts as u64).div_ceil(per as u64) as u32;
    let gy = (rows as u64).div_ceil(rt as u64) as u32;
    (gx.max(1), gy.max(1))
}

#[derive(thiserror::Error, Clone, Debug, PartialEq, Eq)]
pub enum RouterError {
    #[error("missing router kernel symbol {name}")]
    MissingFunction { name: String },
    #[error("router_gemv: unsupported shape: {0}")]
    UnsupportedShape(&'static str),
    #[error("router_gemv: no instance (rt {rt}, nw {nw}, ew {ew})")]
    UnsupportedConfig { rt: u32, nw: u32, ew: u32 },
    #[error("CUDA error: {0:?}")]
    Cuda(#[from] CudaError),
}

/// The shape gate of the decode MoE's router: D 5120, at most 512 routed experts, top-k at most 8, the shared slot
/// last (`slots = topk + 1`), the expert table `experts + 1` rows (the shared expert id is `experts`), and a decode
/// window's rows (`<= 64`). Returns the launch config `routerCfg(rows)`; any refusal falls back to Triton.
pub fn plan(
    rows: usize,
    experts: usize,
    topk: usize,
    slots: usize,
    hidden: usize,
    x_stride: usize,
    table: usize,
) -> Result<[u32; 3], RouterError> {
    if hidden != D || x_stride != D {
        return Err(RouterError::UnsupportedShape("gate width must be 5120"));
    }
    if rows == 0 || rows > MAX_ROWS {
        return Err(RouterError::UnsupportedShape("rows outside the decode window"));
    }
    if experts == 0 || experts > E_MAX {
        return Err(RouterError::UnsupportedShape("experts outside 1..=512"));
    }
    if topk == 0 || topk > K_MAX || topk > experts {
        return Err(RouterError::UnsupportedShape("top-k outside 1..=8"));
    }
    if slots != topk + 1 {
        return Err(RouterError::UnsupportedShape("slots must be topk + 1 (shared last)"));
    }
    if table != experts + 1 {
        return Err(RouterError::UnsupportedShape(
            "expert table must hold the routed experts and the shared one",
        ));
    }
    let cfg = router_cfg(rows);
    let gy = rows.div_ceil(cfg[0] as usize);
    if gy > CNT_MAX {
        return Err(RouterError::UnsupportedShape("row tiles exceed the counter buffer"));
    }
    Ok(cfg)
}

/// The router kernels loaded from the `router_gemv` fatbin.
pub struct Kernels<'a> {
    pub module: Module<'a>,
}

impl<'a> Kernels<'a> {
    /// Loads the fatbin and resolves every instance `router_cfg` can select; a missing symbol refuses the module
    /// (the caller falls back to Triton).
    pub fn load(d: &'a Driver, image: &[u8]) -> Result<Self, RouterError> {
        let module = Module::load(d, image)?;
        for name in KERNEL_NAMES {
            module.function(name).map_err(|e| match e {
                CudaError::NotFound => RouterError::MissingFunction {
                    name: name.to_string(),
                },
                e => RouterError::Cuda(e),
            })?;
        }
        Ok(Self { module })
    }

    /// Launches the instance `router_cfg(rows)` selects with the `Args` struct by value.
    pub fn launch(&self, s: &Stream<'_>, a: &Args, cfg: [u32; 3]) -> Result<(), RouterError> {
        let [rt, nw, ew] = cfg;
        let name = kernel_name(rt, nw, ew).ok_or(RouterError::UnsupportedConfig { rt, nw, ew })?;
        let f = self.module.function(name).map_err(|e| match e {
            CudaError::NotFound => RouterError::MissingFunction {
                name: name.to_string(),
            },
            e => RouterError::Cuda(e),
        })?;
        let (gx, gy) = launch_grid(a.r as usize, a.e as usize, rt, nw, ew);
        let mut args = LaunchArgs::new();
        args.add(*a);
        let config = Config {
            grid: Dim3 { x: gx, y: gy, z: 1 },
            block: Dim3 {
                x: nw * 32,
                y: 1,
                z: 1,
            },
            ..Config::default()
        };
        f.launch(config, s, &mut args)?;
        Ok(())
    }
}

/// `tf_dsv41_router_gemv_v2.route` for the decode MoE: x [R, 5120] bf16, gate [E, 5120] bf16, bias [E] fp32,
/// pick [R, slots] i32, wts [R, slots] fp32 (the shared expert last), logits [R, E] fp32 scratch (the caller's
/// `rd.gl` chunk-sum buffer is large enough), cnt [>= ceil(R / rt)] int32 zero between launches, and the prune rule.
///
/// The gate GEMV, bias add, top-K, shared slot and (when `prune.on`) the prune + kit rounding are the kernel's.
/// `kit = true` rounds the routed weights to fp16 (`__half2float(__float2half_rn(w))`), before the prune when the
/// prune is off and after it when the prune is on, as `select_row` / `prune_pass` do.
#[allow(clippy::too_many_arguments)]
pub fn route(
    k: &Kernels<'_>,
    s: &Stream<'_>,
    x: u64,
    xs: usize,
    gate: u64,
    bias: u64,
    pick: u64,
    wts: u64,
    logits: u64,
    cnt: u64,
    rows: usize,
    experts: usize,
    topk: usize,
    slots: usize,
    scale: f32,
    kit: bool,
    prune: Prune,
    eps: f32,
) -> Result<(), RouterError> {
    if xs != D {
        return Err(RouterError::UnsupportedShape("x row stride must be D = 5120"));
    }
    if rows == 0 || rows > MAX_ROWS {
        return Err(RouterError::UnsupportedShape("rows outside the decode window"));
    }
    if experts == 0 || experts > E_MAX {
        return Err(RouterError::UnsupportedShape("experts outside 1..=512"));
    }
    if topk == 0 || topk > K_MAX || topk > experts {
        return Err(RouterError::UnsupportedShape("top-k outside 1..=8"));
    }
    if slots != topk && slots != topk + 1 {
        return Err(RouterError::UnsupportedShape("slots must be topk or topk + 1"));
    }
    if x == 0 || gate == 0 || bias == 0 || pick == 0 || wts == 0 || logits == 0 || cnt == 0 {
        return Err(RouterError::UnsupportedShape("null router buffer"));
    }
    if x % 16 != 0 || gate % 16 != 0 || xs % 8 != 0 {
        return Err(RouterError::UnsupportedShape(
            "x and gate rows must be 16-byte aligned",
        ));
    }
    if prune.on != 0 {
        if !(prune.topp.is_finite() && prune.topp >= 0.0 && prune.topp <= 1.0) {
            return Err(RouterError::UnsupportedShape("prune.topp outside 0..=1"));
        }
        if prune.min_k < 0 || prune.min_k as usize > topk {
            return Err(RouterError::UnsupportedShape("prune.min_k outside 0..=topk"));
        }
        // Dropped slots must be outside the expert table: the kernel's convention is `drop = Et` (the table size,
        // experts + 1), and a negative drop (-1) is ignored too. Never the shared expert id (experts) or a routed id.
        if prune.drop >= 0 && prune.drop <= experts as i32 {
            return Err(RouterError::UnsupportedShape(
                "prune.drop aliases a routed or shared expert",
            ));
        }
    }
    let cfg = router_cfg(rows);
    let gy = rows.div_ceil(cfg[0] as usize);
    if gy > CNT_MAX {
        return Err(RouterError::UnsupportedShape("row tiles exceed the counter buffer"));
    }
    let a = Args {
        x,
        xs: xs as i64,
        w: gate,
        bias,
        pick,
        wts,
        lg: logits,
        cnt,
        r: rows as i32,
        e: experts as i32,
        k: topk as i32,
        slots: slots as i32,
        select: 1,
        scale,
        kit: i32::from(kit),
        anchor_stride: 0,
        gid: 0,
        gcnt: 0,
        gmem: 0,
        ge: 0,
        maxm: 0,
        group: 0,
        prune,
        eps,
    };
    k.launch(s, &a, cfg)
}

/// fp32 -> fp16 -> fp32 (round to nearest even), as the kernel's `__half2float(__float2half_rn(x))`.
pub fn f16_round(x: f32) -> f32 {
    crate::weights::named::f16_widen(crate::weights::narrow_half(x))
}

/// The kernel's safe softplus (`router_gemv.cu`), operation for operation.
pub fn softplus(z: f32) -> f32 {
    let e = z.min(20.0).exp();
    if z > 20.0 {
        return z;
    }
    if z < -10.0 {
        return e - (0.5 * (e * e));
    }
    (1.0 + e).ln()
}

/// `prune_row`: the top-p prune of one row's `k` routed weights, its operations in order. Kept weights are
/// renormalized (`scale * w / ks`) unless `orig` is set; dropped slots get `w = 0` and `pick = drop` (`dup`: the
/// top expert's id). A row that keeps all `k` slots is left untouched (no renormalization).
pub fn prune_row(p: &Prune, k: usize, w: &mut [f32; K_MAX], pick: &mut [i32; K_MAX]) {
    let mut total = 0.0f32;
    for i in 0..k {
        total += w[i];
    }
    let mut f = [0.0f32; K_MAX];
    for i in 0..k {
        f[i] = w[i] / total;
    }
    let mut rank = [0i32; K_MAX];
    for i in 0..k {
        rank[i] = 0;
        for j in 0..k {
            if (f[j] > f[i]) || (f[j] == f[i] && j < i) {
                rank[i] += 1;
            }
        }
    }
    let mut excl = [0.0f32; K_MAX];
    let mut acc = 0.0f32;
    for r in 0..k {
        for i in 0..k {
            if rank[i] == r as i32 {
                excl[i] = acc;
                acc += f[i];
            }
        }
    }
    let mut keep = [false; K_MAX];
    let mut nk = 0i32;
    let mut top = 0i32;
    let mut ks = 0.0f32;
    for i in 0..k {
        keep[i] = ((excl[i] < p.topp) && (f[i] >= p.min_w)) || (rank[i] < p.min_k);
        if keep[i] {
            nk += 1;
        }
        if rank[i] == 0 {
            top = pick[i];
        }
        ks += if keep[i] { w[i] } else { 0.0 };
    }
    if nk >= k as i32 {
        return;
    }
    for i in 0..k {
        w[i] = if keep[i] {
            if p.orig != 0 {
                w[i]
            } else {
                p.scale * (w[i] / ks)
            }
        } else {
            0.0
        };
        if !keep[i] {
            pick[i] = if p.dup != 0 { top } else { p.drop };
        }
    }
}

/// `select_row` + `prune_pass` on the host: the same arithmetic as the kernel's selection of one row (softplus,
/// sqrt, bias add, top-K by score desc then id asc, weights `scale * s / (total + eps)`, kit rounding, the shared
/// slot at `k` when `slots > k`, then the prune and its kit rounding). `lg` is the row's `e` logits, `bias` the
/// `e` biases; `pick` / `wts` are the row's `slots` outputs.
#[allow(clippy::too_many_arguments)]
pub fn select_row_host(
    lg: &[f32],
    bias: &[f32],
    e: usize,
    k: usize,
    slots: usize,
    scale: f32,
    eps: f32,
    kit: bool,
    prune: &Prune,
    pick: &mut [i32],
    wts: &mut [f32],
) {
    assert!(lg.len() >= e && bias.len() >= e);
    assert!(k >= 1 && k <= K_MAX && k <= e);
    assert!(slots == k || slots == k + 1);
    assert!(pick.len() >= slots && wts.len() >= slots);
    let mut s = vec![0.0f32; e];
    let mut ch = vec![f32::NEG_INFINITY; e];
    for i in 0..e {
        let lv = lg[i];
        s[i] = softplus(lv).sqrt();
        ch[i] = s[i] + bias[i];
    }
    let mut sp = [0.0f32; K_MAX];
    let mut ip = [0i32; K_MAX];
    let mut total = 0.0f32;
    for t in 0..k {
        let mut bv = f32::NEG_INFINITY;
        let mut bi = i32::MAX;
        for i in 0..e {
            if ch[i] > bv {
                bv = ch[i];
                bi = i as i32;
            }
        }
        let mut mine = 0.0f32;
        for i in 0..e {
            if i as i32 == bi {
                mine = s[i];
                ch[i] = f32::NEG_INFINITY;
            }
        }
        sp[t] = mine;
        ip[t] = bi;
        total += sp[t];
    }
    for t in 0..k {
        let mut w = scale * (sp[t] / (total + eps));
        if kit && prune.on == 0 {
            w = f16_round(w);
        }
        pick[t] = ip[t];
        wts[t] = w;
    }
    if slots > k {
        pick[k] = e as i32;
        wts[k] = 1.0;
    }
    if prune.on != 0 {
        let mut wv = [0.0f32; K_MAX];
        let mut pk = [0i32; K_MAX];
        for t in 0..k {
            wv[t] = wts[t];
            pk[t] = pick[t];
        }
        prune_row(prune, k, &mut wv, &mut pk);
        for t in 0..k {
            pick[t] = pk[t];
            wts[t] = if kit { f16_round(wv[t]) } else { wv[t] };
        }
    }
}

/// The host reference over `rows` rows of logits `lg [rows, e]` (row stride `e`) and bias `bias [e]`.
#[allow(clippy::too_many_arguments)]
pub fn route_host(
    lg: &[f32],
    bias: &[f32],
    rows: usize,
    e: usize,
    k: usize,
    slots: usize,
    scale: f32,
    eps: f32,
    kit: bool,
    prune: &Prune,
    pick: &mut [i32],
    wts: &mut [f32],
) {
    for r in 0..rows {
        select_row_host(
            &lg[r * e..(r + 1) * e],
            bias,
            e,
            k,
            slots,
            scale,
            eps,
            kit,
            prune,
            &mut pick[r * slots..(r + 1) * slots],
            &mut wts[r * slots..(r + 1) * slots],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn args_and_prune_layout_match_the_cpp_struct() {
        assert_eq!(std::mem::size_of::<Prune>(), 32);
        assert_eq!(std::mem::size_of::<Args>(), 168);
        assert_eq!(std::mem::align_of::<Args>(), 8);
        assert_eq!(std::mem::offset_of!(Args, prune), 132);
        assert_eq!(std::mem::offset_of!(Args, eps), 164);
        let p = Prune::default();
        assert_eq!((p.min_w, p.topp, p.scale, p.on), (0.0, 0.0, 0.0, 0));
    }

    #[test]
    fn router_cfg_matches_the_zig_table() {
        // block_wide.zig's routerCfg
        let cases = [
            (1, [1, 4, 0]),
            (2, [2, 4, 0]),
            (3, [3, 4, 0]),
            (4, [4, 8, 0]),
            (5, [5, 8, 0]),
            (6, [6, 8, 0]),
            (7, [8, 8, 0]),
            (8, [8, 8, 0]),
            (9, [9, 2, 0]),
            (10, [10, 2, 0]),
            (11, [12, 2, 0]),
            (12, [12, 2, 0]),
            (13, [16, 2, 0]),
            (16, [16, 2, 0]),
            (17, [16, 8, 2]),
            (64, [16, 8, 2]),
        ];
        for (n, cfg) in cases {
            assert_eq!(router_cfg(n), cfg, "routerCfg({n})");
            assert!(kernel_name(cfg[0], cfg[1], cfg[2]).is_some(), "kernel for {cfg:?}");
        }
        assert_eq!(kernel_name(1, 4, 0), Some(KERNEL_NAMES[0]));
        assert_eq!(kernel_name(16, 8, 2), Some(KERNEL_NAMES[11]));
        assert_eq!(kernel_name(7, 8, 0), None);
    }

    #[test]
    fn launch_grid_is_the_kernels_grid() {
        // narrow: ceil(E / NW) CTAs, ceil(R / RT) row tiles; gemv: ceil(E / (NW * EW))
        assert_eq!(launch_grid(1, 384, 1, 4, 0), (96, 1));
        assert_eq!(launch_grid(3, 384, 3, 4, 0), (96, 1));
        assert_eq!(launch_grid(4, 384, 4, 8, 0), (48, 1));
        assert_eq!(launch_grid(16, 384, 16, 2, 0), (192, 1));
        assert_eq!(launch_grid(17, 384, 16, 8, 2), (24, 2));
        assert_eq!(launch_grid(64, 384, 16, 8, 2), (24, 4));
        assert_eq!(launch_grid(1, 128, 1, 4, 0), (32, 1));
    }

    #[test]
    fn plan_accepts_the_decode_shape_and_refuses_others() {
        assert_eq!(plan(4, 384, 6, 7, 5120, 5120, 385), Ok([4, 8, 0]));
        assert_eq!(plan(1, 384, 6, 7, 5120, 5120, 385), Ok([1, 4, 0]));
        assert_eq!(plan(20, 128, 3, 4, 5120, 5120, 129), Ok([16, 8, 2]));
        assert!(plan(4, 384, 6, 7, 4096, 4096, 385).is_err());
        assert!(plan(4, 384, 6, 7, 5120, 5128, 385).is_err());
        assert!(plan(0, 384, 6, 7, 5120, 5120, 385).is_err());
        assert!(plan(65, 384, 6, 7, 5120, 5120, 385).is_err());
        assert!(plan(4, 513, 6, 7, 5120, 5120, 514).is_err());
        assert!(plan(4, 384, 9, 10, 5120, 5120, 385).is_err());
        assert!(plan(4, 384, 6, 6, 5120, 5120, 385).is_err());
        assert!(plan(4, 384, 6, 7, 5120, 5120, 384).is_err());
    }

    #[test]
    fn router_selection_honours_the_switch_default_and_prune() {
        assert!(use_gemv(RouterMode::Gemv, false, false));
        assert!(use_gemv(RouterMode::Gemv, false, true));
        assert!(!use_gemv(RouterMode::Triton, true, true));
        // auto: the parity-verified default, and always the prune path (the Triton route cannot prune)
        assert!(!use_gemv(RouterMode::Auto, false, false));
        assert!(use_gemv(RouterMode::Auto, true, false));
        assert!(use_gemv(RouterMode::Auto, false, true));
        assert!(use_gemv(RouterMode::Auto, true, true));
    }

    #[test]
    fn router_mode_parses_gemv_triton_and_auto() {
        assert_eq!(RouterMode::parse(None), Some(RouterMode::Auto));
        assert_eq!(RouterMode::parse(Some("")), Some(RouterMode::Auto));
        assert_eq!(RouterMode::parse(Some(" auto ")), Some(RouterMode::Auto));
        assert_eq!(RouterMode::parse(Some("gemv")), Some(RouterMode::Gemv));
        assert_eq!(RouterMode::parse(Some("triton")), Some(RouterMode::Triton));
        assert_eq!(RouterMode::parse(Some("other")), None);
    }

    fn prune_on(topp: f32, min_k: i32, scale: f32, drop: i32) -> Prune {
        Prune {
            min_w: 0.0,
            topp,
            scale,
            min_k,
            orig: 0,
            drop,
            dup: 0,
            on: 1,
        }
    }

    #[test]
    fn prune_keeps_the_cumulative_mass_to_topp_with_min_k_three_and_renormalizes() {
        let p = prune_on(0.85, 3, 1.5, 385);
        let mut w = [0.4, 0.25, 0.15, 0.1, 0.06, 0.04, 0.0, 0.0];
        let mut pick = [5, 2, 8, 1, 3, 7, 384, 0];
        prune_row(&p, 6, &mut w, &mut pick);
        // ranks 0..3 have excl 0, 0.4, 0.65, 0.8 < 0.85; rank 4 (0.9) and rank 5 (0.96) drop
        let kept = [0.4f32, 0.25, 0.15, 0.1];
        let ks: f32 = kept.iter().sum();
        for i in 0..4 {
            assert!((w[i] - 1.5 * (kept[i] / ks)).abs() < 1e-7, "slot {i} w {}", w[i]);
        }
        assert_eq!(&w[4..6], &[0.0, 0.0]);
        assert_eq!(&pick[..4], &[5, 2, 8, 1]);
        assert_eq!(&pick[4..6], &[385, 385]);
        // the shared slot (6) is outside the pruned range and untouched
        assert_eq!(pick[6], 384);
    }

    #[test]
    fn prune_floor_min_k_three_keeps_three_when_topp_is_tiny() {
        let p = prune_on(0.01, 3, 1.5, 385);
        let mut w = [0.4, 0.25, 0.15, 0.1, 0.06, 0.04, 0.0, 0.0];
        let mut pick = [5, 2, 8, 1, 3, 7, 384, 0];
        prune_row(&p, 6, &mut w, &mut pick);
        let kept = [0.4f32, 0.25, 0.15];
        let ks: f32 = kept.iter().sum();
        for i in 0..3 {
            assert!((w[i] - 1.5 * (kept[i] / ks)).abs() < 1e-7, "slot {i} w {}", w[i]);
        }
        assert_eq!(&w[3..6], &[0.0, 0.0, 0.0]);
        assert_eq!(&pick[3..6], &[385, 385, 385]);
        assert_eq!(pick[6], 384);
    }

    #[test]
    fn prune_with_topp_one_keeps_every_slot_without_renormalizing() {
        let p = prune_on(1.0, 3, 1.5, 385);
        let mut w = [0.4, 0.25, 0.15, 0.1, 0.06, 0.04, 0.0, 0.0];
        let mut pick = [5, 2, 8, 1, 3, 7, 384, 0];
        let w0 = w;
        let p0 = pick;
        prune_row(&p, 6, &mut w, &mut pick);
        assert_eq!(w, w0);
        assert_eq!(pick, p0);
    }

    #[test]
    fn prune_min_w_orig_and_dup_follow_prune_row() {
        // min_w drops a low-mass slot even inside topp's mass
        let p = prune_on(0.85, 3, 1.5, 385);
        let p = Prune { min_w: 0.2, ..p };
        let mut w = [0.4, 0.25, 0.15, 0.1, 0.06, 0.04, 0.0, 0.0];
        let mut pick = [5, 2, 8, 1, 3, 7, 384, 0];
        prune_row(&p, 6, &mut w, &mut pick);
        assert!(w[3] == 0.0 && pick[3] == 385);
        assert!(w[0] > 0.0 && w[1] > 0.0 && w[2] > 0.0);
        // orig keeps the original weights of the kept slots (no scale/renormalization)
        let p = Prune { orig: 1, ..prune_on(0.85, 3, 1.5, 385) };
        let mut w = [0.4, 0.25, 0.15, 0.1, 0.06, 0.04, 0.0, 0.0];
        let mut pick = [5, 2, 8, 1, 3, 7, 384, 0];
        prune_row(&p, 6, &mut w, &mut pick);
        assert_eq!(&w[..4], &[0.4, 0.25, 0.15, 0.1]);
        assert_eq!(&w[4..6], &[0.0, 0.0]);
        // dup points dropped slots at the top expert
        let p = Prune { dup: 1, ..prune_on(0.85, 3, 1.5, 385) };
        let mut w = [0.4, 0.25, 0.15, 0.1, 0.06, 0.04, 0.0, 0.0];
        let mut pick = [5, 2, 8, 1, 3, 7, 384, 0];
        prune_row(&p, 6, &mut w, &mut pick);
        assert_eq!(pick[4], 5);
        assert_eq!(pick[5], 5);
    }

    #[test]
    fn select_row_keeps_the_shared_slot_and_never_prunes_it() {
        let e = 12;
        let k = 4;
        let slots = k + 1;
        // logits: experts 0..11; bias all 0; expert 2 is the strongest, then 5, 9, 1, 7, ...
        let mut lg = vec![0.0f32; e];
        for (i, v) in lg.iter_mut().enumerate() {
            *v = (i as f32 - 6.0) * 0.1;
        }
        let bias = vec![0.0f32; e];
        let prune = prune_on(0.5, 2, 1.5, e as i32 + 1);
        let mut pick = vec![0i32; slots];
        let mut wts = vec![0.0f32; slots];
        select_row_host(
            &lg,
            &bias,
            e,
            k,
            slots,
            1.5,
            0.0,
            false,
            &prune,
            &mut pick,
            &mut wts,
        );
        // top-4 scores are the four largest logits: 11, 10, 9, 8 (descending id because logits rise with id)
        // prune topp=0.5 with min_k=2: slot 0 (rank 0, excl 0) and slot 1 (rank 1, excl ~0.26 < 0.5) stay;
        // slots 2 and 3 (excl ~0.52, ~0.76) drop and get the drop id (experts + 1, outside the expert table)
        assert_eq!(&pick[..4], &[11, 10, e as i32 + 1, e as i32 + 1]);
        // the shared expert is the last slot, id E = experts, weight 1.0, and the prune leaves it alone
        assert_eq!(pick[k], e as i32);
        assert_eq!(wts[k], 1.0);
        assert!(wts[2] == 0.0 && wts[3] == 0.0);
        let ks = wts[0] + wts[1];
        assert!(ks > 0.0);
        // the kept weights are renormalized to scale (1.5)
        assert!((wts[0] + wts[1] - 1.5).abs() < 1e-5);
    }

    #[test]
    fn select_row_ties_pick_the_lower_id_and_weights_sum_to_scale() {
        let e = 8;
        let k = 3;
        let slots = k + 1;
        // all-equal scores: ties resolve to ids 0, 1, 2; the shared slot is id E
        let lg = vec![0.0f32; e];
        let bias = vec![0.0f32; e];
        let mut pick = vec![0i32; slots];
        let mut wts = vec![0.0f32; slots];
        select_row_host(
            &lg,
            &bias,
            e,
            k,
            slots,
            1.5,
            0.0,
            false,
            &Prune::default(),
            &mut pick,
            &mut wts,
        );
        assert_eq!(&pick[..3], &[0, 1, 2]);
        assert_eq!(pick[k], e as i32);
        assert_eq!(wts[k], 1.0);
        // all softplus(0)=ln 2, sqrt; each weight = 1.5 * s / (3s) = 0.5
        for t in 0..3 {
            assert!((wts[t] - 0.5).abs() < 1e-6, "slot {t} w {}", wts[t]);
        }
    }

    #[test]
    fn kit_rounding_is_before_prune_when_off_and_after_prune_when_on() {
        let e = 6;
        let k = 3;
        let slots = k + 1;
        let lg = vec![0.3f32, -0.2, 0.8, 0.1, -0.5, 0.6];
        let bias = vec![0.0f32; e];
        let prune_off = Prune::default();
        let mut p0 = vec![0i32; slots];
        let mut w0 = vec![0.0f32; slots];
        let mut p1 = vec![0i32; slots];
        let mut w1 = vec![0.0f32; slots];
        select_row_host(&lg, &bias, e, k, slots, 1.5, 0.0, false, &prune_off, &mut p0, &mut w0);
        select_row_host(&lg, &bias, e, k, slots, 1.5, 0.0, true, &prune_off, &mut p1, &mut w1);
        assert_eq!(p0, p1);
        // kit rounds each routed weight to fp16; the shared slot stays 1.0
        for t in 0..k {
            assert_eq!(w1[t], f16_round(w0[t]));
            assert_eq!(w1[t], f16_round(w1[t]));
        }
        assert_eq!(w1[k], 1.0);
        // with the prune on, kit rounds after prune_row
        let prune = prune_on(0.5, 2, 1.5, e as i32 + 1);
        let mut p2 = vec![0i32; slots];
        let mut w2 = vec![0.0f32; slots];
        let mut p3 = vec![0i32; slots];
        let mut w3 = vec![0.0f32; slots];
        select_row_host(&lg, &bias, e, k, slots, 1.5, 0.0, false, &prune, &mut p2, &mut w2);
        select_row_host(&lg, &bias, e, k, slots, 1.5, 0.0, true, &prune, &mut p3, &mut w3);
        assert_eq!(p2, p3);
        for t in 0..k {
            assert_eq!(w3[t], f16_round(w2[t]));
            assert_eq!(w3[t], f16_round(w3[t]));
        }
        assert_eq!(w3[k], 1.0);
    }
}
