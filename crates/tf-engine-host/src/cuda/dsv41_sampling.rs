//! The served `sampling.cu` and `glue.cu` native kernels that DSpark's device path uses: the exact top-k
//! candidate extractor, the native CUDA chain (`dsv41_draft_chain` / `dsv41_draft_chain_search`), the full-vocab
//! Markov-Gumbel chain (`dsv41_ds_*`) and its FP8 E4M3+UE8M0 W2 packer.
//!
//! Mirrors `families/deepseek_v41/sampling_kernels.zig`, `dspark_dev.zig`'s `Chain` and the DSpark glue launches in
//! `kernels_glue_ops.zig`. The pure parts (ABI layouts, argument staging, result unpacking, nucleus/alg selection)
//! are testable without a device.

use std::ffi::c_int;

use crate::cuda_abi::Dim3;
use crate::cuda_driver::{CudaError, Driver};
use crate::cuda_launch::{Args, Config};
use crate::cuda_runtime::{Function, Module, Stream};
use crate::sampling::Sampling;

/// DSpark's candidates a rank at most (`min(64, 128 / world)`).
pub const CHAIN_K_MAX: usize = 64;
/// The chain kernel's candidate array: `world * k` must fit its 128-wide shared arrays.
pub const CHAIN_C_MAX: usize = 128;
/// The chain kernel's block rows: `s_hp[16]`.
pub const CHAIN_N_MAX: usize = 16;
/// Slots a chain launch holds (`Chain::init`).
pub const CHAIN_SLOTS_MAX: usize = 16;
/// The full-vocab chain's slots (`s_w1[4][256]`).
pub const FULL_SLOTS_MAX: usize = 4;
/// The full-vocab chain's width (FULL5: 5 rows a slot).
pub const FULL_WIDTH_MAX: usize = 5;
/// The full-vocab chain's rows across slots.
pub const FULL_ROWS_MAX: usize = 16;
/// `dsv41_ds_nuc64_*` chunk cap (`ds_nuc_max_chunks`) and chunk columns.
pub const FULL_NUC_CHUNKS_MAX: usize = 32;
pub const FULL_NUC_CHUNK: usize = 2048;
/// `DsNucRecord`: 64 keys (512 B) + max_m, sum_exp (16 B) + top2 (32 B).
pub const FULL_NUC_RECORD_BYTES: usize = 560;
pub const FULL_NUC_RECORD_F64: usize = 70;
/// A slot's `GumbelTop2` in f64 words.
pub const GUMBEL_TOP2_F64: usize = 4;

/// `dsv41_sampling_gpu::DraftChainSlot` (56 B).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DraftChainSlot {
    pub seed: u64,
    pub pos0: u64,
    pub anchor: i32,
    pub top_k: i32,
    pub sampled: i32,
    pub pad: i32,
    pub temp: f64,
    pub top_p: f64,
    pub min_p: f64,
}

/// `dsv41_sampling_gpu::FullSlotParam` (32 B).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FullSlotParam {
    pub seed: u64,
    pub temp: f64,
    pub top_p: f64,
    pub sampled: i32,
    pub top_k: i32,
}

impl Default for FullSlotParam {
    fn default() -> Self {
        Self {
            seed: 0,
            temp: 1.0,
            top_p: 1.0,
            sampled: 0,
            top_k: 0,
        }
    }
}

/// `dsv41_sampling_gpu::GumbelPair` (16 B).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GumbelPair {
    pub score_bits: u64,
    pub key: u64,
}

/// `dsv41_sampling_gpu::GumbelTop2` (32 B).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GumbelTop2 {
    pub p: [GumbelPair; 2],
}

/// `dsv41_sampling_gpu::DsNucRecord` (560 B).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DsNucRecord {
    pub keys: [u64; 64],
    pub max_m_bits: u64,
    pub sum_exp_bits: u64,
    pub top2: GumbelTop2,
}

/// `dsv41_sampling_gpu::EmcProposal` (1552 B).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EmcProposal {
    pub draft_tok: i32,
    pub keep: i32,
    pub q_chosen: f64,
    pub ids: [i32; 128],
    pub probs: [f64; 128],
}

const _: () = {
    assert!(std::mem::size_of::<DraftChainSlot>() == 56);
    assert!(std::mem::offset_of!(DraftChainSlot, anchor) == 16);
    assert!(std::mem::offset_of!(DraftChainSlot, temp) == 32);
    assert!(std::mem::size_of::<FullSlotParam>() == 32);
    assert!(std::mem::offset_of!(FullSlotParam, sampled) == 24);
    assert!(std::mem::size_of::<GumbelPair>() == 16);
    assert!(std::mem::size_of::<GumbelTop2>() == 32);
    assert!(std::mem::size_of::<DsNucRecord>() == 560);
    assert!(std::mem::size_of::<EmcProposal>() == 1552);
};

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelError {
    #[error("the image lacks the kernel {0}")]
    Missing(&'static str),
    #[error("unsupported shape")]
    Shape,
    #[error("CUDA error: {0:?}")]
    Cuda(#[from] CudaError),
}

/// DSpark's per-slot chain parameters (`draft/dspark.zig::Params`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DraftParams {
    pub seed: u64,
    pub pos0: u64,
    pub top_k: u32,
    pub sampled: bool,
    pub temperature: f64,
    pub top_p: f64,
    pub min_p: f64,
}

impl DraftParams {
    /// Greedy at the pending token's position `p`: the first draft is keyed at `p + 1`.
    pub fn greedy(p: u64) -> Self {
        Self {
            seed: 0,
            pos0: p + 1,
            top_k: 0,
            sampled: false,
            temperature: 1.0,
            top_p: 1.0,
            min_p: 0.0,
        }
    }

    /// `Params.of(smp, p)`: the seed masked to 63 bits, the first draft at `p + 1`; greedy when `smp` is absent
    /// or its temperature is not positive.
    pub fn of(smp: Option<&Sampling>, p: u64) -> Self {
        match smp {
            None => Self::greedy(p),
            Some(s) if s.temperature <= 0.0 => Self::greedy(p),
            Some(s) => Self {
                seed: s.seed & ((1u64 << 63) - 1),
                pos0: p + 1,
                top_k: s.top_k as u32,
                sampled: true,
                temperature: s.temperature,
                top_p: s.top_p,
                min_p: s.min_p,
            },
        }
    }

    /// `Params.ofScaled(smp, p, scale)`: the proposal temperature scaled by `scale` (0: greedy).
    pub fn of_scaled(smp: Option<&Sampling>, p: u64, scale: f64) -> Self {
        if scale == 1.0 {
            return Self::of(smp, p);
        }
        match smp {
            None => Self::greedy(p),
            Some(s) if s.temperature <= 0.0 || scale <= 0.0 => Self::greedy(p),
            Some(s) => Self {
                seed: s.seed & ((1u64 << 63) - 1),
                pos0: p + 1,
                top_k: s.top_k as u32,
                sampled: true,
                temperature: s.temperature * scale,
                top_p: s.top_p,
                min_p: s.min_p,
            },
        }
    }

    pub fn sampling(&self) -> Option<Sampling> {
        if !self.sampled {
            return None;
        }
        Some(Sampling {
            seed: self.seed,
            temperature: self.temperature,
            top_k: self.top_k as usize,
            top_p: self.top_p,
            min_p: self.min_p,
        })
    }
}

/// `dspark.proposalCalibration()`: the alpha/beta Markov-score scales and the draft proposal top-p override.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProposalCal {
    pub alpha: f32,
    pub beta: f32,
    pub alpha_tail: f32,
    pub beta_tail: f32,
    pub top_p: f64,
}

impl Default for ProposalCal {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            beta: 1.0,
            alpha_tail: 1.0,
            beta_tail: 1.0,
            top_p: 0.0,
        }
    }
}

impl ProposalCal {
    /// The raw env values validated as `dspark.proposalCalibration` does: a finite positive alpha, a finite
    /// nonnegative beta (the tails default to them), each narrowed to f32; top_p is kept as f64.
    pub fn from_raw(a: f64, b: f64, alpha_tail: Option<f64>, beta_tail: Option<f64>, top_p: f64) -> Self {
        let a_f = a as f32;
        let b_f = b as f32;
        let at = alpha_tail.unwrap_or(a);
        let bt = beta_tail.unwrap_or(b);
        let at_f = at as f32;
        let bt_f = bt as f32;
        Self {
            alpha: if a_f.is_finite() && a_f > 0.0 { a_f } else { 1.0 },
            beta: if b_f.is_finite() && b_f >= 0.0 { b_f } else { 1.0 },
            alpha_tail: if at_f.is_finite() && at_f > 0.0 { at_f } else { 1.0 },
            beta_tail: if bt_f.is_finite() && bt_f >= 0.0 { bt_f } else { 1.0 },
            top_p,
        }
    }

    /// A slot's effective top_p: the calibration override when the slot samples with 0 < top_p <= 1 and the
    /// override is positive, else the slot's own.
    pub fn effective_top_p(&self, p: &DraftParams) -> f64 {
        if p.sampled && p.top_p > 0.0 && p.top_p <= 1.0 && self.top_p > 0.0 {
            self.top_p
        } else {
            p.top_p
        }
    }
}

/// `Chain.issueNative`'s staging: one `DraftChainSlot` a slot.
pub fn stage_chain_slots(
    anchors: &[u32],
    params: &[DraftParams],
    cal: &ProposalCal,
    out: &mut [DraftChainSlot],
) -> Result<usize, KernelError> {
    if anchors.len() != params.len() || anchors.len() > CHAIN_SLOTS_MAX || out.len() < anchors.len() {
        return Err(KernelError::Shape);
    }
    for (j, (&an, p)) in anchors.iter().zip(params).enumerate() {
        out[j] = DraftChainSlot {
            seed: p.seed,
            pos0: p.pos0,
            anchor: an as i32,
            top_k: p.top_k as i32,
            sampled: p.sampled as i32,
            pad: 0,
            temp: p.temperature,
            top_p: cal.effective_top_p(p),
            min_p: p.min_p,
        };
    }
    Ok(anchors.len())
}

/// `dspark_slots_device`'s `FullSlotParam` staging.
pub fn full_slot_param(p: &DraftParams, cal: &ProposalCal) -> FullSlotParam {
    FullSlotParam {
        seed: p.seed,
        temp: p.temperature,
        top_p: cal.effective_top_p(p),
        sampled: p.sampled as i32,
        top_k: p.top_k as i32,
    }
}

/// `dspark_slots_device.needsNucleus`: a sampled slot whose top_p cuts or whose top_k is at most 64.
pub fn full_needs_nucleus(p: &FullSlotParam) -> bool {
    p.sampled != 0 && ((p.top_p > 0.0 && p.top_p < 1.0) || (p.top_k > 0 && p.top_k <= FULL_NUC_K as i32))
}

/// `dsv41_ds_nuc64_merge_v2`'s DS_NUC_K.
pub const FULL_NUC_K: usize = 64;

/// `fullAlg`: 2 when a nucleus is ready and any slot needs one, else 1.
pub fn full_alg(nuc_ready: bool, params: &[FullSlotParam]) -> u8 {
    if !nuc_ready {
        return 1;
    }
    if params.iter().any(|p| full_needs_nucleus(p)) {
        2
    } else {
        1
    }
}

/// `Dev.fullReady`: the full-vocab chain's eligibility (world 2, tree off, `slots * width <= 16`).
pub fn full_ready(mk_full: u8, world: usize, slots: usize, width: usize) -> bool {
    if mk_full == 0 || world != 2 || slots == 0 || slots > FULL_SLOTS_MAX || width == 0 {
        return false;
    }
    let max_w = if mk_full >= 2 { FULL_WIDTH_MAX } else { 3 };
    if width > max_w || slots * width > FULL_ROWS_MAX {
        return false;
    }
    true
}

/// The slots of one full-vocab group: `min(4, 16 / width)` at a time (a group's rows fit 16 and 4 slots).
pub fn full_group_slots(width: usize) -> usize {
    if width == 0 || width > FULL_ROWS_MAX {
        return 0;
    }
    (FULL_ROWS_MAX / width).min(FULL_SLOTS_MAX)
}

/// The chain kernel's candidates a rank: `min(64, 128 / world)`.
pub fn chain_k(world: usize) -> usize {
    if world == 0 {
        return 0;
    }
    CHAIN_K_MAX.min(CHAIN_C_MAX / world)
}

/// `Chain::init`'s shape gate: `c <= 128`, `slots <= 16`, and the native kernel's `n <= 16`.
pub fn chain_shape_ok(world: usize, k: usize, n: usize, slots: usize) -> bool {
    slots >= 1
        && slots <= CHAIN_SLOTS_MAX
        && n >= 1
        && n <= CHAIN_N_MAX
        && k >= 1
        && k <= CHAIN_K_MAX
        && world >= 1
        && world * k <= CHAIN_C_MAX
}

/// The chain's output region: `rows_max` words each for drafts (i32), conf (f32), margin (f32).
pub fn chain_out_offsets(rows_max: usize) -> (usize, usize, usize) {
    (0, rows_max, 2 * rows_max)
}

/// The device pointers of the chain's output region from its base.
pub fn chain_out_ptrs(base: u64, rows_max: usize) -> (u64, u64, u64) {
    let w = (rows_max * 4) as u64;
    (base, base + w, base + 2 * w)
}

/// The chain's output words to copy back: drafts, conf, margin (`3 * rows_max` 4-byte words).
pub fn chain_out_words(rows_max: usize) -> usize {
    3 * rows_max
}

/// One result word as an i32 / f32 (`u32` bit patterns from the copy).
pub fn draft_of(words: &[u32], _rows_max: usize, slot: usize, row: usize, n: usize) -> i32 {
    words[slot * n + row] as i32
}

pub fn conf_of(words: &[u32], rows_max: usize, slot: usize, row: usize, n: usize) -> f32 {
    f32::from_bits(words[rows_max + slot * n + row])
}

pub fn margin_of(words: &[u32], rows_max: usize, slot: usize, row: usize, n: usize) -> f32 {
    f32::from_bits(words[2 * rows_max + slot * n + row])
}

/// `dspark.bf16`: a bf16 bit pattern as fp32 (exact, no rounding).
pub fn bf16(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// F16 bits as fp32 (exact, including subnormals, infinities and NaN).
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = (h >> 10) & 0x1F;
    let frac = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = -14i32;
            let mut m = frac;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        sign | (((exp as u32) + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// fp32 bits to bf16 bits, ties to even, as `__float2bfloat16_rn` and the Zig's `bf16_round.bits` do.
pub fn f32_bits_to_bf16_bits(u: u32) -> u16 {
    if u & 0x7FFF_FFFF > 0x7F80_0000 {
        return ((u >> 16) as u16) | 0x40;
    }
    ((u.wrapping_add(0x7FFF + ((u >> 16) & 1))) >> 16) as u16
}

/// The checkpoint's F16 `markov_head.head.weight` as the bf16 the device kernels read (`named.dspark`'s conversion).
pub fn f16_bits_to_bf16_bits(h: u16) -> u16 {
    f32_bits_to_bf16_bits(f16_bits_to_f32(h).to_bits())
}

/// `dsv41_ds_markov_pack_fp8`'s per-32x32-block UE8M0 scale: amax -> (scale byte, inverse multiplier).
pub fn fp8_scale(amax: f32) -> (u8, f32) {
    let b = (amax.abs().max(1e-4f32) * (1.0f32 / 448.0f32)).to_bits();
    let exp_val = ((b >> 23) & 0xFF) as i32 - 127 + i32::from((b & 0x7F_FFFF) != 0);
    let sc_bits = ((exp_val + 127) as u32) << 23;
    let inv = f32::from_bits((254u32 << 23).wrapping_sub(sc_bits));
    (((sc_bits >> 23) & 0xFF) as u8, inv)
}

/// The FP8 scorer's decode of a UE8M0 scale byte (`ds_markov_scores_full_fp8`): 0 -> 2^-127, else `2^(byte-127)`.
pub fn fp8_scale_value(byte: u8) -> f32 {
    if byte == 0 {
        f32::from_bits(0x0040_0000)
    } else {
        f32::from_bits((byte as u32) << 23)
    }
}

/// `dspark.Markov::bias`: w2[id] . w1[prev] in fp32, rank order.
pub fn markov_bias(w1: &[u16], w2: &[u16], rank: usize, prev: u32, id: u32) -> f32 {
    let a = &w1[prev as usize * rank..][..rank];
    let b = &w2[id as usize * rank..][..rank];
    let mut acc = 0.0f32;
    for (&x, &y) in a.iter().zip(b) {
        acc += bf16(x) * bf16(y);
    }
    acc
}

/// The first of (value desc, id asc) among live candidates (`dspark.greedy`).
pub fn greedy_pick(ids: &[i32], z: &[f32]) -> Option<u32> {
    let mut best: Option<usize> = None;
    for (i, (&id, &v)) in ids.iter().zip(z).enumerate() {
        if id < 0 {
            continue;
        }
        match best {
            None => best = Some(i),
            Some(b) => {
                if v > z[b] || (v == z[b] && id < ids[b]) {
                    best = Some(i);
                }
            }
        }
    }
    best.map(|b| ids[b] as u32)
}

/// The host chain over one slot's candidates (`dspark.chain`): greedy only (the Rust drafter has no draft
/// sampling parameters), z = base + bias(prev), each step's pick (value desc, id asc), confidence from `hid`
/// rows and the Markov head's tail. Returns the drafts and confidences.
#[allow(clippy::too_many_arguments)]
pub fn chain_greedy_host(
    w1: &[u16],
    w2: &[u16],
    rank: usize,
    cw: Option<&[f32]>,
    ids: &[i32],
    base: &[f32],
    c: usize,
    n: usize,
    anchor: u32,
    hid: Option<&[f32]>,
    alpha: f32,
    beta: f32,
    drafts: &mut [u32],
    conf: &mut [f32],
) -> Result<(), KernelError> {
    if c == 0 || n == 0 || ids.len() < n * c || base.len() < n * c || drafts.len() < n || conf.len() < n {
        return Err(KernelError::Shape);
    }
    let d = hid.map(|h| h.len() / n).unwrap_or(0);
    let mut z = vec![0.0f32; c];
    let mut prev = anchor;
    for i in 0..n {
        let row_ids = &ids[i * c..][..c];
        let row_base = &base[i * c..][..c];
        for j in 0..c {
            let id = row_ids[j];
            z[j] = if id < 0 {
                f32::NEG_INFINITY
            } else {
                let acc = markov_bias(w1, w2, rank, prev, id as u32);
                if alpha == 1.0 && beta == 1.0 {
                    row_base[j] + acc
                } else {
                    alpha * row_base[j] + beta * acc
                }
            };
        }
        let tok = greedy_pick(row_ids, &z).unwrap_or(prev);
        conf[i] = match (hid, cw) {
            (Some(h), Some(w)) => {
                let mut acc = 0.0f32;
                for t in 0..d {
                    acc += h[i * d + t] * w[t];
                }
                let me = &w1[prev as usize * rank..][..rank];
                for (x, ww) in me.iter().zip(&w[d..][..rank]) {
                    acc += bf16(*x) * ww;
                }
                (1.0 / (1.0 + (-acc as f64).exp())) as f32
            }
            _ => 0.5,
        };
        drafts[i] = tok;
        prev = tok;
    }
    Ok(())
}

fn own_fn<'a>(m: &Module<'a>, name: &str) -> Option<Function<'static>> {
    let f = m.function(name).ok()?;
    // SAFETY: the Module that owns the function handle lives in the same kernels struct and is dropped after
    // every launch (the handles are plain driver pointers; unloading happens only when the struct drops).
    Some(unsafe { std::mem::transmute::<Function<'_>, Function<'static>>(f) })
}

fn launch_cfg(grid: (u32, u32, u32), block: (u32, u32, u32)) -> Config {
    Config {
        grid: Dim3 {
            x: grid.0,
            y: grid.1,
            z: grid.2,
        },
        block: Dim3 {
            x: block.0,
            y: block.1,
            z: block.2,
        },
        ..Config::default()
    }
}

fn cdiv(a: usize, b: usize) -> usize {
    a.div_ceil(b.max(1))
}

/// The DSpark / full-vocab Markov kernels of the served `glue.cu` (`dsv41_glue`).
pub struct GlueKernels<'a> {
    _module: Option<Module<'a>>,
    pub cands_part: Option<Function<'static>>,
    pub cands_merge: Option<Function<'static>>,
    pub cands_part_anchor: Option<Function<'static>>,
    pub cands_merge_markov: Option<Function<'static>>,
    pub markov_anchor_scores: Option<Function<'static>>,
    pub markov_scores_full: Option<Function<'static>>,
    pub markov_pack_fp8: Option<Function<'static>>,
    pub markov_scores_full_fp8: Option<Function<'static>>,
    pub compact_final: Option<Function<'static>>,
}

impl<'a> GlueKernels<'a> {
    pub fn load(d: &'a Driver, image: &[u8]) -> Self {
        let module = match Module::load(d, image) {
            Ok(m) => m,
            Err(_) => {
                return Self {
                    _module: None,
                    cands_part: None,
                    cands_merge: None,
                    cands_part_anchor: None,
                    cands_merge_markov: None,
                    markov_anchor_scores: None,
                    markov_scores_full: None,
                    markov_pack_fp8: None,
                    markov_scores_full_fp8: None,
                    compact_final: None,
                }
            }
        };
        let f = |name: &str| own_fn(&module, name);
        let k = Self {
            cands_part: f("dsv41_ds_cands_part"),
            cands_merge: f("dsv41_ds_cands_merge"),
            cands_part_anchor: f("dsv41_ds_cands_part_anchor"),
            cands_merge_markov: f("dsv41_ds_cands_merge_markov"),
            markov_anchor_scores: f("dsv41_ds_markov_anchor_scores"),
            markov_scores_full: f("dsv41_ds_markov_scores_full"),
            markov_pack_fp8: f("dsv41_ds_markov_pack_fp8"),
            markov_scores_full_fp8: f("dsv41_ds_markov_scores_full_fp8"),
            compact_final: f("dsv41_ds_compact_final"),
            _module: Some(module),
        };
        k
    }

    /// `dsCandidatesFast`'s kernels: the two-stage exact top-k over each rank's logits.
    pub fn has_cands(&self) -> bool {
        self.cands_part.is_some() && self.cands_merge.is_some()
    }

    /// The full-vocab Markov scoring kernels (`MARKOV_FULL`).
    pub fn has_markov_full(&self) -> bool {
        self.markov_scores_full.is_some()
    }

    /// The FP8 W2 packer and scorer (`MARKOV_FP8`).
    pub fn has_markov_fp8(&self) -> bool {
        self.markov_pack_fp8.is_some() && self.markov_scores_full_fp8.is_some()
    }

    /// The anchor-rescue candidate path (`MARKOV_RESCUE`): anchor scores, anchor-aware partition, markov merge.
    pub fn has_cands_markov(&self) -> bool {
        self.has_cands()
            && self.markov_anchor_scores.is_some()
            && self.cands_part_anchor.is_some()
            && self.cands_merge_markov.is_some()
    }

    /// `dsCandidatesFast`: exact top-k of `lg` [rows, V] (stride `ld`) into `out` [rows, 2k] fp32 (values, then
    /// `id0 + col` as int bits); `parts = 8`, `V >= 4096`, `parts * k <= 1024`.
    #[allow(clippy::too_many_arguments)]
    pub fn cands_fast(
        &self,
        s: &Stream<'_>,
        lg: u64,
        ld: usize,
        rows: usize,
        v: usize,
        k: usize,
        id0: u32,
        parts: usize,
        scratch: u64,
        out: u64,
    ) -> Result<(), KernelError> {
        let fp = self.cands_part.as_ref().ok_or(KernelError::Missing("dsv41_ds_cands_part"))?;
        let fm = self.cands_merge.as_ref().ok_or(KernelError::Missing("dsv41_ds_cands_merge"))?;
        if k < 1 || k > CHAIN_K_MAX || v < 1 || rows == 0 || parts == 0 || parts * k > 1024 || scratch == 0 {
            return Err(KernelError::Shape);
        }
        let mut a1 = Args::new();
        a1.add(lg);
        a1.add(ld as i64);
        a1.add(v as c_int);
        a1.add(k as c_int);
        a1.add(parts as c_int);
        a1.add(scratch);
        fp.launch(launch_cfg((parts as u32, rows as u32, 1), (256, 1, 1)), s, &mut a1)?;
        let mut a2 = Args::new();
        a2.add(lg);
        a2.add(ld as i64);
        a2.add(v as c_int);
        a2.add(k as c_int);
        a2.add(id0 as c_int);
        a2.add(parts as c_int);
        a2.add(scratch);
        a2.add(out);
        fm.launch(launch_cfg((rows as u32, 1, 1), (512, 1, 1)), s, &mut a2)?;
        Ok(())
    }

    /// `dsMarkovPackFp8`: BF16 W2 [vocab, R] -> E4M3 q [V, R] + UE8M0 scales [(V+31)/32, R/32].
    pub fn markov_pack_fp8(
        &self,
        s: &Stream<'_>,
        w2: u64,
        id0: u32,
        v: usize,
        vocab: u32,
        rank: usize,
        out_q: u64,
        out_s: u64,
    ) -> Result<(), KernelError> {
        let f = self.markov_pack_fp8.as_ref().ok_or(KernelError::Missing("dsv41_ds_markov_pack_fp8"))?;
        if v == 0 || rank == 0 || rank % 32 != 0 || out_q == 0 || out_s == 0 {
            return Err(KernelError::Shape);
        }
        let n_blks = cdiv(v, 32) * (rank / 32);
        let mut a = Args::new();
        a.add(w2);
        a.add(id0 as c_int);
        a.add(v as c_int);
        a.add(vocab as c_int);
        a.add(rank as c_int);
        a.add(out_q);
        a.add(out_s);
        f.launch(launch_cfg((cdiv(n_blks, 8) as u32, 1, 1), (256, 1, 1)), s, &mut a)?;
        Ok(())
    }

    /// `dsMarkovScoresFull`: full-vocab Markov scores for `step_i` across `slots <= 4` slots.
    #[allow(clippy::too_many_arguments)]
    pub fn markov_scores_full(
        &self,
        s: &Stream<'_>,
        lg: u64,
        ld: usize,
        v: usize,
        id0: u32,
        slots: usize,
        width: usize,
        logit_width: usize,
        step_i: usize,
        vocab: u32,
        row_ids: u64,
        prev_toks: u64,
        w1: u64,
        w2: u64,
        rank: usize,
        alpha: f32,
        beta: f32,
        out_scores: u64,
    ) -> Result<(), KernelError> {
        let f = self.markov_scores_full.as_ref().ok_or(KernelError::Missing("dsv41_ds_markov_scores_full"))?;
        if slots == 0 || slots > FULL_SLOTS_MAX || v == 0 || logit_width == 0 || width == 0 {
            return Err(KernelError::Shape);
        }
        let mut a = Args::new();
        a.add(lg);
        a.add(ld as i64);
        a.add(v as c_int);
        a.add(id0 as c_int);
        a.add(slots as c_int);
        a.add(width as c_int);
        a.add(logit_width as c_int);
        a.add(step_i as c_int);
        a.add(vocab as c_int);
        a.add(row_ids);
        a.add(prev_toks);
        a.add(w1);
        a.add(w2);
        a.add(rank as c_int);
        a.add(alpha);
        a.add(beta);
        a.add(out_scores);
        f.launch(launch_cfg((cdiv(v, 8) as u32, 1, 1), (256, 1, 1)), s, &mut a)?;
        Ok(())
    }

    /// `dsMarkovScoresFullFp8`: the FP8 W2 variant of `markov_scores_full`.
    #[allow(clippy::too_many_arguments)]
    pub fn markov_scores_full_fp8(
        &self,
        s: &Stream<'_>,
        lg: u64,
        ld: usize,
        v: usize,
        id0: u32,
        slots: usize,
        width: usize,
        logit_width: usize,
        step_i: usize,
        vocab: u32,
        row_ids: u64,
        prev_toks: u64,
        w1: u64,
        w2_q: u64,
        w2_s: u64,
        rank: usize,
        alpha: f32,
        beta: f32,
        out_scores: u64,
    ) -> Result<(), KernelError> {
        let f = self
            .markov_scores_full_fp8
            .as_ref()
            .ok_or(KernelError::Missing("dsv41_ds_markov_scores_full_fp8"))?;
        if slots == 0 || slots > FULL_SLOTS_MAX || v == 0 || logit_width == 0 || width == 0 {
            return Err(KernelError::Shape);
        }
        let mut a = Args::new();
        a.add(lg);
        a.add(ld as i64);
        a.add(v as c_int);
        a.add(id0 as c_int);
        a.add(slots as c_int);
        a.add(width as c_int);
        a.add(logit_width as c_int);
        a.add(step_i as c_int);
        a.add(vocab as c_int);
        a.add(row_ids);
        a.add(prev_toks);
        a.add(w1);
        a.add(w2_q);
        a.add(w2_s);
        a.add(rank as c_int);
        a.add(alpha);
        a.add(beta);
        a.add(out_scores);
        f.launch(launch_cfg((cdiv(v, 8) as u32, 1, 1), (256, 1, 1)), s, &mut a)?;
        Ok(())
    }
}

/// The served `sampling.cu` kernels (`dsv41_sampling`).
pub struct SamplingKernels<'a> {
    _module: Option<Module<'a>>,
    pub stats_fn: Option<Function<'static>>,
    pub pack_fn: Option<Function<'static>>,
    pub split_max: Option<Function<'static>>,
    pub split_sum: Option<Function<'static>>,
    pub split_fin: Option<Function<'static>>,
    pub max_fin: Option<Function<'static>>,
    pub max_merge: Option<Function<'static>>,
    pub gumbel_chunk: Option<Function<'static>>,
    pub gumbel_fin: Option<Function<'static>>,
    pub gumbel_merge: Option<Function<'static>>,
    pub nucleus_choose: Option<Function<'static>>,
    pub draft_chain: Option<Function<'static>>,
    pub draft_chain_search: Option<Function<'static>>,
    pub full_top2_chunk: Option<Function<'static>>,
    pub full_top2_fin: Option<Function<'static>>,
    pub full_top2_merge: Option<Function<'static>>,
    pub full_conf_finalize: Option<Function<'static>>,
    pub nuc_chunk: Option<Function<'static>>,
    pub nuc_fin: Option<Function<'static>>,
    pub nuc_merge: Option<Function<'static>>,
    pub nuc_top_part: Option<Function<'static>>,
    pub nuc_top_merge: Option<Function<'static>>,
    pub nuc_stats_sum: Option<Function<'static>>,
    pub nuc_stats_fin_pack: Option<Function<'static>>,
    pub nuc_choose_packed: Option<Function<'static>>,
    pub nuc_top_part_bf16: Option<Function<'static>>,
    pub nuc_top_merge_bf16: Option<Function<'static>>,
}

impl<'a> SamplingKernels<'a> {
    pub fn load(d: &'a Driver, image: &[u8]) -> Self {
        let module = match Module::load(d, image) {
            Ok(m) => m,
            Err(_) => {
                return Self {
                    _module: None,
                    stats_fn: None,
                    pack_fn: None,
                    split_max: None,
                    split_sum: None,
                    split_fin: None,
                    max_fin: None,
                    max_merge: None,
                    gumbel_chunk: None,
                    gumbel_fin: None,
                    gumbel_merge: None,
                    nucleus_choose: None,
                    draft_chain: None,
                    draft_chain_search: None,
                    full_top2_chunk: None,
                    full_top2_fin: None,
                    full_top2_merge: None,
                    full_conf_finalize: None,
                    nuc_chunk: None,
                    nuc_fin: None,
                    nuc_merge: None,
                    nuc_top_part: None,
                    nuc_top_merge: None,
                    nuc_stats_sum: None,
                    nuc_stats_fin_pack: None,
                    nuc_choose_packed: None,
                    nuc_top_part_bf16: None,
                    nuc_top_merge_bf16: None,
                }
            }
        };
        let f = |name: &str| own_fn(&module, name);
        let k = Self {
            stats_fn: f("_ZN14dsv41_sampling12stats_kernelEPKfxidPd"),
            pack_fn: f("_ZN14dsv41_sampling11pack_kernelEPKfPKxiiPf"),
            split_max: f("dsv41_sampling_stats_max"),
            split_sum: f("dsv41_sampling_stats_sum"),
            split_fin: f("dsv41_sampling_stats_fin"),
            max_fin: f("dsv41_sampling_max_fin"),
            max_merge: f("dsv41_sampling_max_merge"),
            gumbel_chunk: f("dsv41_sampling_gumbel_chunk"),
            gumbel_fin: f("dsv41_sampling_gumbel_fin"),
            gumbel_merge: f("dsv41_sampling_gumbel_merge"),
            nucleus_choose: f("dsv41_sampling_nucleus_choose"),
            draft_chain: f("dsv41_draft_chain"),
            draft_chain_search: f("dsv41_draft_chain_search"),
            full_top2_chunk: f("dsv41_ds_gumbel_top2_chunk"),
            full_top2_fin: f("dsv41_ds_gumbel_top2_fin"),
            full_top2_merge: f("dsv41_ds_gumbel_top2_merge"),
            full_conf_finalize: f("dsv41_ds_conf_finalize"),
            nuc_chunk: f("dsv41_ds_nuc64_chunk"),
            nuc_fin: f("dsv41_ds_nuc64_fin"),
            nuc_merge: f("dsv41_ds_nuc64_merge_v2"),
            nuc_top_part: f("dsv41_sampling_nuc_top_part"),
            nuc_top_merge: f("dsv41_sampling_nuc_top_merge"),
            nuc_stats_sum: f("dsv41_sampling_stats_sum_fast"),
            nuc_stats_fin_pack: f("dsv41_sampling_stats_fin_pack"),
            nuc_choose_packed: f("dsv41_sampling_nucleus_choose_packed"),
            nuc_top_part_bf16: f("dsv41_sampling_nuc_top_part_bf16"),
            nuc_top_merge_bf16: f("dsv41_sampling_nuc_top_merge_bf16"),
            _module: Some(module),
        };
        k
    }

    /// The native CUDA DSpark chain (`TF_DSV41_DRAFT_CHAIN_CUDA`).
    pub fn has_draft_chain(&self) -> bool {
        self.draft_chain.is_some()
    }

    /// The wide-search chain kernel (`draft_chain_search`).
    pub fn has_draft_chain_search(&self) -> bool {
        self.draft_chain_search.is_some()
    }

    /// The full-vocab Markov-Gumbel chain's kernels (`MARKOV_FULL`).
    pub fn has_full_chain(&self) -> bool {
        self.full_top2_chunk.is_some()
            && self.full_top2_fin.is_some()
            && self.full_top2_merge.is_some()
            && self.full_conf_finalize.is_some()
    }

    /// The analytic K=64 draft nucleus (`TF_DSV41_DS_DRAFT_NUC`).
    pub fn has_full_nuc(&self) -> bool {
        self.nuc_chunk.is_some() && self.nuc_fin.is_some() && self.nuc_merge.is_some()
    }

    /// `dsv41_sampling::stats_kernel` / `pack_kernel` (SAMPLED_CAL's stats and candidate pack).
    pub fn has_stats_pack(&self) -> bool {
        self.stats_fn.is_some() && self.pack_fn.is_some()
    }

    /// `dsv41_sampling_split`: the per-SM statistics kernels.
    pub fn has_split(&self) -> bool {
        self.split_max.is_some() && self.split_sum.is_some() && self.split_fin.is_some()
    }

    /// `dsv41_sampling_gpu`'s keyed Gumbel-Max and nucleus choose.
    pub fn has_gpu_pick(&self) -> bool {
        self.max_fin.is_some()
            && self.max_merge.is_some()
            && self.gumbel_chunk.is_some()
            && self.gumbel_fin.is_some()
            && self.gumbel_merge.is_some()
            && self.nucleus_choose.is_some()
    }

    /// `dsv41_draft_chain`: the device chain over the gathered candidates [W][rows][2k] fp32 (values, then ids
    /// as int bits), `group` the slots a group (S when the gather is one contiguous region), `n` rows a slot.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_chain(
        &self,
        s: &Stream<'_>,
        gathered: u64,
        world: usize,
        k: usize,
        n: usize,
        group: usize,
        slots: usize,
        w1: u64,
        w2: u64,
        hid: u64,
        cw: u64,
        d: usize,
        rank: usize,
        has_conf: bool,
        slots_dev: u64,
        out_draft: u64,
        out_conf: u64,
        out_margin: u64,
        alpha: f32,
        beta: f32,
        out_emc: u64,
    ) -> Result<(), KernelError> {
        let f = self.draft_chain.as_ref().ok_or(KernelError::Missing("dsv41_draft_chain"))?;
        if !chain_shape_ok(world, k, n, slots) || group == 0 {
            return Err(KernelError::Shape);
        }
        let mut a = Args::new();
        a.add(gathered);
        a.add(world as c_int);
        a.add(k as c_int);
        a.add(n as c_int);
        a.add(group as c_int);
        a.add(slots as c_int);
        a.add(w1);
        a.add(w2);
        a.add(hid);
        a.add(cw);
        a.add(d as c_int);
        a.add(rank as c_int);
        a.add(c_int::from(has_conf));
        a.add(slots_dev);
        a.add(out_draft);
        a.add(out_conf);
        a.add(out_margin);
        a.add(alpha);
        a.add(beta);
        a.add(out_emc);
        f.launch(launch_cfg((slots as u32, 1, 1), (128, 1, 1)), s, &mut a)?;
        Ok(())
    }

    /// `dsv41_draft_chain_search`: the wide-search chain (gathered candidates plus the wide tail).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_chain_search(
        &self,
        s: &Stream<'_>,
        gathered: u64,
        tail_gathered: u64,
        world: usize,
        k: usize,
        k_tail: usize,
        n: usize,
        group: usize,
        slots: usize,
        w1: u64,
        w2: u64,
        hid: u64,
        cw: u64,
        d: usize,
        rank: usize,
        has_conf: bool,
        slots_dev: u64,
        out_draft: u64,
        out_conf: u64,
        out_margin: u64,
        alpha: f32,
        beta: f32,
    ) -> Result<(), KernelError> {
        let f = self
            .draft_chain_search
            .as_ref()
            .ok_or(KernelError::Missing("dsv41_draft_chain_search"))?;
        if !chain_shape_ok(world, k, n, slots) || group == 0 || k_tail == 0 {
            return Err(KernelError::Shape);
        }
        let mut a = Args::new();
        a.add(gathered);
        a.add(tail_gathered);
        a.add(world as c_int);
        a.add(k as c_int);
        a.add(k_tail as c_int);
        a.add(n as c_int);
        a.add(group as c_int);
        a.add(slots as c_int);
        a.add(w1);
        a.add(w2);
        a.add(hid);
        a.add(cw);
        a.add(d as c_int);
        a.add(rank as c_int);
        a.add(c_int::from(has_conf));
        a.add(slots_dev);
        a.add(out_draft);
        a.add(out_conf);
        a.add(out_margin);
        a.add(alpha);
        a.add(beta);
        f.launch(launch_cfg((slots as u32, 1, 1), (256, 1, 1)), s, &mut a)?;
        Ok(())
    }

    /// `dsGumbelTop2Local`: the per-rank top-2 of the full-vocab scores, in chunks, then a final reduce.
    #[allow(clippy::too_many_arguments)]
    pub fn full_gumbel_top2_local(
        &self,
        s: &Stream<'_>,
        scores: u64,
        v: usize,
        chunk_sz: usize,
        id0: u32,
        slots: usize,
        width: usize,
        step_i: usize,
        row_pos: u64,
        sparams: u64,
        part: u64,
        out: u64,
    ) -> Result<(), KernelError> {
        let fc = self.full_top2_chunk.as_ref().ok_or(KernelError::Missing("dsv41_ds_gumbel_top2_chunk"))?;
        let ff = self.full_top2_fin.as_ref().ok_or(KernelError::Missing("dsv41_ds_gumbel_top2_fin"))?;
        if slots == 0 || slots > FULL_SLOTS_MAX || v == 0 || chunk_sz == 0 || width == 0 {
            return Err(KernelError::Shape);
        }
        let chunks = cdiv(v, chunk_sz);
        let mut a1 = Args::new();
        a1.add(scores);
        a1.add(v as c_int);
        a1.add(chunk_sz as c_int);
        a1.add(id0 as c_int);
        a1.add(width as c_int);
        a1.add(step_i as c_int);
        a1.add(row_pos);
        a1.add(sparams);
        a1.add(part);
        fc.launch(launch_cfg((chunks as u32, slots as u32, 1), (256, 1, 1)), s, &mut a1)?;
        let mut a2 = Args::new();
        a2.add(part);
        a2.add(chunks as c_int);
        a2.add(slots as c_int);
        a2.add(out);
        ff.launch(launch_cfg((slots as u32, 1, 1), (32, 1, 1)), s, &mut a2)?;
        Ok(())
    }

    /// `dsGumbelTop2Merge`: merge the ranks' top-2s and write the step's token and margin.
    #[allow(clippy::too_many_arguments)]
    pub fn full_gumbel_top2_merge(
        &self,
        s: &Stream<'_>,
        gathered: u64,
        world: usize,
        slots: usize,
        width: usize,
        step_i: usize,
        sparams: u64,
        out_tok: u64,
        out_margin: u64,
    ) -> Result<(), KernelError> {
        let f = self.full_top2_merge.as_ref().ok_or(KernelError::Missing("dsv41_ds_gumbel_top2_merge"))?;
        if slots == 0 || slots > FULL_SLOTS_MAX || world == 0 || width == 0 {
            return Err(KernelError::Shape);
        }
        let mut a = Args::new();
        a.add(gathered);
        a.add(world as c_int);
        a.add(slots as c_int);
        a.add(width as c_int);
        a.add(step_i as c_int);
        a.add(sparams);
        a.add(out_tok);
        a.add(out_margin);
        f.launch(launch_cfg((1, 1, 1), (32, 1, 1)), s, &mut a)?;
        Ok(())
    }

    /// `dsNuc64Local`: the per-rank analytic K=64 draft nucleus (`DS_DRAFT_NUC`).
    #[allow(clippy::too_many_arguments)]
    pub fn full_nuc64_local(
        &self,
        s: &Stream<'_>,
        scores: u64,
        v: usize,
        chunk_sz: usize,
        id0: u32,
        slots: usize,
        width: usize,
        step_i: usize,
        row_pos: u64,
        sparams: u64,
        part: u64,
        out: u64,
    ) -> Result<(), KernelError> {
        let fc = self.nuc_chunk.as_ref().ok_or(KernelError::Missing("dsv41_ds_nuc64_chunk"))?;
        let ff = self.nuc_fin.as_ref().ok_or(KernelError::Missing("dsv41_ds_nuc64_fin"))?;
        if slots == 0 || slots > FULL_SLOTS_MAX || v == 0 || chunk_sz == 0 || width == 0 {
            return Err(KernelError::Shape);
        }
        let chunks = cdiv(v, chunk_sz);
        if chunks == 0 || chunks > FULL_NUC_CHUNKS_MAX {
            return Err(KernelError::Shape);
        }
        let mut a1 = Args::new();
        a1.add(scores);
        a1.add(v as c_int);
        a1.add(chunk_sz as c_int);
        a1.add(id0 as c_int);
        a1.add(width as c_int);
        a1.add(step_i as c_int);
        a1.add(row_pos);
        a1.add(sparams);
        a1.add(part);
        fc.launch(launch_cfg((chunks as u32, slots as u32, 1), (256, 1, 1)), s, &mut a1)?;
        let mut a2 = Args::new();
        a2.add(part);
        a2.add(chunks as c_int);
        a2.add(slots as c_int);
        a2.add(sparams);
        a2.add(out);
        ff.launch(launch_cfg((slots as u32, 1, 1), (512, 1, 1)), s, &mut a2)?;
        Ok(())
    }

    /// `dsNuc64Merge`: merge the ranks' records, cut the nucleus and pick the step's token.
    #[allow(clippy::too_many_arguments)]
    pub fn full_nuc64_merge(
        &self,
        s: &Stream<'_>,
        gathered: u64,
        world: usize,
        slots: usize,
        width: usize,
        step_i: usize,
        row_pos: u64,
        sparams: u64,
        gamma: f64,
        out_tok: u64,
        out_margin: u64,
    ) -> Result<(), KernelError> {
        let f = self.nuc_merge.as_ref().ok_or(KernelError::Missing("dsv41_ds_nuc64_merge_v2"))?;
        if slots == 0 || slots > FULL_SLOTS_MAX || world == 0 || width == 0 {
            return Err(KernelError::Shape);
        }
        let mut a = Args::new();
        a.add(gathered);
        a.add(world as c_int);
        a.add(slots as c_int);
        a.add(width as c_int);
        a.add(step_i as c_int);
        a.add(row_pos);
        a.add(sparams);
        a.add(gamma);
        a.add(out_tok);
        a.add(out_margin);
        f.launch(launch_cfg((slots as u32, 1, 1), (128, 1, 1)), s, &mut a)?;
        Ok(())
    }

    /// `dsConfFinalize`: the confidence head over `S * emit_j` rows.
    #[allow(clippy::too_many_arguments)]
    pub fn full_conf_finalize(
        &self,
        s: &Stream<'_>,
        hid: u64,
        cw: u64,
        w1: u64,
        row_ids: u64,
        out_tok: u64,
        d: usize,
        rank: usize,
        slots: usize,
        width: usize,
        logit_width: usize,
        emit_j: usize,
        vocab: usize,
        out_conf: u64,
    ) -> Result<(), KernelError> {
        let f = self
            .full_conf_finalize
            .as_ref()
            .ok_or(KernelError::Missing("dsv41_ds_conf_finalize"))?;
        if slots == 0 || slots > FULL_SLOTS_MAX || width == 0 || emit_j == 0 || emit_j > width {
            return Err(KernelError::Shape);
        }
        let mut a = Args::new();
        a.add(hid);
        a.add(cw);
        a.add(w1);
        a.add(row_ids);
        a.add(out_tok);
        a.add(d as c_int);
        a.add(rank as c_int);
        a.add(slots as c_int);
        a.add(width as c_int);
        a.add(logit_width as c_int);
        a.add(emit_j as c_int);
        a.add(vocab as c_int);
        a.add(out_conf);
        f.launch(launch_cfg(((slots * emit_j) as u32, 1, 1), (256, 1, 1)), s, &mut a)?;
        Ok(())
    }

    /// `sampling.stats_kernel`: per-row (max, sum exp(v/t - max/t)) in f64 [rows, 2].
    pub fn stats(&self, s: &Stream<'_>, lg: u64, ld: usize, rows: usize, c: usize, t: f64, out: u64) -> Result<(), KernelError> {
        let f = self.stats_fn.as_ref().ok_or(KernelError::Missing("stats_kernel"))?;
        if rows < 1 || c < 1 || !(t > 0.0) {
            return Err(KernelError::Shape);
        }
        let mut a = Args::new();
        a.add(lg);
        a.add(ld as i64);
        a.add(c as c_int);
        a.add(t);
        a.add(out);
        f.launch(launch_cfg((rows as u32, 1, 1), (1024, 1, 1)), s, &mut a)?;
        Ok(())
    }

    /// `sampling.pack_kernel`: fp32 [rows, 2k] at `out` from vals fp32 / cols int64 [rows, k].
    pub fn pack(
        &self,
        s: &Stream<'_>,
        vals: u64,
        cols: u64,
        rows: usize,
        k: usize,
        id0: u32,
        out: u64,
    ) -> Result<(), KernelError> {
        let f = self.pack_fn.as_ref().ok_or(KernelError::Missing("pack_kernel"))?;
        if rows < 1 || k < 1 {
            return Err(KernelError::Shape);
        }
        let mut a = Args::new();
        a.add(vals);
        a.add(cols);
        a.add(k as c_int);
        a.add(id0 as c_int);
        a.add(out);
        f.launch(launch_cfg((rows as u32, 1, 1), (256, 1, 1)), s, &mut a)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_structs_match_the_kernels() {
        assert_eq!(std::mem::size_of::<DraftChainSlot>(), 56);
        assert_eq!(std::mem::size_of::<FullSlotParam>(), 32);
        assert_eq!(std::mem::size_of::<GumbelPair>(), 16);
        assert_eq!(std::mem::size_of::<GumbelTop2>(), 32);
        assert_eq!(std::mem::size_of::<DsNucRecord>(), 560);
        assert_eq!(std::mem::size_of::<EmcProposal>(), 1552);
        assert_eq!(FULL_NUC_RECORD_BYTES, std::mem::size_of::<DsNucRecord>());
        assert_eq!(FULL_NUC_RECORD_F64 * 8, FULL_NUC_RECORD_BYTES);
    }

    #[test]
    fn draft_params_of_masks_the_seed_and_defaults_to_greedy() {
        let smp = Sampling {
            seed: (1u64 << 63) | 77,
            temperature: 0.8,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.05,
        };
        let base = DraftParams::of(Some(&smp), 100);
        assert_eq!(base.seed, 77);
        assert_eq!(base.pos0, 101);
        assert!(base.sampled);
        assert_eq!(base.top_k, 20);
        assert_eq!(base, DraftParams::of_scaled(Some(&smp), 100, 1.0));
        let half = DraftParams::of_scaled(Some(&smp), 100, 0.5);
        assert!(half.sampled);
        assert_eq!(half.seed, base.seed);
        assert_eq!(half.pos0, base.pos0);
        assert_eq!(half.top_k, base.top_k);
        assert!((half.temperature - 0.4).abs() < 1e-12);
        let greedy_p = DraftParams::of_scaled(Some(&smp), 100, 0.0);
        assert!(!greedy_p.sampled);
        assert_eq!(greedy_p.pos0, 101);
        assert!(!DraftParams::of_scaled(None, 100, 0.5).sampled);
        let g = DraftParams::of(None, 99);
        assert_eq!(g, DraftParams::greedy(99));
        assert_eq!((g.pos0, g.top_k, g.sampled), (100, 0, false));
        let zero_t = Sampling {
            temperature: 0.0,
            ..smp
        };
        assert!(!DraftParams::of(Some(&zero_t), 100).sampled);
    }

    #[test]
    fn proposal_calibration_validates_like_dspark() {
        let c = ProposalCal::from_raw(2.0, 0.5, None, None, 0.9);
        assert_eq!((c.alpha, c.beta, c.alpha_tail, c.beta_tail, c.top_p), (2.0, 0.5, 2.0, 0.5, 0.9));
        // non-finite / out-of-range values fall back to 1.0
        let c = ProposalCal::from_raw(f64::NAN, -1.0, Some(f64::INFINITY), Some(-0.0), 0.0);
        assert_eq!((c.alpha, c.beta, c.alpha_tail, c.beta_tail), (1.0, 1.0, 1.0, 0.0));
        let c = ProposalCal::from_raw(1.0, 1.0, Some(3.0), Some(4.0), 0.0);
        assert_eq!((c.alpha_tail, c.beta_tail), (3.0, 4.0));
        // effective top_p: override only when the slot samples with 0 < top_p <= 1
        let cal = ProposalCal {
            top_p: 0.8,
            ..ProposalCal::default()
        };
        let smp = DraftParams::of(
            Some(&Sampling {
                seed: 1,
                temperature: 1.0,
                top_k: 20,
                top_p: 0.95,
                min_p: 0.0,
            }),
            10,
        );
        assert_eq!(cal.effective_top_p(&smp), 0.8);
        assert_eq!(ProposalCal::default().effective_top_p(&smp), 0.95);
        assert_eq!(cal.effective_top_p(&DraftParams::greedy(10)), 1.0);
        let full = DraftParams::of(
            Some(&Sampling {
                seed: 1,
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
            }),
            10,
        );
        assert_eq!(cal.effective_top_p(&full), 0.8);
    }

    #[test]
    fn staged_chain_slots_match_the_zig_stage_args() {
        let greedy = DraftParams::greedy(99);
        let smp = DraftParams::of(
            Some(&Sampling {
                seed: (1u64 << 63) | 77,
                temperature: 0.7,
                top_k: 20,
                top_p: 0.95,
                min_p: 0.05,
            }),
            1234,
        );
        let cal = ProposalCal::default();
        let mut out = [DraftChainSlot::default(); 2];
        let n = stage_chain_slots(&[11, 22], &[greedy, smp], &cal, &mut out).unwrap();
        assert_eq!(n, 2);
        assert_eq!(
            out[0],
            DraftChainSlot {
                seed: 0,
                pos0: 100,
                anchor: 11,
                top_k: 0,
                sampled: 0,
                pad: 0,
                temp: 1.0,
                top_p: 1.0,
                min_p: 0.0,
            }
        );
        assert_eq!(
            out[1],
            DraftChainSlot {
                seed: 77,
                pos0: 1235,
                anchor: 22,
                top_k: 20,
                sampled: 1,
                pad: 0,
                temp: 0.7,
                top_p: 0.95,
                min_p: 0.05,
            }
        );
        // the calibration override replaces a sampled slot's top_p
        let cal2 = ProposalCal {
            top_p: 0.9,
            ..ProposalCal::default()
        };
        let mut out2 = [DraftChainSlot::default(); 1];
        stage_chain_slots(&[22], &[smp], &cal2, &mut out2).unwrap();
        assert_eq!(out2[0].top_p, 0.9);
        // too many slots / mismatched lengths
        assert!(stage_chain_slots(&[0; 17], &[greedy; 17], &cal, &mut [DraftChainSlot::default(); 17]).is_err());
        assert!(stage_chain_slots(&[1, 2], &[greedy], &cal, &mut out).is_err());
        // full slot params and the alg/nucleus selection
        let fp = full_slot_param(&smp, &cal);
        assert_eq!(fp, FullSlotParam { seed: 77, temp: 0.7, top_p: 0.95, sampled: 1, top_k: 20 });
        assert!(full_needs_nucleus(&fp));
        assert_eq!(full_alg(true, &[fp]), 2);
        assert_eq!(full_alg(false, &[fp]), 1);
        assert_eq!(full_alg(true, &[full_slot_param(&greedy, &cal)]), 1);
        assert!(!full_needs_nucleus(&full_slot_param(&greedy, &cal)));
    }

    #[test]
    fn shape_gates_match_the_zig() {
        assert_eq!(chain_k(2), 64);
        assert_eq!(chain_k(4), 32);
        assert_eq!(chain_k(1), 64);
        assert!(chain_shape_ok(2, 64, 5, 4));
        assert!(chain_shape_ok(2, 64, 16, 16));
        assert!(!chain_shape_ok(2, 64, 17, 1));
        assert!(!chain_shape_ok(2, 64, 5, 17));
        assert!(!chain_shape_ok(2, 65, 5, 1));
        assert!(!chain_shape_ok(2, 64, 0, 1));
        assert!(!chain_shape_ok(2, 64, 5, 0));
        assert!(full_ready(2, 2, 4, 4));
        assert!(full_ready(2, 2, 3, 5));
        assert!(!full_ready(2, 2, 4, 5)); // 20 > 16
        assert!(full_ready(1, 2, 3, 3));
        assert!(!full_ready(1, 2, 3, 4)); // FULL3 width cap
        assert!(!full_ready(2, 4, 1, 1));
        assert!(!full_ready(0, 2, 1, 1));
        assert!(!full_ready(2, 2, 5, 1));
        assert_eq!(full_group_slots(5), 3);
        assert_eq!(full_group_slots(4), 4);
        assert_eq!(full_group_slots(3), 4);
        assert_eq!(full_group_slots(0), 0);
    }

    #[test]
    fn chain_output_layout_and_unpacking() {
        let rows_max = 160usize;
        let (d, c, m) = chain_out_offsets(rows_max);
        assert_eq!((d, c, m), (0, 160, 320));
        let base = 0x1000u64;
        let (pd, pc, pm) = chain_out_ptrs(base, rows_max);
        assert_eq!((pd, pc, pm), (base, base + 640, base + 1280));
        let mut words = vec![0u32; chain_out_words(rows_max)];
        let (slots, n, steps) = (2usize, 5usize, 3usize);
        for s in 0..slots {
            for i in 0..n {
                let idx = s * n + i;
                words[d + idx] = (100 + s * 10 + i) as u32;
                words[c + idx] = (0.25f32 * (idx as f32 + 1.0)).to_bits();
                words[m + idx] = (idx as f32).to_bits();
            }
        }
        for s in 0..slots {
            for i in 0..steps {
                assert_eq!(draft_of(&words, rows_max, s, i, n), (100 + s * 10 + i) as i32);
                assert_eq!(conf_of(&words, rows_max, s, i, n), 0.25f32 * ((s * n + i) as f32 + 1.0));
                assert_eq!(margin_of(&words, rows_max, s, i, n), (s * n + i) as f32);
            }
        }
    }

    #[test]
    fn host_chain_is_greedy_by_value_then_id_and_conf_is_the_sigmoid() {
        // a tiny Markov table: rank 2, vocab 4
        let rank = 2usize;
        let w1: Vec<u16> = vec![
            0x3f80, 0x0000, // token 0: 1.0, 0.0
            0x4000, 0x0000, // token 1: 2.0, 0.0
            0x0000, 0x3f80, // token 2: 0.0, 1.0
            0x0000, 0x0000, // token 3
        ];
        let w2: Vec<u16> = vec![
            0x3f80, 0x0000, // id 0: 1.0, 0.0
            0x3f80, 0x0000, // id 1: 1.0, 0.0
            0x0000, 0x3f80, // id 2: 0.0, 1.0
            0x4000, 0x0000, // id 3: 2.0, 0.0
        ];
        let cw: Vec<f32> = vec![0.5, 0.5, 1.0, 1.0, 1.0, 1.0]; // D=4? here hid len 4, rank 2 -> D=4? cw = D + rank = 6
        // one slot, n = 2 rows, c = 3 candidates
        let ids = [0i32, 1, 2, /* row 1 */ 1, 2, 3];
        let base = [1.0f32, 1.0, 1.0, 1.0, 1.0, 1.0];
        let hid = [1.0f32; 4 * 2];
        let mut drafts = [0u32; 2];
        let mut conf = [0.0f32; 2];
        chain_greedy_host(&w1, &w2, rank, Some(&cw), &ids, &base, 3, 2, 1, Some(&hid), 1.0, 1.0, &mut drafts, &mut conf).unwrap();
        // step 0: prev = anchor 1; bias(1, id): id 0 -> 2.0, id 1 -> 2.0, id 2 -> 0.0; z = 3,3,1; tie 0/1 -> id 0
        assert_eq!(drafts[0], 0);
        // step 1: prev = 0; bias(0, id): id 0 -> 1.0, id 1 -> 1.0, id 2 -> 0.0; row1 ids [1,2,3] -> z = 2,1,3 -> id 3
        assert_eq!(drafts[1], 3);
        // conf: sigmoid(hid.row . cw[0..4] + w1[prev] . cw[4..6]); hid=1 so hid part = 0.5+0.5+1+1 = 3.0
        // step 0 prev=anchor=1: w1[1] = [2,0] -> . [1,1] = 2.0 -> total 5.0
        assert!((conf[0] - (1.0f32 / (1.0 + (-5.0f64).exp()) as f32)).abs() < 1e-6);
        // step 1 prev=0: w1[0] = [1,0] -> 1.0 -> total 4.0
        assert!((conf[1] - (1.0f32 / (1.0 + (-4.0f64).exp()) as f32)).abs() < 1e-6);
        // negative ids are dead
        assert_eq!(greedy_pick(&[-1, -1], &[f32::NEG_INFINITY, f32::NEG_INFINITY]), None);
        assert_eq!(greedy_pick(&[5, 3], &[1.0, 1.0]), Some(3));
    }

    #[test]
    fn checkpoint_f16_markov_head_converts_to_the_bf16_the_device_kernels_read() {
        // markov_head.head.weight is F16 in the checkpoint (markov_embed is BF16); the host Markov loop reads HEAD
        // as fp16, while the chain/full-vocab kernels read w2 as bf16. Reading the raw F16 bits as bf16 (0x3C00 vs
        // 0x3F80 for 1.0) is the semantic bug that collapsed draft acceptance.
        assert_eq!(f16_bits_to_bf16_bits(0x3C00), 0x3F80); // 1.0
        assert_eq!(f16_bits_to_bf16_bits(0xC100), 0xC020); // -2.5
        assert_eq!(f16_bits_to_bf16_bits(0x0001), 0x3380); // 2^-24 (f16 subnormal)
        assert_eq!(f16_bits_to_bf16_bits(0x7BFF), 0x4780); // 65504 rounds up to bf16 65536
        assert_eq!(f16_bits_to_bf16_bits(0x7C00), 0x7F80); // +inf
        assert_eq!(f16_bits_to_bf16_bits(0x7E00), 0x7FC0); // quiet NaN
        assert_eq!(f16_bits_to_f32(0x3C00), 1.0);
        assert_eq!(f16_bits_to_f32(0xC100), -2.5);
        assert_eq!(f16_bits_to_f32(0x0001), 2f32.powi(-24));
        // ties to even, as the Zig's bf16Round
        assert_eq!(f32_bits_to_bf16_bits((1.0f32 + 1.0 / 256.0).to_bits()), 0x3F80);
        assert_eq!(f32_bits_to_bf16_bits((1.0f32 + 3.0 / 256.0).to_bits()), 0x3F82);
        // the raw F16 bits are not the bf16 bits
        assert_ne!(0x3C00u16, 0x3F80u16);
    }

    #[test]
    fn markov_bias_sums_in_rank_order() {
        let w1 = [0x3f80u16, 0x4000, 0x3f80, 0x3f80];
        let w2 = [0x4000u16, 0x3f80, 0x3f80, 0x3f80];
        // prev 0: [1.0, 2.0], id 1: [1.0, 1.0] -> 1*1 + 2*1 = 3.0
        assert_eq!(markov_bias(&w1, &w2, 2, 0, 1), 3.0);
        assert_eq!(bf16(0x3f80), 1.0);
        assert_eq!(bf16(0x4000), 2.0);
    }

    #[test]
    fn fp8_block_scale_matches_the_pack_kernel() {
        assert_eq!(fp8_scale(448.0), (127, 1.0));
        assert_eq!(fp8_scale_value(127), 1.0);
        assert_eq!(fp8_scale(896.0), (128, 0.5));
        assert_eq!(fp8_scale_value(128), 2.0);
        assert_eq!(fp8_scale(1.0), (119, 256.0));
        assert_eq!(fp8_scale_value(119), f32::from_bits(119u32 << 23));
        // the kernel floors a zero block at amax = 1e-4 -> exp_val = -22
        assert_eq!(fp8_scale(0.0), (105, 4194304.0));
        assert_eq!(fp8_scale_value(105), f32::from_bits(105u32 << 23));
        assert_eq!(fp8_scale_value(0), f32::from_bits(0x0040_0000));
        assert_eq!(fp8_scale(-896.0), (128, 0.5));
    }

    #[test]
    fn missing_symbols_gate_every_device_feature_off() {
        let sk = SamplingKernels {
            _module: None,
            stats_fn: None,
            pack_fn: None,
            split_max: None,
            split_sum: None,
            split_fin: None,
            max_fin: None,
            max_merge: None,
            gumbel_chunk: None,
            gumbel_fin: None,
            gumbel_merge: None,
            nucleus_choose: None,
            draft_chain: None,
            draft_chain_search: None,
            full_top2_chunk: None,
            full_top2_fin: None,
            full_top2_merge: None,
            full_conf_finalize: None,
            nuc_chunk: None,
            nuc_fin: None,
            nuc_merge: None,
            nuc_top_part: None,
            nuc_top_merge: None,
            nuc_stats_sum: None,
            nuc_stats_fin_pack: None,
            nuc_choose_packed: None,
            nuc_top_part_bf16: None,
            nuc_top_merge_bf16: None,
        };
        assert!(!sk.has_draft_chain());
        assert!(!sk.has_draft_chain_search());
        assert!(!sk.has_full_chain());
        assert!(!sk.has_full_nuc());
        assert!(!sk.has_stats_pack());
        assert!(!sk.has_split());
        assert!(!sk.has_gpu_pick());
        let gk = GlueKernels {
            _module: None,
            cands_part: None,
            cands_merge: None,
            cands_part_anchor: None,
            cands_merge_markov: None,
            markov_anchor_scores: None,
            markov_scores_full: None,
            markov_pack_fp8: None,
            markov_scores_full_fp8: None,
            compact_final: None,
        };
        assert!(!gk.has_cands());
        assert!(!gk.has_markov_full());
        assert!(!gk.has_markov_fp8());
        assert!(!gk.has_cands_markov());
    }
}
