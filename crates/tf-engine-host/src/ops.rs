//! The torch operations of the served forward that only move or widen bytes, on TensorFold's own torch-op kernels
//! (zig/kernels/cuda/torch_ops: pointwise.cu, movement.cu; ours in dsv41_ops.cu) with their development launchers'
//! geometry: `.float()` of bf16 and fp16 (exact), `.to(bf16)` of fp32 (round to nearest even), `.contiguous()` and row
//! copies, row gathers and scatters by index (`t[idx]`, `t[idx] = rows`), and the integer selections of the indexer
//! (torch's top-k of int64 keys, kernels.topk_indices). Their bytes are the same as torch's by construction; the layer
//! gate checks them.
//! Mirrors `ops.zig`.

use std::ffi::c_int;
use std::fmt;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

use crate::cuda_abi::Dim3;
use crate::cuda_driver::{CudaError, Driver};
use crate::cuda_launch::{Args, Config};
use crate::cuda_runtime::{Module, Stream};

/// launch_shape.h's tf_launch_blocks: a block a `threads` elements, at most 65535.
pub fn blocks(count: usize, threads: usize) -> u32 {
    ((count + threads - 1) / threads).min(65535) as u32
}

/// The paced prefetch's delay before the first wave, in nanoseconds (TF_EXL3_L2_DELAY_NS at Model.open).
pub static L2_DELAY_NS: AtomicI64 = AtomicI64::new(3000);
/// The paced prefetch's bandwidth in GB/s, as f64 bits (TF_EXL3_L2_RATE_GBPS at Model.open; 0 GB/s: every chunk at
/// once).
pub static L2_RATE_GBPS_BITS: AtomicU64 = AtomicU64::new(0x406c_c000_0000_0000); // 230.0

/// Sets the paced prefetch's settings (Zig's `l2_delay_ns` / `l2_rate_gbps`).
pub fn set_l2(delay_ns: i64, rate_gbps: f64) {
    L2_DELAY_NS.store(delay_ns, Ordering::Relaxed);
    L2_RATE_GBPS_BITS.store(rate_gbps.to_bits(), Ordering::Relaxed);
}

/// The paced prefetch's delay before the first wave, in nanoseconds.
pub fn l2_delay_ns() -> i64 {
    L2_DELAY_NS.load(Ordering::Relaxed)
}

/// The paced prefetch's bandwidth in GB/s.
pub fn l2_rate_gbps() -> f64 {
    f64::from_bits(L2_RATE_GBPS_BITS.load(Ordering::Relaxed))
}

/// tf_ds_l2_prefetch_kernel's argument: up to 16 device ranges (their first byte and length).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Prefetch {
    pub ptr: [u64; 16],
    pub bytes: [u64; 16],
    pub n: c_int,
}

impl Default for Prefetch {
    fn default() -> Self {
        Self {
            ptr: [0; 16],
            bytes: [0; 16],
            n: 0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpsError {
    BadTopK,
    Overlap,
    UnsupportedShape,
    MissingFunction { name: String },
    Cuda(CudaError),
}

impl fmt::Display for OpsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OpsError::BadTopK => write!(f, "top-k size out of range"),
            OpsError::Overlap => write!(f, "rows overlap"),
            OpsError::UnsupportedShape => write!(f, "unsupported shape"),
            OpsError::MissingFunction { name } => write!(f, "missing kernel symbol {name}"),
            OpsError::Cuda(e) => write!(f, "CUDA error: {e:?}"),
        }
    }
}

impl std::error::Error for OpsError {}

impl From<CudaError> for OpsError {
    fn from(value: CudaError) -> Self {
        OpsError::Cuda(value)
    }
}

pub const TO_F32_FN: &str = "tf_bf16_to_f32_kernel";
pub const F16_TO_F32_FN: &str = "tf_ds_f16_to_f32_kernel";
pub const ADD2_BF16_FN: &str = "tf_ds_add2_bf16_kernel";
pub const Y_WIDEN_FN: &str = "tf_ds_ywiden_kernel";
pub const TOPK_I64_FN: &str = "tf_ds_topk_i64_kernel";
pub const TOPK_INDICES_FN: &str = "tf_ds_topk_indices_kernel";
pub const SCATTER_ROWS_FN: &str = "tf_ds_scatter_rows_kernel";
pub const CAND_FAST_FN: &str = "tf_ds_cand_fast_kernel";
pub const IOTA_VIS_FN: &str = "tf_ds_iota_vis_kernel";
pub const L2_PREFETCH_FN: &str = "tf_ds_l2_prefetch_kernel";
pub const BLOCK_MAX_FN: &str = "tf_ds_block_max_kernel";
pub const POOL_PICK_FN: &str = "tf_ds_pool_pick_kernel";
pub const APPLY_POOL_FN: &str = "tf_ds_apply_pool_kernel";
pub const TO_BF16_FN: &str = "tf_f32_to_bf16_kernel";
pub const STRIDED_FN: &str = "tf_strided_copy_kernel";
pub const GATHER_ROWS_FN: &str = "tf_gather_rows_kernel";
pub const COPY16_FN: &str = "tf_ds_copy_rows16_kernel";
pub const ARGMAX_ROWS_FN: &str = "tf_ds_argmax_rows_kernel";
pub const GPU_CLOCK_FN: &str = "tf_ds_clock_kernel";
pub const REST_GROUP_FN: &str = "tf_ds_rest_group_kernel";
pub const REMAP_PICKS_FN: &str = "tf_ds_remap_picks_kernel";
pub const ASSEMBLE_REST_FN: &str = "tf_ds_assemble_rest_kernel";
pub const KEYS_REBASE_FN: &str = "tf_ds_keys_rebase_kernel";

/// The symbols resolved from the pointwise image.
pub const POINTWISE_FUNCTIONS: [&str; 2] = [TO_F32_FN, TO_BF16_FN];
/// The symbols resolved from the movement image.
pub const MOVEMENT_FUNCTIONS: [&str; 2] = [STRIDED_FN, GATHER_ROWS_FN];
/// The symbols resolved from the family image.
pub const FAMILY_FUNCTIONS: [&str; 19] = [
    F16_TO_F32_FN,
    ADD2_BF16_FN,
    Y_WIDEN_FN,
    TOPK_I64_FN,
    TOPK_INDICES_FN,
    SCATTER_ROWS_FN,
    CAND_FAST_FN,
    IOTA_VIS_FN,
    L2_PREFETCH_FN,
    BLOCK_MAX_FN,
    POOL_PICK_FN,
    APPLY_POOL_FN,
    COPY16_FN,
    ARGMAX_ROWS_FN,
    GPU_CLOCK_FN,
    REST_GROUP_FN,
    REMAP_PICKS_FN,
    ASSEMBLE_REST_FN,
    KEYS_REBASE_FN,
];

/// A planned launch's geometry and packed arguments, before a module function is resolved.
struct Launch {
    config: Config,
    args: Args,
}

fn dim3(x: u32, y: u32) -> Dim3 {
    Dim3 { x, y, z: 1 }
}

fn launch_config(grid_x: u32, grid_y: u32, block_x: u32, block_y: u32, shared: u32) -> Config {
    Config {
        grid: dim3(grid_x, grid_y),
        block: dim3(block_x, block_y),
        shared,
        ..Config::default()
    }
}

fn require(module: &Module<'_>, name: &str) -> Result<(), OpsError> {
    module
        .function(name)
        .map(|_| ())
        .map_err(|_| OpsError::MissingFunction {
            name: name.to_string(),
        })
}

fn launch(
    module: &Module<'_>,
    name: &str,
    plan: Option<Launch>,
    stream: &Stream<'_>,
) -> Result<(), OpsError> {
    let Some(mut plan) = plan else {
        return Ok(());
    };
    let f = module
        .function(name)
        .map_err(|_| OpsError::MissingFunction {
            name: name.to_string(),
        })?;
    f.launch(plan.config, stream, &mut plan.args)?;
    Ok(())
}

pub struct Ops<'a> {
    pub pointwise: Module<'a>,
    pub movement: Module<'a>,
    pub family: Module<'a>,
}

impl<'a> Ops<'a> {
    /// The three images (cuda.kernels.torch_pointwise, torch_movement and dsv41_ops, or the fatbins' bytes).
    pub fn load(
        driver: &'a Driver,
        pointwise: &[u8],
        movement: &[u8],
        family: &[u8],
    ) -> Result<Ops<'a>, OpsError> {
        let pw = Module::load(driver, pointwise)?;
        let mv = Module::load(driver, movement)?;
        let fm = Module::load(driver, family)?;
        for name in POINTWISE_FUNCTIONS {
            require(&pw, name)?;
        }
        for name in MOVEMENT_FUNCTIONS {
            require(&mv, name)?;
        }
        for name in FAMILY_FUNCTIONS {
            require(&fm, name)?;
        }
        Ok(Ops {
            pointwise: pw,
            movement: mv,
            family: fm,
        })
    }

    /// `.float()` of `count` bf16 values (exact).
    pub fn to_f32(
        &self,
        s: &Stream<'_>,
        input: u64,
        out: u64,
        count: usize,
    ) -> Result<(), OpsError> {
        launch(&self.pointwise, TO_F32_FN, plan_to_f32(input, out, count), s)
    }

    /// `.float()` of `count` fp16 values (exact).
    pub fn f16_to_f32(
        &self,
        s: &Stream<'_>,
        input: u64,
        out: u64,
        count: usize,
    ) -> Result<(), OpsError> {
        launch(
            &self.family,
            F16_TO_F32_FN,
            plan_to_f32(input, out, count),
            s,
        )
    }

    /// Comm.sum of two ranks' fp32 partials then `.to(bf16)`: out = bf16(g0 + g1), one fp32 add in rank order.
    pub fn add2_bf16(
        &self,
        s: &Stream<'_>,
        g0: u64,
        g1: u64,
        out: u64,
        count: usize,
    ) -> Result<(), OpsError> {
        launch(
            &self.family,
            ADD2_BF16_FN,
            plan_add2_bf16(g0, g1, out, count),
            s,
        )
    }

    /// prompt2d ySums: pieces bf16 [4, half, w] -> dst fp32 [n, 2 w], widened exactly (tf_ds_ywiden_kernel).
    pub fn y_widen(
        &self,
        s: &Stream<'_>,
        pieces: u64,
        dst: u64,
        n: usize,
        half: usize,
        w: usize,
    ) -> Result<(), OpsError> {
        launch(
            &self.family,
            Y_WIDEN_FN,
            plan_y_widen(pieces, dst, n, half, w),
            s,
        )
    }

    /// keys.topk(k, sorted=False).values of unique int64 keys [rows, n] (row stride ks) into top [rows, k], the set in no
    /// particular order (_topk_finish sorts the indices).
    pub fn topk_i64(
        &self,
        s: &Stream<'_>,
        keys: u64,
        ks: usize,
        rows: usize,
        n: usize,
        k: usize,
        top: u64,
    ) -> Result<(), OpsError> {
        launch(
            &self.family,
            TOPK_I64_FN,
            plan_topk_i64(keys, ks, rows, n, k, top)?,
            s,
        )
    }

    /// kernels.topk_indices(score, k) with torch.where(top < vis, top, -1): each row's k highest fp32 scores' columns
    /// ascending (ties to the lower column), a column at or past vis[r] as -1. score [rows, n] (row stride ss), vis
    /// [rows] int64, out [rows, k] int64.
    pub fn topk_indices(
        &self,
        s: &Stream<'_>,
        score: u64,
        ss: usize,
        rows: usize,
        n: usize,
        k: usize,
        vis: u64,
        out: u64,
    ) -> Result<(), OpsError> {
        launch(
            &self.family,
            TOPK_INDICES_FN,
            plan_topk_indices(score, ss, rows, n, k, vis, out)?,
            s,
        )
    }

    /// dst row idx[i] = src row i (`t[idx] = rows`, distinct int64 indices): `rows` rows of `bytes` bytes, src rows
    /// `src_ld` bytes apart, dst rows `dst_ld`.
    pub fn scatter_rows(
        &self,
        s: &Stream<'_>,
        src: u64,
        src_ld: usize,
        idx: u64,
        dst: u64,
        dst_ld: usize,
        bytes: usize,
        rows: usize,
    ) -> Result<(), OpsError> {
        launch(
            &self.family,
            SCATTER_ROWS_FN,
            plan_scatter_rows(src, src_ld, idx, dst, dst_ld, bytes, rows),
            s,
        )
    }

    /// rounds.py _candidates_fast's mask when the pool takes every block: out [rows, nb] u8 (row stride os) = the block
    /// of bsize scores (row stride ss) has a maximum above -inf, or is the row's newest, (vis - 1) // bsize.
    pub fn cand_fast(
        &self,
        s: &Stream<'_>,
        score: u64,
        ss: usize,
        nb: usize,
        bsize: usize,
        vis: u64,
        out: u64,
        os: usize,
        rows: usize,
    ) -> Result<(), OpsError> {
        launch(
            &self.family,
            CAND_FAST_FN,
            plan_cand_fast(score, ss, nb, bsize, vis, out, os, rows),
            s,
        )
    }

    /// Every 128-byte line of `pf`'s ranges touched into L2 (one block of 128 threads); writes nothing.
    pub fn l2_prefetch(&self, s: &Stream<'_>, pf: Prefetch) -> Result<(), OpsError> {
        let delay_ns = l2_delay_ns();
        let wave_ns = l2_wave_ns(l2_rate_gbps());
        launch(
            &self.family,
            L2_PREFETCH_FN,
            plan_l2_prefetch(pf, delay_ns, wave_ns),
            s,
        )
    }

    /// The indexer's selection of every scanned key (its top-k takes all nb): out [rows, nb] int64 = j where j <
    /// vis[r], else -1 (vis [rows] int64), on the device.
    pub fn iota_vis(
        &self,
        s: &Stream<'_>,
        vis: u64,
        out: u64,
        nb: usize,
        rows: usize,
    ) -> Result<(), OpsError> {
        launch(
            &self.family,
            IOTA_VIS_FN,
            plan_iota_vis(vis, out, nb, rows),
            s,
        )
    }

    /// The candidate pool's block maxima (model.py _candidates, rounds.py _candidate_blocks): out [rows, nb] fp32 (row
    /// stride os, nb = ceil(width / bsize)) = each block's maximum of the scores [rows, width] (row stride ss; the last
    /// block padded with -inf, a NaN wins), the row's newest block (vis - 1) // bsize pinned to +inf.
    pub fn block_max(
        &self,
        s: &Stream<'_>,
        score: u64,
        ss: usize,
        width: usize,
        bsize: usize,
        vis: u64,
        out: u64,
        os: usize,
        rows: usize,
    ) -> Result<(), OpsError> {
        launch(
            &self.family,
            BLOCK_MAX_FN,
            plan_block_max(score, ss, width, bsize, vis, out, os, rows),
            s,
        )
    }

    /// The pool from each row's top blocks idx [rows, k] int64 of the block maxima bmax [rows, nb] (row stride bs):
    /// _candidates' mask u8 [rows, nb] (row stride ms; zeros but the picked blocks above -inf) and/or
    /// _candidate_blocks' list int32 [rows, k] (the block, or -1 when its maximum is not above -inf); 0 leaves one out.
    pub fn pool_pick(
        &self,
        s: &Stream<'_>,
        bmax: u64,
        bs: usize,
        nb: usize,
        idx: u64,
        k: usize,
        mask: u64,
        ms: usize,
        cblk: u64,
        rows: usize,
    ) -> Result<(), OpsError> {
        launch(
            &self.family,
            POOL_PICK_FN,
            plan_pool_pick(bmax, bs, nb, idx, k, mask, ms, cblk, rows),
            s,
        )
    }

    /// model.py apply_candidates, in place: -inf at every column of score [rows, width] (row stride ss) whose block of
    /// bsize the row's pool mask (u8, row stride ms) leaves out.
    pub fn apply_pool(
        &self,
        s: &Stream<'_>,
        score: u64,
        ss: usize,
        width: usize,
        bsize: usize,
        mask: u64,
        ms: usize,
        rows: usize,
    ) -> Result<(), OpsError> {
        launch(
            &self.family,
            APPLY_POOL_FN,
            plan_apply_pool(score, ss, width, bsize, mask, ms, rows),
            s,
        )
    }

    /// `.to(torch.bfloat16)` of `count` fp32 values (round to nearest even).
    pub fn to_bf16(
        &self,
        s: &Stream<'_>,
        input: u64,
        out: u64,
        count: usize,
    ) -> Result<(), OpsError> {
        launch(
            &self.pointwise,
            TO_BF16_FN,
            plan_to_f32(input, out, count),
            s,
        )
    }

    /// `rows` rows of `bytes` bytes from src (rows `src_ld` bytes apart) to dst (rows `dst_ld` bytes apart).
    pub fn copy_rows(
        &self,
        s: &Stream<'_>,
        src: u64,
        src_ld: usize,
        dst: u64,
        dst_ld: usize,
        bytes: usize,
        rows: usize,
    ) -> Result<(), OpsError> {
        match plan_copy_rows(src, src_ld, dst, dst_ld, bytes, rows)? {
            Some(plan) if plan.copy16 => launch(&self.family, COPY16_FN, Some(plan.launch), s),
            Some(plan) => launch(&self.movement, STRIDED_FN, Some(plan.launch), s),
            None => Ok(()),
        }
    }

    /// Each row's greedy token (sampling.argmax's: the first largest, a NaN never larger, 0 when the first value is
    /// NaN): out [rows] u32 of logits [rows, n] fp32 (row stride ld floats).
    pub fn argmax_rows(
        &self,
        s: &Stream<'_>,
        logits: u64,
        ld: usize,
        n: usize,
        rows: usize,
        out: u64,
    ) -> Result<(), OpsError> {
        launch(
            &self.family,
            ARGMAX_ROWS_FN,
            plan_argmax_rows(logits, ld, n, rows, out),
            s,
        )
    }

    /// A parity split's rest grouping (experts2d _rest_group_kernel): the places of (uids, count, members [maxu, maxm])
    /// whose expert's rest this pair computes, in order, into (ruids, rcount, rmembers).
    pub fn rest_group(
        &self,
        s: &Stream<'_>,
        uids: u64,
        count: u64,
        members: u64,
        owner: u64,
        mine: u32,
        ruids: u64,
        rcount: u64,
        rmembers: u64,
        maxu: usize,
        maxm: usize,
    ) -> Result<(), OpsError> {
        launch(
            &self.family,
            REST_GROUP_FN,
            plan_rest_group(uids, count, members, owner, mine, ruids, rcount, rmembers, maxu, maxm),
            s,
        )
    }

    /// rest_picks: out int32 [n] = remap[pick[i]].
    pub fn remap_picks(
        &self,
        s: &Stream<'_>,
        pick: u64,
        remap: u64,
        out: u64,
        n: usize,
    ) -> Result<(), OpsError> {
        launch(
            &self.family,
            REMAP_PICKS_FN,
            plan_remap_picks(pick, remap, out, n),
            s,
        )
    }

    /// assemble_rest: out fp16 [P, 2 ig + ir] from the pairs' packs (main rows [P, ig] then rest rows [P, ir] each),
    /// the rest of a slot from owner[pick].
    pub fn assemble_rest(
        &self,
        s: &Stream<'_>,
        part0: u64,
        part1: u64,
        pick: u64,
        owner: u64,
        out: u64,
        p: usize,
        ig: usize,
        ir: usize,
    ) -> Result<(), OpsError> {
        launch(
            &self.family,
            ASSEMBLE_REST_FN,
            plan_assemble_rest(part0, part1, pick, owner, out, p, ig, ir)?,
            s,
        )
    }

    /// TF_DS_IDX_SPLIT (idx_split.zig), in place: a node's top keys [rows, k] int64 (row stride ld elements) of its
    /// columns [c0, c0 + n) as keys of the whole row: each key of a column of the node's less c0 (its inverted column
    /// the row's, its score word kept), a pad (a low word of no such column) as it was.
    pub fn keys_rebase(
        &self,
        s: &Stream<'_>,
        keys: u64,
        ld: usize,
        k: usize,
        n: usize,
        c0: usize,
        rows: usize,
    ) -> Result<(), OpsError> {
        launch(
            &self.family,
            KEYS_REBASE_FN,
            plan_keys_rebase(keys, ld, k, n, c0, rows),
            s,
        )
    }

    /// The GPU clock (ns) into buf[i] when the stream reaches it (a profile).
    pub fn gpu_clock(
        &self,
        s: &Stream<'_>,
        buf: u64,
        tag: u32,
        reset: bool,
        cap: u32,
    ) -> Result<(), OpsError> {
        launch(
            &self.family,
            GPU_CLOCK_FN,
            Some(plan_gpu_clock(buf, tag, reset, cap)),
            s,
        )
    }

    /// dst row i = src row idx[i] (int64 indices, rows of `bytes` bytes); an index outside [0, src_rows) sets the
    /// caller's zeroed uint32 flag `invalid` and leaves that row as it was.
    pub fn gather_rows(
        &self,
        s: &Stream<'_>,
        src: u64,
        src_rows: usize,
        idx: u64,
        dst: u64,
        bytes: usize,
        rows: usize,
        invalid: u64,
    ) -> Result<(), OpsError> {
        launch(
            &self.movement,
            GATHER_ROWS_FN,
            plan_gather_rows(src, src_rows, idx, dst, bytes, rows, invalid),
            s,
        )
    }
}

fn plan_to_f32(input: u64, out: u64, count: usize) -> Option<Launch> {
    if count == 0 {
        return None;
    }
    let mut args = Args::new();
    args.add(input);
    args.add(out);
    args.add(count as u64);
    Some(Launch {
        config: launch_config(blocks(count, 256), 1, 256, 1, 0),
        args,
    })
}

fn plan_add2_bf16(g0: u64, g1: u64, out: u64, count: usize) -> Option<Launch> {
    if count == 0 {
        return None;
    }
    let mut args = Args::new();
    args.add(g0);
    args.add(g1);
    args.add(out);
    args.add(count as u64);
    Some(Launch {
        config: launch_config(blocks(count, 256), 1, 256, 1, 0),
        args,
    })
}

fn plan_y_widen(pieces: u64, dst: u64, n: usize, half: usize, w: usize) -> Option<Launch> {
    if n == 0 {
        return None;
    }
    let mut args = Args::new();
    args.add(pieces);
    args.add(dst);
    args.add(n as u64);
    args.add(half as u64);
    args.add(w as u64);
    Some(Launch {
        config: launch_config(blocks(n * 2 * w, 256), 1, 256, 1, 0),
        args,
    })
}

fn plan_topk_i64(
    keys: u64,
    ks: usize,
    rows: usize,
    n: usize,
    k: usize,
    top: u64,
) -> Result<Option<Launch>, OpsError> {
    if rows == 0 {
        return Ok(None);
    }
    if k > n {
        return Err(OpsError::BadTopK);
    }
    let mut args = Args::new();
    args.add(keys);
    args.add(ks as i64);
    args.add(n as i32);
    args.add(k as i32);
    args.add(top);
    Ok(Some(Launch {
        config: launch_config(rows as u32, 1, 1024, 1, 0),
        args,
    }))
}

fn plan_topk_indices(
    score: u64,
    ss: usize,
    rows: usize,
    n: usize,
    k: usize,
    vis: u64,
    out: u64,
) -> Result<Option<Launch>, OpsError> {
    if rows == 0 {
        return Ok(None);
    }
    if k > n || k > 2048 {
        return Err(OpsError::BadTopK);
    }
    let mut args = Args::new();
    args.add(score);
    args.add(ss as i64);
    args.add(n as i32);
    args.add(k as i32);
    args.add(vis);
    args.add(out);
    Ok(Some(Launch {
        config: launch_config(rows as u32, 1, 1024, 1, 0),
        args,
    }))
}

fn plan_scatter_rows(
    src: u64,
    src_ld: usize,
    idx: u64,
    dst: u64,
    dst_ld: usize,
    bytes: usize,
    rows: usize,
) -> Option<Launch> {
    if rows == 0 {
        return None;
    }
    let mut args = Args::new();
    args.add(src);
    args.add(src_ld as i64);
    args.add(idx);
    args.add(dst);
    args.add(dst_ld as i64);
    args.add(bytes as i64);
    args.add(rows as i32);
    Some(Launch {
        config: launch_config(rows as u32, 1, 256, 1, 0),
        args,
    })
}

fn plan_cand_fast(
    score: u64,
    ss: usize,
    nb: usize,
    bsize: usize,
    vis: u64,
    out: u64,
    os: usize,
    rows: usize,
) -> Option<Launch> {
    if rows == 0 {
        return None;
    }
    let mut args = Args::new();
    args.add(score);
    args.add(ss as i64);
    args.add(nb as i32);
    args.add(bsize as i32);
    args.add(vis);
    args.add(out);
    args.add(os as i64);
    Some(Launch {
        config: launch_config(blocks(nb, 256), rows as u32, 256, 1, 0),
        args,
    })
}

/// Waves of 128 chunks of 8 KiB at `rate_gbps`, in nanoseconds; 0 for an unthrottled rate.
fn l2_wave_ns(rate_gbps: f64) -> i64 {
    if rate_gbps > 0.0 {
        (128.0 * 8192.0 / rate_gbps) as i64
    } else {
        0
    }
}

fn plan_l2_prefetch(pf: Prefetch, delay_ns: i64, wave_ns: i64) -> Option<Launch> {
    if pf.n == 0 {
        return None;
    }
    let mut args = Args::new();
    args.add(pf);
    args.add(delay_ns);
    args.add(wave_ns);
    Some(Launch {
        config: launch_config(1, 1, 128, 1, 0),
        args,
    })
}

fn plan_iota_vis(vis: u64, out: u64, nb: usize, rows: usize) -> Option<Launch> {
    if rows == 0 || nb == 0 {
        return None;
    }
    let mut args = Args::new();
    args.add(vis);
    args.add(out);
    args.add(nb as i32);
    Some(Launch {
        config: launch_config(blocks(nb, 256), rows as u32, 256, 1, 0),
        args,
    })
}

fn plan_block_max(
    score: u64,
    ss: usize,
    width: usize,
    bsize: usize,
    vis: u64,
    out: u64,
    os: usize,
    rows: usize,
) -> Option<Launch> {
    if rows == 0 {
        return None;
    }
    let nb = (width + bsize - 1) / bsize;
    let mut args = Args::new();
    args.add(score);
    args.add(ss as i64);
    args.add(width as i32);
    args.add(bsize as i32);
    args.add(vis);
    args.add(out);
    args.add(os as i64);
    args.add(nb as i32);
    Some(Launch {
        config: launch_config(blocks(nb, 256), rows as u32, 256, 1, 0),
        args,
    })
}

fn plan_pool_pick(
    bmax: u64,
    bs: usize,
    nb: usize,
    idx: u64,
    k: usize,
    mask: u64,
    ms: usize,
    cblk: u64,
    rows: usize,
) -> Option<Launch> {
    if rows == 0 {
        return None;
    }
    let mut args = Args::new();
    args.add(bmax);
    args.add(bs as i64);
    args.add(nb as i32);
    args.add(idx);
    args.add(k as i32);
    args.add(mask);
    args.add(ms as i64);
    args.add(cblk);
    Some(Launch {
        config: launch_config(rows as u32, 1, 1024, 1, 0),
        args,
    })
}

fn plan_apply_pool(
    score: u64,
    ss: usize,
    width: usize,
    bsize: usize,
    mask: u64,
    ms: usize,
    rows: usize,
) -> Option<Launch> {
    if rows == 0 {
        return None;
    }
    let mut args = Args::new();
    args.add(score);
    args.add(ss as i64);
    args.add(width as i32);
    args.add(bsize as i32);
    args.add(mask);
    args.add(ms as i64);
    Some(Launch {
        config: launch_config(blocks(width, 256), rows as u32, 256, 1, 0),
        args,
    })
}

struct CopyPlan {
    launch: Launch,
    copy16: bool,
}

fn plan_copy_rows(
    src: u64,
    src_ld: usize,
    dst: u64,
    dst_ld: usize,
    bytes: usize,
    rows: usize,
) -> Result<Option<CopyPlan>, OpsError> {
    if rows == 0 {
        return Ok(None);
    }
    if src_ld < bytes || dst_ld < bytes {
        return Err(OpsError::Overlap);
    }
    if (src | dst | src_ld as u64 | dst_ld as u64 | bytes as u64) % 16 == 0 && rows <= 65535 {
        // 16-byte words, a word a thread (the same bytes)
        let mut args = Args::new();
        args.add(src);
        args.add((src_ld / 16) as u64);
        args.add(dst);
        args.add((dst_ld / 16) as u64);
        args.add((bytes / 16) as u64);
        return Ok(Some(CopyPlan {
            launch: Launch {
                config: launch_config(blocks(bytes / 16, 256), rows as u32, 256, 1, 0),
                args,
            },
            copy16: true,
        }));
    }
    let mut args = Args::new();
    args.add(src);
    args.add(dst);
    // tf_strided_copy (outer, middle, inner, source_outer, source_middle, destination_outer, destination_middle):
    // a row a block
    for v in [
        rows as u64,
        1,
        bytes as u64,
        src_ld as u64,
        bytes as u64,
        dst_ld as u64,
        bytes as u64,
    ] {
        args.add(v);
    }
    Ok(Some(CopyPlan {
        launch: Launch {
            config: launch_config(rows as u32, 1, 256, 1, 0),
            args,
        },
        copy16: false,
    }))
}

fn plan_argmax_rows(logits: u64, ld: usize, n: usize, rows: usize, out: u64) -> Option<Launch> {
    if rows == 0 || n == 0 {
        return None;
    }
    let mut args = Args::new();
    args.add(logits);
    args.add(ld as u64);
    args.add(n as i32);
    args.add(out);
    Some(Launch {
        config: launch_config(rows as u32, 1, 1024, 1, 0),
        args,
    })
}

#[allow(clippy::too_many_arguments)]
fn plan_rest_group(
    uids: u64,
    count: u64,
    members: u64,
    owner: u64,
    mine: u32,
    ruids: u64,
    rcount: u64,
    rmembers: u64,
    maxu: usize,
    maxm: usize,
) -> Option<Launch> {
    if maxu == 0 {
        return None;
    }
    let mut args = Args::new();
    for v in [uids, count, members, owner] {
        args.add(v);
    }
    args.add(mine as i32);
    for v in [ruids, rcount, rmembers] {
        args.add(v);
    }
    args.add(maxu as i32);
    args.add(maxm as i32);
    Some(Launch {
        config: launch_config(maxu as u32, 1, 32, 1, 0),
        args,
    })
}

fn plan_remap_picks(pick: u64, remap: u64, out: u64, n: usize) -> Option<Launch> {
    if n == 0 {
        return None;
    }
    let mut args = Args::new();
    for v in [pick, remap, out] {
        args.add(v);
    }
    args.add(n as i32);
    Some(Launch {
        config: launch_config(blocks(n, 256), 1, 256, 1, 0),
        args,
    })
}

fn plan_assemble_rest(
    part0: u64,
    part1: u64,
    pick: u64,
    owner: u64,
    out: u64,
    p: usize,
    ig: usize,
    ir: usize,
) -> Result<Option<Launch>, OpsError> {
    if p == 0 {
        return Ok(None);
    }
    if ig % 8 != 0 || ir % 8 != 0 {
        return Err(OpsError::UnsupportedShape);
    }
    let mut args = Args::new();
    for v in [part0, part1, pick, owner, out] {
        args.add(v);
    }
    for v in [p, ig / 8, ir / 8] {
        args.add(v as i32);
    }
    Ok(Some(Launch {
        config: launch_config(p as u32, 1, 64, 1, 0),
        args,
    }))
}

fn plan_keys_rebase(
    keys: u64,
    ld: usize,
    k: usize,
    n: usize,
    c0: usize,
    rows: usize,
) -> Option<Launch> {
    if rows == 0 || k == 0 {
        return None;
    }
    let mut args = Args::new();
    args.add(keys);
    args.add(ld as i64);
    args.add(k as i32);
    args.add(n as i64);
    args.add(c0 as i64);
    Some(Launch {
        config: launch_config(blocks(k, 256), rows as u32, 256, 1, 0),
        args,
    })
}

fn plan_gpu_clock(buf: u64, tag: u32, reset: bool, cap: u32) -> Launch {
    let mut args = Args::new();
    args.add(buf);
    args.add(tag);
    args.add(reset as u32);
    args.add(cap);
    Launch {
        config: launch_config(1, 1, 32, 1, 0),
        args,
    }
}

fn plan_gather_rows(
    src: u64,
    src_rows: usize,
    idx: u64,
    dst: u64,
    bytes: usize,
    rows: usize,
    invalid: u64,
) -> Option<Launch> {
    if rows == 0 {
        return None;
    }
    let mut args = Args::new();
    args.add(src);
    args.add(dst);
    args.add(idx);
    args.add(rows as u64);
    args.add(src_rows as u64);
    args.add(bytes as u64);
    args.add(invalid);
    Some(Launch {
        config: launch_config(rows as u32, 1, 256, 1, 0),
        args,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launch_geometry_of_the_development_launchers() {
        assert_eq!(blocks(1, 256), 1);
        assert_eq!(blocks(257, 256), 2);
        assert_eq!(blocks(1 << 40, 256), 65535);
    }

    #[test]
    fn conversion_plans_and_zero_counts() {
        assert!(plan_to_f32(1, 2, 0).is_none());
        let p = plan_to_f32(0x1000, 0x2000, 513).unwrap();
        assert_eq!((p.config.grid.x, p.config.grid.y, p.config.grid.z), (3, 1, 1));
        assert_eq!((p.config.block.x, p.config.block.y), (256, 1));
        assert_eq!(p.config.shared, 0);
        assert_eq!(p.args.len(), 3);
        assert_eq!(p.args.integer(0), Some(0x1000));
        assert_eq!(p.args.integer(1), Some(0x2000));
        assert_eq!(p.args.integer(2), Some(513));

        assert!(plan_add2_bf16(1, 2, 3, 0).is_none());
        let p = plan_add2_bf16(0x10, 0x20, 0x30, 1).unwrap();
        assert_eq!(p.args.len(), 4);
        assert_eq!(p.args.integer(0), Some(0x10));
        assert_eq!(p.args.integer(1), Some(0x20));
        assert_eq!(p.args.integer(2), Some(0x30));
        assert_eq!(p.args.integer(3), Some(1));

        assert!(plan_y_widen(1, 2, 0, 4, 8).is_none());
        let p = plan_y_widen(0x10, 0x20, 3, 4, 8).unwrap();
        assert_eq!(p.config.grid.x, blocks(3 * 2 * 8, 256));
        assert_eq!(p.args.len(), 5);
        assert_eq!(p.args.integer(3), Some(4));
        assert_eq!(p.args.integer(4), Some(8));
    }

    #[test]
    fn topk_checks_and_geometry() {
        assert!(plan_topk_i64(0, 4, 0, 8, 4, 0).unwrap().is_none());
        assert_eq!(
            plan_topk_i64(0, 4, 1, 8, 9, 0).err(),
            Some(OpsError::BadTopK)
        );
        let p = plan_topk_i64(0x100, 64, 7, 50, 10, 0x200).unwrap().unwrap();
        assert_eq!((p.config.grid.x, p.config.block.x), (7, 1024));
        assert_eq!(p.args.len(), 5);
        assert_eq!(p.args.integer(0), Some(0x100));
        assert_eq!(p.args.integer(1), Some(64));
        assert_eq!(p.args.integer(2), Some(50));
        assert_eq!(p.args.integer(3), Some(10));
        assert_eq!(p.args.integer(4), Some(0x200));

        assert!(plan_topk_indices(0, 8, 0, 16, 4, 0, 0).unwrap().is_none());
        assert_eq!(
            plan_topk_indices(0, 8, 1, 16, 17, 0, 0).err(),
            Some(OpsError::BadTopK)
        );
        assert_eq!(
            plan_topk_indices(0, 8, 1, 4096, 2049, 0, 0).err(),
            Some(OpsError::BadTopK)
        );
        let p = plan_topk_indices(0x10, 32, 3, 16, 4, 0x20, 0x30)
            .unwrap()
            .unwrap();
        assert_eq!((p.config.grid.x, p.config.block.x), (3, 1024));
        assert_eq!(p.args.len(), 6);
        assert_eq!(p.args.integer(1), Some(32));
        assert_eq!(p.args.integer(2), Some(16));
        assert_eq!(p.args.integer(3), Some(4));
        assert_eq!(p.args.integer(4), Some(0x20));
        assert_eq!(p.args.integer(5), Some(0x30));
    }

    #[test]
    fn copy_rows_fast_path_strided_and_overlap() {
        assert!(plan_copy_rows(0, 16, 0, 16, 16, 0).unwrap().is_none());
        assert_eq!(
            plan_copy_rows(0, 8, 0, 16, 16, 1).err(),
            Some(OpsError::Overlap)
        );
        assert_eq!(
            plan_copy_rows(0, 16, 0, 8, 16, 1).err(),
            Some(OpsError::Overlap)
        );
        // aligned, rows within 65535: 16-byte word copy
        let c = plan_copy_rows(0x1000, 32, 0x2000, 64, 16, 65535)
            .unwrap()
            .unwrap();
        assert!(c.copy16);
        assert_eq!((c.launch.config.grid.x, c.launch.config.grid.y), (1, 65535));
        assert_eq!(c.launch.config.block.x, 256);
        assert_eq!(c.launch.args.len(), 5);
        assert_eq!(c.launch.args.integer(0), Some(0x1000));
        assert_eq!(c.launch.args.integer(1), Some(2));
        assert_eq!(c.launch.args.integer(2), Some(0x2000));
        assert_eq!(c.launch.args.integer(3), Some(4));
        assert_eq!(c.launch.args.integer(4), Some(1));
        // more than 65535 rows: strided copy
        let c = plan_copy_rows(0x1000, 32, 0x2000, 64, 16, 65536)
            .unwrap()
            .unwrap();
        assert!(!c.copy16);
        assert_eq!((c.launch.config.grid.x, c.launch.config.grid.y), (65536, 1));
        assert_eq!(c.launch.args.len(), 9);
        assert_eq!(c.launch.args.integer(0), Some(0x1000));
        assert_eq!(c.launch.args.integer(1), Some(0x2000));
        for (i, v) in [65536u64, 1, 16, 32, 16, 64, 16].into_iter().enumerate() {
            assert_eq!(c.launch.args.integer(2 + i), Some(v));
        }
        // unaligned bytes: strided copy
        let c = plan_copy_rows(0x1000, 24, 0x2000, 24, 12, 4).unwrap().unwrap();
        assert!(!c.copy16);
        assert_eq!((c.launch.config.grid.x, c.launch.config.grid.y), (4, 1));
        assert_eq!(c.launch.args.integer(4), Some(12));
    }

    #[test]
    fn l2_prefetch_wave_and_args() {
        assert_eq!(l2_wave_ns(0.0), 0);
        assert_eq!(l2_wave_ns(-1.0), 0);
        assert_eq!(l2_wave_ns(230.0), 4559);
        assert_eq!(l2_wave_ns(256.0), 4096);

        let mut pf = Prefetch::default();
        assert_eq!(pf.n, 0);
        assert!(pf.ptr.iter().all(|&p| p == 0));
        assert!(pf.bytes.iter().all(|&b| b == 0));
        assert!(plan_l2_prefetch(pf, 3000, 4559).is_none());

        pf.n = 1;
        pf.ptr[0] = 0xabc000;
        pf.bytes[0] = 8192;
        let p = plan_l2_prefetch(pf, 3000, 4559).unwrap();
        assert_eq!((p.config.grid.x, p.config.block.x), (1, 128));
        assert_eq!(p.args.len(), 3);
        assert_eq!(p.args.size(0), Some(std::mem::size_of::<Prefetch>()));
        assert_eq!(p.args.size(0), Some(264));
        assert_eq!(p.args.integer(1), Some(3000));
        assert_eq!(p.args.integer(2), Some(4559));
    }

    #[test]
    fn l2_settings_default_and_round_trip() {
        let (delay, rate) = (l2_delay_ns(), l2_rate_gbps());
        assert_eq!(delay, 3000);
        assert_eq!(rate, 230.0);
        set_l2(1234, 0.0);
        assert_eq!(l2_delay_ns(), 1234);
        assert_eq!(l2_rate_gbps(), 0.0);
        set_l2(delay, rate);
        assert_eq!(l2_delay_ns(), delay);
        assert_eq!(l2_rate_gbps(), rate);
    }

    #[test]
    fn indexer_and_pool_plans() {
        assert!(plan_cand_fast(0, 8, 4, 256, 0, 0, 4, 0).is_none());
        let p = plan_cand_fast(0x10, 32, 4, 256, 0x20, 0x30, 4, 3).unwrap();
        assert_eq!((p.config.grid.x, p.config.grid.y, p.config.block.x), (1, 3, 256));
        assert_eq!(p.args.len(), 7);
        assert_eq!(p.args.integer(2), Some(4));
        assert_eq!(p.args.integer(3), Some(256));

        assert!(plan_iota_vis(0, 0, 4, 0).is_none());
        assert!(plan_iota_vis(0, 0, 0, 1).is_none());
        let p = plan_iota_vis(0x10, 0x20, 300, 2).unwrap();
        assert_eq!((p.config.grid.x, p.config.grid.y), (2, 2));
        assert_eq!(p.args.len(), 3);
        assert_eq!(p.args.integer(2), Some(300));

        assert!(plan_block_max(0, 8, 1000, 256, 0, 0, 4, 0).is_none());
        let p = plan_block_max(0x10, 32, 1000, 256, 0x20, 0x30, 4, 3).unwrap();
        assert_eq!(p.args.len(), 8);
        assert_eq!(p.args.integer(2), Some(1000));
        assert_eq!(p.args.integer(3), Some(256));
        assert_eq!(p.args.integer(6), Some(4));
        assert_eq!(p.args.integer(7), Some(4)); // nb = ceil(1000 / 256)
        assert_eq!((p.config.grid.x, p.config.grid.y), (1, 3));

        let p = plan_pool_pick(0x10, 32, 4, 0x20, 4, 0x30, 4, 0x40, 3).unwrap();
        assert_eq!((p.config.grid.x, p.config.block.x), (3, 1024));
        assert_eq!(p.args.len(), 8);
        assert_eq!(p.args.integer(2), Some(4));
        assert_eq!(p.args.integer(4), Some(4));

        let p = plan_apply_pool(0x10, 32, 1000, 256, 0x20, 4, 3).unwrap();
        assert_eq!((p.config.grid.x, p.config.grid.y), (4, 3));
        assert_eq!(p.args.len(), 6);
        assert_eq!(p.args.integer(2), Some(1000));
        assert_eq!(p.args.integer(3), Some(256));
    }

    #[test]
    fn scatter_gather_rest_and_clock_plans() {
        assert!(plan_scatter_rows(0, 8, 0, 0, 8, 8, 0).is_none());
        let p = plan_scatter_rows(0x10, 32, 0x20, 0x30, 64, 16, 5).unwrap();
        assert_eq!((p.config.grid.x, p.config.block.x), (5, 256));
        assert_eq!(p.args.len(), 7);
        assert_eq!(p.args.integer(1), Some(32));
        assert_eq!(p.args.integer(4), Some(64));
        assert_eq!(p.args.integer(5), Some(16));
        assert_eq!(p.args.integer(6), Some(5));

        assert!(plan_gather_rows(0, 8, 0, 0, 8, 0, 0).is_none());
        let p = plan_gather_rows(0x10, 8, 0x20, 0x30, 16, 5, 0x40).unwrap();
        assert_eq!((p.config.grid.x, p.config.block.x), (5, 256));
        assert_eq!(p.args.len(), 7);
        for (i, v) in [0x10u64, 0x30, 0x20, 5, 8, 16, 0x40].into_iter().enumerate() {
            assert_eq!(p.args.integer(i), Some(v));
        }

        assert!(plan_rest_group(0, 0, 0, 0, 0, 0, 0, 0, 0, 4).is_none());
        let p = plan_rest_group(0x1, 0x2, 0x3, 0x4, 2, 0x5, 0x6, 0x7, 4, 8).unwrap();
        assert_eq!((p.config.grid.x, p.config.block.x), (4, 32));
        assert_eq!(p.args.len(), 10);
        for (i, v) in [0x1u64, 0x2, 0x3, 0x4].into_iter().enumerate() {
            assert_eq!(p.args.integer(i), Some(v));
        }
        assert_eq!(p.args.integer(4), Some(2));
        for (i, v) in [0x5u64, 0x6, 0x7, 4, 8].into_iter().enumerate() {
            assert_eq!(p.args.integer(5 + i), Some(v));
        }

        assert!(plan_remap_picks(0, 0, 0, 0).is_none());
        let p = plan_remap_picks(0x10, 0x20, 0x30, 3).unwrap();
        assert_eq!((p.config.grid.x, p.config.block.x), (1, 256));
        assert_eq!(p.args.len(), 4);
        assert_eq!(p.args.integer(3), Some(3));

        assert!(plan_assemble_rest(0, 0, 0, 0, 0, 0, 8, 8).unwrap().is_none());
        assert_eq!(
            plan_assemble_rest(0, 0, 0, 0, 0, 1, 12, 8).err(),
            Some(OpsError::UnsupportedShape)
        );
        assert_eq!(
            plan_assemble_rest(0, 0, 0, 0, 0, 1, 8, 12).err(),
            Some(OpsError::UnsupportedShape)
        );
        let p = plan_assemble_rest(0x1, 0x2, 0x3, 0x4, 0x5, 5, 16, 8)
            .unwrap()
            .unwrap();
        assert_eq!((p.config.grid.x, p.config.block.x), (5, 64));
        assert_eq!(p.args.len(), 8);
        assert_eq!(p.args.integer(5), Some(5));
        assert_eq!(p.args.integer(6), Some(2));
        assert_eq!(p.args.integer(7), Some(1));

        assert!(plan_keys_rebase(0, 8, 4, 16, 0, 0).is_none());
        assert!(plan_keys_rebase(0, 8, 0, 16, 0, 1).is_none());
        let p = plan_keys_rebase(0x10, 8, 300, 16, 32, 2).unwrap();
        assert_eq!((p.config.grid.x, p.config.grid.y), (2, 2));
        assert_eq!(p.args.len(), 5);
        assert_eq!(p.args.integer(1), Some(8));
        assert_eq!(p.args.integer(2), Some(300));
        assert_eq!(p.args.integer(3), Some(16));
        assert_eq!(p.args.integer(4), Some(32));

        let p = plan_gpu_clock(0x10, 7, true, 1000);
        assert_eq!((p.config.grid.x, p.config.block.x), (1, 32));
        assert_eq!(p.args.len(), 4);
        assert_eq!(p.args.integer(0), Some(0x10));
        assert_eq!(p.args.integer(1), Some(7));
        assert_eq!(p.args.integer(2), Some(1));
        assert_eq!(p.args.integer(3), Some(1000));
        let p = plan_gpu_clock(0x10, 7, false, 1000);
        assert_eq!(p.args.integer(2), Some(0));

        assert!(plan_argmax_rows(0, 8, 16, 0, 0).is_none());
        assert!(plan_argmax_rows(0, 8, 0, 1, 0).is_none());
        let p = plan_argmax_rows(0x10, 8, 16, 3, 0x20).unwrap();
        assert_eq!((p.config.grid.x, p.config.block.x), (3, 1024));
        assert_eq!(p.args.len(), 4);
        assert_eq!(p.args.integer(1), Some(8));
        assert_eq!(p.args.integer(2), Some(16));
        assert_eq!(p.args.integer(3), Some(0x20));
    }
}
