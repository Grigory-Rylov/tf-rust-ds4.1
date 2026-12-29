//! The served forward's torch arithmetic at torch's own rounding points (zig/kernels/cuda/dsv41_torch.cu), byte-equal to
//! the served build's torch ops on GB10 (tools/dsv41-zig/rec/zrec_torchlab.py): ops.rms_norm with its mean in torch's
//! reduction order, _compress's ratio-2 softmax and weighted sum, ops.rope_'s complex multiply, the indexer's bf16
//! head weights and the DSpark taps' mean over the streams.
//! Mirrors `exact.zig`.

use std::fmt;

use crate::cuda_abi::Dim3;
use crate::cuda_driver::{CudaError, Driver};
use crate::cuda_launch::{Args, Config};
use crate::cuda_runtime::{Module, Stream};

/// launch_shape.h's tf_launch_blocks: a block a `threads` elements, at most 65535.
pub fn blocks(count: usize, threads: usize) -> u32 {
    ((count + threads - 1) / threads).min(65535) as u32
}

/// The largest power of two at or below `n` (0 for 0).
pub fn last_pow2(n: usize) -> usize {
    if n == 0 {
        0
    } else {
        1usize << n.ilog2()
    }
}

/// Reduce.cuh's block width for the mean over a contiguous last dim of d floats (vectorized: d / 4 vector lanes) at
/// `rows` outputs, 512 threads a block at most (ReduceConfig.set_block_dimension).
pub fn rms_lanes(d: usize, rows: usize) -> usize {
    let dim0 = d / 4;
    let d0 = if dim0 < 512 { last_pow2(dim0) } else { 512 };
    let d1 = if rows < 512 { last_pow2(rows) } else { 512 };
    let bw = d0.min(32);
    let bh = d1.min(512 / bw);
    d0.min(512 / bh)
}

/// The indexer's weight scale as Python computes it (idx_dim ** -0.5 * idx_heads ** -0.5) and torch passes it (fp32).
pub fn index_scale(idx_dim: usize, idx_heads: usize) -> f32 {
    let v = (idx_dim as f64).powf(-0.5) * (idx_heads as f64).powf(-0.5);
    v as f32
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExactError {
    UnsupportedShape,
    MissingFunction { name: String },
    Cuda(CudaError),
}

impl fmt::Display for ExactError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ExactError::UnsupportedShape => write!(f, "unsupported shape"),
            ExactError::MissingFunction { name } => write!(f, "missing kernel symbol {name}"),
            ExactError::Cuda(e) => write!(f, "CUDA error: {e:?}"),
        }
    }
}

impl std::error::Error for ExactError {}

impl From<CudaError> for ExactError {
    fn from(value: CudaError) -> Self {
        ExactError::Cuda(value)
    }
}

pub const RMS_NORM_FN: &str = "tf_ds_rms_norm_kernel";
pub const COMPRESS2_FN: &str = "tf_ds_compress2_kernel";
pub const ROPE_FN: &str = "tf_ds_rope_kernel";
pub const BF16_SCALE_FN: &str = "tf_ds_bf16_scale_kernel";
pub const HC_MEAN4_FN: &str = "tf_ds_hc_mean4_kernel";

/// The symbols resolved from the torch arithmetic image.
pub const FUNCTIONS: [&str; 5] = [
    RMS_NORM_FN,
    COMPRESS2_FN,
    ROPE_FN,
    BF16_SCALE_FN,
    HC_MEAN4_FN,
];

/// A planned launch's geometry and packed arguments, before the module function is resolved.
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

fn launch(
    module: &Module<'_>,
    name: &str,
    plan: Option<Launch>,
    stream: &Stream<'_>,
) -> Result<(), ExactError> {
    let Some(mut plan) = plan else {
        return Ok(());
    };
    let f = module
        .function(name)
        .map_err(|_| ExactError::MissingFunction {
            name: name.to_string(),
        })?;
    f.launch(plan.config, stream, &mut plan.args)?;
    Ok(())
}

pub struct Exact<'a> {
    pub module: Module<'a>,
}

impl<'a> Exact<'a> {
    /// cuda.kernels.dsv41_torch (or the fatbin's bytes).
    pub fn load(driver: &'a Driver, image: &[u8]) -> Result<Exact<'a>, ExactError> {
        let module = Module::load(driver, image)?;
        for name in FUNCTIONS {
            module
                .function(name)
                .map_err(|_| ExactError::MissingFunction {
                    name: name.to_string(),
                })?;
        }
        Ok(Exact { module })
    }

    /// ops.rms_norm(x, w, eps): out bf16 [rows, d] (row stride ldo) from x bf16 [rows, d] (row stride ldx), w bf16 [d];
    /// d a multiple of 4, at least 128 (torch's vectorized mean).
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm(
        &self,
        s: &Stream<'_>,
        x: u64,
        ldx: usize,
        w: u64,
        out: u64,
        ldo: usize,
        rows: usize,
        d: usize,
        eps: f32,
    ) -> Result<(), ExactError> {
        launch(
            &self.module,
            RMS_NORM_FN,
            plan_rms_norm(x, ldx, w, out, ldo, rows, d, eps)?,
            s,
        )
    }

    /// _compress at ratio 2: kv, score fp32 [g, 2, c] -> out bf16 [g, c] = bf16((kv * score.softmax(dim=1)).sum(1)).
    pub fn compress2(
        &self,
        s: &Stream<'_>,
        kv: u64,
        score: u64,
        out: u64,
        g: usize,
        c: usize,
    ) -> Result<(), ExactError> {
        launch(
            &self.module,
            COMPRESS2_FN,
            plan_compress2(kv, score, out, g, c),
            s,
        )
    }

    /// ops.rope_(x[..., off : off + 2 * half], complex(cos, sin)[pos]) of n rows of x bf16 (row stride ldx), in place;
    /// `inverse` rotates back (f.conj()).
    #[allow(clippy::too_many_arguments)]
    pub fn rope(
        &self,
        s: &Stream<'_>,
        x: u64,
        ldx: usize,
        off: usize,
        cos: u64,
        sin: u64,
        pos: u64,
        n: usize,
        half: usize,
        inverse: bool,
    ) -> Result<(), ExactError> {
        launch(
            &self.module,
            ROPE_FN,
            plan_rope(x, ldx, off, cos, sin, pos, n, half, inverse),
            s,
        )
    }

    /// wl.to(bf16) * scale of `count` fp32 values (the indexer's head weights).
    pub fn bf16_scale(
        &self,
        s: &Stream<'_>,
        input: u64,
        out: u64,
        count: usize,
        scale: f32,
    ) -> Result<(), ExactError> {
        launch(
            &self.module,
            BF16_SCALE_FN,
            plan_bf16_scale(input, out, count, scale),
            s,
        )
    }

    /// h.to(fp32).mean(1).to(bf16) of the streams h [rows, 4, d] bf16 into out [rows, d] (row stride os): a DSpark tap.
    pub fn hc_mean4(
        &self,
        s: &Stream<'_>,
        h: u64,
        out: u64,
        os: usize,
        rows: usize,
        d: usize,
    ) -> Result<(), ExactError> {
        launch(
            &self.module,
            HC_MEAN4_FN,
            plan_hc_mean4(h, out, os, rows, d),
            s,
        )
    }
}

fn plan_rms_norm(
    x: u64,
    ldx: usize,
    w: u64,
    out: u64,
    ldo: usize,
    rows: usize,
    d: usize,
    eps: f32,
) -> Result<Option<Launch>, ExactError> {
    if rows == 0 {
        return Ok(None);
    }
    if d % 4 != 0 || d < 128 {
        return Err(ExactError::UnsupportedShape);
    }
    let lanes = rms_lanes(d, rows);
    let h = (512 / lanes).min(64).max(1);
    // torch's mean factor: float(outputs) / numel
    let factor = rows as f32 / (rows * d) as f32;
    let mut args = Args::new();
    args.add(x);
    args.add(ldx as i64);
    args.add(w);
    args.add(out);
    args.add(ldo as i64);
    args.add(rows as i32);
    args.add(d as i32);
    args.add(factor);
    args.add(eps);
    let smem: u32 = if lanes > 32 {
        (lanes * h * 4) as u32
    } else {
        0
    };
    Ok(Some(Launch {
        config: launch_config(
            ((rows + h - 1) / h) as u32,
            1,
            lanes as u32,
            h as u32,
            smem,
        ),
        args,
    }))
}

fn plan_compress2(kv: u64, score: u64, out: u64, g: usize, c: usize) -> Option<Launch> {
    if g == 0 {
        return None;
    }
    let mut args = Args::new();
    args.add(kv);
    args.add(score);
    args.add(out);
    args.add(g as i32);
    args.add(c as i32);
    Some(Launch {
        config: launch_config(blocks(g * c, 256).min(4096), 1, 256, 1, 0),
        args,
    })
}

#[allow(clippy::too_many_arguments)]
fn plan_rope(
    x: u64,
    ldx: usize,
    off: usize,
    cos: u64,
    sin: u64,
    pos: u64,
    n: usize,
    half: usize,
    inverse: bool,
) -> Option<Launch> {
    if n == 0 {
        return None;
    }
    let mut args = Args::new();
    args.add(x);
    args.add(ldx as i64);
    args.add(off as i32);
    args.add(cos);
    args.add(sin);
    args.add(pos);
    args.add(n as i32);
    args.add(half as i32);
    args.add(inverse as i32);
    Some(Launch {
        config: launch_config(blocks(n * half, 256).min(4096), 1, 256, 1, 0),
        args,
    })
}

fn plan_bf16_scale(input: u64, out: u64, count: usize, scale: f32) -> Option<Launch> {
    if count == 0 {
        return None;
    }
    let mut args = Args::new();
    args.add(input);
    args.add(out);
    args.add(count as u64);
    args.add(scale);
    Some(Launch {
        config: launch_config(blocks(count, 256), 1, 256, 1, 0),
        args,
    })
}

fn plan_hc_mean4(h: u64, out: u64, os: usize, rows: usize, d: usize) -> Option<Launch> {
    if rows == 0 {
        return None;
    }
    let mut args = Args::new();
    args.add(h);
    args.add(out);
    args.add(os as i64);
    args.add(rows as i32);
    args.add(d as i32);
    Some(Launch {
        config: launch_config(blocks(rows * d, 256).min(4096), 1, 256, 1, 0),
        args,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn torch_s_reduction_block_widths_for_the_norms_the_forward_takes() {
        // d 512: 32 lanes from 16 rows up, 64 at 8 rows, 128 at 4 or fewer (the recorded launches' blocks)
        assert_eq!(rms_lanes(512, 1024), 32);
        assert_eq!(rms_lanes(512, 16), 32);
        assert_eq!(rms_lanes(512, 8), 64);
        assert_eq!(rms_lanes(512, 4), 128);
        assert_eq!(rms_lanes(512, 1), 128);
        // d 128: 32 vector lanes, always one warp
        assert_eq!(rms_lanes(128, 1), 32);
        assert_eq!(rms_lanes(128, 2048), 32);
    }

    #[test]
    fn the_indexer_s_weight_scale_128_pow_neg_half_times_32_pow_neg_half_in_fp32() {
        assert_eq!(index_scale(128, 32).to_bits(), 0x3c80_0000);
    }

    #[test]
    fn blocks_and_last_pow2() {
        assert_eq!(blocks(1, 256), 1);
        assert_eq!(blocks(257, 256), 2);
        assert_eq!(blocks(1 << 40, 256), 65535);

        assert_eq!(last_pow2(0), 0);
        assert_eq!(last_pow2(1), 1);
        assert_eq!(last_pow2(2), 2);
        assert_eq!(last_pow2(3), 2);
        assert_eq!(last_pow2(4), 4);
        assert_eq!(last_pow2(7), 4);
        assert_eq!(last_pow2(8), 8);
        assert_eq!(last_pow2(1 << 20), 1 << 20);
    }

    #[test]
    fn rms_norm_plans_and_shape_checks() {
        assert!(plan_rms_norm(0, 8, 0, 0, 8, 0, 512, 1e-5).unwrap().is_none());
        assert_eq!(
            plan_rms_norm(0, 8, 0, 0, 8, 1, 130, 1e-5).err(),
            Some(ExactError::UnsupportedShape)
        );
        assert_eq!(
            plan_rms_norm(0, 8, 0, 0, 8, 1, 124, 1e-5).err(),
            Some(ExactError::UnsupportedShape)
        );
        // rows 16, d 512: 32 lanes, h = 16, no shared memory
        let p = plan_rms_norm(0x10, 1024, 0x20, 0x30, 512, 16, 512, 1e-5)
            .unwrap()
            .unwrap();
        assert_eq!(p.config.grid.x, 1);
        assert_eq!((p.config.block.x, p.config.block.y), (32, 16));
        assert_eq!(p.config.shared, 0);
        assert_eq!(p.args.len(), 9);
        assert_eq!(p.args.integer(0), Some(0x10));
        assert_eq!(p.args.integer(1), Some(1024));
        assert_eq!(p.args.integer(2), Some(0x20));
        assert_eq!(p.args.integer(3), Some(0x30));
        assert_eq!(p.args.integer(4), Some(512));
        assert_eq!(p.args.integer(5), Some(16));
        assert_eq!(p.args.integer(6), Some(512));
        assert_eq!(p.args.size(7), Some(4));
        assert_eq!(p.args.size(8), Some(4));
        assert_eq!(p.args.integer(7), Some(0x3b00_0000)); // 16 / 8192 = 0.001953125
        // rows 4, d 512: 128 lanes, h = 4, shared = lanes * h * 4
        let p = plan_rms_norm(0x10, 1024, 0x20, 0x30, 512, 4, 512, 1e-5)
            .unwrap()
            .unwrap();
        assert_eq!((p.config.block.x, p.config.block.y), (128, 4));
        assert_eq!(p.config.shared, 2048);
        assert_eq!(p.config.grid.x, 1);
    }

    #[test]
    fn compress2_rope_scale_and_mean4_plans() {
        assert!(plan_compress2(0, 0, 0, 0, 8).is_none());
        let p = plan_compress2(0x10, 0x20, 0x30, 10, 100).unwrap();
        assert_eq!((p.config.grid.x, p.config.block.x), (4, 256));
        assert_eq!(p.args.len(), 5);
        assert_eq!(p.args.integer(3), Some(10));
        assert_eq!(p.args.integer(4), Some(100));
        let p = plan_compress2(0x10, 0x20, 0x30, 10000, 10000).unwrap();
        assert_eq!(p.config.grid.x, 4096);

        assert!(plan_rope(0, 8, 0, 0, 0, 0, 0, 64, false).is_none());
        let p = plan_rope(0x10, 1024, 8, 0x20, 0x30, 0x40, 3, 64, true).unwrap();
        assert_eq!((p.config.grid.x, p.config.block.x), (1, 256));
        assert_eq!(p.args.len(), 9);
        assert_eq!(p.args.integer(1), Some(1024));
        assert_eq!(p.args.integer(2), Some(8));
        assert_eq!(p.args.integer(3), Some(0x20));
        assert_eq!(p.args.integer(4), Some(0x30));
        assert_eq!(p.args.integer(5), Some(0x40));
        assert_eq!(p.args.integer(6), Some(3));
        assert_eq!(p.args.integer(7), Some(64));
        assert_eq!(p.args.integer(8), Some(1));
        let p = plan_rope(0, 8, 0, 0, 0, 0, 1, 64, false).unwrap();
        assert_eq!(p.args.integer(8), Some(0));
        let p = plan_rope(0, 8, 0, 0, 0, 0, 1 << 20, 64, false).unwrap();
        assert_eq!(p.config.grid.x, 4096);

        assert!(plan_bf16_scale(0, 0, 0, 1.0).is_none());
        let p = plan_bf16_scale(0x10, 0x20, 513, 2.0).unwrap();
        assert_eq!((p.config.grid.x, p.config.block.x), (3, 256));
        assert_eq!(p.args.len(), 4);
        assert_eq!(p.args.integer(2), Some(513));
        assert_eq!(p.args.size(3), Some(4));

        assert!(plan_hc_mean4(0, 0, 8, 0, 128).is_none());
        let p = plan_hc_mean4(0x10, 0x20, 512, 3, 256).unwrap();
        assert_eq!((p.config.grid.x, p.config.block.x), (3, 256));
        assert_eq!(p.args.len(), 5);
        assert_eq!(p.args.integer(2), Some(512));
        assert_eq!(p.args.integer(3), Some(3));
        assert_eq!(p.args.integer(4), Some(256));
        let p = plan_hc_mean4(0, 0, 8, 1024, 1024).unwrap();
        assert_eq!(p.config.grid.x, 4096);
    }
}
