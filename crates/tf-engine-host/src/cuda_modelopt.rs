//! ModelOpt checkpoints' tensors as stored, repacked on the GPU into the lane matmul's and NVFP4 experts' layouts.
//! Mirrors the pure views and launch plans of `cuda/modelopt.zig`.

use crate::cuda_abi::Dim3;
use crate::cuda_launch::{Args, Config};
use crate::nvfp4;
use crate::qmmf::{Mode, Weight};

pub use nvfp4::padded;

pub const FP8_LANE_FN: &str = "tf_pack_fp8_lane";
pub const BF16_LANE_FN: &str = "tf_pack_bf16_lane";
pub const FP4_WORDS_FN: &str = "tf_pack_fp4_words";
pub const FP4_SCALES_FN: &str = "tf_pack_fp4_scales";
pub const FP4_EXPERTS_FN: &str = "tf_pack_fp4_experts";

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelOptError {
    #[error("UnexpectedTensor")]
    UnexpectedTensor,
}

pub struct Launch {
    pub function: &'static str,
    pub config: Config,
    pub args: Args,
}

fn flat(function: &'static str, src: u64, out: u64, n: usize, k: usize, total: usize) -> Launch {
    let mut args = Args::new();
    args.add(src);
    args.add(out);
    args.add(n as i32);
    args.add(k as i32);
    args.add(total as i64);
    Launch {
        function,
        config: Config {
            grid: Dim3 {
                x: ((total + 255) / 256) as u32,
                y: 1,
                z: 1,
            },
            block: Dim3 { x: 256, y: 1, z: 1 },
            ..Config::default()
        },
        args,
    }
}

/// e4m3 codes [n, k] at `src` into `out` (padded(n) * k bytes): a `.fp8` lane weight's codes.
pub fn fp8_lane(src: u64, out: u64, n: usize, k: usize) -> Launch {
    flat(FP8_LANE_FN, src, out, n, k, padded(n) * k)
}

/// bf16 [n, k] at `src` into `out` (padded(n) * k * 2 bytes): a `.bf16` lane weight.
pub fn bf16_lane(src: u64, out: u64, n: usize, k: usize) -> Launch {
    flat(BF16_LANE_FN, src, out, n, k, padded(n) * k)
}

pub struct Fp4LanePlan {
    pub words: Launch,
    pub scales: Launch,
}

/// NVFP4 codes [n, k/2] and e4m3 scales [n, k/16] into an `.nvfp4` lane weight's words and scale tiles.
pub fn fp4_lane(
    codes: u64,
    scales: u64,
    words: u64,
    tiles: u64,
    n: usize,
    k: usize,
) -> Fp4LanePlan {
    let words_total = padded(n) / 64 * (k / 64) * 512;
    let scales_total = padded(n) * (k / 16);
    Fp4LanePlan {
        words: flat(FP4_WORDS_FN, codes, words, n, k, words_total),
        scales: flat(FP4_SCALES_FN, scales, tiles, n, k, scales_total),
    }
}

/// `count` experts' codes [E][n][ks/2] and scales [E][n][ks/16], inputs k0.., as part m of `parts`.
pub fn fp4_experts(
    codes: u64,
    scales: u64,
    out: u64,
    count: usize,
    n: usize,
    ks: usize,
    k0: usize,
    k: usize,
    parts: usize,
    m: usize,
) -> Result<Launch, ModelOptError> {
    if n % 32 != 0 || k % 32 != 0 || k0 % 16 != 0 || k0 + k > ks {
        return Err(ModelOptError::UnexpectedTensor);
    }
    let mut args = Args::new();
    args.add(codes);
    args.add(scales);
    args.add(out);
    for v in [n, ks, k0, k, parts, m] {
        args.add(v as i32);
    }
    Ok(Launch {
        function: FP4_EXPERTS_FN,
        config: Config {
            grid: Dim3 {
                x: (k / 32) as u32,
                y: (n / 32) as u32,
                z: count as u32,
            },
            block: Dim3 { x: 144, y: 1, z: 1 },
            ..Config::default()
        },
        args,
    })
}

/// The lane matmul's view of a packed per-tensor FP8 projection.
pub fn fp8_weight(codes: u64, scale: f32, n: usize, k: usize) -> Weight {
    Weight::new(
        Mode::Fp8,
        codes,
        0,
        scale,
        n as u32,
        k as u32,
        padded(n) as u32,
    )
}

/// The lane matmul's view of a packed bf16 projection.
pub fn bf16_weight(w: u64, n: usize, k: usize) -> Weight {
    Weight::new(Mode::Bf16, w, 0, 1.0, n as u32, k as u32, padded(n) as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lane_views_carry_their_mode_padded_rows_and_scale() {
        let f = fp8_weight(1, 0.5, 10304, 2688);
        assert_eq!(f.mode, Mode::Fp8);
        assert_eq!(f.npad, 10368);
        assert_eq!(f.scale, 0.5);
        let b = bf16_weight(1, 256, 2688);
        assert_eq!(b.mode, Mode::Bf16);
        assert_eq!(b.npad, 256);
        assert_eq!(b.scale, 1.0);
    }

    #[test]
    fn packer_launch_plans_follow_the_padded_layout() {
        let p = fp8_lane(0x10, 0x20, 10304, 2688);
        let total = padded(10304) * 2688;
        assert_eq!(p.function, FP8_LANE_FN);
        assert_eq!(p.config.grid, Dim3 { x: ((total + 255) / 256) as u32, y: 1, z: 1 });
        assert_eq!(p.config.block.x, 256);
        assert_eq!(p.args.len(), 5);
        assert_eq!(p.args.integer(2), Some(10304));
        assert_eq!(p.args.integer(3), Some(2688));
        assert_eq!(p.args.integer(4), Some(total as u64));

        let b = bf16_lane(0x10, 0x20, 256, 2688);
        assert_eq!(b.function, BF16_LANE_FN);
        assert_eq!(b.args.integer(4), Some((256usize * 2688) as u64));

        let fp4 = fp4_lane(0x10, 0x20, 0x30, 0x40, 128, 256);
        assert_eq!(fp4.words.function, FP4_WORDS_FN);
        assert_eq!(fp4.words.args.integer(4), Some((padded(128) / 64 * (256 / 64) * 512) as u64));
        assert_eq!(fp4.scales.function, FP4_SCALES_FN);
        assert_eq!(fp4.scales.args.integer(4), Some((padded(128) * (256 / 16)) as u64));

        let e = fp4_experts(0x10, 0x20, 0x30, 2, 128, 256, 32, 64, 4, 1).unwrap();
        assert_eq!(e.function, FP4_EXPERTS_FN);
        assert_eq!(e.config.grid, Dim3 { x: 2, y: 4, z: 2 });
        assert_eq!(e.config.block.x, 144);
        assert_eq!(e.args.len(), 9);
        assert_eq!(e.args.integer(8), Some(1));
        assert!(matches!(
            fp4_experts(0, 0, 0, 1, 96, 256, 8, 64, 1, 0),
            Err(ModelOptError::UnexpectedTensor)
        ));
        assert!(matches!(
            fp4_experts(0, 0, 0, 1, 96, 64, 16, 64, 1, 0),
            Err(ModelOptError::UnexpectedTensor)
        ));
        assert!(fp4_experts(0, 0, 0, 1, 96, 256, 16, 128, 1, 0).is_ok());
    }
}
