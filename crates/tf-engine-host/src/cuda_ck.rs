//! ModelOpt checkpoints in their own math: FP8 x FP8 projections and NVFP4 x NVFP4 experts.
//! Mirrors the pure plans of `cuda/ck.zig`.

use crate::cuda_abi::Dim3;
use crate::cuda_grouped::Plan;
use crate::cuda_launch::{Args, Config};
use crate::qmmf::{self, Mode, Weight};

pub const LANE_NAMES: [&str; 8] = [
    "tf_ck8_16",
    "tf_ck8_16c",
    "tf_ck8_32",
    "tf_ck8_32c",
    "tf_ck8_64",
    "tf_ck8_64c",
    "tf_ck8_64s",
    "tf_ck8_64sc",
];
pub const REDUCE_FN: &str = "tf_ck8_reduce";
pub const QUANT8_FN: &str = "tf_ck_quant8";
pub const QUANT4_FN: &str = "tf_ck_quant4";
pub const PACK4_FN: &str = "tf_ck_pack4";
pub const PACK4_SCALES_FN: &str = "tf_ck_pack4_scales";
pub const UP_RELU2_FN: &str = "tf_ck4_up_relu2";
pub const DOWN_F32_FN: &str = "tf_ck4_down_f32";

/// One fp32 factor: the checkpoint's runtimes multiply the input scale by the weight's in fp32.
pub fn alpha(act: f32, scale: f32) -> f32 {
    act * scale
}

/// 1 / the input scale in fp32, as the quantizers take it.
pub fn inverse(act: f32) -> f32 {
    1.0 / act
}

/// Bytes an NVFP4 row quantization of `rows` rows of `k` inputs takes: codes, then an e4m3 scale a 16.
pub fn rows_bytes(rows: usize, k: usize) -> usize {
    rows * k / 2 + rows * k / 16
}

/// Bytes a layer's words and scale tiles take a direction: n outputs from k inputs for `count` experts.
pub fn packed_bytes(count: usize, n: usize, k: usize) -> [usize; 2] {
    [count * n * k / 2, count * n * (k / 16)]
}

/// One layer's experts in the FP4 mma's layout: words and scale tiles a direction, alpha a direction and expert.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layer {
    pub up: u64,
    pub up_s: u64,
    pub down: u64,
    pub down_s: u64,
    pub up_alpha: u64,
    pub down_alpha: u64,
    pub up_act: f32,
    pub down_act: f32,
    pub experts: usize,
    pub width: usize,
    pub dims: usize,
}

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum CkError {
    #[error("FormatMismatch")]
    FormatMismatch,
    #[error("NeedsPartials")]
    NeedsPartials,
    #[error("UnexpectedTensor")]
    UnexpectedTensor,
}

#[derive(Default)]
pub struct Launch {
    pub function: &'static str,
    pub config: Config,
    pub args: Args,
}

fn config(grid: Dim3, block: u32, shared: u32, cluster: Option<Dim3>) -> Config {
    Config {
        grid,
        block: Dim3 {
            x: block,
            y: 1,
            z: 1,
        },
        shared,
        cluster,
        ..Config::default()
    }
}

/// bf16 rows [m, k] (`ldx` apart) to e4m3(x / act) at `out` [m, k], in the FP8 weights' fragment order.
pub fn quant8(
    x: u64,
    ldx: usize,
    m: usize,
    k: usize,
    act: f32,
    out: u64,
) -> Launch {
    let mut args = Args::new();
    args.add(x);
    args.add(ldx as i32);
    args.add(m as i32);
    args.add(k as i32);
    args.add(inverse(act));
    args.add(out);
    Launch {
        function: QUANT8_FN,
        config: config(
            Dim3 {
                x: ((m * (k / 16) + 127) / 128) as u32,
                y: 1,
                z: 1,
            },
            128,
            0,
            None,
        ),
        args,
    }
}

/// The lane FP8 projection plus its optional split-K reduce launch.
pub struct LanePlan {
    pub lane: Launch,
    pub reduce: Option<Launch>,
}

/// e4m3 rows [m, k] at `x8` times the `.fp8` weight `w` under input scale `act`, bf16 at `y` [m, n].
pub fn lane8(
    clusters: bool,
    x8: u64,
    m: usize,
    w: Weight,
    act: f32,
    y: u64,
    part: u64,
) -> Result<LanePlan, CkError> {
    if w.mode != Mode::Fp8 {
        return Err(CkError::FormatMismatch);
    }
    let sk = qmmf::split_k(w.n as usize, w.k as usize) as usize;
    let cluster = sk > 1 && sk <= 8 && clusters;
    if sk > 1 && !cluster && part == 0 {
        return Err(CkError::NeedsPartials);
    }
    let bm = if m <= 16 {
        16
    } else if m <= 32 {
        32
    } else {
        64
    };
    let ti = if bm == 16 {
        0
    } else if bm == 32 {
        1
    } else if m % 64 == 0 {
        2
    } else {
        3
    };
    let function = LANE_NAMES[ti * 2 + usize::from(cluster)];
    let stage = (bm * 64 + 4096 + 127) / 128 * 128;
    let smem = (4 * stage).max(if cluster { bm * 64 * 4 } else { 0 }) as u32;
    let rows_t = (m + bm - 1) / bm;
    let group = rows_t
        .min((12 << 20) / (bm * w.k as usize))
        .max(1);
    let al = alpha(act, w.scale);
    let mut args = Args::new();
    args.add(x8);
    args.add(w.codes);
    args.add(al);
    args.add(y);
    args.add(part);
    for v in [m, w.n as usize, w.k as usize, sk, group] {
        args.add(v as i32);
    }
    let lane = Launch {
        function,
        config: Config {
            grid: Dim3 {
                x: (rows_t * ((w.n as usize + 63) / 64)) as u32,
                y: 1,
                z: sk as u32,
            },
            block: Dim3 { x: 128, y: 1, z: 1 },
            shared: smem,
            cluster: cluster.then_some(Dim3 {
                x: 1,
                y: 1,
                z: sk as u32,
            }),
            ..Config::default()
        },
        args,
    };
    let reduce = if sk > 1 && !cluster {
        let total = m * w.n as usize;
        let mut r = Args::new();
        r.add(part);
        r.add(y);
        r.add(total as i64);
        r.add(sk as i32);
        r.add(al);
        Some(Launch {
            function: REDUCE_FN,
            config: config(
                Dim3 {
                    x: ((total + 255) / 256) as u32,
                    y: 1,
                    z: 1,
                },
                256,
                0,
                None,
            ),
            args: r,
        })
    } else {
        None
    };
    Ok(LanePlan { lane, reduce })
}

/// bf16 rows [m, k] (`ldx` apart) to NVFP4 under input scale `act`: codes [m][k/2] then scales [m][k/16] at `out`.
pub fn quant4(x: u64, ldx: usize, m: usize, k: usize, act: f32, out: u64) -> Launch {
    let mut args = Args::new();
    args.add(x);
    args.add(ldx as i32);
    args.add(m as i32);
    args.add(k as i32);
    args.add(inverse(act));
    args.add(out);
    args.add(out + (m * k / 2) as u64);
    Launch {
        function: QUANT4_FN,
        config: config(
            Dim3 {
                x: ((m * (k / 16) + 127) / 128) as u32,
                y: 1,
                z: 1,
            },
            128,
            0,
            None,
        ),
        args,
    }
}

pub struct PackPlan {
    pub pack: Launch,
    pub scales: Launch,
}

/// `count` experts' NVFP4 bytes [count][n][ks/2] and scales [count][n][ks/16], inputs k0 .. k0 + k, packed.
pub fn pack(
    codes: u64,
    scales: u64,
    count: usize,
    n: usize,
    ks: usize,
    k0: usize,
    k: usize,
    words: u64,
    tiles: u64,
) -> Result<PackPlan, CkError> {
    if n % 64 != 0 || k % 64 != 0 || k0 % 64 != 0 || k0 + k > ks {
        return Err(CkError::UnexpectedTensor);
    }
    let mut a = Args::new();
    a.add(codes);
    for v in [n, ks, k0, k] {
        a.add(v as i32);
    }
    a.add(words);
    let pack = Launch {
        function: PACK4_FN,
        config: config(
            Dim3 {
                x: (n / 64) as u32,
                y: (k / 64) as u32,
                z: count as u32,
            },
            256,
            0,
            None,
        ),
        args: a,
    };
    let total = count * n * (k / 16);
    let mut b = Args::new();
    b.add(scales);
    for v in [n, ks, k0, k] {
        b.add(v as i32);
    }
    b.add(tiles);
    b.add(total as i64);
    let scale_launch = Launch {
        function: PACK4_SCALES_FN,
        config: config(
            Dim3 {
                x: ((total + 255) / 256) as u32,
                y: 1,
                z: 1,
            },
            256,
            0,
            None,
        ),
        args: b,
    };
    Ok(PackPlan {
        pack,
        scales: scale_launch,
    })
}

fn run_plan(
    function: &'static str,
    resident: usize,
    rows: u64,
    nrows: usize,
    slots: usize,
    w: u64,
    ws: u64,
    al: u64,
    k: usize,
    n: usize,
    p: Plan,
    out: u64,
    items: usize,
) -> Option<Launch> {
    let nb = n / 64;
    let grid = ((items * nb + 3) / 4).min(resident);
    if grid < 1 {
        return None;
    }
    let mut args = Args::new();
    args.add(rows);
    args.add(rows + (nrows * k / 2) as u64);
    args.add(slots as i32);
    args.add(w);
    args.add(ws);
    args.add(al);
    args.add(k as i32);
    args.add(n as i32);
    for v in [p.items, p.counts, p.members, out] {
        args.add(v);
    }
    Some(Launch {
        function,
        config: config(
            Dim3 {
                x: grid as u32,
                y: 1,
                z: 1,
            },
            128,
            0,
            None,
        ),
        args,
    })
}

/// relu^2 up over a plan: NVFP4 rows (quant4's, at `rows`, `k` wide; row = pair / slots) to bf16 [pairs][width].
#[allow(clippy::too_many_arguments)]
pub fn up_plan(
    layer: &Layer,
    rows: u64,
    nrows: usize,
    slots: usize,
    p: Plan,
    out: u64,
    items: usize,
    resident: usize,
) -> Option<Launch> {
    run_plan(
        UP_RELU2_FN,
        resident,
        rows,
        nrows,
        slots,
        layer.up,
        layer.up_s,
        layer.up_alpha,
        layer.dims,
        layer.width,
        p,
        out,
        items,
    )
}

/// down over a plan: NVFP4 pair rows (quant4's, at `rows`) to fp32 [pairs][dims].
#[allow(clippy::too_many_arguments)]
pub fn down_plan(
    layer: &Layer,
    rows: u64,
    nrows: usize,
    p: Plan,
    out: u64,
    items: usize,
    resident: usize,
) -> Option<Launch> {
    run_plan(
        DOWN_F32_FN,
        resident,
        rows,
        nrows,
        0,
        layer.down,
        layer.down_s,
        layer.down_alpha,
        layer.width,
        layer.dims,
        p,
        out,
        items,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer() -> Layer {
        Layer {
            up: 0x10,
            up_s: 0x20,
            down: 0x30,
            down_s: 0x40,
            up_alpha: 0x50,
            down_alpha: 0x60,
            up_act: 1.0,
            down_act: 1.0,
            experts: 2,
            width: 64,
            dims: 128,
        }
    }

    #[test]
    fn factors_and_row_bytes() {
        assert_eq!(alpha(0.5, 0.25), 0.125);
        assert_eq!(inverse(2.0), 0.5);
        assert_eq!(rows_bytes(4, 1024), 4 * 512 + 4 * 64);
        assert_eq!(packed_bytes(2, 64, 1024), [2 * 64 * 1024 / 2, 2 * 64 * 64]);
    }

    #[test]
    fn quant_and_pack_plans_have_expected_grids_and_arguments() {
        let q8 = quant8(0x10, 64, 8, 256, 2.0, 0x20);
        assert_eq!(q8.function, QUANT8_FN);
        assert_eq!(q8.config.grid, Dim3 { x: (8 * 16 + 127) / 128, y: 1, z: 1 });
        assert_eq!(q8.config.block.x, 128);
        assert_eq!(q8.args.len(), 6);
        assert_eq!(q8.args.integer(0), Some(0x10));
        assert_eq!(q8.args.integer(1), Some(64));

        let q4 = quant4(0x10, 64, 8, 256, 2.0, 0x20);
        assert_eq!(q4.function, QUANT4_FN);
        assert_eq!(q4.args.len(), 7);
        assert_eq!(q4.args.integer(6), Some(0x20 + 8 * 256 / 2));

        let pk = pack(0x10, 0x20, 2, 128, 256, 64, 64, 0x30, 0x40).unwrap();
        assert_eq!(pk.pack.function, PACK4_FN);
        assert_eq!(pk.pack.config.grid, Dim3 { x: 2, y: 1, z: 2 });
        assert_eq!(pk.pack.config.block.x, 256);
        assert_eq!(pk.pack.args.len(), 6);
        assert_eq!(pk.scales.function, PACK4_SCALES_FN);
        let total = 2 * 128 * (64 / 16);
        assert_eq!(pk.scales.config.grid.x, ((total + 255) / 256) as u32);
        assert_eq!(pk.scales.args.integer(5), Some(0x40));
        assert_eq!(pk.scales.args.integer(6), Some(total as u64));
        assert!(matches!(
            pack(0, 0, 1, 64, 64, 32, 64, 0, 0),
            Err(CkError::UnexpectedTensor)
        ));
    }

    #[test]
    fn lane8_selects_tile_cluster_and_reduce() {
        let w = Weight::new(Mode::Fp8, 0x10, 0, 0.5, 2560, 6144, 2560);
        let p = lane8(true, 0x100, 8, w, 2.0, 0x200, 0x300).unwrap();
        assert_eq!(p.lane.function, "tf_ck8_16c");
        assert_eq!(p.lane.config.grid, Dim3 { x: 40, y: 1, z: 8 });
        assert_eq!(p.lane.config.cluster, Some(Dim3 { x: 1, y: 1, z: 8 }));
        assert_eq!(p.lane.args.len(), 10);
        assert_eq!(p.lane.args.integer(2), Some(1.0f32.to_bits() as u64));
        assert!(p.reduce.is_none());

        let p = lane8(false, 0x100, 16, w, 2.0, 0x200, 0x300).unwrap();
        assert_eq!(p.lane.function, "tf_ck8_16");
        assert!(p.lane.config.cluster.is_none());
        let r = p.reduce.unwrap();
        assert_eq!(r.function, REDUCE_FN);
        let total = 16 * 2560;
        assert_eq!(r.config.grid.x, ((total + 255) / 256) as u32);
        assert_eq!(r.args.integer(2), Some(total as u64));
        assert_eq!(r.args.integer(3), Some(8));

        assert!(matches!(
            lane8(false, 0, 8, w, 1.0, 0, 0),
            Err(CkError::NeedsPartials)
        ));
        let not_fp8 = Weight::new(Mode::Fp8g, 0, 0, 1.0, 64, 64, 64);
        assert!(matches!(
            lane8(true, 0, 8, not_fp8, 1.0, 0, 0),
            Err(CkError::FormatMismatch)
        ));

        let w64 = Weight::new(Mode::Fp8, 0, 0, 1.0, 128, 2560, 128);
        let p = lane8(true, 0, 64, w64, 1.0, 0, 0).unwrap();
        assert_eq!(p.lane.function, "tf_ck8_64c");
        let p = lane8(true, 0, 80, w64, 1.0, 0, 0).unwrap();
        assert_eq!(p.lane.function, "tf_ck8_64sc");
    }

    #[test]
    fn up_and_down_plans_use_the_grouped_plan_and_resident_bound() {
        let l = layer();
        let p = Plan {
            members: 11,
            items: 12,
            counts: 13,
            rank: 14,
            hist: 15,
        };
        let u = up_plan(&l, 0x100, 16, 2, p, 0x200, 4, 100).unwrap();
        assert_eq!(u.function, UP_RELU2_FN);
        assert_eq!(u.config.grid.x, (4 * 1 + 3) / 4);
        assert_eq!(u.args.len(), 12);
        assert_eq!(u.args.integer(0), Some(0x100));
        assert_eq!(u.args.integer(1), Some(0x100 + 16 * 128 / 2));
        assert_eq!(u.args.integer(2), Some(2));
        assert_eq!(u.args.integer(8), Some(12));
        assert_eq!(u.args.integer(11), Some(0x200));

        let d = down_plan(&l, 0x100, 16, p, 0x200, 1, 100).unwrap();
        assert_eq!(d.function, DOWN_F32_FN);
        assert_eq!(d.args.integer(2), Some(0));
        assert_eq!(d.args.integer(3), Some(0x30));
        assert!(up_plan(&l, 0, 16, 0, p, 0, 0, 100).is_none());
    }
}
