//! qlinear.cu's affine-4 layout, weight views, split-K, passed-by-value parts and smem constants.
//! Mirrors the pure parts of `cuda/qlinear.zig`.

use std::ffi::c_int;

use crate::cuda_abi::Dim3;
use crate::cuda_launch::{Args, Config, LaunchPlan};
use crate::qmmf::{self, Mode, Weight as LaneWeight};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Affine4Layout {
    pub npad: usize,
    pub words: usize,
    pub scales: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Affine4 {
    pub w: u64,
    pub s: u64,
    pub b: u64,
    pub n: usize,
    pub k: usize,
    pub npad: usize,
}

impl Affine4 {
    /// The tiled sizes for n outputs from k inputs: rows padded to 128, then the words', scales' and biases' bytes.
    pub fn layout(n: usize, k: usize) -> Affine4Layout {
        let npad = (n + 127) / 128 * 128;
        Affine4Layout {
            npad,
            words: npad * k / 2,
            scales: k / 64 * npad * 2,
        }
    }
}

/// One projection's weights in any format this module serves; every one but affine4 is a lane matmul mode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Weight {
    Affine4(Affine4),
    Fp8g(LaneWeight),
    Nvfp4(LaneWeight),
    Fp8(LaneWeight),
    Bf16(LaneWeight),
}

impl Weight {
    pub fn outputs(&self) -> usize {
        match self {
            Weight::Affine4(q) => q.n,
            Weight::Fp8g(q) | Weight::Nvfp4(q) | Weight::Fp8(q) | Weight::Bf16(q) => q.n as usize,
        }
    }

    pub fn inputs(&self) -> usize {
        match self {
            Weight::Affine4(q) => q.k,
            Weight::Fp8g(q) | Weight::Nvfp4(q) | Weight::Fp8(q) | Weight::Bf16(q) => q.k as usize,
        }
    }

    /// The lane matmul mode for every format but affine4.
    pub fn lane_mode(&self) -> Option<Mode> {
        match self {
            Weight::Affine4(_) => None,
            Weight::Fp8g(_) => Some(Mode::Fp8g),
            Weight::Nvfp4(_) => Some(Mode::Fp4),
            Weight::Fp8(_) => Some(Mode::Fp8),
            Weight::Bf16(_) => Some(Mode::Bf16),
        }
    }

    /// Decode/prompt to fp32 unrounded is built for nvfp4 only.
    pub fn supports_f32_out(&self) -> bool {
        matches!(self, Weight::Nvfp4(_))
    }
}

/// Rows in: bf16 `x` rows `ldx` apart (0: packed), their 64-group sums, and the lane's slice partials.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rows {
    pub x: u64,
    pub ldx: usize,
    pub sums: u64,
    pub part: u64,
}

/// An ldx of 0 means packed rows; otherwise it must equal the weight's k.
pub fn row_stride_ok(ldx: usize, k: usize) -> bool {
    ldx == 0 || ldx == k
}

pub mod symbols {
    pub const GROUP: &str = "_ZN12tf_qmm_group12group_kernelILi64ELi16ELi64ELi1ELi4ELi8ELb0ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKfNS_5PartsEiiiii";
    pub const PREFILL: &str = "_ZN14tf_qmm_prefill14prefill_kernelILi64ELi128ELi128ELi2ELi4ELi3ELb0EEEvPK13__nv_bfloat16PKjS3_S3_Pviiiiii";
    pub const GEMV: &str = "_ZN12tf_lane_gemv11gemv_kernelILi64ELi64ELi8EEEvPK13__nv_bfloat16PKfNS_4PartEiii";
    pub const GEMV_SPLIT: &str = "tf_lane_gemv_split";
    pub const PACK_WORDS: &str = "tf_pack_dense";
    pub const PACK_SCALES: &str = "tf_transpose_pad16";
}

/// qmm_group.cu's Part and Parts, passed by value: four projections at most, one used here.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Part {
    pub w: u64,
    pub scales: u64,
    pub biases: u64,
    pub out: u64,
    pub n: c_int,
    pub npad: c_int,
    pub sk: c_int,
    pub tiles: c_int,
    pub first: c_int,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Parts {
    pub p: [Part; 4],
    pub count: c_int,
}

/// lane_gemv.cu's Part: one projection whose column tiles the CTAs share out.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GemvPart {
    pub w: u64,
    pub scales: u64,
    pub biases: u64,
    pub out: u64,
    pub n: c_int,
    pub npad: c_int,
    pub sk: c_int,
    pub tiles: c_int,
}

pub const GROUP_SMEM: u32 = 35328; // LaneTile<64, 16, 64, 1, 4, 8>::SMEM
pub const SPLIT_SMEM: u32 = 17664; // LaneTile<64, 16, 64, 1, 4, 4>::SMEM
pub const PREFILL_SMEM: u32 = 62976; // Tile<64, 128, 128, 2, 4, 3>::SMEM

/// qmm.split_k: K slices fixed by the weight's shape, never by the row count.
pub fn split_k(n: usize, k: usize) -> usize {
    qmmf::split_k(n, k) as usize
}


/// The split-K work and ticket buffers, described by device addresses and work capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Split {
    pub work: u64,
    pub tickets: u64,
    pub work_len: usize,
}

/// The affine-4 kernels: qmm_group's cluster tile, lane_gemv and its split-K form, qmm_prefill's prompt GEMM.
pub struct Affine4Kernels {
    pub gemv_blocks: usize,
    pub pdl: bool,
    pub split: Option<Split>,
}

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum QLinearError {
    #[error("WindowTooWide")]
    WindowTooWide,
    #[error("SplitTooWide")]
    SplitTooWide,
    #[error("Invalid")]
    Invalid,
}

fn launch(function: &str, grid_x: u32, block_x: u32, shared: u32, args: Args) -> LaunchPlan {
    LaunchPlan::new(
        function,
        Config {
            grid: Dim3 { x: grid_x, y: 1, z: 1 },
            block: Dim3 {
                x: block_x,
                y: 1,
                z: 1,
            },
            shared,
            ..Config::default()
        },
        args,
    )
}

/// qmm_fast.tile: MLX words (n, k/8), scales and biases (n, k/64) on the device into q's tiles (Affine4.layout).
pub fn pack_plans(words: u64, scales: u64, biases: u64, q: Affine4) -> Vec<LaunchPlan> {
    let kg = q.k / 64;
    let total = (q.npad / 64 * kg * 512) as u64;
    let mut g = Args::new();
    g.add(words);
    for v in [q.n, q.k / 8, kg] {
        g.add(v as c_int);
    }
    g.add(q.w);
    g.add(total as i64);
    let mut plans = vec![launch(
        symbols::PACK_WORDS,
        ((total + 255) / 256) as u32,
        256,
        0,
        g,
    )];
    let cells = (kg * q.npad) as u64;
    for (src, out) in [(scales, q.s), (biases, q.b)] {
        let mut t = Args::new();
        t.add(src);
        for v in [q.n, kg, q.npad] {
            t.add(v as c_int);
        }
        t.add(out);
        plans.push(launch(
            symbols::PACK_SCALES,
            ((cells + 255) / 256) as u32,
            256,
            0,
            t,
        ));
    }
    plans
}

/// qmm.matmul: x (rows, k) bf16 with group sums xs -> out (rows, n) bf16, qmm_group's tile-2 bits on every path.
pub fn decode_plan(
    x: u64,
    xs: u64,
    q: Affine4,
    out: u64,
    rows: usize,
    k: &Affine4Kernels,
) -> Result<LaunchPlan, QLinearError> {
    if rows > 16 {
        return Err(QLinearError::WindowTooWide);
    }
    let sk = split_k(q.n, q.k);
    let tiles = (q.n + 63) / 64;
    if sk > 1 {
        if let Some(sp) = k.split {
            if tiles > 192 || tiles * sk * 16 * 64 * 4 > sp.work_len {
                return Err(QLinearError::SplitTooWide);
            }
            let mut g = Args::new();
            g.add(x);
            g.add(xs);
            g.add(GemvPart {
                w: q.w,
                scales: q.s,
                biases: q.b,
                out,
                n: q.n as c_int,
                npad: q.npad as c_int,
                sk: sk as c_int,
                tiles: tiles as c_int,
            });
            for v in [rows, q.k, q.k] {
                g.add(v as c_int);
            }
            g.add(sp.work);
            g.add(sp.tickets);
            return Ok(launch(
                symbols::GEMV_SPLIT,
                (tiles * sk) as u32,
                128,
                SPLIT_SMEM,
                g,
            ));
        }
        let mut g = Args::new();
        g.add(x);
        g.add(xs);
        g.add(GemvPart {
            w: q.w,
            scales: q.s,
            biases: q.b,
            out,
            n: q.n as c_int,
            npad: q.npad as c_int,
            sk: sk as c_int,
            tiles: tiles as c_int,
        });
        for v in [rows, q.k, q.k] {
            g.add(v as c_int);
        }
        let mut cfg = launch(
            symbols::GEMV,
            tiles.min(k.gemv_blocks) as u32,
            128,
            GROUP_SMEM,
            g,
        );
        cfg.config.pdl = k.pdl;
        return Ok(cfg);
    }
    let mut parts = Parts::default();
    parts.count = 1;
    parts.p[0] = Part {
        w: q.w,
        scales: q.s,
        biases: q.b,
        out,
        n: q.n as c_int,
        npad: q.npad as c_int,
        sk: sk as c_int,
        tiles: tiles as c_int,
        first: 0,
    };
    let rows_t = (rows + 15) / 16;
    let clusters = rows_t * tiles;
    let mut g = Args::new();
    g.add(x);
    g.add(xs);
    g.add(parts);
    for v in [rows, q.k, q.k, rows_t, sk] {
        g.add(v as c_int);
    }
    let mut plan = launch(
        symbols::GROUP,
        (clusters * sk) as u32,
        128,
        GROUP_SMEM,
        g,
    );
    plan.config.cluster = if sk > 1 {
        Some(Dim3 {
            x: sk as u32,
            y: 1,
            z: 1,
        })
    } else {
        None
    };
    plan.config.pdl = k.pdl;
    Ok(plan)
}

/// qmm.prefill_matmul (tile 0): weights rounded once to bf16, one fp32 chain over K; bf16 out.
pub fn prompt_plan(x: u64, q: Affine4, out: u64, rows: usize) -> LaunchPlan {
    let rows_t = (rows + 127) / 128;
    let band = (12usize << 20) / (128 * q.k * 2);
    let band = 1.max(rows_t.min(band));
    let group = 1.max(rows_t.min(band));
    let mut g = Args::new();
    for v in [x, q.w, q.s, q.b, out] {
        g.add(v);
    }
    for v in [rows, q.n, q.k, q.npad, q.k, group] {
        g.add(v as c_int);
    }
    let grid = rows_t * ((q.n + 127) / 128);
    launch(symbols::PREFILL, grid as u32, 256, PREFILL_SMEM, g)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn affine4_layout_pads_rows_and_sizes_words_scales() {
        let l = Affine4::layout(10304, 2688);
        assert_eq!(l.npad, 10368);
        assert_eq!(l.words, 10368 * 2688 / 2);
        assert_eq!(l.scales, 42 * 10368 * 2);
    }

    #[test]
    fn weight_views_report_shapes_and_modes() {
        let a = Weight::Affine4(Affine4 {
            w: 0,
            s: 0,
            b: 0,
            n: 10304,
            k: 2688,
            npad: 10304,
        });
        let lane = LaneWeight::new(Mode::Fp8g, 0, 0, 1.0, 7168, 2560, 7168);
        let f = Weight::Fp8g(lane);
        assert_eq!(a.outputs(), 10304);
        assert_eq!(a.inputs(), 2688);
        assert_eq!(f.outputs(), 7168);
        assert_eq!(f.inputs(), 2560);
        assert_eq!(a.lane_mode(), None);
        assert_eq!(f.lane_mode(), Some(Mode::Fp8g));
        assert_eq!(Weight::Nvfp4(lane).lane_mode(), Some(Mode::Fp4));
        assert!(Weight::Nvfp4(lane).supports_f32_out());
        assert!(!f.supports_f32_out());
        assert!(row_stride_ok(0, 2688));
        assert!(row_stride_ok(2688, 2688));
        assert!(!row_stride_ok(64, 2688));
    }

    #[test]
    fn split_k_and_part_layouts() {
        assert_eq!(split_k(10304, 2688), 2);
        assert_eq!(split_k(2688, 4096), 8);
        assert_eq!(split_k(4608, 2688), 2);
        assert_eq!(split_k(2688, 5376), 4);
        assert_eq!(split_k(131072, 2688), 1);
        assert_eq!(std::mem::size_of::<Part>(), 56);
        assert_eq!(std::mem::size_of::<Parts>(), 232);
        assert_eq!(std::mem::size_of::<GemvPart>(), 48);
        assert_eq!(GROUP_SMEM, 35328);
        assert_eq!(SPLIT_SMEM, 17664);
        assert_eq!(PREFILL_SMEM, 62976);
    }
    fn arg<T: Copy>(a: &mut Args, i: usize) -> T {
        let ptrs = a.pointers().unwrap();
        unsafe { *(*ptrs.add(i) as *const T) }
    }

    #[test]
    fn pack_plans_cover_words_scales_and_biases() {
        let q = Affine4 {
            w: 0x1111,
            s: 0x2222,
            b: 0x3333,
            n: 10304,
            k: 2688,
            npad: 10368,
        };
        let mut plans = pack_plans(0xaaaa, 0xbbbb, 0xcccc, q);
        assert_eq!(plans.len(), 3);
        let total = (10368 / 64 * 42 * 512) as u64;
        let cells = (42 * 10368) as u64;

        let words = &mut plans[0];
        assert_eq!(words.function, symbols::PACK_WORDS);
        assert_eq!(words.config.grid, Dim3 { x: ((total + 255) / 256) as u32, y: 1, z: 1 });
        assert_eq!(words.config.block, Dim3 { x: 256, y: 1, z: 1 });
        assert_eq!(words.config.shared, 0);
        assert_eq!(words.args.len(), 6);
        assert_eq!(words.args.integer(0), Some(0xaaaa));
        assert_eq!(words.args.integer(1), Some(10304));
        assert_eq!(words.args.integer(2), Some(336));
        assert_eq!(words.args.integer(3), Some(42));
        assert_eq!(words.args.integer(4), Some(0x1111));
        assert_eq!(words.args.integer(5), Some(total));

        for (i, (src, out)) in [(0xbbbb, 0x2222), (0xcccc, 0x3333)].into_iter().enumerate() {
            let p = &mut plans[1 + i];
            assert_eq!(p.function, symbols::PACK_SCALES);
            assert_eq!(p.config.grid, Dim3 { x: ((cells + 255) / 256) as u32, y: 1, z: 1 });
            assert_eq!(p.config.block, Dim3 { x: 256, y: 1, z: 1 });
            assert_eq!(p.args.len(), 5);
            assert_eq!(p.args.integer(0), Some(src));
            assert_eq!(p.args.integer(1), Some(10304));
            assert_eq!(p.args.integer(2), Some(42));
            assert_eq!(p.args.integer(3), Some(10368));
            assert_eq!(p.args.integer(4), Some(out));
        }
    }

    #[test]
    fn decode_rejects_more_than_sixteen_rows() {
        let q = Affine4 {
            w: 1,
            s: 2,
            b: 3,
            n: 64,
            k: 64,
            npad: 128,
        };
        let k = Affine4Kernels {
            gemv_blocks: 1,
            pdl: false,
            split: None,
        };
        assert_eq!(
            decode_plan(0, 0, q, 0, 17, &k).err(),
            Some(QLinearError::WindowTooWide)
        );
    }

    #[test]
    fn decode_selects_split_gemv_and_cluster_plans() {
        let q = Affine4 {
            w: 0x111,
            s: 0x222,
            b: 0x333,
            n: 10304,
            k: 2688,
            npad: 10368,
        };
        let split = Split {
            work: 0x555,
            tickets: 0x666,
            work_len: 384 * 16 * 64 * 4,
        };
        let k = Affine4Kernels {
            gemv_blocks: 64,
            pdl: false,
            split: Some(split),
        };
        let mut plan = decode_plan(0x10, 0x20, q, 0x30, 8, &k).unwrap();
        assert_eq!(plan.function, symbols::GEMV_SPLIT);
        let tiles = (q.n + 63) / 64;
        assert_eq!(plan.config.grid, Dim3 { x: (tiles * 2) as u32, y: 1, z: 1 });
        assert_eq!(plan.config.block, Dim3 { x: 128, y: 1, z: 1 });
        assert_eq!(plan.config.shared, SPLIT_SMEM);
        assert_eq!(plan.config.cluster, None);
        assert_eq!(plan.config.pdl, false);
        assert_eq!(plan.args.len(), 8);
        assert_eq!(plan.args.integer(0), Some(0x10));
        assert_eq!(plan.args.integer(1), Some(0x20));
        let gp: GemvPart = arg(&mut plan.args, 2);
        assert_eq!(
            gp,
            GemvPart {
                w: q.w,
                scales: q.s,
                biases: q.b,
                out: 0x30,
                n: q.n as c_int,
                npad: q.npad as c_int,
                sk: 2,
                tiles: tiles as c_int,
            }
        );
        assert_eq!(plan.args.integer(3), Some(8));
        assert_eq!(plan.args.integer(4), Some(q.k as u64));
        assert_eq!(plan.args.integer(5), Some(q.k as u64));
        assert_eq!(plan.args.integer(6), Some(0x555));
        assert_eq!(plan.args.integer(7), Some(0x666));

        let narrow = Affine4Kernels {
            gemv_blocks: 64,
            pdl: false,
            split: Some(Split {
                work: 0x555,
                tickets: 0x666,
                work_len: 1,
            }),
        };
        assert_eq!(
            decode_plan(0x10, 0x20, q, 0x30, 8, &narrow).err(),
            Some(QLinearError::SplitTooWide)
        );

        let gemv = Affine4Kernels {
            gemv_blocks: 64,
            pdl: true,
            split: None,
        };
        let mut plan = decode_plan(0x10, 0x20, q, 0x30, 8, &gemv).unwrap();
        assert_eq!(plan.function, symbols::GEMV);
        assert_eq!(plan.config.grid, Dim3 { x: tiles.min(64) as u32, y: 1, z: 1 });
        assert_eq!(plan.config.block, Dim3 { x: 128, y: 1, z: 1 });
        assert_eq!(plan.config.shared, GROUP_SMEM);
        assert!(plan.config.pdl);
        assert_eq!(plan.config.cluster, None);
        assert_eq!(plan.args.len(), 6);
        let gp: GemvPart = arg(&mut plan.args, 2);
        assert_eq!(gp.sk, 2);
        assert_eq!(gp.tiles, tiles as c_int);

        let qc = Affine4 {
            w: 0x444,
            s: 0x555,
            b: 0x666,
            n: 131072,
            k: 2688,
            npad: 131072,
        };
        let cluster_k = Affine4Kernels {
            gemv_blocks: 64,
            pdl: true,
            split: None,
        };
        let mut plan = decode_plan(0x77, 0x88, qc, 0x99, 8, &cluster_k).unwrap();
        assert_eq!(plan.function, symbols::GROUP);
        let ctiles = (qc.n + 63) / 64;
        assert_eq!(plan.config.grid, Dim3 { x: ctiles as u32, y: 1, z: 1 });
        assert_eq!(plan.config.block, Dim3 { x: 128, y: 1, z: 1 });
        assert_eq!(plan.config.shared, GROUP_SMEM);
        assert_eq!(plan.config.cluster, None);
        assert!(plan.config.pdl);
        assert_eq!(plan.args.len(), 8);
        assert_eq!(plan.args.integer(0), Some(0x77));
        assert_eq!(plan.args.integer(1), Some(0x88));
        let parts: Parts = arg(&mut plan.args, 2);
        assert_eq!(parts.count, 1);
        assert_eq!(
            parts.p[0],
            Part {
                w: qc.w,
                scales: qc.s,
                biases: qc.b,
                out: 0x99,
                n: qc.n as c_int,
                npad: qc.npad as c_int,
                sk: 1,
                tiles: ctiles as c_int,
                first: 0,
            }
        );
        assert_eq!(parts.p[1], Part::default());
        assert_eq!(plan.args.integer(3), Some(8));
        assert_eq!(plan.args.integer(4), Some(qc.k as u64));
        assert_eq!(plan.args.integer(5), Some(qc.k as u64));
        assert_eq!(plan.args.integer(6), Some(1));
        assert_eq!(plan.args.integer(7), Some(1));
    }

    #[test]
    fn prompt_plan_bands_rows_and_groups_them() {
        let q = Affine4 {
            w: 0x111,
            s: 0x222,
            b: 0x333,
            n: 10304,
            k: 2688,
            npad: 10368,
        };
        let plan = prompt_plan(0x10, q, 0x20, 300);
        assert_eq!(plan.function, symbols::PREFILL);
        assert_eq!(
            plan.config.grid,
            Dim3 {
                x: (3 * ((q.n + 127) / 128)) as u32,
                y: 1,
                z: 1
            }
        );
        assert_eq!(plan.config.block, Dim3 { x: 256, y: 1, z: 1 });
        assert_eq!(plan.config.shared, PREFILL_SMEM);
        assert_eq!(plan.args.len(), 11);
        assert_eq!(plan.args.integer(0), Some(0x10));
        assert_eq!(plan.args.integer(1), Some(q.w));
        assert_eq!(plan.args.integer(2), Some(q.s));
        assert_eq!(plan.args.integer(3), Some(q.b));
        assert_eq!(plan.args.integer(4), Some(0x20));
        assert_eq!(plan.args.integer(5), Some(300));
        assert_eq!(plan.args.integer(6), Some(q.n as u64));
        assert_eq!(plan.args.integer(7), Some(q.k as u64));
        assert_eq!(plan.args.integer(8), Some(q.npad as u64));
        assert_eq!(plan.args.integer(9), Some(q.k as u64));
        assert_eq!(plan.args.integer(10), Some(3));

        // rows_t = 32 exceeds the 18-row band, so group clamps to the band.
        let wide = prompt_plan(0x10, q, 0x20, 4096);
        assert_eq!(
            wide.config.grid,
            Dim3 {
                x: (32 * ((q.n + 127) / 128)) as u32,
                y: 1,
                z: 1
            }
        );
        assert_eq!(wide.args.integer(10), Some(18));
    }

}
