//! pfdense (TF_DSV41_PF_DENSE=fused): prefill's dense EXL3 GEMM with the trellis decoded inside the kernel, bit-exact
//! to unpack + Triton's `_gemm` epilogue, and its FP8 QMMA fast path (K2 10 and 12): the rotated rows quantized to
//! e4m3 and the GEMM on `mma.m16n8k32.e4m3`.
//! Mirrors `kernels_ops.zig`'s `pfdGemm` / `pfdGemmRotFp8` and `kernels_shapes.zig`'s `pfd`.

use crate::cuda_abi::Dim3;
use crate::cuda_driver::{CudaError, Driver};
use crate::cuda_launch::{Args as LaunchArgs, Config};
use crate::cuda_runtime::{Function, Module, Stream};
use crate::exl3_linear::DType;
use crate::knob_types::PFD_K2S;
use crate::tri_markov::OutType as TriOutType;

pub use crate::knob_types::PFD_CFGS;

#[derive(thiserror::Error, Clone, Debug, PartialEq, Eq)]
pub enum PfdenseError {
    #[error("pfdense image lacks the kernel {name}")]
    MissingKernel { name: String },
    #[error("unsupported width or configuration")]
    Unsupported,
    #[error("bad shape or strides")]
    Shape,
    #[error("CUDA error: {0:?}")]
    Cuda(#[from] CudaError),
}

/// `pfdense_args.h`'s OutType.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutType {
    F16 = 0,
    Bf16 = 1,
    F32 = 2,
}

impl From<TriOutType> for OutType {
    fn from(o: TriOutType) -> Self {
        match o {
            TriOutType::Bf16 => OutType::Bf16,
            TriOutType::Fp32 => OutType::F32,
        }
    }
}

/// `dsv41_pfd::Args`, field for field (C layout: 88 bytes, `m` at offset 64).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Args {
    /// [M, K] fp16 rotated rows, or the FP8 path's e4m3 rows
    pub xh: u64,
    /// trellis words: tile (kt, nt) at kt * stride_k + (nt / 8) * stride_nb + (nt % 8) * 4 K2
    pub t: u64,
    pub stride_k: i64,
    pub stride_nb: i64,
    /// fp16 [N]
    pub svh: u64,
    /// fp16 [N] or null
    pub bias: u64,
    /// [M, N] of OutType, unit column stride, row stride `o_stride` (elements)
    pub out: u64,
    pub o_stride: i64,
    pub m: i32,
    pub k: i32,
    pub n: i32,
    pub group: i32,
    pub out_type: i32,
}

const _: () = {
    assert!(std::mem::offset_of!(Args, m) == 64);
    assert!(std::mem::size_of::<Args>() == 88);
};

/// The FP8 path's scratch: `x8` ((M * K + 255) & !255 bytes of e4m3 rows) and `xsc` (M fp32 row scales).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fp8Scratch {
    pub x8: u64,
    pub xsc: u64,
}

impl Fp8Scratch {
    /// Bytes of the e4m3 rows (rounded up to 256) and the fp32 scales for `m` rows of `k` columns.
    pub fn bytes(m: usize, k: usize) -> (usize, usize) {
        ((m * k + 255) & !255, m * 4)
    }
}

/// The width's index in `PFD_K2S` (8, 10, 12, 16), or None.
pub fn width_index(k2: u32) -> Option<usize> {
    PFD_K2S.iter().position(|&w| w == k2)
}

/// `pfd.threads`: warps a block times 32.
pub fn threads(cfg: usize) -> u32 {
    PFD_CFGS[cfg][1] * PFD_CFGS[cfg][2] * 32
}

/// `Lay<K2, LANES, Cfg>::SMEM`: the stage ring with its two B buffers, or the epilogue's planes.
pub fn smem(cfg: usize, k2: u32) -> u32 {
    let [bm, wm, _, ks, nst] = PFD_CFGS[cfg];
    let a_bytes = bm * (16 * ks) * 2;
    let w_bytes = ks * 8 * (4 * k2) * 4;
    let ring = nst * (a_bytes + w_bytes);
    let main = ring + 2 * (ks * 8 * 32 * 16);
    let epi = (bm / wm) * 128 * 2 * 2;
    main.max(epi)
}

/// `pfd.symbol`: the Itanium-ABI mangled name of `pfd_kernel<K2, LANES, Cfg<BM, WM, WN, KS, NST>>`.
pub fn symbol(k2: u32, lanes: bool, cfg: usize) -> String {
    let [bm, wm, wn, ks, nst] = PFD_CFGS[cfg];
    format!(
        "_ZN9dsv41_pfd10pfd_kernelILi{k2}ELb{}ENS_3CfgILi{bm}ELi{wm}ELi{wn}ELi{ks}ELi{nst}EEEEEvNS_4ArgsE",
        lanes as u8
    )
}

/// The words of a `[K, N]` strips trellis: `(K / 16) * (N / 16) * 4 K2`.
pub fn word_count(k: usize, n: usize, k2: u32) -> usize {
    (k / 16) * (n / 16) * 4 * k2 as usize
}

/// pfdense.cpp gemm's checks on the shapes and strides (dtype and alignment are the caller's).
pub fn check(a: Args, k2: u32, lanes: bool, cfg: usize, words: usize) -> Result<(), PfdenseError> {
    if width_index(k2).is_none() || (lanes && k2 == 16) {
        return Err(PfdenseError::Unsupported);
    }
    if cfg >= PFD_CFGS.len() {
        return Err(PfdenseError::Unsupported);
    }
    let ks = PFD_CFGS[cfg][3] as i64;
    let (k, n) = (a.k as i64, a.n as i64);
    if a.m < 1 || k % 128 != 0 || k < 128 || k % (16 * ks) != 0 {
        return Err(PfdenseError::Shape);
    }
    if n % 128 != 0 || n < 128 || a.o_stride % 2 != 0 || a.o_stride < n {
        return Err(PfdenseError::Shape);
    }
    let tw = 4 * k2 as i64;
    if a.stride_k % 4 != 0 || a.stride_nb % 4 != 0 || a.stride_k < 8 * tw || a.stride_nb < 8 * tw {
        return Err(PfdenseError::Shape);
    }
    let last = (k / 16 - 1) * a.stride_k + (n / 128 - 1) * a.stride_nb + 8 * tw;
    if last > words as i64 {
        return Err(PfdenseError::Shape);
    }
    if !(1..=1024).contains(&a.group) {
        return Err(PfdenseError::Shape);
    }
    Ok(())
}

/// Opts the kernel into `bytes` of dynamic shared memory (the served build's `fitShared`); false when this GPU
/// cannot hold it.
fn fits(f: &Function<'_>, bytes: u32) -> bool {
    bytes == 0 || f.allow_dynamic_shared(bytes).is_ok()
}

/// The four pfdense images (K2 8, 10, 12, 16): every `pfd_kernel` of both forms (strips, and lanes for K2 8-12) and
/// the FP8 QMMA path's quant and GEMM entry points.
pub struct Kernels<'a> {
    modules: [Module<'a>; 4],
    pfd: [[[Option<String>; PFD_CFGS.len()]; 2]; 4],
    fp8: [[Option<String>; 2]; 2],
    quant_e4m3: String,
    rot_quant_e4m3: String,
}

impl<'a> Kernels<'a> {
    /// Loads the four images (K2 8, 10, 12, 16): every kernel by its mangled name, opting each into its dynamic
    /// shared memory; a kernel whose shared memory does not fit this GPU is left absent.
    pub fn load(d: &'a Driver, k8: &[u8], k10: &[u8], k12: &[u8], k16: &[u8]) -> Result<Kernels<'a>, PfdenseError> {
        let modules = [
            Module::load(d, k8)?,
            Module::load(d, k10)?,
            Module::load(d, k12)?,
            Module::load(d, k16)?,
        ];
        let mut pfd: [[[Option<String>; PFD_CFGS.len()]; 2]; 4] =
            std::array::from_fn(|_| std::array::from_fn(|_| std::array::from_fn(|_| None)));
        for (ki, &k2) in PFD_K2S.iter().enumerate() {
            for li in 0..2 {
                let lanes = li == 1;
                if lanes && k2 == 16 {
                    continue;
                }
                for cfg in 0..PFD_CFGS.len() {
                    let name = symbol(k2, lanes, cfg);
                    let f = modules[ki]
                        .function(&name)
                        .map_err(|_| PfdenseError::MissingKernel { name: name.clone() })?;
                    if fits(&f, smem(cfg, k2)) {
                        pfd[ki][li][cfg] = Some(name);
                    }
                }
            }
        }
        let quant_e4m3 = "tf_exl3_pfd_quant_e4m3".to_string();
        let rot_quant_e4m3 = "tf_exl3_pfd_rot_quant_e4m3".to_string();
        for name in [&quant_e4m3, &rot_quant_e4m3] {
            modules[1]
                .function(name)
                .map_err(|_| PfdenseError::MissingKernel { name: name.clone() })?;
        }
        let mut fp8: [[Option<String>; 2]; 2] = Default::default();
        for (i, (mi, strips, lanes, smem_b)) in [
            (1usize, "tf_exl3_pfd_fp8_k10", "tf_exl3_pfd_fp8_lanes_k10", 43008u32),
            (2, "tf_exl3_pfd_fp8_k12", "tf_exl3_pfd_fp8_lanes_k12", 45056),
        ]
        .into_iter()
        .enumerate()
        {
            for (li, name) in [strips, lanes].into_iter().enumerate() {
                let f = modules[mi]
                    .function(name)
                    .map_err(|_| PfdenseError::MissingKernel { name: name.to_string() })?;
                if fits(&f, smem_b) {
                    fp8[i][li] = Some(name.to_string());
                }
            }
        }
        Ok(Kernels {
            modules,
            pfd,
            fp8,
            quant_e4m3,
            rot_quant_e4m3,
        })
    }
}

/// The FP8 QMMA GEMM kernel of width `k2` (10, 12) and form, and its dynamic shared memory, when it fits the GPU.
fn fp8_kernel<'k>(k: &'k Kernels<'_>, k2: u32, lanes: bool) -> Option<(&'k str, u32)> {
    let fi = if k2 == 10 { 0 } else { 1 };
    k.fp8[fi][lanes as usize]
        .as_deref()
        .map(|name| (name, if k2 == 10 { 43008 } else { 45056 }))
}

/// `tf_exl3_pfd_fp8_k10` / `k12` (or their lanes twins): out [M, N] from the e4m3 rows `a.xh` and the row scales
/// `xsc`.
fn fp8_gemm(
    k: &Kernels<'_>,
    stream: &Stream<'_>,
    a: Args,
    xsc: u64,
    k2: u32,
    lanes: bool,
) -> Result<(), PfdenseError> {
    let (name, shared) = fp8_kernel(k, k2, lanes).ok_or(PfdenseError::Unsupported)?;
    let mut args = LaunchArgs::new();
    args.add(a);
    args.add(xsc);
    let launch = Config {
        grid: Dim3 {
            x: (((a.m as usize + 127) / 128) * (a.n as usize >> 7)) as u32,
            y: 1,
            z: 1,
        },
        block: Dim3 { x: 256, y: 1, z: 1 },
        shared,
        ..Config::default()
    };
    k.modules[if k2 == 10 { 1 } else { 2 }]
        .function(name)?
        .launch(launch, stream, &mut args)?;
    Ok(())
}

/// pfdGemm's FP8 fast path: `pfd_quant_e4m3` of the rotated fp16 rows, then the e4m3 QMMA GEMM.
fn quant_gemm(
    k: &Kernels<'_>,
    stream: &Stream<'_>,
    a: Args,
    sc: Fp8Scratch,
    k2: u32,
    lanes: bool,
) -> Result<(), PfdenseError> {
    let mut args = LaunchArgs::new();
    args.add(a.xh);
    args.add(sc.x8);
    args.add(sc.xsc);
    args.add(a.m);
    args.add(a.k);
    let launch = Config {
        grid: Dim3 { x: a.m as u32, y: 1, z: 1 },
        block: Dim3 { x: 256, y: 1, z: 1 },
        ..Config::default()
    };
    k.modules[1].function(&k.quant_e4m3)?.launch(launch, stream, &mut args)?;
    let mut a8 = a;
    a8.xh = sc.x8;
    fp8_gemm(k, stream, a8, sc.xsc, k2, lanes)
}

/// pfdGemm: out [M, N] = xh [M, K] (rotated, fp16) through the trellis decoded in the kernel. When a scratch buffer
/// is given and the FP8 QMMA path applies (K2 10 or 12, M >= 128, K % 64 == 0, N % 128 == 0), the rotated rows are
/// quantized to e4m3 and the FP8 GEMM runs instead.
#[allow(clippy::too_many_arguments)]
pub fn gemm(
    k: &Kernels<'_>,
    stream: &Stream<'_>,
    a: Args,
    k2: u32,
    lanes: bool,
    cfg: usize,
    words: usize,
    scratch: Option<Fp8Scratch>,
) -> Result<(), PfdenseError> {
    check(a, k2, lanes, cfg, words)?;
    let (m, kdim, n) = (a.m as usize, a.k as usize, a.n as usize);
    if let Some(sc) = scratch {
        if (k2 == 10 || k2 == 12)
            && m >= 128
            && kdim % 64 == 0
            && n % 128 == 0
            && fp8_kernel(k, k2, lanes).is_some()
        {
            return quant_gemm(k, stream, a, sc, k2, lanes);
        }
    }
    let ki = width_index(k2).ok_or(PfdenseError::Unsupported)?;
    let name = k.pfd[ki][lanes as usize][cfg]
        .as_deref()
        .ok_or(PfdenseError::Unsupported)?;
    let bm = PFD_CFGS[cfg][0] as usize;
    let mut args = LaunchArgs::new();
    args.add(a);
    let launch = Config {
        grid: Dim3 {
            x: (((m + bm - 1) / bm) * (n >> 7)) as u32,
            y: 1,
            z: 1,
        },
        block: Dim3 { x: threads(cfg), y: 1, z: 1 },
        shared: smem(cfg, k2),
        ..Config::default()
    };
    k.modules[ki].function(name)?.launch(launch, stream, &mut args)?;
    Ok(())
}

/// pfdGemmRotFp8: the fused rot_in + quant_e4m3 + FP8 QMMA GEMM (K2 10 or 12, M >= 128, K % 128 == 0, K <= 16384,
/// N % 128 == 0). Returns true when it ran; false when the path does not apply, and the caller runs rot_in and gemm.
#[allow(clippy::too_many_arguments)]
pub fn gemm_rot_fp8(
    k: &Kernels<'_>,
    stream: &Stream<'_>,
    a: Args,
    x: u64,
    x_dtype: DType,
    suh: u64,
    k2: u32,
    lanes: bool,
    cfg: usize,
    words: usize,
    scratch: Option<Fp8Scratch>,
) -> Result<bool, PfdenseError> {
    check(a, k2, lanes, cfg, words)?;
    let (m, kdim, n) = (a.m as usize, a.k as usize, a.n as usize);
    let Some(sc) = scratch else {
        return Ok(false);
    };
    if !((k2 == 10 || k2 == 12) && m >= 128 && kdim % 128 == 0 && kdim <= 16384 && n % 128 == 0)
        || fp8_kernel(k, k2, lanes).is_none()
    {
        return Ok(false);
    }
    let mut args = LaunchArgs::new();
    args.add(x);
    args.add(x_dtype.as_i32());
    args.add(suh);
    args.add(sc.x8);
    args.add(sc.xsc);
    args.add(a.m);
    args.add(a.k);
    let launch = Config {
        grid: Dim3 { x: m as u32, y: 1, z: 1 },
        block: Dim3 { x: 256, y: 1, z: 1 },
        shared: (kdim * 2) as u32,
        ..Config::default()
    };
    k.modules[1].function(&k.rot_quant_e4m3)?.launch(launch, stream, &mut args)?;
    let mut a8 = a;
    a8.xh = sc.x8;
    fp8_gemm(k, stream, a8, sc.xsc, k2, lanes)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::knob_types::pfd_heuristic;

    fn args(k: u32, n: u32, k2: u32, m: i32, group: i32) -> Args {
        let tw = 4 * k2 as i64;
        Args {
            xh: 0x1000,
            t: 0x2000,
            stride_k: 8 * tw,
            stride_nb: (k as i64 / 16) * 8 * tw,
            svh: 0x3000,
            bias: 0,
            out: 0x4000,
            o_stride: n as i64,
            m,
            k: k as i32,
            n: n as i32,
            group,
            out_type: OutType::Bf16 as i32,
        }
    }

    #[test]
    fn pfdense_args_layout_matches_the_kernel_struct() {
        assert_eq!(std::mem::offset_of!(Args, m), 64);
        assert_eq!(std::mem::size_of::<Args>(), 88);
        let a = Args::default();
        assert_eq!((a.xh, a.t, a.m, a.out_type), (0, 0, 0, 0));
        assert_eq!(OutType::F16 as i32, 0);
        assert_eq!(OutType::Bf16 as i32, 1);
        assert_eq!(OutType::F32 as i32, 2);
        assert_eq!(OutType::from(TriOutType::Bf16), OutType::Bf16);
        assert_eq!(OutType::from(TriOutType::Fp32), OutType::F32);
    }

    #[test]
    fn pfdense_cfgs_threads_and_smem_match_the_laid_out_ring() {
        // threads: WM * WN warps of 32
        let want_threads = [256, 256, 256, 128, 128, 256, 128, 256];
        for (cfg, &want) in want_threads.iter().enumerate() {
            assert_eq!(threads(cfg), want, "cfg {cfg}");
        }
        // cfg 0 at K2=10: 3 stages of (128*32*2 + 2*8*40*4) B plus 2 B buffers of 2*8*32*16 B
        assert_eq!(smem(0, 10), 3 * (8192 + 2560) + 2 * 8192);
        // cfg 5 at K2=10: the heuristic's two-stage pick, 37.9 KiB (2 blocks an SM inside GB10's budget)
        assert_eq!(smem(5, 10), 2 * (8192 + 2560) + 2 * 8192);
        // cfg 0 at K2=16: 8-bit strips, wider stage words
        assert_eq!(smem(0, 16), 3 * (8192 + 4096) + 2 * 8192);
        // cfg 7 at K2=12: 256-row tile, 4x2 warps, epilogue 64*512 B under the main ring
        assert_eq!(smem(7, 12), 3 * (256 * 32 * 2 + 2 * 8 * 48 * 4) + 2 * 8192);
        // every config's epilogue fits or is dominated by the main ring; all stay inside GB10's ~101 KiB opt-in
        for cfg in 0..PFD_CFGS.len() {
            for k2 in PFD_K2S {
                assert!(smem(cfg, k2) > 0 && smem(cfg, k2) < 80 * 1024);
            }
        }
    }

    #[test]
    fn pfdense_symbols_mangle_like_the_compiled_kernels() {
        assert_eq!(
            symbol(10, false, 0),
            "_ZN9dsv41_pfd10pfd_kernelILi10ELb0ENS_3CfgILi128ELi2ELi4ELi2ELi3EEEEEvNS_4ArgsE"
        );
        assert_eq!(
            symbol(12, true, 7),
            "_ZN9dsv41_pfd10pfd_kernelILi12ELb1ENS_3CfgILi256ELi4ELi2ELi2ELi3EEEEEvNS_4ArgsE"
        );
        assert_eq!(
            symbol(16, false, 6),
            "_ZN9dsv41_pfd10pfd_kernelILi16ELb0ENS_3CfgILi32ELi1ELi4ELi2ELi4EEEEEvNS_4ArgsE"
        );
    }

    #[test]
    fn pfdense_check_accepts_strips_shapes_and_rejects_bad_ones() {
        let k = 4096;
        let n = 1024;
        let k2 = 10;
        let words = word_count(k as usize, n as usize, k2);
        assert_eq!(words, (k as usize / 16) * (n as usize / 16) * 4 * k2 as usize);
        let ok = args(k, n, k2, 512, 8);
        assert_eq!(check(ok, k2, false, 5, words), Ok(()));
        assert_eq!(check(ok, k2, true, 0, words), Ok(()));
        // width and configuration
        assert_eq!(check(ok, 6, false, 5, words), Err(PfdenseError::Unsupported));
        assert_eq!(check(ok, k2, false, 8, words), Err(PfdenseError::Unsupported));
        assert_eq!(
            check(args(k, n, 16, 512, 8), 16, true, 0, word_count(k as usize, n as usize, 16)),
            Err(PfdenseError::Unsupported)
        );
        // rows, K, N, strides and words
        assert_eq!(check(args(k, n, k2, 0, 8), k2, false, 5, words), Err(PfdenseError::Shape));
        assert_eq!(
            check(args(4160, n, k2, 512, 8), k2, false, 5, word_count(4160, n as usize, k2)),
            Err(PfdenseError::Shape)
        );
        assert_eq!(
            check(args(k, 1153, k2, 512, 8), k2, false, 5, word_count(k as usize, 1153, k2)),
            Err(PfdenseError::Shape)
        );
        let mut odd = ok;
        odd.o_stride = 1023;
        assert_eq!(check(odd, k2, false, 5, words), Err(PfdenseError::Shape));
        let mut short = ok;
        short.stride_k = 8;
        assert_eq!(check(short, k2, false, 5, words), Err(PfdenseError::Shape));
        assert_eq!(check(ok, k2, false, 5, words - 1), Err(PfdenseError::Shape));
        let mut group = ok;
        group.group = 0;
        assert_eq!(check(group, k2, false, 5, words), Err(PfdenseError::Shape));
        group.group = 1025;
        assert_eq!(check(group, k2, false, 5, words), Err(PfdenseError::Shape));
        // the cfg's K step must divide K
        assert_eq!(
            check(args(128, n, k2, 512, 8), k2, false, 1, word_count(128, n as usize, k2)),
            Ok(())
        );
    }

    #[test]
    fn pfdense_heuristic_takes_the_widest_config_that_fills_a_wave() {
        assert_eq!(pfd_heuristic(4096, 4096, 10, 2048, 48), [5, 8]);
        assert_eq!(pfd_heuristic(4096, 1024, 10, 2048, 48), [5, 8]);
        assert_eq!(pfd_heuristic(4096, 1024, 10, 512, 48), [4, 8]);
        assert_eq!(pfd_heuristic(4096, 512, 10, 256, 48), [6, 8]);
        // other widths start from cfg 0
        assert_eq!(pfd_heuristic(4096, 4096, 8, 2048, 48), [0, 8]);
    }

    #[test]
    fn pfdense_fp8_scratch_bytes_round_the_rows_to_256() {
        assert_eq!(Fp8Scratch::bytes(128, 64), (8192, 512));
        assert_eq!(Fp8Scratch::bytes(1, 1), (256, 4));
        assert_eq!(Fp8Scratch::bytes(129, 64), ((129 * 64 + 255) & !255, 516));
    }
}
