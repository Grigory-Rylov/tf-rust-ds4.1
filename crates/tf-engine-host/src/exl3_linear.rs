//! EXL3 linears of 1 to 128 rows as the served build runs them (exl3/linear.py's Exl3Group,
//! linear_grouped.cu): one rot_many launch rotating every layer's input rows, one glinear launch for each
//! (bits, codebook, warps) set, from the served build's own cubin. Each output has its layer's own plan, K
//! ranges and reduction order.
//! Mirrors `exl3_linear.zig`.

use std::ffi::c_int;
use std::fmt;

use crate::cuda_abi::Dim3;
use crate::cuda_driver::{CudaError, Driver};
use crate::cuda_launch::{Args, Config};
use crate::cuda_runtime::{Module, Stream};
use crate::elf;
use crate::weights::Linear;

/// The layers one launch takes (linear_grouped.cu GMAX).
pub const GMAX: usize = 8;
/// mul1, the codebook of every tensor of our checkpoint (CODEBOOK_IDS).
pub const CODEBOOK_MUL1: u32 = 2;

/// The dtype of a layer's input or output rows.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F16 = 0,
    Bf16 = 1,
    F32 = 2,
}

impl DType {
    /// Bytes of one element: 4 for f32, 2 otherwise.
    pub fn bytes(self) -> usize {
        match self {
            DType::F32 => 4,
            DType::F16 | DType::Bf16 => 2,
        }
    }

    pub fn as_i32(self) -> i32 {
        self as i32
    }
}

/// (K splits, warps a program) of a K x N layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub sk: u32,
    pub wk: u32,
}

/// (K splits, warps a program) for a K x N layer (linear.py plan): the shape's alone, so a layer keeps one
/// reduction for every row count. Narrow layers take K splits to fill the SMs; wide ones 8 warps; the K tile
/// count bounds both.
pub fn plan(k: usize, n: usize) -> Plan {
    let blocks = 192;
    let min_tiles = 8;
    let kt = k / 16;
    let nb = n / 128;
    let mut sk: usize = 1;
    let mut wk: usize = if nb >= 64 { 8 } else { 4 };
    if nb < 64 {
        while nb * sk < blocks && sk < 64 {
            sk *= 2;
        }
    }
    while (wk > 4 || sk > 1) && (kt % (sk * wk) != 0 || kt / (sk * wk) < min_tiles) {
        if wk > 4 {
            wk = 4;
        } else if sk > 1 {
            sk /= 2;
        } else {
            break;
        }
    }
    Plan {
        sk: sk as u32,
        wk: wk as u32,
    }
}

/// The N a layer's plan is made for: its own, or the TP2 slice's a 2D column part keeps (`Linear::plan_n`).
pub fn plan_n(l: &Linear) -> usize {
    if l.plan_n != 0 {
        l.plan_n as usize
    } else {
        l.n as usize
    }
}

/// (words between k tiles, words between 128-column blocks) of a layer's words in the strips layout.
pub fn strides(l: &Linear) -> [i64; 2] {
    let tw: i64 = 4 * l.k2 as i64;
    [8 * tw, (l.k as i64 / 16) * 8 * tw]
}

/// linear_grouped.cu's GLayer, field for field (C layout). Zig's `T`, `Z`, `K`, `N` and `SK` are `t`, `z`, `k`,
/// `n` and `sk` here.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GLayer {
    pub xh: u64,
    pub t: u64,
    pub svh: u64,
    pub bias: u64,
    pub y: u64,
    pub z: u64,
    pub counters: u64,
    pub ldx: i64,
    pub ldy: i64,
    pub stride_k: i64,
    pub stride_nb: i64,
    pub y_dtype: c_int,
    pub k: c_int,
    pub n: c_int,
    pub sk: c_int,
    pub first: c_int,
    pub rsuh: u64,
    pub rxh: u64,
    pub ldr: i64,
    pub roff: c_int,
    pub rcos: u64,
    pub rsin: u64,
    pub rpos: u64,
    pub rhd: c_int,
    pub rrd: c_int,
}

/// linear_grouped.cu's GArgs, field for field (C layout).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GArgs {
    pub l: [GLayer; GMAX],
    pub n: c_int,
    pub m: c_int,
    pub discard: c_int,
}

/// linear_grouped.cu's RLayer, field for field (C layout).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RLayer {
    pub x: u64,
    pub suh: u64,
    pub xh: u64,
    pub ldx: i64,
    pub x_dtype: c_int,
    pub k: c_int,
    pub first: c_int,
}

/// linear_grouped.cu's RArgs, field for field (C layout).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RArgs {
    pub l: [RLayer; GMAX],
    pub n: c_int,
    pub m: c_int,
}

const _: () = {
    // the sizes the kernels were compiled with (pointers and long longs 8 bytes, ints 4, C padding)
    assert!(std::mem::size_of::<GLayer>() == 176);
    assert!(std::mem::size_of::<GArgs>() == 1424);
    assert!(std::mem::size_of::<RLayer>() == 48);
    assert!(std::mem::size_of::<RArgs>() == 392);
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Exl3LinearError {
    BadCubin,
    MissingKernel,
    TooManyLayers,
    Cuda(CudaError),
}

impl fmt::Display for Exl3LinearError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Exl3LinearError::BadCubin => write!(f, "not a cubin with symbols"),
            Exl3LinearError::MissingKernel => write!(f, "linear_grouped cubin lacks a required kernel"),
            Exl3LinearError::TooManyLayers => write!(f, "more than {GMAX} layers in one launch"),
            Exl3LinearError::Cuda(e) => write!(f, "CUDA error: {e:?}"),
        }
    }
}

impl std::error::Error for Exl3LinearError {}

impl From<CudaError> for Exl3LinearError {
    fn from(value: CudaError) -> Self {
        Exl3LinearError::Cuda(value)
    }
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|w| w == needle)
}

/// "ILi7ELi2ELi8EE..." -> {7, 2, 8}
pub fn template3(s: &[u8]) -> Option<[u32; 3]> {
    let mut out = [0u32; 3];
    let mut rest = s;
    for v in out.iter_mut() {
        let i = find(rest, b"Li")?;
        rest = &rest[i + 2..];
        let e = rest.iter().position(|&b| b == b'E')?;
        *v = std::str::from_utf8(&rest[..e]).ok()?.parse::<u32>().ok()?;
        rest = &rest[e + 1..];
    }
    Some(out)
}

/// The cubin's kernels: glinear_kernel<K2, codebook, warps> by name, and rot_many_kernel.
pub struct Kernels<'a> {
    pub module: Module<'a>,
    pub rot_many: String,
    pub glinear: [[[Option<String>; 2]; 3]; 17],
}

impl<'a> Kernels<'a> {
    /// The served build's linear_grouped cubin (cuobjdump of tensorfold_exl3_linear_v7's .so).
    pub fn load(d: &'a Driver, cubin: &[u8]) -> Result<Kernels<'a>, Exl3LinearError> {
        let module = Module::load(d, cubin)?;
        let mut rot_many: Option<String> = None;
        let mut glinear: [[[Option<String>; 2]; 3]; 17] =
            std::array::from_fn(|_| std::array::from_fn(|_| std::array::from_fn(|_| None)));
        let mut names = elf::Symbols::init(cubin).ok_or(Exl3LinearError::BadCubin)?;
        while let Some(name) = names.next() {
            if find(name, b"rot_many_kernel").is_some() {
                let s = std::str::from_utf8(name).map_err(|_| Exl3LinearError::BadCubin)?;
                module.function(s)?;
                rot_many = Some(s.to_string());
                continue;
            }
            let Some(at) = find(name, b"glinear_kernelILi") else {
                continue;
            };
            let Some(t) = template3(&name[at + "glinear_kernel".len()..]) else {
                continue;
            };
            if t[0] > 16 || t[1] > 2 || (t[2] != 4 && t[2] != 8) {
                continue;
            }
            let s = std::str::from_utf8(name).map_err(|_| Exl3LinearError::BadCubin)?;
            module.function(s)?;
            glinear[t[0] as usize][t[1] as usize][if t[2] == 8 { 1 } else { 0 }] = Some(s.to_string());
        }
        let rot_many = rot_many.ok_or(Exl3LinearError::MissingKernel)?;
        Ok(Kernels {
            module,
            rot_many,
            glinear,
        })
    }
}

/// Exl3Group.rotated's `rot` for a layer: its outputs also rotated into the next layer's input rows (rot_many's
/// bits of y): that layer's suh, its rotated rows (fp16, row stride ldr) and the output's column offset there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RotOut {
    pub suh: u64,
    pub xh: u64,
    pub ldr: i64,
    pub off: u32,
}

/// Exl3Group.rotated's `rope` for a layer: its bf16 outputs leave with rope_heads applied (cos / sin fp32
/// [*, rd / 2], positions int64 [M], heads of hd columns, RoPE on their last rd).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RopeOut {
    pub cos: u64,
    pub sin: u64,
    pub pos: u64,
    pub hd: u32,
    pub rd: u32,
}

/// One layer's call: its rotated input rows, its output rows and dtype, its split-K counters (int32
/// [8 N / 128], left zero by the kernel) and, for SK > 1, its partials' place in the launch's Z; the folds its
/// epilogue makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Call {
    pub layer: Linear,
    pub x: u64,
    pub ldx: i64,
    pub x_dtype: DType,
    pub xh: u64,
    pub y: u64,
    pub ldy: i64,
    pub y_dtype: DType,
    pub counters: u64,
    pub rot: Option<RotOut>,
    pub rope: Option<RopeOut>,
}

impl Call {
    fn layer_plan(&self) -> Plan {
        plan(self.layer.k as usize, plan_n(&self.layer))
    }
}

/// rot_many: every layer's input rows rotated into its xh rows [M, K] fp16, one launch.
pub fn rot_many_plan(
    calls: &[Call],
    m: usize,
    pdl: bool,
) -> Result<(Config, Args), Exl3LinearError> {
    if calls.len() > GMAX {
        return Err(Exl3LinearError::TooManyLayers);
    }
    let mut a = RArgs {
        n: calls.len() as c_int,
        m: m as c_int,
        ..RArgs::default()
    };
    let mut warps: usize = 0;
    for (i, c) in calls.iter().enumerate() {
        a.l[i] = RLayer {
            x: c.x,
            suh: c.layer.suh,
            xh: c.xh,
            ldx: c.ldx,
            x_dtype: c.x_dtype.as_i32(),
            k: c.layer.k as c_int,
            first: warps as c_int,
        };
        warps += m * (c.layer.k as usize / 128);
    }
    let mut args = Args::new();
    args.add(a);
    let cfg = Config {
        grid: Dim3 {
            x: ((warps + 3) / 4) as u32,
            y: 1,
            z: 1,
        },
        block: Dim3 { x: 128, y: 1, z: 1 },
        pdl,
        ..Config::default()
    };
    Ok((cfg, args))
}

/// rot_many launch on `stream`.
pub fn rot_many(
    k: &Kernels<'_>,
    stream: &Stream<'_>,
    calls: &[Call],
    m: usize,
    pdl: bool,
) -> Result<(), Exl3LinearError> {
    let (cfg, mut args) = rot_many_plan(calls, m, pdl)?;
    let f = k.module.function(&k.rot_many)?;
    f.launch(cfg, stream, &mut args)?;
    Ok(())
}

/// One glinear launch of a group: the (K2, warps) kernel it takes and its config and arguments.
pub struct GLinearPlan {
    pub k2: u32,
    pub wk: u32,
    pub cfg: Config,
    pub args: Args,
}

/// The glinear launches of a group (Exl3Group.rotated, with each call's folds): each (bits, codebook, warps) set
/// in first-seen order, its split layers' partials in z (fp32, SK * M * N floats each, in order).
pub fn glinear_plans(
    calls: &[Call],
    m: usize,
    z: u64,
    pdl: bool,
    discard: bool,
) -> Result<Vec<GLinearPlan>, Exl3LinearError> {
    if calls.len() > GMAX {
        return Err(Exl3LinearError::TooManyLayers);
    }
    let mut done = [false; GMAX];
    let mut plans = Vec::new();
    for (i, first) in calls.iter().enumerate() {
        if done[i] {
            continue;
        }
        let pf = first.layer_plan();
        let mut a = GArgs {
            m: m as c_int,
            ..GArgs::default()
        };
        let mut blocks: usize = 0;
        let mut zoff: u64 = 0;
        let mut any_z = false;
        for (j, c) in calls.iter().enumerate().skip(i) {
            let pj = c.layer_plan();
            if done[j] || c.layer.k2 != first.layer.k2 || pj.wk != pf.wk {
                continue;
            }
            done[j] = true;
            let s = strides(&c.layer);
            let n = a.n as usize;
            a.l[n] = GLayer {
                xh: c.xh,
                ldx: c.layer.k as i64,
                t: c.layer.words,
                stride_k: s[0],
                stride_nb: s[1],
                svh: c.layer.svh,
                y: c.y,
                y_dtype: c.y_dtype.as_i32(),
                ldy: c.ldy,
                k: c.layer.k as c_int,
                n: c.layer.n as c_int,
                sk: pj.sk as c_int,
                counters: c.counters,
                first: blocks as c_int,
                ..GLayer::default()
            };
            if let Some(r) = c.rot {
                a.l[n].rsuh = r.suh;
                a.l[n].rxh = r.xh;
                a.l[n].ldr = r.ldr;
                a.l[n].roff = r.off as c_int;
            }
            if let Some(r) = c.rope {
                a.l[n].rcos = r.cos;
                a.l[n].rsin = r.sin;
                a.l[n].rpos = r.pos;
                a.l[n].rhd = r.hd as c_int;
                a.l[n].rrd = r.rd as c_int;
            }
            if pj.sk > 1 {
                a.l[n].z = z + zoff * 4;
                zoff += pj.sk as u64 * m as u64 * c.layer.n as u64;
                any_z = true;
            }
            blocks += (c.layer.n as usize / 128) * pj.sk as usize;
            a.n += 1;
        }
        a.discard = (discard && any_z) as c_int;
        let mut args = Args::new();
        args.add(a);
        let smem = pf.wk * (m.min(8) as u32) * 128 * 4;
        let cfg = Config {
            grid: Dim3 {
                x: blocks as u32,
                y: 1,
                z: 1,
            },
            block: Dim3 {
                x: pf.wk * 32,
                y: 1,
                z: 1,
            },
            shared: smem,
            pdl,
            ..Config::default()
        };
        plans.push(GLinearPlan {
            k2: first.layer.k2,
            wk: pf.wk,
            cfg,
            args,
        });
    }
    Ok(plans)
}

/// The glinear launches of a group on `stream`.
pub fn glinear(
    k: &Kernels<'_>,
    stream: &Stream<'_>,
    calls: &[Call],
    m: usize,
    z: u64,
    pdl: bool,
    discard: bool,
) -> Result<(), Exl3LinearError> {
    for p in glinear_plans(calls, m, z, pdl, discard)? {
        let GLinearPlan {
            k2,
            wk,
            cfg,
            mut args,
        } = p;
        let name = k
            .glinear
            .get(k2 as usize)
            .and_then(|row| row.get(CODEBOOK_MUL1 as usize))
            .and_then(|row| row.get(if wk == 8 { 1 } else { 0 }))
            .and_then(|o| o.as_deref())
            .ok_or(Exl3LinearError::MissingKernel)?;
        let f = k.module.function(name)?;
        f.launch(cfg, stream, &mut args)?;
    }
    Ok(())
}

/// Floats of Z a group needs at m rows (every split layer's SK * M * N).
pub fn z_floats(layers: &[Linear], m: usize) -> usize {
    let mut n = 0usize;
    for l in layers {
        let p = plan(l.k as usize, plan_n(l));
        if p.sk > 1 {
            n += p.sk as usize * m * l.n as usize;
        }
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer(k: u32, n: u32, k2: u32) -> Linear {
        Linear {
            words: 0,
            suh: 0,
            svh: 0,
            k,
            n,
            k2,
            plan_n: 0,
        }
    }

    fn arg_value<T: Copy>(a: &mut Args, i: usize) -> T {
        let ptrs = a.pointers().unwrap();
        let arr = unsafe { std::slice::from_raw_parts(ptrs, a.len()) };
        unsafe { *(arr[i] as *const T) }
    }

    #[test]
    fn plans_as_linear_py_makes_them() {
        // narrow layers take K splits to fill the SMs; wide ones 8 warps; the K tile count bounds both
        assert_eq!(plan(1280, 32768).wk, 8);
        assert_eq!(plan(1280, 32768).sk, 1);
        let q = plan(5120, 1280);
        assert_eq!(q.wk, 4);
        assert!(q.sk > 1 && (5120 / 16) % (q.sk * q.wk) == 0);
        assert_eq!(
            template3(b"ILi7ELi2ELi8EEEvNS_5GArgsE"),
            Some([7, 2, 8])
        );
    }

    #[test]
    fn plans_and_strides_equal_every_recorded_glinear_layer_of_the_served_build() {
        // (K, N, SK, WK, K2, stride_k, stride_nb) of each distinct layer the recording's glinear calls passed
        const SEEN: [[u32; 7]; 18] = [
            [512, 128, 1, 4, 16, 512, 16384],
            [1280, 4096, 2, 4, 10, 320, 25600],
            [1280, 16384, 1, 8, 8, 256, 20480],
            [1280, 16384, 1, 8, 10, 320, 25600],
            [3072, 25600, 1, 8, 8, 256, 49152],
            [3072, 25600, 1, 8, 10, 320, 61440],
            [4096, 1024, 8, 4, 8, 256, 65536],
            [4096, 1024, 8, 4, 10, 320, 81920],
            [4096, 5120, 8, 4, 8, 256, 65536],
            [4096, 5120, 8, 4, 10, 320, 81920],
            [5120, 512, 8, 4, 8, 256, 81920],
            [5120, 512, 8, 4, 10, 320, 102400],
            [5120, 512, 8, 4, 12, 384, 122880],
            [5120, 1280, 8, 4, 8, 256, 81920],
            [5120, 1280, 8, 4, 10, 320, 102400],
            [5120, 1280, 8, 4, 12, 384, 122880],
            [5120, 64640, 1, 8, 12, 384, 122880],
            [15360, 5120, 8, 4, 8, 256, 245760],
        ];
        for r in SEEN {
            let p = plan(r[0] as usize, r[1] as usize);
            assert_eq!(r[2], p.sk);
            assert_eq!(r[3], p.wk);
            let s = strides(&layer(r[0], r[1], r[4]));
            assert_eq!(r[5] as i64, s[0]);
            assert_eq!(r[6] as i64, s[1]);
        }
    }

    #[test]
    fn a_2d_node_s_column_part_keeps_its_tp2_slice_s_plan() {
        // wq_b of a pair: 8,192 of the rank's 16,384 columns, planned as the 16,384 the TP2 rank launches
        let part = Linear {
            words: 0,
            suh: 0,
            svh: 0,
            k: 1024,
            n: 8192,
            k2: 2,
            plan_n: 16384,
        };
        assert_eq!(plan(part.k as usize, plan_n(&part)), plan(1024, 16384));
        let whole = layer(1024, 16384, 2);
        assert_eq!(plan(whole.k as usize, plan_n(&whole)), plan(1024, 16384));
    }

    #[test]
    fn template3_reads_three_integers_and_rejects_short_names() {
        assert_eq!(template3(b"ILi7ELi2ELi8EEEvNS_5GArgsE"), Some([7, 2, 8]));
        assert_eq!(template3(b"ILi16ELi0ELi4EEEv"), Some([16, 0, 4]));
        assert_eq!(template3(b"ILi7ELi2EE"), None);
        assert_eq!(template3(b"v"), None);
    }

    #[test]
    fn rot_many_plan_sums_warps_and_keeps_first_offsets() {
        let mut calls: Vec<Call> = [
            layer(5120, 1280, 8),
            layer(1280, 32768, 8),
            layer(4096, 1024, 8),
            layer(1280, 4096, 8),
        ]
        .iter()
        .enumerate()
        .map(|(i, l)| Call {
            layer: *l,
            x: 0x1000 + i as u64,
            ldx: 64,
            x_dtype: if i % 2 == 0 { DType::Bf16 } else { DType::F16 },
            xh: 0x2000 + i as u64,
            y: 0x3000 + i as u64,
            ldy: 128,
            y_dtype: DType::F16,
            counters: 0x4000 + i as u64,
            rot: None,
            rope: None,
        })
        .collect();
        calls[1].x_dtype = DType::F32;

        let (cfg, mut args) = rot_many_plan(&calls, 4, true).unwrap();
        assert_eq!(cfg.grid, Dim3 { x: 92, y: 1, z: 1 });
        assert_eq!(cfg.block, Dim3 { x: 128, y: 1, z: 1 });
        assert!(cfg.pdl);
        let a: RArgs = arg_value(&mut args, 0);
        assert_eq!(a.n, 4);
        assert_eq!(a.m, 4);
        assert_eq!(a.l[0].first, 0);
        assert_eq!(a.l[1].first, 160);
        assert_eq!(a.l[2].first, 200);
        assert_eq!(a.l[3].first, 328);
        assert_eq!(a.l[0].k, 5120);
        assert_eq!(a.l[1].k, 1280);
        assert_eq!(a.l[1].x_dtype, DType::F32 as i32);
        assert_eq!(a.l[0].x_dtype, DType::Bf16 as i32);
        assert_eq!(a.l[2].xh, 0x2002);
        assert_eq!(a.l[3].ldx, 64);
        assert_eq!(a.l[3].suh, 0);

        // nine layers overflow the fixed-size argument arrays
        let nine: Vec<Call> = std::iter::repeat(calls[0]).take(9).collect();
        assert_eq!(
            rot_many_plan(&nine, 4, false).err(),
            Some(Exl3LinearError::TooManyLayers)
        );
    }

    #[test]
    fn glinear_plans_group_by_k2_and_warps_in_first_seen_order() {
        let rot = RotOut {
            suh: 0xa1,
            xh: 0xa2,
            ldr: 64,
            off: 7,
        };
        let rope = RopeOut {
            cos: 0xb1,
            sin: 0xb2,
            pos: 0xb3,
            hd: 8,
            rd: 64,
        };
        let calls = vec![
            Call {
                layer: Linear {
                    words: 0x11,
                    suh: 0x12,
                    svh: 0x13,
                    k: 5120,
                    n: 1280,
                    k2: 8,
                    plan_n: 0,
                },
                x: 0x21,
                ldx: 64,
                x_dtype: DType::Bf16,
                xh: 0x22,
                y: 0x23,
                ldy: 128,
                y_dtype: DType::F16,
                counters: 0x24,
                rot: None,
                rope: None,
            },
            Call {
                layer: layer(1280, 32768, 8),
                x: 0x31,
                ldx: 64,
                x_dtype: DType::Bf16,
                xh: 0x32,
                y: 0x33,
                ldy: 128,
                y_dtype: DType::Bf16,
                counters: 0x34,
                rot: Some(rot),
                rope: None,
            },
            Call {
                layer: layer(4096, 1024, 8),
                x: 0x41,
                ldx: 64,
                x_dtype: DType::Bf16,
                xh: 0x42,
                y: 0x43,
                ldy: 128,
                y_dtype: DType::F16,
                counters: 0x44,
                rot: Some(rot),
                rope: Some(rope),
            },
            Call {
                layer: layer(1280, 4096, 8),
                x: 0x51,
                ldx: 64,
                x_dtype: DType::Bf16,
                xh: 0x52,
                y: 0x53,
                ldy: 128,
                y_dtype: DType::F16,
                counters: 0x54,
                rot: None,
                rope: None,
            },
        ];

        let mut plans = glinear_plans(&calls, 4, 0x10000, true, true).unwrap();
        assert_eq!(plans.len(), 2);
        assert_eq!((plans[0].k2, plans[0].wk), (8, 4));
        assert_eq!((plans[1].k2, plans[1].wk), (8, 8));

        // group 0: calls 0, 2, 3
        let p0 = &mut plans[0];
        assert_eq!(p0.cfg.grid, Dim3 { x: 208, y: 1, z: 1 });
        assert_eq!(p0.cfg.block, Dim3 { x: 128, y: 1, z: 1 });
        assert_eq!(p0.cfg.shared, 4 * 4 * 128 * 4);
        assert!(p0.cfg.pdl);
        let a: GArgs = arg_value(&mut p0.args, 0);
        assert_eq!(a.n, 3);
        assert_eq!(a.m, 4);
        assert_eq!(a.discard, 1);
        // call 0: K 5120, N 1280, SK 8
        assert_eq!(a.l[0].xh, 0x22);
        assert_eq!(a.l[0].t, 0x11);
        assert_eq!(a.l[0].ldx, 5120);
        assert_eq!(a.l[0].stride_k, 256);
        assert_eq!(a.l[0].stride_nb, 81920);
        assert_eq!(a.l[0].svh, 0x13);
        assert_eq!(a.l[0].y, 0x23);
        assert_eq!(a.l[0].y_dtype, DType::F16 as i32);
        assert_eq!(a.l[0].ldy, 128);
        assert_eq!((a.l[0].k, a.l[0].n, a.l[0].sk), (5120, 1280, 8));
        assert_eq!(a.l[0].counters, 0x24);
        assert_eq!(a.l[0].first, 0);
        assert_eq!(a.l[0].z, 0x10000);
        assert_eq!(a.l[0].rsuh, 0);
        // call 2: K 4096, N 1024, SK 8, first 80, Z after 8 * 4 * 1280 floats
        assert_eq!((a.l[1].k, a.l[1].n, a.l[1].sk), (4096, 1024, 8));
        assert_eq!(a.l[1].first, 80);
        assert_eq!(a.l[1].z, 0x10000 + 8 * 4 * 1280 * 4);
        assert_eq!(a.l[1].stride_k, 256);
        assert_eq!(a.l[1].stride_nb, 65536);
        assert_eq!(a.l[1].rsuh, 0xa1);
        assert_eq!(a.l[1].rxh, 0xa2);
        assert_eq!(a.l[1].ldr, 64);
        assert_eq!(a.l[1].roff, 7);
        assert_eq!(a.l[1].rcos, 0xb1);
        assert_eq!(a.l[1].rsin, 0xb2);
        assert_eq!(a.l[1].rpos, 0xb3);
        assert_eq!(a.l[1].rhd, 8);
        assert_eq!(a.l[1].rrd, 64);
        // call 3: K 1280, N 4096, SK 2, first 144, Z after 8 * 4 * 1024 more floats
        assert_eq!((a.l[2].k, a.l[2].n, a.l[2].sk), (1280, 4096, 2));
        assert_eq!(a.l[2].first, 144);
        assert_eq!(a.l[2].z, 0x10000 + (8 * 4 * 1280 + 8 * 4 * 1024) * 4);
        assert_eq!(a.l[2].stride_nb, 20480);
        assert_eq!(a.l[2].rsuh, 0);
        assert_eq!(a.l[2].rcos, 0);

        // group 1: call 1, no splits, so no Z and no discard even with discard set
        let p1 = &mut plans[1];
        assert_eq!(p1.cfg.grid, Dim3 { x: 256, y: 1, z: 1 });
        assert_eq!(p1.cfg.block, Dim3 { x: 256, y: 1, z: 1 });
        assert_eq!(p1.cfg.shared, 8 * 4 * 128 * 4);
        let b: GArgs = arg_value(&mut p1.args, 0);
        assert_eq!(b.n, 1);
        assert_eq!(b.discard, 0);
        assert_eq!((b.l[0].k, b.l[0].n, b.l[0].sk), (1280, 32768, 1));
        assert_eq!(b.l[0].first, 0);
        assert_eq!(b.l[0].z, 0);
        assert_eq!(b.l[0].y_dtype, DType::Bf16 as i32);
        assert_eq!(b.l[0].rsuh, 0xa1);
        assert_eq!(b.l[0].rcos, 0);
        assert_eq!(b.l[0].stride_nb, 20480);

        // discard off stays 0; m above 8 caps the shared memory at 8 warps of rows
        let mut plans = glinear_plans(&calls, 16, 0x10000, false, false).unwrap();
        let a: GArgs = arg_value(&mut plans[0].args, 0);
        assert_eq!(a.discard, 0);
        assert_eq!(a.l[0].z, 0x10000);
        assert_eq!(plans[0].cfg.shared, 4 * 8 * 128 * 4);
        assert_eq!(plans[1].cfg.shared, 8 * 8 * 128 * 4);
        assert!(!plans[0].cfg.pdl);

        let nine: Vec<Call> = std::iter::repeat(calls[0]).take(9).collect();
        assert_eq!(
            glinear_plans(&nine, 4, 0, false, false).err(),
            Some(Exl3LinearError::TooManyLayers)
        );
    }

    #[test]
    fn z_floats_sums_only_the_split_layers() {
        let layers = [
            layer(5120, 1280, 8),
            layer(1280, 32768, 8),
            layer(4096, 1024, 8),
            layer(1280, 4096, 8),
        ];
        assert_eq!(z_floats(&layers, 4), 8 * 4 * 1280 + 8 * 4 * 1024 + 2 * 4 * 4096);
        assert_eq!(z_floats(&layers, 1), 8 * 1280 + 8 * 1024 + 2 * 4096);
        assert_eq!(z_floats(&[], 64), 0);
    }
}
