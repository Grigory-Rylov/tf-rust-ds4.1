//! The prompt path's EXL3 linear (exl3/prefill.py matmul, more than 128 rows): the input rows rotated into fp16
//! (rot_in: fp16(((x * suh) H) / sqrt(128))), the weight's trellis decoded into fp16 W_q [K, N] (unpack), then the
//! Triton GEMM (tri_markov::matmul) with the 128 x 128 Hadamard and svh. rot_in and unpack are the served build's
//! (linear.cu's cubin of tensorfold_exl3_linear_v7).
//! Mirrors `exl3_prefill.zig`.

use std::fmt;

use crate::cuda_abi::Dim3;
use crate::cuda_driver::{CudaError, Driver};
use crate::cuda_launch::{Args, Config};
use crate::cuda_runtime::{Module, Stream};
use crate::elf;
use crate::exl3_linear::{self, DType};
use crate::tri::{TritonLaunch, Tri};
use crate::tri_markov::{self, MarkovError, OutType};
use crate::weights::Linear;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PrefillError {
    BadCubin,
    MissingKernel,
    Unaligned,
    Cuda(CudaError),
    Markov(MarkovError),
}

impl fmt::Display for PrefillError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PrefillError::BadCubin => write!(f, "not a cubin with symbols"),
            PrefillError::MissingKernel => write!(f, "linear cubin lacks a required kernel"),
            PrefillError::Unaligned => write!(f, "rot_in input or stride is not 16-byte aligned"),
            PrefillError::Cuda(e) => write!(f, "CUDA error: {e:?}"),
            PrefillError::Markov(e) => write!(f, "Markov GEMM error: {e}"),
        }
    }
}

impl std::error::Error for PrefillError {}

impl From<CudaError> for PrefillError {
    fn from(value: CudaError) -> Self {
        PrefillError::Cuda(value)
    }
}

impl From<MarkovError> for PrefillError {
    fn from(value: MarkovError) -> Self {
        PrefillError::Markov(value)
    }
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|w| w == needle)
}

/// "ILi7ELi2EEEv..." -> {7, 2}
pub fn template2(s: &[u8]) -> Option<[u32; 2]> {
    let mut out = [0u32; 2];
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

/// linear.cu's kernels: rot_in and unpack_kernel<K2, codebook> by name.
pub struct Kernels<'a> {
    pub module: Module<'a>,
    pub rot_in: String,
    pub unpack: [[Option<String>; 3]; 17],
}

impl<'a> Kernels<'a> {
    /// linear.cu's cubin (the one with unpack_kernel): kernels found by name, since the anonymous namespace's hash
    /// changes with every build.
    pub fn load(d: &'a Driver, cubin: &[u8]) -> Result<Kernels<'a>, PrefillError> {
        let module = Module::load(d, cubin)?;
        let mut rot_in: Option<String> = None;
        let mut unpack: [[Option<String>; 3]; 17] =
            std::array::from_fn(|_| std::array::from_fn(|_| None));
        let mut names = elf::Symbols::init(cubin).ok_or(PrefillError::BadCubin)?;
        while let Some(name) = names.next() {
            if find(name, b"rot_in_kernel").is_some() {
                let s = std::str::from_utf8(name).map_err(|_| PrefillError::BadCubin)?;
                module.function(s)?;
                rot_in = Some(s.to_string());
                continue;
            }
            let Some(at) = find(name, b"unpack_kernelILi") else {
                continue;
            };
            let Some(t) = template2(&name[at + "unpack_kernel".len()..]) else {
                continue;
            };
            if t[0] > 16 || t[1] > 2 {
                continue;
            }
            let s = std::str::from_utf8(name).map_err(|_| PrefillError::BadCubin)?;
            module.function(s)?;
            unpack[t[0] as usize][t[1] as usize] = Some(s.to_string());
        }
        let rot_in = rot_in.ok_or(PrefillError::MissingKernel)?;
        Ok(Kernels {
            module,
            rot_in,
            unpack,
        })
    }
}

/// rot_in: xh [M, K] fp16 (contiguous) from x's M rows (row stride ldx elements, rows 16-byte aligned), K a multiple
/// of 128: a warp a 128-column block, four blocks a program, a row a grid row.
#[allow(clippy::too_many_arguments)]
pub fn rot_in(
    k: &Kernels<'_>,
    stream: &Stream<'_>,
    x: u64,
    x_dtype: DType,
    ldx: usize,
    suh: u64,
    xh: u64,
    m: usize,
    kdim: usize,
) -> Result<(), PrefillError> {
    if kdim % 128 != 0 || x % 16 != 0 || (ldx * x_dtype.bytes()) % 16 != 0 {
        return Err(PrefillError::Unaligned);
    }
    let mut args = Args::new();
    args.add(x);
    args.add(x_dtype.as_i32());
    args.add(ldx as i64);
    args.add(suh);
    args.add(xh);
    args.add(kdim as i32);
    let cfg = Config {
        grid: Dim3 {
            x: ((kdim / 128 + 3) / 4) as u32,
            y: m as u32,
            z: 1,
        },
        block: Dim3 { x: 128, y: 1, z: 1 },
        ..Config::default()
    };
    let f = k.module.function(&k.rot_in)?;
    f.launch(cfg, stream, &mut args)?;
    Ok(())
}

/// unpack: W_q [K, N] fp16 from the layer's trellis words, a warp a 16 x 16 tile.
pub fn unpack(
    k: &Kernels<'_>,
    stream: &Stream<'_>,
    l: &Linear,
    w: u64,
) -> Result<(), PrefillError> {
    let name = k
        .unpack
        .get(l.k2 as usize)
        .and_then(|row| row.get(exl3_linear::CODEBOOK_MUL1 as usize))
        .and_then(|o| o.as_deref())
        .ok_or(PrefillError::MissingKernel)?;
    let s = exl3_linear::strides(l);
    let mut args = Args::new();
    args.add(l.words);
    args.add(w);
    args.add(l.n as i32);
    args.add(s[0]);
    args.add(s[1]);
    let cfg = Config {
        grid: Dim3 {
            x: l.n / 16,
            y: l.k / 16,
            z: 1,
        },
        block: Dim3 { x: 32, y: 1, z: 1 },
        ..Config::default()
    };
    let f = k.module.function(name)?;
    f.launch(cfg, stream, &mut args)?;
    Ok(())
}

/// prefill.Workspace: one rotated input xh (fp16, at least M * K) and one W_q (fp16, at least K * N), each the
/// largest call's, reused by every call on the stream, and the bf16 Hadamard (`hadamard()`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Workspace {
    pub xh: u64,
    pub w: u64,
    pub h: u64,
}

/// prefill.matmul without a bias (no DeepSeek-V4.1 linear has one): out [M, N] (row stride os elements) = x [M, K]
/// (row stride ldx) @ W, the prompt path's arithmetic.
///
/// rot_in and unpack launch on `stream`; the Triton GEMM is returned as a `TritonLaunch` plan for the caller to run
/// on the AOT set (the Zig build launches it on `t.stream`).
#[allow(clippy::too_many_arguments)]
pub fn matmul(
    k: &Kernels<'_>,
    t: &Tri,
    ws: Workspace,
    l: &Linear,
    x: u64,
    x_dtype: DType,
    ldx: usize,
    out: u64,
    out_type: OutType,
    os: usize,
    m: usize,
    stream: &Stream<'_>,
) -> Result<TritonLaunch, PrefillError> {
    rot_in(k, stream, x, x_dtype, ldx, l.suh, ws.xh, m, l.k as usize)?;
    unpack(k, stream, l, ws.w)?;
    Ok(tri_markov::matmul(
        t,
        ws.xh,
        ws.w,
        ws.h,
        l.svh,
        None,
        out,
        out_type,
        os,
        m,
        l.k as usize,
        l.n as usize,
    )?)
}

/// prefill.Workspace.hadamard: H [128, 128] bf16, 1 - 2 * parity(i & j) (the bits of +-1.0).
pub fn hadamard(out: &mut [u16; 128 * 128]) {
    for i in 0..128 {
        for j in 0..128 {
            out[i * 128 + j] = if (i & j).count_ones() & 1 == 1 {
                0xbf80
            } else {
                0x3f80
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_prompt_gemm_s_hadamard_is_pm1_symmetric_and_orthogonal() {
        let mut h = [0u16; 128 * 128];
        hadamard(&mut h);
        for j in 0..128 {
            assert_eq!(h[j], 0x3f80);
        }
        for i in 0..128 {
            for j in 0..128 {
                assert_eq!(h[i * 128 + j], h[j * 128 + i]);
                let mut dot: i32 = 0;
                for c in 0..128 {
                    let a = if h[i * 128 + c] == 0x3f80 { 1 } else { -1 };
                    let b = if h[j * 128 + c] == 0x3f80 { 1 } else { -1 };
                    dot += a * b;
                }
                assert_eq!(dot, if i == j { 128 } else { 0 });
            }
        }
    }

    #[test]
    fn unpack_kernels_by_template_arguments() {
        assert_eq!(
            template2(b"ILi7ELi2EEEvPKjP6__halfill"),
            Some([7, 2])
        );
        assert_eq!(
            template2(b"ILi16ELi2EEEvPKjP6__halfill"),
            Some([16, 2])
        );
        assert_eq!(template2(b"v"), None);
        assert_eq!(template2(b"ILi7E"), None);
    }

    #[test]
    fn dtype_bytes_are_four_for_f32_and_two_otherwise() {
        assert_eq!(DType::F16.bytes(), 2);
        assert_eq!(DType::Bf16.bytes(), 2);
        assert_eq!(DType::F32.bytes(), 4);
        assert_eq!(DType::F16.as_i32(), 0);
        assert_eq!(DType::Bf16.as_i32(), 1);
        assert_eq!(DType::F32.as_i32(), 2);
    }
}
