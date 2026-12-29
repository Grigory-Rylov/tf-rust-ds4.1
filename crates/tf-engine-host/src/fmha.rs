//! The vision tower's attention as the served lane runs it: F.scaled_dot_product_attention on fp32 q, k, v [1, 16, n, 64]
//! picks PyTorch's memory-efficient kernel, fmha_cutlassF_f32_aligned_64x64_rf_sm80 (cutlass AttentionKernel<float,
//! Sm80, aligned, 64, 64, 64, single value iteration, supports dropout>). Its sm_120 SASS is the one GB10 runs; we launch
//! that same cubin (extracted from the served image's libtorch_cuda.so, BSD-3, see THIRD_PARTY_NOTICES) with the
//! Params torch fills (kernel_forward.h; the recorded launch's 272 bytes, field for field), so the output is torch's.
//!
//! Ported from `families/dsv41/fmha.zig`.

use crate::cuda_abi::Dim3;
use crate::cuda_driver::{CudaError, Driver};
use crate::cuda_launch::{Args, Config, LaunchPlan};
use crate::cuda_runtime::{Module, Stream};

pub const KERNEL_NAME: &str = "_Z39fmha_cutlassF_f32_aligned_64x64_rf_sm80N22PyTorchMemEffAttention15AttentionKernelIfN7cutlass4arch4Sm80ELb1ELi64ELi64ELi64ELb1ELb1EE6ParamsE";
/// The cubin's file in the kit (TF_DS_KIT/vision/).
pub const CUBIN_FILE: &str = "torch_fmha_sm120.cubin";

/// AttentionKernel::Params, as the recording's launch lays it out (272 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    pub query: u64,
    pub key: u64,
    pub value: u64,
    pub attn_bias: u64,
    pub seqstart_q: u64,
    pub seqstart_k: u64,
    pub seqlen_k: u64,
    pub causal_diagonal_offset: u32,
    pub _pad0: u32,
    pub output: u64,
    pub output_accum: u64,
    pub logsumexp: u64,
    pub window_size: i32,
    pub scale: f32,
    pub head_dim: i32,
    pub head_dim_value: i32,
    pub num_queries: i32,
    pub num_keys: i32,
    pub num_keys_absolute: i32,
    pub custom_mask_type: u8,
    pub _pad1: [u8; 3],
    pub q_stride_m: i32,
    pub k_stride_m: i32,
    pub v_stride_m: i32,
    pub bias_stride_m: i32,
    pub o_stride_m: i32,
    pub q_stride_h: i32,
    pub k_stride_h: i32,
    pub v_stride_h: i32,
    pub bias_stride_h: i64,
    pub q_stride_b: i64,
    pub k_stride_b: i64,
    pub v_stride_b: i64,
    pub bias_stride_b: i64,
    pub num_batches: i32,
    pub num_heads: i32,
    pub use_dropout: u8,
    pub _pad2: [u8; 7],
    pub dropout_batch_head_rng_offset: u64,
    pub dropout_prob: f32,
    pub _pad3: u32,
    pub philox_seed: u64,
    pub philox_offset: u64,
    pub philox_offset_intragraph: u32,
    pub philox_captured: u8,
    pub _pad4: [u8; 3],
    pub _pad5: u64,
    pub extragraph_offset: u64,
    pub seed: u64,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            query: 0,
            key: 0,
            value: 0,
            attn_bias: 0,
            seqstart_q: 0,
            seqstart_k: 0,
            seqlen_k: 0,
            causal_diagonal_offset: 0,
            _pad0: 0,
            output: 0,
            output_accum: 0,
            logsumexp: 0,
            window_size: 0,
            scale: 0.0,
            head_dim: 0,
            head_dim_value: 0,
            num_queries: 0,
            num_keys: 0,
            num_keys_absolute: 0,
            custom_mask_type: 0,
            _pad1: [0; 3],
            q_stride_m: 0,
            k_stride_m: 0,
            v_stride_m: 0,
            bias_stride_m: 0,
            o_stride_m: 0,
            q_stride_h: 0,
            k_stride_h: 0,
            v_stride_h: 0,
            bias_stride_h: 0,
            q_stride_b: 0,
            k_stride_b: 0,
            v_stride_b: 0,
            bias_stride_b: 0,
            num_batches: 0,
            num_heads: 0,
            use_dropout: 0,
            _pad2: [0; 7],
            dropout_batch_head_rng_offset: 0,
            dropout_prob: 0.0,
            _pad3: 0,
            philox_seed: 0,
            philox_offset: 0,
            philox_offset_intragraph: 0,
            philox_captured: 0,
            _pad4: [0; 3],
            _pad5: 0,
            extragraph_offset: 0,
            seed: 0,
        }
    }
}

const _: () = {
    assert!(std::mem::size_of::<Params>() == 272);
    assert!(std::mem::offset_of!(Params, output) == 64);
    assert!(std::mem::offset_of!(Params, scale) == 92);
    assert!(std::mem::offset_of!(Params, q_stride_m) == 120);
    assert!(std::mem::offset_of!(Params, q_stride_b) == 160);
    assert!(std::mem::offset_of!(Params, num_batches) == 192);
    assert!(std::mem::offset_of!(Params, philox_seed) == 224);
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FmhaError {
    ZeroShape,
    Overflow,
    Cuda(CudaError),
}

impl std::fmt::Display for FmhaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FmhaError::ZeroShape => f.write_str("fmha: empty sequence or no heads"),
            FmhaError::Overflow => f.write_str("fmha: shape overflows the kernel's 32-bit fields"),
            FmhaError::Cuda(e) => write!(f, "fmha: CUDA error: {e:?}"),
        }
    }
}

impl std::error::Error for FmhaError {}

impl From<CudaError> for FmhaError {
    fn from(value: CudaError) -> Self {
        FmhaError::Cuda(value)
    }
}

/// The loaded attention cubin: torch's memory-efficient fp32 kernel, launched with `plan`'s geometry and params.
pub struct Fmha<'a> {
    module: Module<'a>,
}

impl<'a> Fmha<'a> {
    /// Loads the cubin and checks that the kernel symbol is present.
    pub fn load(d: &'a Driver, cubin: &[u8]) -> Result<Fmha<'a>, FmhaError> {
        let module = Module::load(d, cubin)?;
        module.function(KERNEL_NAME)?;
        Ok(Fmha { module })
    }

    /// Runs the non-causal attention of one image on `stream`.
    pub fn run(
        &self,
        stream: &Stream<'_>,
        q: u64,
        k: u64,
        v: u64,
        out: u64,
        n: usize,
        heads: usize,
    ) -> Result<(), FmhaError> {
        let mut plan = plan(q, k, v, out, n, heads)?;
        let f = self.module.function(KERNEL_NAME)?;
        f.launch(plan.config, stream, &mut plan.args)?;
        Ok(())
    }
}

/// Non-causal attention of one image: q, k, v fp32 [n, heads, 64] (row stride heads * 64), out fp32 [n, heads, 64];
/// scale 1 / sqrt(64), torch's launch grid (ceil(n / 64), heads, 1), 128 threads, 36,352 bytes of shared memory.
pub fn params(q: u64, k: u64, v: u64, out: u64, n: usize, heads: usize) -> Params {
    let hd = 64i32;
    let row = (heads * 64) as i32;
    Params {
        query: q,
        key: k,
        value: v,
        output: out,
        scale: 0.125,
        head_dim: hd,
        head_dim_value: hd,
        num_queries: n as i32,
        num_keys: n as i32,
        q_stride_m: row,
        k_stride_m: row,
        v_stride_m: row,
        o_stride_m: row,
        q_stride_h: hd,
        k_stride_h: hd,
        v_stride_h: hd,
        q_stride_b: row as i64,
        k_stride_b: row as i64,
        v_stride_b: row as i64,
        num_batches: 1,
        num_heads: heads as i32,
        ..Params::default()
    }
}

pub fn plan(
    q: u64,
    k: u64,
    v: u64,
    out: u64,
    n: usize,
    heads: usize,
) -> Result<LaunchPlan, FmhaError> {
    if n == 0 || heads == 0 {
        return Err(FmhaError::ZeroShape);
    }
    let row = heads.checked_mul(64).ok_or(FmhaError::Overflow)?;
    if row > i32::MAX as usize || n > i32::MAX as usize || heads > i32::MAX as usize {
        return Err(FmhaError::Overflow);
    }
    let gx = n.checked_add(63).ok_or(FmhaError::Overflow)? / 64;
    if gx > u32::MAX as usize {
        return Err(FmhaError::Overflow);
    }
    let mut args = Args::new();
    args.add(params(q, k, v, out, n, heads));
    Ok(LaunchPlan::new(
        KERNEL_NAME,
        Config {
            grid: Dim3 {
                x: gx as u32,
                y: heads as u32,
                z: 1,
            },
            block: Dim3 {
                x: 32,
                y: 4,
                z: 1,
            },
            shared: 36352,
            ..Config::default()
        },
        args,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn params_layout_matches_torch() {
        assert_eq!(std::mem::size_of::<Params>(), 272);
        assert_eq!(std::mem::offset_of!(Params, output), 64);
        assert_eq!(std::mem::offset_of!(Params, scale), 92);
        assert_eq!(std::mem::offset_of!(Params, q_stride_m), 120);
        assert_eq!(std::mem::offset_of!(Params, q_stride_b), 160);
        assert_eq!(std::mem::offset_of!(Params, num_batches), 192);
        assert_eq!(std::mem::offset_of!(Params, philox_seed), 224);
        assert_eq!(KERNEL_NAME, "_Z39fmha_cutlassF_f32_aligned_64x64_rf_sm80N22PyTorchMemEffAttention15AttentionKernelIfN7cutlass4arch4Sm80ELb1ELi64ELi64ELi64ELb1ELb1EE6ParamsE");
        assert_eq!(CUBIN_FILE, "torch_fmha_sm120.cubin");
    }

    #[test]
    fn params_fields_are_filled() {
        let p = params(0x11, 0x22, 0x33, 0x44, 17, 16);
        assert_eq!(p.query, 0x11);
        assert_eq!(p.key, 0x22);
        assert_eq!(p.value, 0x33);
        assert_eq!(p.output, 0x44);
        assert_eq!(p.scale, 0.125);
        assert_eq!(p.head_dim, 64);
        assert_eq!(p.head_dim_value, 64);
        assert_eq!(p.num_queries, 17);
        assert_eq!(p.num_keys, 17);
        for stride in [p.q_stride_m, p.k_stride_m, p.v_stride_m, p.o_stride_m] {
            assert_eq!(stride, 16 * 64);
        }
        for stride in [p.q_stride_h, p.k_stride_h, p.v_stride_h] {
            assert_eq!(stride, 64);
        }
        for stride in [p.q_stride_b, p.k_stride_b, p.v_stride_b] {
            assert_eq!(stride, 16 * 64);
        }
        assert_eq!(p.num_batches, 1);
        assert_eq!(p.num_heads, 16);
        let d = Params::default();
        assert_eq!(p.attn_bias, d.attn_bias);
        assert_eq!(p.logsumexp, d.logsumexp);
        assert_eq!(p.bias_stride_b, 0);
        assert_eq!(p.philox_seed, 0);
        assert_eq!(p.seed, 0);
    }

    #[test]
    fn plan_launches_torch_grid_and_passes_params() {
        let plan = plan(1, 2, 3, 4, 130, 16).unwrap();
        assert_eq!(plan.function, KERNEL_NAME);
        assert_eq!(plan.config.grid, Dim3 { x: 3, y: 16, z: 1 });
        assert_eq!(plan.config.block, Dim3 { x: 32, y: 4, z: 1 });
        assert_eq!(plan.config.shared, 36352);
        assert_eq!(plan.args.len(), 1);
        assert_eq!(plan.args.size(0), Some(std::mem::size_of::<Params>()));
        assert_eq!(plan.args.offset(0), Some(0));
        let mut args = plan.args.clone();
        let ptrs = args.pointers().unwrap();
        let got = unsafe { *(*ptrs as *const Params) };
        assert_eq!(got.query, 1);
        assert_eq!(got.output, 4);
        assert_eq!(got.num_queries, 130);
        assert_eq!(got.num_heads, 16);
        assert_eq!(got.scale, 0.125);
    }

    #[test]
    fn plan_rejects_zero_and_overflow() {
        assert!(matches!(plan(0, 0, 0, 0, 0, 16), Err(FmhaError::ZeroShape)));
        assert!(matches!(plan(0, 0, 0, 0, 8, 0), Err(FmhaError::ZeroShape)));
        assert!(matches!(
            plan(0, 0, 0, 0, 8, (i32::MAX as usize / 64) + 1),
            Err(FmhaError::Overflow)
        ));
        assert!(matches!(
            plan(0, 0, 0, 0, i32::MAX as usize + 1, 1),
            Err(FmhaError::Overflow)
        ));
    }
}
