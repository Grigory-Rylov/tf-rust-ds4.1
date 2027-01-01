//! The CUDA kernel fatbins of the DeepSeek-V4.1 engine, built by `build.rs` with nvcc and embedded as the Zig build
//! embeds them (`cuda/kernels.zig`'s `Blob`).
//!
//! Each image is a CUDA fatbin for the SASS targets `TF_KERNEL_SMS` names (default `121`, the GB10).

pub static TORCH_POINTWISE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/torch_pointwise.fatbin"));
pub static TORCH_MOVEMENT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/torch_movement.fatbin"));
pub static DSV41_OPS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dsv41_ops.fatbin"));
pub static DSV41_TORCH: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dsv41_torch.fatbin"));
pub static DSV41_RDMA: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dsv41_rdma.fatbin"));
pub static DSV41_EXPERTS_PAR: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dsv41_experts_par.fatbin"));
pub static PFDENSE_K8: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/pfdense_k8.fatbin"));
pub static PFDENSE_K10: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/pfdense_k10.fatbin"));
pub static PFDENSE_K12: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/pfdense_k12.fatbin"));
pub static PFDENSE_K16: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/pfdense_k16.fatbin"));
pub static X3GM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/x3gm.fatbin"));
pub static X3GM3: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/x3gm3.fatbin"));
pub static X3GM_PLAN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/x3gm_plan.fatbin"));
pub static PREFILL_GLUE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/prefill_glue.fatbin"));
pub static X3LD: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/x3ld.fatbin"));
pub static X3LD_EPI: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/x3ld_epi.fatbin"));
/// `sampling.cu`: the keyed sampler's kernels, the full-vocab Markov chain and the native DSpark chain.
pub static SAMPLING: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/sampling.fatbin"));
/// `glue.cu`: the window's glue, the DSpark candidates and the full-vocab Markov scoring kernels.
pub static GLUE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/glue.fatbin"));
/// `l2pf.cu`: `tfl2pf::segments_kernel<Bulk>` (`TF_DSV41_L2PF`), a table of (address, bytes) rows touched into L2.
pub static L2PF: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/l2pf.fatbin"));
/// `l2pace.cu`: `dsv41_l2pace::paced_kernel`, a site's table touched into L2 at a paced rate.
pub static L2PACE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/l2pace.fatbin"));
/// `router_gemv.cu`: the native MoE router (`dsv41_rg::gemv_kernel` / `narrow_kernel`: gate GEMV, bias, top-K
/// and the folded top-p prune), the served Zig's `dsv41_router_gemv` image.
pub static ROUTER_GEMV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/router_gemv.fatbin"));

/// The images the prompt engine's modules load, by the names `ops::Ops::load`, `exact::Exact::load` and the model use.
#[derive(Clone, Copy, Debug)]
pub struct KernelImages<'a> {
    pub torch_pointwise: &'a [u8],
    pub torch_movement: &'a [u8],
    pub dsv41_ops: &'a [u8],
    pub dsv41_torch: &'a [u8],
    pub pfdense_k8: &'a [u8],
    pub pfdense_k10: &'a [u8],
    pub pfdense_k12: &'a [u8],
    pub pfdense_k16: &'a [u8],
    pub x3gm: &'a [u8],
    pub x3gm3: &'a [u8],
    pub x3gm_plan: &'a [u8],
    pub prefill_glue: &'a [u8],
    pub x3ld: &'a [u8],
    pub x3ld_epi: &'a [u8],
    pub sampling: &'a [u8],
    pub glue: &'a [u8],
    pub l2pf: &'a [u8],
    pub l2pace: &'a [u8],
    pub router_gemv: &'a [u8],
}

impl<'a> KernelImages<'a> {
    /// The images this build embeds.
    pub const fn embedded() -> Self {
        Self {
            torch_pointwise: TORCH_POINTWISE,
            torch_movement: TORCH_MOVEMENT,
            dsv41_ops: DSV41_OPS,
            dsv41_torch: DSV41_TORCH,
            pfdense_k8: PFDENSE_K8,
            pfdense_k10: PFDENSE_K10,
            pfdense_k12: PFDENSE_K12,
            pfdense_k16: PFDENSE_K16,
            x3gm: X3GM,
            x3gm3: X3GM3,
            x3gm_plan: X3GM_PLAN,
            prefill_glue: PREFILL_GLUE,
            x3ld: X3LD,
            x3ld_epi: X3LD_EPI,
            sampling: SAMPLING,
            glue: GLUE,
            l2pf: L2PF,
            l2pace: L2PACE,
            router_gemv: ROUTER_GEMV,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_images_are_cuda_fatbins() {
        // CUDA fatbin magic 0xba55ed50, little endian, at the start of every image
        for (name, image) in [
            ("torch_pointwise", TORCH_POINTWISE),
            ("torch_movement", TORCH_MOVEMENT),
            ("dsv41_ops", DSV41_OPS),
            ("dsv41_torch", DSV41_TORCH),
            ("dsv41_rdma", DSV41_RDMA),
            ("dsv41_experts_par", DSV41_EXPERTS_PAR),
            ("pfdense_k8", PFDENSE_K8),
            ("pfdense_k10", PFDENSE_K10),
            ("pfdense_k12", PFDENSE_K12),
            ("pfdense_k16", PFDENSE_K16),
            ("x3gm", X3GM),
            ("x3gm3", X3GM3),
            ("x3gm_plan", X3GM_PLAN),
            ("prefill_glue", PREFILL_GLUE),
            ("x3ld", X3LD),
            ("x3ld_epi", X3LD_EPI),
            ("sampling", SAMPLING),
            ("glue", GLUE),
            ("l2pf", L2PF),
            ("l2pace", L2PACE),
            ("router_gemv", ROUTER_GEMV),
        ] {
            assert!(image.len() > 16, "{name} is empty");
            assert_eq!(&image[..4], &[0x50, 0xed, 0x55, 0xba], "{name} is not a CUDA fatbin");
        }
    }
}
