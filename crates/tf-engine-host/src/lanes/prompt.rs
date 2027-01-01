//! A prompt chunk's forward on one TP rank, mirroring `families/dsv41/prompt.zig` (`Model._forward_k` step by step
//! on the served build's kernels): the streams of the chunk's tokens (`embed_init`), then a layer at a time the
//! attention mixes (`hc_pre`, or `hc_pre_pf` with the previous layer's gathered MoE partials posted first), attention
//! (`attention_k`), the gather of its partials, the FFN mixes with that post fused in (`hc_pre_pf`), the MoE and its
//! gather, whose post goes into the next layer's mixes; before an Engram layer's mixes, its Engram (`engram_apply`).
//! Compressed layers (ratio 1, 2): a kv source's compressor and index keys into the caches (`kv_source_update`), the
//! indexer's top-k (the scored keys and the selection; from the candidate source on: fp32 scores and `topk_indices`),
//! and the sparse attention over the window (a later chunk's first keys from the ring) and the selected latents.
//! Decode-sized rows (1..128) take the grouped EXL3 linears. With replay (bounded replay prefill) the decoder's first
//! layer cuts the chunk to its rows at or past replay (`replay_cut`); DSpark taps (`tap`) and the head on the last row
//! (`head`) end it.
//!
//! TP2 only: the Zig engine branches on `e.two`, `e.ring` and `e.par` (the four-node 2D split, the RDMA ring and the
//! parity split). Those fields do not exist in this port; the non-2D branch is taken (NCCL all-gathers, the plain
//! `hc_post_rs` / `engram_gate` path), and `e.world` is TP2's world. Not yet: ring mode's verify windows, a pool that
//! leaves blocks out, a chunk starting inside a compressor group, and Engram sums over more than two ranks; those
//! are refused with `EngineError::UnalignedWindow`, `UnsupportedCompressionRatio` and `UnsupportedTopology`.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};

use tf_config::Config;

use crate::aot;
use crate::comm::Comm;
use crate::cublas::Blas;
use crate::cuda_driver::Driver;
use crate::cuda_memory::DeviceBuffer;
use crate::cuda_nccl::DataType;
use crate::cuda_runtime::Stream;
use crate::engram;
use crate::engram_aio::Aio;
use crate::engram_io::{self, Pool, Table, Tables};
use crate::engine::EngineError;
use crate::exact::{self, Exact};
use crate::exl3_experts::{self, DecodeScratch, Scratch};
use crate::exl3_linear::{self, DType};
use crate::exl3_prefill;
use crate::idx_split;
use crate::knob_types::PfDense;
use crate::l2pf;
use crate::ops::Ops;
use crate::pfdense;
use crate::router_gemv;
use crate::tri::{self, Tri, TritonLaunch};
use crate::tri_attn;
use crate::tri_basic;
use crate::tri_hc;
use crate::tri_index;
use crate::tri_markov::OutType;
use crate::tri_norm;
use crate::weights::{Experts, Layer, Linear, Weights};
use crate::dsv41_sampling;
use crate::x3gm;
use crate::x3ld;

/// The indexer's `[rows, n_comp]` keys a row block holds at most (model.py: `rb * n_comp <= 2^26 / 4` past 16 rows).
pub const KEY_ELEMS: usize = 1 << 24;
/// A row block's rows at most where the layers before the candidate source prune (`prunes`: `n_comp > 32,768`, so
/// `rb = 2^26 / (4 n_comp) < 512`).
pub const PRUNED_ROWS: usize = 512;
/// model.py's RING_EXTRA: window ring slots beyond the window (a verify window never clobbers a key it reads).
/// The rows of one fp32 cuBLAS call in a prompt pass (the gate logits, the indexer weights): the 2048-row passes the
/// served build makes. A longer pass splits these two calls at it, so its rows keep the served bits.
pub const GEMM_ROWS: usize = 2048;
/// The longest prompt pass the host-side row tables (vis, the compressor groups) hold.
pub const MAX_PASS_ROWS: usize = 8192;
pub const RING_EXTRA: usize = 16;
/// model.py's RAW: per-position compressor inputs kept (a ratio-2 group's earlier row for the next chunk).
pub const RAW_ROWS: usize = 64;

/// TF_DS_REPLAY_FLOOR=1 (model.zig sets it on every rank): a small chunk whose window reaches below the floor reads it
/// by the gather path (off: ring mode, as the served lane reads, the slot's previous request's keys below the floor).
pub static REPLAY_FLOOR: AtomicBool = AtomicBool::new(false);

/// TF_DS_WAVES (model.zig sets it): a pass's two waves each apply their part of the Engram rows read ahead for the pass.
pub static WAVES: AtomicBool = AtomicBool::new(false);

/// Device memory carved in 256-byte aligned pieces from blocks allocated as it grows, all freed together: the first
/// block init's size, then blocks of `BLOCK` bytes; a piece of `OWN` bytes or more takes a block of its own (the
/// pool's caches), so a pool of any size costs what its pieces take plus at most one block. `used`: the pieces'
/// bytes; `reserved`: the blocks'.
pub struct Arena<'a> {
    pub d: &'a Driver,
    pub blocks: Vec<DeviceBuffer<'a>>,
    pub cur: Option<usize>, // the block small pieces come from
    pub at: usize,          // its next free byte
    pub used: usize,
    pub reserved: usize,
}

impl<'a> Arena<'a> {
    pub const MAX_BLOCKS: usize = 1024;
    pub const BLOCK: usize = 256 << 20;
    pub const OWN: usize = 64 << 20;

    pub fn init(d: &'a Driver, bytes: usize) -> Result<Arena<'a>, EngineError> {
        let mut a = Arena {
            d,
            blocks: Vec::new(),
            cur: None,
            at: 0,
            used: 0,
            reserved: 0,
        };
        if bytes > 0 {
            a.cur = Some(a.grow(bytes)?);
            a.at = 0;
        }
        Ok(a)
    }

    pub fn grow(&mut self, bytes: usize) -> Result<usize, EngineError> {
        if self.blocks.len() == Self::MAX_BLOCKS {
            return Err(EngineError::ArenaFull);
        }
        let b = DeviceBuffer::alloc(self.d, bytes)?;
        self.blocks.push(b);
        self.reserved += bytes;
        Ok(self.blocks.len() - 1)
    }

    /// Frees every block (the buffers' Drop releases the device memory).
    pub fn deinit(&mut self) {
        self.blocks.clear();
        self.cur = None;
        self.at = 0;
    }

    /// Frees every block, consuming the arena.
    pub fn close(mut self) {
        self.blocks.clear();
        self.cur = None;
    }

    pub fn take(&mut self, bytes: usize) -> Result<u64, EngineError> {
        if bytes >= Self::OWN {
            let aligned = (bytes + 255) / 256 * 256;
            let i = self.grow(aligned)?;
            self.used += bytes;
            return Ok(self.blocks[i].ptr());
        }
        let mut at = (self.at + 255) / 256 * 256;
        let need_new = match self.cur {
            None => true,
            Some(ci) => at + bytes > self.blocks[ci].len(),
        };
        if need_new {
            self.cur = Some(self.grow(Self::BLOCK)?);
            at = 0;
        }
        self.at = at + bytes;
        self.used += bytes;
        Ok(self.blocks[self.cur.expect("arena has a current block")].ptr() + at as u64)
    }
}

/// A RoPE kind's tables on the device: cos, sin fp32 `[rows, rope_dim / 2]` (ops.RopeTables' rows).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rope {
    pub cos: u64,
    pub sin: u64,
}

/// What a chunk's steps run on: one rank's weights, kernels, stream and gather.
pub struct Engine<'a> {
    pub d: &'a Driver,
    pub s: &'a Stream<'a>,
    pub t: &'a Tri,
    pub aot: &'a aot::Set<'a>,
    pub blas: &'a Blas,
    pub comm: &'a Comm,
    pub pf: &'a exl3_prefill::Kernels<'a>,
    pub lin: &'a exl3_linear::Kernels<'a>,
    pub ex: &'a exl3_experts::Kernels<'a>,
    pub pfdense: &'a pfdense::Kernels<'a>,
    /// TF_DSV41_GM_V2 / _V3 / _GU2: the x3gm prompt MoE (v1 / v2 / v3, GU2's 128-member gate/up plan).
    pub gm: &'a x3gm::Kernels<'a>,
    pub gm_v2: x3gm::GmMode,
    pub gm_v3: bool,
    pub gm_gu2: bool,
    /// TF_DSV41_X3LD_EPI / _PD: the decode MoE's x3ld expert streamer with fused epilogues (served: on, pd 2).
    pub x3ld: &'a x3ld::Kernels<'a>,
    pub x3ld_epi: bool,
    pub x3ld_epi_pd: u32,
    /// sampling.cu's native kernels (`dsv41_sampling`): the DSpark chain and the full-vocab Markov-Gumbel chain.
    pub sampling: &'a dsv41_sampling::SamplingKernels<'a>,
    /// glue.cu's DSpark candidates and full-vocab Markov scoring (`dsv41_glue`).
    pub glue: &'a dsv41_sampling::GlueKernels<'a>,
    /// l2pf.cu / l2pace.cu: the table-based L2 prefetch kernels (`TF_DSV41_L2PF`) and their settings.
    pub l2pf: &'a l2pf::Kernels<'a>,
    pub l2pf_settings: l2pf::Settings,
    /// router_gemv.cu's native MoE router (`TF_DSV41_ROUTER`), None when it is off or its image failed to load, and
    /// the expert top-p prune (`TF_DSV41_EXPERT_TOPP`; None: off).
    pub router_gemv: Option<&'a router_gemv::Kernels<'a>>,
    pub router_mode: router_gemv::RouterMode,
    pub expert_topp: Option<f64>,
    /// TF_DSV41_ENGRAM_DEDUP (default on): the prompt Engram path reads/decodes unique n-gram rows and expands them.
    pub engram_dedup: bool,
    /// TF_DSV41_GATHER_BF16: the TP partial-sum exchange rounds each partial to bf16 before the all-gather and widens
    /// the gathered buffer back to fp32 (opt-in lossy; off: the bit-exact fp32 exchange).
    pub gather_bf16: bool,
    /// The device's SM count (`tfl2pf`'s grid cap).
    pub sms: u32,
    pub ops: &'a Ops<'a>,
    pub exact: &'a Exact<'a>,
    /// TF_DSV41_PF_DENSE=fused's choices; None: the unpack + Triton `_gemm` path.
    pub pfd: Option<&'a PfDense>,
    /// TF_DSV41_PF_DENSE_FP8: the fused dense GEMM's FP8 QMMA fast path.
    pub pfd_fp8: bool,
    pub c: &'a Config,
    pub w: &'a Weights<DeviceBuffer<'a>>,
    pub world: usize,
    pub plain: Rope,
    pub compressed: Rope,
    pub round_rows: usize,
    pub config: &'a tf_config::EngineConfig,
}

impl<'a> Engine<'a> {
    /// A decode-size all-gather of `count` fp32 a rank into `dst`, rank after rank (TP2: NCCL; the RDMA ring is not
    /// ported).
    pub fn gather_f32(&self, src: u64, dst: u64, count: usize) -> Result<(), EngineError> {
        self.comm
            .all_gather(src, dst, count, DataType::F32, self.s)?;
        Ok(())
    }

    /// An all-gather of `count` f64 words (the full-vocab chain's GumbelTop2 / nucleus records).
    pub fn gather_f64(&self, src: u64, dst: u64, count: usize) -> Result<(), EngineError> {
        self.comm
            .all_gather(src, dst, count, DataType::F64, self.s)?;
        Ok(())
    }

    pub fn heads(&self) -> usize {
        self.c.heads as usize / self.world
    }

    pub fn slots(&self) -> usize {
        self.c.topk as usize + 1
    }

    /// A sequence's window ring for one layer: bf16 `[window + RING_EXTRA, head_dim]`.
    pub fn ring_bytes(&self) -> usize {
        (self.c.window as usize + RING_EXTRA) * self.c.head_dim as usize * 2
    }

    /// Runs one planned Triton launch through the AOT set on this engine's stream.
    pub fn run_triton(&self, launch: &TritonLaunch) -> Result<(), EngineError> {
        self.aot.run(
            self.s,
            &launch.name,
            launch.grid,
            &launch.args,
            &launch.consts,
        )?;
        Ok(())
    }

    /// Runs planned launches in order.
    pub fn run_triton_all(&self, launches: &[TritonLaunch]) -> Result<(), EngineError> {
        for l in launches {
            self.run_triton(l)?;
        }
        Ok(())
    }
}

/// An image span of the prompt: positions `[at, at + len)`, its rows from row `row` of the image rows buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub at: usize,
    pub len: usize,
    pub row: usize,
}

/// The rows `[r0, r1)` of the chunk (relative to its start) a span covers, if any.
pub fn overlap(sp: Span, start: usize, n: usize) -> Option<[usize; 2]> {
    let lo = sp.at.max(start);
    let hi = (sp.at + sp.len).min(start + n);
    if lo < hi {
        Some([lo - start, hi - start])
    } else {
        None
    }
}

/// A layer's split-K counters (Exl3Linear.counters) by its trellis words.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counter {
    pub words: u64,
    pub ptr: u64,
}

/// A prompt chunk's buffers for up to `cap` rows (model.py `_forward_k`'s and its steps' `torch.empty`s).
pub struct Chunk {
    pub cap: usize,
    pub spans: Vec<Span>, // the prompt's image spans (absolute positions)
    pub img_rows: u64,    // bf16 [span tokens, D]: their rows
    pub pick_vl: u64,     // int32 [cap, slots]: the routing of span rows with the image bias, before it joins pick
    pub wts_vl: u64,      // fp32 [cap, slots]
    pub n: usize,
    pub start: usize,
    pub ids: u64,    // int64 [cap]
    pub pos: u64,    // int64 [n]: start .. start + n (pos0; a replay cut uploads pos[first:] there)
    pub pos0: u64,   // int64 [cap]: the chunk's positions (begin() writes them, a replay cut its rows')
    pub h: u64,      // bf16 [cap, hc, D]: the streams
    pub h_alt: u64,  // their second buffer (hc_pre_pf writes the posted streams there)
    pub x: u64,      // bf16 [cap, D]: a block's input rows
    pub part: u64,   // fp32 [cap * HC_BLOCKS * 32]
    pub pre: u64,    // fp32 [cap, hc]: the layer's input pre (the previous layer's FFN pre_out)
    pub pre_a: u64,  // fp32 [cap, hc]
    pub pre_f: u64,  // fp32 [cap, hc]
    pub post: u64,   // fp32 [cap, hc]
    pub comb: u64,   // fp32 [cap, hc, hc]
    // attention
    pub qa: u64,     // bf16 [cap, q_lora]
    pub y: u64,      // bf16 [cap, head_dim]
    pub qr: u64,     // bf16 [cap, q_lora]
    pub q: u64,      // bf16 [cap, heads, head_dim]
    pub wsrc: u64,   // bf16 [window - 1 + cap, head_dim]
    pub wlo: u64,    // int64 [1]
    pub o: u64,      // bf16 [cap, heads, head_dim]
    pub u: u64,      // bf16 [cap, groups * o_lora]
    pub pa: u64,     // fp32 [cap, D]: the attention partial
    pub ga: u64,     // fp32 [world, cap, D]: its gather
    pub pa_bf16: u64, // bf16 [cap, D]: the attention partial rounded (TF_DSV41_GATHER_BF16)
    pub ga_bf16: u64, // bf16 [world, cap, D]: its bf16 gather
    pub neg: u64,    // int64 [cap], -1: no ring slot (model.py _neg)
    pub ring_idx: u64, // int64 [ring]
    pub rslot: u64,  // int64 [RING_EXTRA]: ring mode's slots, pos % R
    pub pm_: u64,    // fp32 [16, heads, 8]: the split attention's partials (ring mode's rows)
    pub pl_: u64,
    pub po_: u64,    // fp32 [16, heads, 8, head_dim]
    pub invalid: u64, // uint32 [1]
    // compressed layers
    pub kvc: u64,    // fp32 [cap, head_dim]: the compressor's kv projection
    pub scc: u64,    // fp32 [cap, head_dim]: its gate scores
    pub lat: u64,    // bf16 [cap, head_dim]: the compressed latents
    pub lat2: u64,   // bf16 [cap, head_dim]: their RoPE'd copy (the cache's)
    pub ik: u64,     // bf16 [cap, index_head_dim]: the index keys
    pub groups: u64, // int64 [cap]: the new latents' groups
    pub gpos: u64,   // int64 [cap]: their positions (group * ratio)
    pub raw_idx: u64, // int64 [RAW]
    pub iq: u64,     // bf16 [cap, index_heads * index_head_dim]
    pub iq4: u64,    // bf16 [cap, index_heads * index_head_dim]: fp4_qd's bytes
    pub wl: u64,     // fp32 [cap, index_heads]
    pub iw: u64,     // bf16 [cap, index_heads]: the heads' weights
    pub vis: u64,    // int64 [cap]: compressed entries a row sees
    pub vis_blk: u64, // int64 [cap]: an indexer row block's vis when its view of vis is not 16-byte aligned
    pub keys: u64,   // int64 [rows of a block, n_comp]: at most KEY_ELEMS
    pub score: u64,  // fp32 [rows of a block, n_comp]: the candidate pool's layers' index scores
    pub tmax: u64,   // int64 [rows of a block, cdiv(n_comp, 64)]
    pub cidx: u64,   // int64 [cap, index_topk]: the selected latents
    pub max_comp: usize,
    // the candidate pool past candidate_blocks blocks (model.py _candidates, apply_candidates): the chunk's block mask
    // (u8 [cap, pool_ms]), a row block's block maxima (fp32) and their top blocks (int64 [rows, candidate_blocks]), a
    // row's every_vis (no mask); the layers before the candidate source's pruned selection (tpos, cand: up to
    // PRUNED_ROWS rows)
    pub pool: u64,
    pub pool_ms: usize,
    pub bmax: u64,
    pub pidx: u64,
    pub every: u64,
    pub pbufs: tri_index::PrunedBufs,
    // TF_DS_IDX_SPLIT (idx_split.rs): this node's k largest keys of its columns (int64 [cap, index_topk]) and its
    // columns' vis (int64 [cap]); the all-gather and the merge take keys (key_cap elements)
    pub split_top: u64,
    pub split_vis: u64,
    pub key_cap: usize,
    // MoE
    pub xf: u64,     // fp32 [cap, D]
    pub gate_f: u64, // fp32 [experts, D]
    pub logits: u64, // fp32 [cap, experts]
    pub pick: u64,   // int32 [cap, slots]
    pub wts: u64,    // fp32 [cap, slots]
    pub pm: u64,     // fp32 [cap, D]: the MoE partial
    pub gm: u64,     // fp32 [world, cap, D]: its gather (the pending post)
    pub pm_bf16: u64, // bf16 [cap, D]: the MoE partial rounded (TF_DSV41_GATHER_BF16)
    pub gm_bf16: u64, // bf16 [world, cap, D]: its bf16 gather
    pub ga_rs: usize, // ga's and gm's rank stride in elements as their last gather left them
    pub gm_rs: usize,
    pub y_neg: bool, // TF_DS_2D_YX: ga's and gm's rank-1 slot at cap * D holds -0.0 (written once)
    pub xs: Scratch,
    // x3gm's prompt MoE scratch: the routed picks and fp16-rounded weights [cap * slots], the ticket
    // [2 * x3gm::MAX_WIDTHS], the width mask [cap * slots] and the plan sets at bm 64 and bm 128 (order [cap * slots],
    // pe / poff / pcnt [plan_passes], npass [1]); the routed rows are the xs scratch's xg / xu / xd and z.
    pub gm_pk: u64,
    pub gm_w6: u64,
    pub gm_ticket: u64,
    pub gm_masked: u64,
    pub gm_order: u64,
    pub gm_pe: u64,
    pub gm_poff: u64,
    pub gm_pcnt: u64,
    pub gm_npass: u64,
    pub gm_order2: u64,
    pub gm_pe2: u64,
    pub gm_poff2: u64,
    pub gm_pcnt2: u64,
    pub gm_npass2: u64,
    // Model._moe_scratch's decode scratch: windows under 64 rows (a prompt's small chunk, every decode round), one for
    // every layer of the same slots and experts, its epoch carried from call to call
    pub xsd: DecodeScratch,
    pub gl: u64, // fp32 [16, D / 256, experts]: rowmm_gate's chunk sums (chunks of up to 16 rows)
    pub cidxp: u64, // int64 [cap, index_topk + 16]: the selection padded with -1 to whole 16-column tiles
    // Engram (zero when no layer has it)
    pub eb: u64,  // bf16 [cap, cols * engram_head_dim]: the rows read
    pub ek: u64,  // fp32 [cap, hc * D + D]: their projection, this rank's columns
    pub ekg: u64, // fp32 [world, cap, hc * D + D]: its gather
    pub kv: u64,  // bf16 [cap, hc * D + D]: the ranks' sum
    pub ws: exl3_prefill::Workspace,
    pub pfd_scratch: pfdense::Fp8Scratch, // the fused dense GEMM's FP8 rows and scales
    pub blas_ws: u64, // cuBLAS workspace
    // the grouped EXL3 linears of decode-sized rows (1..128): rotated rows, split-K partials, each layer's counters
    pub gxh: u64, // fp16 [128, the largest group's sum of K]
    pub gz: u64,  // fp32 [the largest group's split-K partials at 128 rows]
    pub counters: [Counter; 640],
    pub n_counters: usize,
    pub ktop: u64, // int64 [cap, index_topk]: torch's top-k values for _topk_finish
    // the DSpark taps and the head
    pub taps: u64,    // bf16 [taps, cap, D]: each tap layer's mean of the streams (Model.forward's taps)
    pub head_x: u64,  // bf16 [1, D]: collapse_norm of the last row
    pub head_l: u64,  // fp32 [1, this rank's vocabulary columns]: its logits
    pub head_g: u64,  // fp32 [world, 1, columns]: their gather (the prompt's logits, rank after rank)
    pub pending: bool, // gm holds a MoE gather whose post is not in h yet
}

impl Default for Chunk {
    fn default() -> Self {
        Chunk {
            cap: 0,
            spans: Vec::new(),
            img_rows: 0,
            pick_vl: 0,
            wts_vl: 0,
            n: 0,
            start: 0,
            ids: 0,
            pos: 0,
            pos0: 0,
            h: 0,
            h_alt: 0,
            x: 0,
            part: 0,
            pre: 0,
            pre_a: 0,
            pre_f: 0,
            post: 0,
            comb: 0,
            qa: 0,
            y: 0,
            qr: 0,
            q: 0,
            wsrc: 0,
            wlo: 0,
            o: 0,
            u: 0,
            pa: 0,
            ga: 0,
            pa_bf16: 0,
            ga_bf16: 0,
            neg: 0,
            ring_idx: 0,
            rslot: 0,
            pm_: 0,
            pl_: 0,
            po_: 0,
            invalid: 0,
            kvc: 0,
            scc: 0,
            lat: 0,
            lat2: 0,
            ik: 0,
            groups: 0,
            gpos: 0,
            raw_idx: 0,
            iq: 0,
            iq4: 0,
            wl: 0,
            iw: 0,
            vis: 0,
            vis_blk: 0,
            keys: 0,
            score: 0,
            tmax: 0,
            cidx: 0,
            max_comp: 0,
            pool: 0,
            pool_ms: 0,
            bmax: 0,
            pidx: 0,
            every: 0,
            pbufs: tri_index::PrunedBufs {
                tpos: 0,
                cand: 0,
                every: 0,
            },
            split_top: 0,
            split_vis: 0,
            key_cap: 0,
            xf: 0,
            gate_f: 0,
            logits: 0,
            pick: 0,
            wts: 0,
            pm: 0,
            gm: 0,
            pm_bf16: 0,
            gm_bf16: 0,
            ga_rs: 0,
            gm_rs: 0,
            y_neg: false,
            xs: Scratch::default(),
            gm_pk: 0,
            gm_w6: 0,
            gm_ticket: 0,
            gm_masked: 0,
            gm_order: 0,
            gm_pe: 0,
            gm_poff: 0,
            gm_pcnt: 0,
            gm_npass: 0,
            gm_order2: 0,
            gm_pe2: 0,
            gm_poff2: 0,
            gm_pcnt2: 0,
            gm_npass2: 0,
            xsd: DecodeScratch::default(),
            gl: 0,
            cidxp: 0,
            eb: 0,
            ek: 0,
            ekg: 0,
            kv: 0,
            ws: exl3_prefill::Workspace::default(),
            pfd_scratch: pfdense::Fp8Scratch::default(),
            blas_ws: 0,
            gxh: 0,
            gz: 0,
            counters: [Counter { words: 0, ptr: 0 }; 640],
            n_counters: 0,
            ktop: 0,
            taps: 0,
            head_x: 0,
            head_l: 0,
            head_g: 0,
            pending: false,
        }
    }
}

impl Chunk {
    /// Every buffer for `cap` rows from `a`, the compressed layers' for chunks ending by position `tokens`; the
    /// scratch the served build zeros (or fills with -1) is set the same.
    pub fn init<'e, 'a>(
        e: &Engine<'e>,
        a: &mut Arena<'a>,
        cap: usize,
        tokens: usize,
    ) -> Result<Chunk, EngineError> {
        let c = e.c;
        let d = c.hidden as usize;
        let hc = c.hc_mult as usize;
        let l0 = &e.w.layers[0];
        let hl = e.heads();
        let hd = c.head_dim as usize;
        let groups = l0.groups as usize;
        let o_lora = l0.wo_a[0].n as usize;
        let ex = l0.experts;
        let sl = e.slots();
        let mut ch = Chunk {
            cap,
            ..Chunk::default()
        };
        ch.ids = a.take(cap * 8)?;
        ch.pos0 = a.take(cap * 8)?;
        ch.pos = ch.pos0;
        ch.h = a.take(cap * hc * d * 2)?;
        ch.h_alt = a.take(cap * hc * d * 2)?;
        ch.x = a.take(cap * d * 2)?;
        ch.part = a.take(cap * tri_basic::HC_BLOCKS * 32 * 4)?;
        ch.pre = a.take(cap * hc * 4)?;
        ch.pre_a = a.take(cap * hc * 4)?;
        ch.pre_f = a.take(cap * hc * 4)?;
        ch.post = a.take(cap * hc * 4)?;
        ch.comb = a.take(cap * hc * hc * 4)?;
        ch.qa = a.take(cap * l0.wq_a.n as usize * 2)?;
        ch.y = a.take(cap * hd * 2)?;
        ch.qr = a.take(cap * l0.wq_a.n as usize * 2)?;
        ch.q = a.take(cap * hl * hd * 2)?;
        ch.wsrc = a.take((c.window as usize - 1 + cap) * hd * 2)?;
        ch.wlo = a.take(8)?;
        ch.o = a.take(cap * hl * hd * 2)?;
        ch.u = a.take(cap * groups * o_lora * 2)?;
        ch.pa = a.take(cap * d * 4)?;
        ch.ga = a.take(e.world * cap * d * 4)?;
        ch.pa_bf16 = a.take(cap * d * 2)?;
        ch.ga_bf16 = a.take(e.world * cap * d * 2)?;
        ch.neg = a.take(cap * 8)?;
        ch.ring_idx = a.take((c.window as usize + RING_EXTRA) * 8)?;
        ch.rslot = a.take(RING_EXTRA * 8)?;
        ch.pm_ = a.take(RING_EXTRA * hl * tri_attn::ATTN_SPLITS * 4)?;
        ch.pl_ = a.take(RING_EXTRA * hl * tri_attn::ATTN_SPLITS * 4)?;
        ch.po_ = a.take(RING_EXTRA * hl * tri_attn::ATTN_SPLITS * hd * 4)?;
        ch.invalid = a.take(4)?;
        ch.xf = a.take(cap * d * 4)?;
        ch.gate_f = a.take(c.experts as usize * d * 4)?;
        ch.logits = a.take(cap * c.experts as usize * 4)?;
        ch.pick = a.take(cap * sl * 4)?;
        ch.wts = a.take(cap * sl * 4)?;
        ch.pick_vl = a.take(cap * sl * 4)?;
        ch.wts_vl = a.take(cap * sl * 4)?;
        ch.pm = a.take(cap * d * 4)?;
        ch.gm = a.take(e.world * cap * d * 4)?;
        ch.pm_bf16 = a.take(cap * d * 2)?;
        ch.gm_bf16 = a.take(e.world * cap * d * 2)?;
        // compressed layers: the smallest ratio sets the most compressed entries a row can see
        let mut min_ratio: usize = 0;
        for lay in &e.w.layers {
            let r = lay.ratio as usize;
            if r != 0 && (min_ratio == 0 || r < min_ratio) {
                min_ratio = r;
            }
        }
        if min_ratio != 0 {
            let ih = c.index_heads as usize * c.index_dim as usize;
            ch.max_comp = tokens / min_ratio;
            ch.kvc = a.take(cap * hd * 4)?;
            ch.scc = a.take(cap * hd * 4)?;
            ch.lat = a.take(cap * hd * 2)?;
            ch.lat2 = a.take(cap * hd * 2)?;
            ch.ik = a.take(cap * c.index_dim as usize * 2)?;
            ch.groups = a.take(cap * 8)?;
            ch.gpos = a.take(cap * 8)?;
            ch.raw_idx = a.take(RAW_ROWS * 8)?;
            ch.iq = a.take(cap * ih * 2)?;
            ch.iq4 = a.take(cap * ih * 2)?;
            ch.wl = a.take(cap * c.index_heads as usize * 4)?;
            ch.iw = a.take(cap * c.index_heads as usize * 2)?;
            ch.vis = a.take(cap * 8)?;
            ch.vis_blk = a.take(cap * 8)?;
            // the indexer's row blocks keep rows * n_comp under 2^24 (model.py rb), so their keys under KEY_ELEMS
            let ke = (cap * ch.max_comp).min(KEY_ELEMS);
            ch.keys = a.take(ke * 8)?;
            ch.key_cap = ke;
            ch.score = a.take(ke * 4)?;
            ch.tmax = a.take((ke / tri_index::TILE + cap) * 8)?;
            ch.cidx = a.take(cap * c.index_topk as usize * 8)?;
            ch.ktop = a.take(cap * c.index_topk as usize * 8)?;
            ch.cidxp = a.take(cap * (c.index_topk as usize + 16) * 8)?;
            // the pool: only past candidate_blocks blocks, so a row block holds at most KEY_ELEMS / 2048 rows there
            let cb = c.candidate_block_size as usize;
            ch.pool_ms = (ch.max_comp + cb - 1) / cb;
            if ch.pool_ms > c.candidate_blocks as usize {
                ch.pool = a.take(cap * ch.pool_ms)?;
                ch.bmax = a.take((16 * ch.pool_ms).max(KEY_ELEMS / cb + cap) * 4)?;
                ch.pidx = a.take(cap * c.candidate_blocks as usize * 8)?;
            }
            ch.every = a.take(cap * 8)?;
            {
                let ev = vec![tri_index::EVERY_VIS; cap];
                upload(e, ch.every, &ev, cap * 8)?;
                e.s.synchronize()?; // the host copy is freed next
            }
            if tri_index::prunes(ch.max_comp, c.index_topk as usize) {
                ch.pbufs = tri_index::PrunedBufs {
                    tpos: a.take(PRUNED_ROWS * c.index_topk as usize * 8)?,
                    cand: a.take(PRUNED_ROWS * c.index_topk as usize * tri_index::TILE * 8)?,
                    every: ch.every,
                };
            }
            if let Some(split_from) = split_from(e.config) {
                if ch.max_comp >= split_from && e.comm.world() > 1 {
                    ch.split_top = a.take(cap * c.index_topk as usize * 8)?;
                    ch.split_vis = a.take(cap * 8)?;
                }
            }
        }
        for lay in &e.w.layers {
            let Some(ew) = lay.engram_wkv else {
                continue;
            };
            let en = ew.n as usize;
            ch.eb = a.take(cap * ew.k as usize * 2)?;
            ch.ek = a.take(cap * ew.n as usize * 4)?;
            ch.ekg = a.take(e.world * cap * en * 4)?;
            ch.kv = a.take(cap * en * 2)?;
            break;
        }
        let sz = Scratch::sizes(
            cap,
            sl,
            ex.dims as usize,
            ex.width as usize + ex.rest.map(|r| r.width as usize).unwrap_or(0),
            ex.count as usize,
        );
        let mut xs = Scratch {
            rows: cap,
            slots: sl,
            ..Scratch::default()
        };
        xs.xg = a.take(sz[0])?;
        xs.xu = a.take(sz[1])?;
        xs.xd = a.take(sz[2])?;
        xs.z = a.take(sz[3])?;
        xs.no_y = a.take(sz[4])?;
        xs.ids = a.take(sz[5])?;
        xs.count = a.take(sz[6])?;
        xs.counts = a.take(sz[7])?;
        xs.members = a.take(sz[8])?;
        xs.work_gu = a.take(sz[9])?;
        xs.work_d = a.take(sz[10])?;
        ch.xs = xs;
        // x3gm's prompt MoE scratch, sized for the chunk's rows and the largest expert count
        let gm_pairs = cap * sl;
        let gm_emax = e
            .w
            .layers
            .iter()
            .map(|l| l.experts.count as usize)
            .max()
            .unwrap_or(1);
        let gm_tmax = x3gm::plan_passes(gm_pairs, gm_emax, x3gm::BM);
        let gm_tmax2 = x3gm::plan_passes(gm_pairs, gm_emax, x3gm::BM2);
        ch.gm_pk = a.take(gm_pairs * 4)?;
        ch.gm_w6 = a.take(gm_pairs * 4)?;
        ch.gm_masked = a.take(gm_pairs * 4)?;
        ch.gm_ticket = a.take(2 * x3gm::MAX_WIDTHS * 4)?;
        ch.gm_order = a.take(gm_pairs * 4)?;
        ch.gm_pe = a.take(gm_tmax * 4)?;
        ch.gm_poff = a.take(gm_tmax * 4)?;
        ch.gm_pcnt = a.take(gm_tmax * 4)?;
        ch.gm_npass = a.take(4)?;
        ch.gm_order2 = a.take(gm_pairs * 4)?;
        ch.gm_pe2 = a.take(gm_tmax2 * 4)?;
        ch.gm_poff2 = a.take(gm_tmax2 * 4)?;
        ch.gm_pcnt2 = a.take(gm_tmax2 * 4)?;
        ch.gm_npass2 = a.take(4)?;
        ch.xsd = decode_scratch(e, a, &ex, sl)?;
        ch.gl = a.take(16 * (d / 256) * c.experts as usize * 4)?;
        // prefill.Workspace: the largest prompt GEMM's rotated input and W_q (fp16) over every layer, and the Hadamard
        let mut max_xk: usize = 0;
        let mut max_kn: usize = 0;
        for lay in &e.w.layers {
            let mut ls: [Option<Linear>; 16] = [None; 16];
            ls[0] = Some(lay.wq_a);
            ls[1] = Some(lay.wkv);
            ls[2] = Some(lay.wq_b);
            ls[3] = Some(lay.wo_b);
            for (g, wo) in lay.wo_a[..lay.groups as usize].iter().enumerate() {
                ls[4 + g] = Some(*wo);
            }
            ls[8] = lay.comp_wkv;
            ls[9] = lay.comp_wgate;
            ls[10] = lay.idx_wq_b;
            ls[11] = lay.idx_wk;
            ls[12] = lay.engram_wkv;
            for ol in ls.iter().flatten() {
                max_xk = max_xk.max(ol.k as usize);
                max_kn = max_kn.max(ol.k as usize * ol.n as usize);
            }
        }
        ch.ws = exl3_prefill::Workspace {
            xh: a.take(cap * max_xk * 2)?,
            w: a.take(max_kn * 2)?,
            h: a.take(128 * 128 * 2)?,
        };
        if e.pfd.is_some() && e.pfd_fp8 {
            let (x8, xsc) = pfdense::Fp8Scratch::bytes(cap, max_xk);
            ch.pfd_scratch = pfdense::Fp8Scratch {
                x8: a.take(x8)?,
                xsc: a.take(xsc)?,
            };
        }
        ch.blas_ws = a.take(Blas::workspace_bytes)?;
        // grouped linears: every layer's counters (int32 [8 N / 128], zeros, left zero by each launch), the largest
        // group's rotated rows and partials at 128 rows
        let mut max_gk: usize = 0;
        let mut max_gz: usize = 0;
        ch.n_counters = 0;
        for lay in &e.w.layers {
            layer_linears(e, &mut ch, a, lay, &mut max_gk, &mut max_gz)?;
        }
        {
            // the head: one row through its own group
            let l = e.w.head;
            add_linear(e, &mut ch, a, &l, &mut max_gk, &mut max_gz)?;
            ch.head_x = a.take(d * 2)?;
            ch.head_l = a.take(l.n as usize * 4)?;
            ch.head_g = a.take(e.world * l.n as usize * 4)?;
        }
        if let Some(ds) = &e.w.dspark {
            // the drafter (draft.rs): its stages' linears as a layer's, main_proj, and the stages' wkv as one group
            let mut kv_k: usize = 0;
            let mut kv: [Linear; 8] = [Linear::default(); 8];
            if ds.blocks.len() > kv.len() {
                return Err(EngineError::TooManyStages);
            }
            for (j, lay) in ds.blocks.iter().enumerate() {
                layer_linears(e, &mut ch, a, lay, &mut max_gk, &mut max_gz)?;
                kv[j] = lay.wkv;
                kv_k += lay.wkv.k as usize;
            }
            max_gk = max_gk.max(kv_k);
            max_gz = max_gz.max(exl3_linear::z_floats(&kv[..ds.blocks.len()], 128));
            add_linear(e, &mut ch, a, &ds.main_proj, &mut max_gk, &mut max_gz)?;
        }
        ch.taps = a.take(c.dspark_targets.len().max(1) * cap * d * 2)?;
        ch.gxh = a.take(128 * max_gk * 2)?;
        ch.gz = a.take(max_gz.max(1) * 4)?;
        // the scratch as experts.py makes it: zeros, the member lists -1
        for (p, n) in [
            (xs.xg, sz[0]),
            (xs.xu, sz[1]),
            (xs.xd, sz[2]),
            (xs.z, sz[3]),
            (xs.no_y, sz[4]),
            (xs.ids, sz[5]),
            (xs.count, sz[6]),
            (xs.counts, sz[7]),
        ] {
            fill(e, p, 0, n)?;
        }
        fill32(e, xs.members, 0xffff_ffff, sz[8] / 4)?;
        fill(e, ch.neg, 0xff, cap * 8)?;
        let mut had = [0u16; 128 * 128];
        exl3_prefill::hadamard(&mut had);
        upload(e, ch.ws.h, &had, had.len() * 2)?;
        Ok(ch)
    }
}

/// A layer's linears in the chunk's grouped-linear sizes (its attention input group, its wo_a group, each alone at 128
/// rows) and each one's split-K counters (Chunk::init).
fn layer_linears<'e, 'a>(
    e: &Engine<'e>,
    ch: &mut Chunk,
    a: &mut Arena<'a>,
    lay: &Layer,
    max_gk: &mut usize,
    max_gz: &mut usize,
) -> Result<(), EngineError> {
    let in_group = [lay.wq_a, lay.wkv];
    *max_gk = (*max_gk).max(lay.wq_a.k as usize + lay.wkv.k as usize);
    *max_gz = (*max_gz).max(exl3_linear::z_floats(&in_group, 128));
    let mut wo_k: usize = 0;
    for wo in &lay.wo_a[..lay.groups as usize] {
        wo_k += wo.k as usize;
    }
    *max_gk = (*max_gk).max(wo_k);
    *max_gz = (*max_gz).max(exl3_linear::z_floats(&lay.wo_a[..lay.groups as usize], 128));
    let mut ls: [Option<Linear>; 16] = [None; 16];
    ls[0] = Some(lay.wq_a);
    ls[1] = Some(lay.wkv);
    ls[2] = Some(lay.wq_b);
    ls[3] = Some(lay.wo_b);
    for (g, wo) in lay.wo_a[..lay.groups as usize].iter().enumerate() {
        ls[4 + g] = Some(*wo);
    }
    ls[8] = lay.comp_wkv;
    ls[9] = lay.comp_wgate;
    ls[10] = lay.idx_wq_b;
    ls[11] = lay.idx_wk;
    ls[12] = lay.engram_wkv;
    for ol in ls.iter().flatten() {
        add_linear(e, ch, a, ol, max_gk, max_gz)?;
    }
    Ok(())
}

/// One linear alone at 128 rows in the chunk's grouped-linear sizes, and its split-K counters (int32 [8 N / 128], zeros,
/// left zero by each launch).
fn add_linear<'e, 'a>(
    e: &Engine<'e>,
    ch: &mut Chunk,
    a: &mut Arena<'a>,
    l: &Linear,
    max_gk: &mut usize,
    max_gz: &mut usize,
) -> Result<(), EngineError> {
    *max_gk = (*max_gk).max(l.k as usize);
    *max_gz = (*max_gz).max(exl3_linear::z_floats(std::slice::from_ref(l), 128));
    if ch.n_counters == ch.counters.len() {
        return Err(EngineError::TooManyLinears);
    }
    let bytes = 8 * (l.n as usize / 128) * 4;
    let ptr = a.take(bytes)?;
    fill(e, ptr, 0, bytes)?;
    ch.counters[ch.n_counters] = Counter {
        words: l.words,
        ptr,
    };
    ch.n_counters += 1;
    Ok(())
}

/// Model._moe_scratch's decode scratch: experts.py `Scratch(rows=max(n, 64), prompt=False)`, zeros but its member
/// lists' -1 (made at the first window under 64 rows and never replaced).
pub fn decode_scratch<'e, 'a>(
    e: &Engine<'e>,
    a: &mut Arena<'a>,
    ex: &Experts,
    slots: usize,
) -> Result<DecodeScratch, EngineError> {
    let rows = exl3_experts::EXACT_ROWS;
    let sz = DecodeScratch::sizes(
        rows,
        slots,
        ex.dims as usize,
        ex.width as usize,
        ex.count as usize,
    )?;
    let mut sc = DecodeScratch {
        rows,
        slots,
        ..DecodeScratch::default()
    };
    sc.xg = take_zero(e, a, sz[0])?;
    sc.xu = take_zero(e, a, sz[1])?;
    sc.xd = take_zero(e, a, sz[2])?;
    sc.z = take_zero(e, a, sz[3])?;
    sc.y = take_zero(e, a, sz[4])?;
    sc.cnt_gu = take_zero(e, a, sz[5])?;
    sc.cnt_d = take_zero(e, a, sz[6])?;
    sc.epoch = take_zero(e, a, sz[7])?;
    sc.ready = take_zero(e, a, sz[8])?;
    sc.ready_cnt = take_zero(e, a, sz[9])?;
    sc.ids = take_zero(e, a, sz[10])?;
    sc.count = take_zero(e, a, sz[11])?;
    sc.members = a.take(sz[12])?;
    fill32(e, sc.members, 0xffff_ffff, sz[12] / 4)?;
    sc.epi_ticket = take_zero(e, a, sz[13])?;
    Ok(sc)
}

fn take_zero<'e, 'a>(
    e: &Engine<'e>,
    a: &mut Arena<'a>,
    bytes: usize,
) -> Result<u64, EngineError> {
    let p = a.take(bytes)?;
    fill(e, p, 0, bytes)?;
    Ok(p)
}

/// Host bytes to the device in the stream's order (the stream is non-blocking: the legacy stream's synchronous copies
/// would not wait for its kernels). Pageable host memory is staged before the call returns.
pub fn upload<T>(e: &Engine<'_>, dst: u64, src: &[T], bytes: usize) -> Result<(), EngineError> {
    if bytes == 0 {
        return Ok(());
    }
    e.d.check(
        unsafe {
            (e.d.api.cuMemcpyHtoDAsync_v2)(
                dst,
                src.as_ptr() as *const c_void,
                bytes,
                e.s.handle(),
            )
        },
        "cuMemcpyHtoDAsync",
    )?;
    Ok(())
}

/// cuMemsetD8 in the stream's order.
pub fn fill(e: &Engine<'_>, dst: u64, value: u8, bytes: usize) -> Result<(), EngineError> {
    if bytes == 0 {
        return Ok(());
    }
    e.d.check(
        unsafe { (e.d.api.cuMemsetD8Async)(dst, value, bytes, e.s.handle()) },
        "cuMemsetD8Async",
    )?;
    Ok(())
}

/// cuMemsetD32 in the stream's order.
pub fn fill32(e: &Engine<'_>, dst: u64, value: u32, words: usize) -> Result<(), EngineError> {
    if words == 0 {
        return Ok(());
    }
    e.d.check(
        unsafe { (e.d.api.cuMemsetD32Async)(dst, value, words, e.s.handle()) },
        "cuMemsetD32Async",
    )?;
    Ok(())
}

/// A layer's split-K counters (Exl3Linear.counters) by its trellis words.
pub fn counter_of(ch: &Chunk, l: &Linear) -> Result<u64, EngineError> {
    for c in &ch.counters[..ch.n_counters] {
        if c.words == l.words {
            return Ok(c.ptr);
        }
    }
    Err(EngineError::NoCounters)
}

/// Exl3Group(ls) on m (1..128) rows (linear.py): one rot_many launch rotating every layer's input rows xs[i] (bf16,
/// row stride ldxs[i]) into the group's buffer, then a glinear launch for each (bits, warps) set, outputs into outs[i]
/// (row stride ldos[i], dtype types[i]); programmatic dependent launches, split-K partials dropped from L2 (the served
/// TF_EXL3_PDL and TF_EXL3_L2_DISCARD).
#[allow(clippy::too_many_arguments)]
pub fn grouped(
    e: &Engine<'_>,
    ch: &Chunk,
    m: usize,
    ls: &[Linear],
    xs: &[u64],
    ldxs: &[usize],
    outs: &[u64],
    ldos: &[usize],
    types: &[DType],
) -> Result<(), EngineError> {
    if m == 0 || m > 128 || ls.len() > 8 {
        return Err(EngineError::NotADecodeWindow);
    }
    let mut calls = Vec::with_capacity(ls.len());
    let mut off: usize = 0;
    for (i, l) in ls.iter().enumerate() {
        calls.push(exl3_linear::Call {
            layer: *l,
            x: xs[i],
            ldx: ldxs[i] as i64,
            x_dtype: DType::Bf16,
            xh: ch.gxh + (off * 2) as u64,
            y: outs[i],
            ldy: ldos[i] as i64,
            y_dtype: types[i],
            counters: counter_of(ch, l)?,
            rot: None,
            rope: None,
        });
        off += m * l.k as usize;
    }
    exl3_linear::rot_many(e.lin, e.s, &calls, m, true)?;
    exl3_linear::glinear(e.lin, e.s, &calls, m, ch.gz, true, true)?;
    Ok(())
}

/// Exl3Group.rotated on m rows already rotated into each call's xh (a kernel that folds the rotation in wrote them):
/// the glinear launches alone, each call's counters and folds as given.
pub fn grouped_rotated(
    e: &Engine<'_>,
    ch: &Chunk,
    m: usize,
    calls: &mut [exl3_linear::Call],
) -> Result<(), EngineError> {
    if m == 0 || m > 128 || calls.len() > exl3_linear::GMAX {
        return Err(EngineError::NotADecodeWindow);
    }
    for c in calls.iter_mut() {
        c.counters = counter_of(ch, &c.layer)?;
    }
    exl3_linear::glinear(e.lin, e.s, calls, m, ch.gz, true, true)?;
    Ok(())
}

/// The pool's compressed-attention caches (model.py PoolCache: comp, index_k, comp_raw), by kv-source layer: the
/// compressed latents as packed FP4 (codes [rows, head_dim / 2], E8M0 scales [rows, head_dim / 16]), the index keys
/// (codes [rows, index_head_dim / 2], scales [rows, index_head_dim / 32], 127 when unwritten) over `cap` positions of
/// streams' extents (rows = cap / ratio + 2), and, at ratio 2, each slot's positional store of the compressor's raw kv
/// and scores (fp32 [RAW, head_dim] each, `slots` of them). One stream's caches (SeqCache) are a view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Caches {
    pub comp_codes: [u64; 64],
    pub comp_scales: [u64; 64],
    pub idx_codes: [u64; 64],
    pub idx_scales: [u64; 64],
    pub raw_kv: [u64; 64],
    pub raw_score: [u64; 64],
    pub cap: usize,   // positions
    pub slots: usize, // the positional stores' slots
}

impl Default for Caches {
    fn default() -> Self {
        Caches {
            comp_codes: [0; 64],
            comp_scales: [0; 64],
            idx_codes: [0; 64],
            idx_scales: [0; 64],
            raw_kv: [0; 64],
            raw_score: [0; 64],
            cap: 0,
            slots: 1,
        }
    }
}

impl Caches {
    pub fn init<'e, 'a>(
        e: &Engine<'e>,
        a: &mut Arena<'a>,
        cap: usize,
        slots: usize,
    ) -> Result<Caches, EngineError> {
        let c = e.c;
        let mut cs = Caches {
            cap,
            slots,
            ..Caches::default()
        };
        for (i, lay) in e.w.layers.iter().enumerate() {
            if lay.comp_wkv.is_none() {
                continue;
            }
            let r = lay.ratio as usize;
            let rows = cap / r + 2;
            cs.comp_codes[i] = a.take(rows * c.head_dim as usize / 2)?;
            cs.comp_scales[i] = a.take(rows * c.head_dim as usize / 16)?;
            if lay.idx_wk.is_some() {
                cs.idx_codes[i] = a.take(rows * c.index_dim as usize / 2)?;
                cs.idx_scales[i] = a.take(rows * c.index_dim as usize / 32)?;
            }
            if r > 1 {
                cs.raw_kv[i] = a.take(slots * RAW_ROWS * c.head_dim as usize * 4)?;
                cs.raw_score[i] = a.take(slots * RAW_ROWS * c.head_dim as usize * 4)?;
            }
        }
        cs.clear(e)?;
        Ok(cs)
    }

    /// A new pool's caches, as PoolCache makes them: zeros, the index keys' E8M0 scales 127 (1.0).
    pub fn clear(&self, e: &Engine<'_>) -> Result<(), EngineError> {
        let c = e.c;
        for (i, lay) in e.w.layers.iter().enumerate() {
            if lay.comp_wkv.is_none() {
                continue;
            }
            let r = lay.ratio as usize;
            let rows = self.cap / r + 2;
            fill(e, self.comp_codes[i], 0, rows * c.head_dim as usize / 2)?;
            fill(e, self.comp_scales[i], 0, rows * c.head_dim as usize / 16)?;
            if lay.idx_wk.is_some() {
                fill(e, self.idx_codes[i], 0, rows * c.index_dim as usize / 2)?;
                fill(e, self.idx_scales[i], 127, rows * c.index_dim as usize / 32)?;
            }
            if r > 1 {
                fill(
                    e,
                    self.raw_kv[i],
                    0,
                    self.slots * RAW_ROWS * c.head_dim as usize * 4,
                )?;
                fill(
                    e,
                    self.raw_score[i],
                    0,
                    self.slots * RAW_ROWS * c.head_dim as usize * 4,
                )?;
            }
        }
        Ok(())
    }

    /// The stream in pool slot `slot` with its extent from position `base` (MultiDecoder: pool_view): its compressed
    /// rows from base / ratio, its slot's positional stores (one slot's view: its prompt chunks read positions from 0).
    pub fn view(
        &self,
        e: &Engine<'_>,
        slot: usize,
        base: usize,
    ) -> Result<Caches, EngineError> {
        let c = e.c;
        if slot >= self.slots || base >= self.cap {
            return Err(EngineError::BadView);
        }
        let mut v = *self;
        v.slots = 1;
        v.cap = self.cap - base;
        for (i, lay) in e.w.layers.iter().enumerate() {
            if lay.comp_wkv.is_none() {
                continue;
            }
            let r = lay.ratio as usize;
            if base % r != 0 {
                return Err(EngineError::BadView);
            }
            let g = base / r;
            v.comp_codes[i] += (g * c.head_dim as usize / 2) as u64;
            v.comp_scales[i] += (g * c.head_dim as usize / 16) as u64;
            if lay.idx_wk.is_some() {
                v.idx_codes[i] += (g * c.index_dim as usize / 2) as u64;
                v.idx_scales[i] += (g * c.index_dim as usize / 32) as u64;
            }
            if r > 1 {
                v.raw_kv[i] += (slot * RAW_ROWS * c.head_dim as usize * 4) as u64;
                v.raw_score[i] += (slot * RAW_ROWS * c.head_dim as usize * 4) as u64;
            }
        }
        Ok(v)
    }
}

/// What one forward carries from layer to layer (model.py `_forward_k`'s `shared`): the latest kv-source layer, and the
/// latest indexer's selection (in the chunk's cidx, kk a row).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shared {
    pub kv_layer: Option<usize>,
    pub kk: Option<usize>,
    pub pool: bool,
}

/// The chunk's rows: token ids at positions start .., their streams h [n, hc, D] (every stream the token's embedding
/// row) and pre [n, hc] = (1, 0, 0, 0): embed_init, the bytes of forward()'s embedding rows expanded over the streams.
pub fn begin(
    e: &Engine<'_>,
    ch: &mut Chunk,
    ids: &[i64],
    start: usize,
    host_pos: &mut [i64],
) -> Result<(), EngineError> {
    let n = ids.len();
    if n > ch.cap || host_pos.len() < n {
        return Err(EngineError::ChunkTooLong);
    }
    ch.n = n;
    ch.start = start;
    ch.pending = false;
    for (i, p) in host_pos[..n].iter_mut().enumerate() {
        *p = (start + i) as i64;
    }
    upload(e, ch.ids, ids, n * 8)?;
    ch.pos = ch.pos0;
    upload(e, ch.pos, &host_pos[..n], n * 8)?;
    let l = tri_basic::embed_init(
        e.t,
        e.w.embed,
        ch.ids,
        ch.h,
        ch.pre,
        n,
        e.c.hidden as usize,
        e.c.hc_mult as usize,
    );
    e.run_triton(&l)?;
    Ok(())
}

/// merge_image_embeddings on the chunk: each span row's embedding (in every one of the hc streams) replaced by its
/// image row (the delimiters' learned rows and the aligner's), before the first layer.
pub fn embed_spans(e: &Engine<'_>, ch: &Chunk) -> Result<(), EngineError> {
    let c = e.c;
    let row = c.hidden as usize * 2;
    let hc = c.hc_mult as usize;
    for sp in &ch.spans {
        let Some(o) = overlap(*sp, ch.start, ch.n) else {
            continue;
        };
        let src = ch.img_rows + ((sp.row + (ch.start + o[0] - sp.at)) * row) as u64;
        for s in 0..hc {
            let dst = ch.h + ((o[0] * hc + s) * row) as u64;
            e.ops
                .copy_rows(e.s, src, row, dst, hc * row, row, o[1] - o[0])?;
        }
    }
    Ok(())
}

/// The streams' second buffer becomes the streams (hc_pre_pf wrote the posted ones there) and the old one the spare.
fn swap_streams(ch: &mut Chunk, src: u64) {
    debug_assert_eq!(src, ch.h_alt);
    ch.h_alt = ch.h;
    ch.h = src;
}

/// Layer `li`'s attention mixes: x = RMSNorm of the streams mixed by pre, pre_a / post / comb from their own mixes;
/// with a pending MoE gather, hc_pre_pf posts it into the streams first.
pub fn attn_mixes(e: &Engine<'_>, ch: &mut Chunk, li: usize) -> Result<(), EngineError> {
    let lay = &e.w.layers[li];
    let c = e.c;
    if ch.pending {
        let plan = tri_hc::hc_pre_pf(
            e.t,
            ch.h,
            lay.hc_attn[0],
            lay.hc_attn[1],
            lay.hc_attn[2],
            ch.pre,
            lay.attn_norm,
            c.eps,
            c.hc_eps,
            c.hc_sinkhorn_iters as usize,
            ch.x,
            ch.pre_a,
            ch.post,
            ch.comb,
            ch.part,
            Some(tri_hc::Posted {
                gathered: ch.gm,
                world: e.world,
                h_out: ch.h_alt,
                rs: ch.gm_rs,
            }),
            ch.n,
            c.hidden as usize,
        )?;
        e.run_triton_all(&plan.launches)?;
        swap_streams(ch, plan.src);
        ch.pending = false;
    } else {
        let launches = tri_basic::hc_pre(
            e.t,
            ch.h,
            lay.hc_attn[0],
            lay.hc_attn[1],
            lay.hc_attn[2],
            ch.pre,
            lay.attn_norm,
            c.eps,
            c.hc_eps,
            c.hc_sinkhorn_iters as usize,
            ch.x,
            ch.pre_a,
            ch.post,
            ch.comb,
            ch.part,
            ch.n,
            c.hidden as usize,
        );
        e.run_triton_all(&launches)?;
    }
    Ok(())
}

/// mm(layer, x, out_dtype) of m rows: the prompt GEMM beyond 128 rows, the layer's own group (GROUPED) up to 128.
#[allow(clippy::too_many_arguments)]
fn mm_rows(
    e: &Engine<'_>,
    ch: &Chunk,
    m: usize,
    l: &Linear,
    x: u64,
    ldx: usize,
    out: u64,
    out_type: OutType,
    os: usize,
) -> Result<(), EngineError> {
    if m > 128 {
        if let Some(p) = e.pfd {
            if PfDense::eligible(l.k as i64, l.n as i64, l.k2, false) {
                return mm_pfd(e, ch, m, l, p, x, ldx, out, out_type, os);
            }
        }
        let launch = exl3_prefill::matmul(
            e.pf,
            e.t,
            ch.ws,
            l,
            x,
            DType::Bf16,
            ldx,
            out,
            out_type,
            os,
            m,
            e.s,
        )?;
        return e.run_triton(&launch);
    }
    let dt = match out_type {
        OutType::Bf16 => DType::Bf16,
        OutType::Fp32 => DType::F32,
    };
    grouped(
        e,
        ch,
        m,
        std::slice::from_ref(l),
        &[x],
        &[ldx],
        &[out],
        &[os],
        &[dt],
    )
}

/// TF_DSV41_PF_DENSE=fused: rot_in into the workspace (or the FP8 path's fused rot and quant), then one pfdense GEMM
/// over the whole layer, its trellis decoded in the kernel.
#[allow(clippy::too_many_arguments)]
fn mm_pfd(
    e: &Engine<'_>,
    ch: &Chunk,
    m: usize,
    l: &Linear,
    p: &PfDense,
    x: u64,
    ldx: usize,
    out: u64,
    out_type: OutType,
    os: usize,
) -> Result<(), EngineError> {
    let (k, n, k2) = (l.k as usize, l.n as usize, l.k2);
    let s = exl3_linear::strides(l);
    let c = p.pick(k, n, k2, m);
    let args = pfdense::Args {
        xh: ch.ws.xh,
        t: l.words,
        stride_k: s[0],
        stride_nb: s[1],
        svh: l.svh,
        bias: 0,
        out,
        o_stride: os as i64,
        m: m as i32,
        k: l.k as i32,
        n: l.n as i32,
        group: c[1] as i32,
        out_type: pfdense::OutType::from(out_type) as i32,
    };
    let scratch = e.pfd_fp8.then_some(ch.pfd_scratch);
    let words = pfdense::word_count(k, n, k2);
    // the fused rot + quant kernel reads the input rows at stride K: only a contiguous input takes it (wo_a's group
    // slice of o is a view with the full head width as its row stride)
    let fuse_rot_fp8 =
        (k2 == 10 || k2 == 12) && m >= 128 && k % 128 == 0 && k <= 16384 && n % 128 == 0 && ldx == k;
    if !fuse_rot_fp8 {
        exl3_prefill::rot_in(e.pf, e.s, x, DType::Bf16, ldx, l.suh, ch.ws.xh, m, k)?;
    }
    if fuse_rot_fp8
        && pfdense::gemm_rot_fp8(
            e.pfdense,
            e.s,
            args,
            x,
            DType::Bf16,
            l.suh,
            k2,
            false,
            c[0] as usize,
            words,
            scratch,
        )?
    {
        return Ok(());
    }
    if fuse_rot_fp8 {
        exl3_prefill::rot_in(e.pf, e.s, x, DType::Bf16, ldx, l.suh, ch.ws.xh, m, k)?;
    }
    pfdense::gemm(e.pfdense, e.s, args, k2, false, c[0] as usize, words, scratch)?;
    Ok(())
}

/// mm of the chunk's rows.
pub fn mm(
    e: &Engine<'_>,
    ch: &Chunk,
    l: &Linear,
    x: u64,
    ldx: usize,
    out: u64,
    out_type: OutType,
    os: usize,
) -> Result<(), EngineError> {
    mm_rows(e, ch, ch.n, l, x, ldx, out, out_type, os)
}

/// split_from from the config's TF_DS_IDX_SPLIT: 1 from idx_split.default_min columns, a larger number from that
/// many; unset or 0: as served.
pub fn split_from(config: &tf_config::EngineConfig) -> Option<usize> {
    config.idx_split.map(|x| {
        if x == 1 {
            idx_split::DEFAULT_MIN
        } else {
            x as usize
        }
    })
}

/// Announces a configured TF_DS_IDX_SPLIT (the Zig `splitEnv`).
pub fn split_env(config: &tf_config::EngineConfig) {
    if let Some(split_from) = split_from(config) {
        eprintln!(
            "the keyed indexer layers' rows of {split_from} columns or more split over the nodes (TF_DS_IDX_SPLIT)"
        );
    }
}

/// attention_k: the partial pa [n, D] fp32 of this rank's heads; the chunk's keys go into the layer's window ring
/// (bf16 [window + RING_EXTRA, head_dim]). A compressed layer also attends to its kv source's latents the indexer picks
/// (a kv source first compresses the chunk into them). `floor`: no window key before this position.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    e: &Engine<'_>,
    ch: &mut Chunk,
    cs: &Caches,
    sh: &mut Shared,
    li: usize,
    ring: u64,
    floor: usize,
    kv_done: bool,
) -> Result<(), EngineError> {
    let lay = &e.w.layers[li];
    let c = e.c;
    let n = ch.n;
    let start = ch.start;
    let hd = c.head_dim as usize;
    let rd = c.rope_dim as usize;
    let hl = e.heads();
    // _cs: the layer's RoPE kind (compressed layers rotate by the compressed table) for every rotation it makes
    let rope = if lay.ratio != 0 {
        e.compressed
    } else {
        e.plain
    };
    let ring_rows = c.window as usize + RING_EXTRA;
    // ring mode (a chunk of RING_EXTRA rows or fewer): the rows' keys into the ring first, the attention reads the ring.
    // With replay_floor, not when the window reaches below `floor` (the replay's cut: below it the ring holds the slot's
    // previous request's keys): such a chunk reads by the gather path from the floor, as one large chunk's rows would
    let below = floor > start.saturating_sub(c.window as usize - 1);
    let ring_mode = n <= RING_EXTRA && !(REPLAY_FLOOR.load(Ordering::Relaxed) && below);
    let one_split = !ring_mode && n <= tri::decode_rows();
    // attn_in: wq_a and wkv of x, one prompt GEMM each, or one group up to 128 rows
    if n > 128 {
        mm(
            e,
            ch,
            &lay.wq_a,
            ch.x,
            c.hidden as usize,
            ch.qa,
            OutType::Bf16,
            lay.wq_a.n as usize,
        )?;
        mm(e, ch, &lay.wkv, ch.x, c.hidden as usize, ch.y, OutType::Bf16, hd)?;
    } else {
        grouped(
            e,
            ch,
            n,
            &[lay.wq_a, lay.wkv],
            &[ch.x, ch.x],
            &[c.hidden as usize, c.hidden as usize],
            &[ch.qa, ch.y],
            &[lay.wq_a.n as usize, hd],
            &[DType::Bf16, DType::Bf16],
        )?;
    }
    let l = tri_basic::rmsnorm(
        e.t,
        ch.qa,
        lay.wq_a.n as usize,
        lay.q_norm,
        ch.qr,
        lay.wq_a.n as usize,
        c.eps,
        n,
        lay.wq_a.n as usize,
    );
    e.run_triton(&l)?;
    mm(
        e,
        ch,
        &lay.wq_b,
        ch.qr,
        lay.wq_a.n as usize,
        ch.q,
        OutType::Bf16,
        hl * hd,
    )?;
    let l = tri_norm::rope_heads(
        e.t,
        ch.q,
        rope.cos,
        rope.sin,
        ch.pos,
        rd,
        false,
        n,
        hl,
        hd,
    );
    e.run_triton(&l)?;
    // the window keys: the ring's last window - 1 positions before start, then this chunk's rows
    let lo = floor.max(start.saturating_sub(c.window as usize - 1));
    let wsrc_rows = if ring_mode {
        ring_rows
    } else {
        start - lo + n
    };
    if ring_mode {
        // kv_norm_rope into ring rows pos % R (and its rows out), the attention's window keys the ring, WLO zero
        let mut slots = [0i64; RING_EXTRA];
        for (j, slot) in slots.iter_mut().enumerate().take(n) {
            *slot = ((start + j) % ring_rows) as i64;
        }
        upload(e, ch.rslot, &slots, n * 8)?;
        let l = tri_norm::kv_norm_rope(
            e.t,
            ch.y,
            lay.kv_norm,
            rope.cos,
            rope.sin,
            ch.pos,
            ring,
            ring_rows,
            ch.rslot,
            c.eps,
            true,
            rd,
            ch.wsrc,
            n,
            hd,
        );
        e.run_triton(&l)?;
    } else if start > lo {
        // wsrc[:start - lo] = ring[arange(lo, start) % R]
        let mut ridx = [0i64; 256];
        if start - lo > ridx.len() {
            return Err(EngineError::WindowTooLong);
        }
        for (j, r) in ridx.iter_mut().enumerate().take(start - lo) {
            *r = ((lo + j) % ring_rows) as i64;
        }
        upload(e, ch.ring_idx, &ridx, (start - lo) * 8)?;
        fill(e, ch.invalid, 0, 4)?;
        e.ops.gather_rows(
            e.s,
            ring,
            ring_rows,
            ch.ring_idx,
            ch.wsrc,
            hd * 2,
            start - lo,
            ch.invalid,
        )?;
    }
    let lo64: i64 = if ring_mode { 0 } else { lo as i64 };
    upload(e, ch.wlo, std::slice::from_ref(&lo64), 8)?;
    let kv = ch.wsrc + ((start - lo) * hd * 2) as u64;
    // slots -1: the keys go to wsrc only (ring_mode is off); the ring is written after the attention
    if !ring_mode {
        let l = tri_norm::kv_norm_rope(
            e.t,
            ch.y,
            lay.kv_norm,
            rope.cos,
            rope.sin,
            ch.pos,
            ring,
            ring_rows,
            ch.neg,
            c.eps,
            true,
            rd,
            kv,
            n,
            hd,
        );
        e.run_triton(&l)?;
    }
    let mut comp = tri_attn::Comp::None;
    let mut n_idx: usize = 0;
    let mut padded = false;
    if lay.ratio != 0 {
        let r = lay.ratio as usize;
        if lay.comp_wkv.is_some() && !kv_done {
            kv_source_update(e, ch, cs, sh, li)?;
        }
        let src = sh.kv_layer.ok_or(EngineError::NoKvSource)?;
        let n_comp_end = (start + n) / r;
        // vis = (pos + 1) // ratio: the compressed entries row i may see (host-made: the same integers)
        let mut vis_host = [0i64; MAX_PASS_ROWS];
        if n > vis_host.len() {
            return Err(EngineError::ChunkTooLong);
        }
        for (i, v) in vis_host.iter_mut().enumerate().take(n) {
            *v = ((start + i + 1) / r) as i64;
        }
        upload(e, ch.vis, &vis_host[..n], n * 8)?;
        if let Some(wqb) = lay.idx_wq_b {
            indexer(e, ch, cs, sh, li, &wqb, src, n_comp_end, rope)?;
        }
        let kk = sh.kk.ok_or(EngineError::NoIndexerSelection)?;
        comp = tri_attn::Comp::Fp4 {
            codes: cs.comp_codes[src],
            scales: cs.comp_scales[src],
        };
        n_idx = kk;
        if kk % 16 != 0 && (n > tri::decode_rows() || one_split) {
            // sparse_attn: a prompt chunk's pick list padded with -1 to whole 16-column tiles (F.pad), read from there
            let kp = (kk + 15) / 16 * 16;
            fill(e, ch.cidxp, 0xff, n * kp * 8)?;
            e.ops
                .copy_rows(e.s, ch.cidx, kk * 8, ch.cidxp, kp * 8, kk * 8, n)?;
            padded = true;
        }
    }
    let attn = tri_attn::Attn {
        q: ch.q,
        out: ch.o,
        rows: n,
        h: hl,
        hd,
        sink: lay.sink,
        wsrc: if ring_mode { ring } else { ch.wsrc },
        wsrc_rows,
        wlo: ch.wlo,
        ring: ring_mode,
        comp,
        idx: if n_idx > 0 {
            if padded {
                ch.cidxp
            } else {
                ch.cidx
            }
        } else {
            0
        },
        n_idx,
        pos: ch.pos,
        scale: scale(hd),
        window: c.window as usize,
        parts: tri_attn::Parts {
            pm: ch.pm_,
            pl: ch.pl_,
            po: ch.po_,
        },
        one_split,
        ..tri_attn::Attn::default()
    };
    let launches = tri_attn::sparse_attn(e.t, &attn)?;
    e.run_triton_all(&launches)?;
    let l = tri_norm::rope_heads(
        e.t,
        ch.o,
        rope.cos,
        rope.sin,
        ch.pos,
        rd,
        true,
        n,
        hl,
        hd,
    );
    e.run_triton(&l)?;
    // ring[pos[-keep:] % R] = kv[-keep:] (ring mode wrote them before the attention)
    let keep: usize = if ring_mode {
        0
    } else {
        n.min(ring_rows)
    };
    if keep > 0 {
        let mut idx = [0i64; 256];
        for (j, v) in idx.iter_mut().enumerate().take(keep) {
            *v = ((start + n - keep + j) % ring_rows) as i64;
        }
        upload(e, ch.ring_idx, &idx, keep * 8)?;
        e.ops.scatter_rows(
            e.s,
            kv + ((n - keep) * hd * 2) as u64,
            hd * 2,
            ch.ring_idx,
            ring,
            hd * 2,
            hd * 2,
            keep,
        )?;
    }
    // wo_a: each group's column block of o read in place, written into its column block of u; then wo_b to fp32
    let groups = lay.groups as usize;
    let gk = hl * hd / groups;
    let uw = groups * lay.wo_a[0].n as usize;
    let mut col: usize = 0;
    if n > 128 {
        for (g, wo) in lay.wo_a[..groups].iter().enumerate() {
            mm(
                e,
                ch,
                wo,
                ch.o + (g * gk * 2) as u64,
                hl * hd,
                ch.u + (col * 2) as u64,
                OutType::Bf16,
                uw,
            )?;
            col += wo.n as usize;
        }
    } else {
        // one group: the column blocks of o read in place, written into u's column blocks
        let mut xs = [0u64; 4];
        let mut outs = [0u64; 4];
        for (g, wo) in lay.wo_a[..groups].iter().enumerate() {
            xs[g] = ch.o + (g * gk * 2) as u64;
            outs[g] = ch.u + (col * 2) as u64;
            col += wo.n as usize;
        }
        let lds = [hl * hd; 4];
        let oss = [uw; 4];
        let dts = [DType::Bf16; 4];
        grouped(
            e,
            ch,
            n,
            &lay.wo_a[..groups],
            &xs[..groups],
            &lds[..groups],
            &outs[..groups],
            &oss[..groups],
            &dts[..groups],
        )?;
    }
    mm(
        e,
        ch,
        &lay.wo_b,
        ch.u,
        uw,
        ch.pa,
        OutType::Fp32,
        c.hidden as usize,
    )?;
    Ok(())
}

/// kv_source_update of a kv-source layer on the chunk (no earlier pending row: a chunk starting on a group boundary):
/// _compress's new latents (ratio 1: RMSNorm of the bf16 projection; ratio 2: of the pairs' softmax-weighted kv), its
/// positional store's last RAW rows, then the index keys (RMSNorm of idx_wk's projection, RoPE) and the RoPE'd latents
/// into the caches as FP4 (fp4_store).
fn kv_source_update(
    e: &Engine<'_>,
    ch: &mut Chunk,
    cs: &Caches,
    sh: &mut Shared,
    li: usize,
) -> Result<(), EngineError> {
    let lay = &e.w.layers[li];
    let c = e.c;
    let n = ch.n;
    let start = ch.start;
    let hd = c.head_dim as usize;
    let rd = c.rope_dim as usize;
    let r = lay.ratio as usize;
    let cwkv = lay.comp_wkv.ok_or(EngineError::NoKvSource)?;
    if start % r != 0 {
        // the group's earlier rows from the positional store
        return Err(EngineError::UnalignedWindow);
    }
    let full = n / r;
    if r == 1 {
        mm(e, ch, &cwkv, ch.x, c.hidden as usize, ch.lat2, OutType::Bf16, hd)?;
        e.exact.rms_norm(e.s, ch.lat2, hd, lay.comp_norm, ch.lat, hd, n, hd, c.eps)?;
    } else {
        if r != 2 {
            return Err(EngineError::UnsupportedCompressionRatio);
        }
        mm(e, ch, &cwkv, ch.x, c.hidden as usize, ch.kvc, OutType::Fp32, hd)?;
        let wgate = lay.comp_wgate.ok_or(EngineError::NoKvSource)?;
        mm(e, ch, &wgate, ch.x, c.hidden as usize, ch.scc, OutType::Fp32, hd)?;
        // rk[pw] = kv[-keep:], rs[pw] = score[-keep:]: pw = positions start + n - keep .. % RAW
        let keep: usize = n.min(RAW_ROWS);
        let mut idx = [0i64; RAW_ROWS];
        for (j, v) in idx.iter_mut().enumerate().take(keep) {
            *v = ((start + n - keep + j) % RAW_ROWS) as i64;
        }
        upload(e, ch.raw_idx, &idx, keep * 8)?;
        e.ops.scatter_rows(
            e.s,
            ch.kvc + ((n - keep) * hd * 4) as u64,
            hd * 4,
            ch.raw_idx,
            cs.raw_kv[li],
            hd * 4,
            hd * 4,
            keep,
        )?;
        e.ops.scatter_rows(
            e.s,
            ch.scc + ((n - keep) * hd * 4) as u64,
            hd * 4,
            ch.raw_idx,
            cs.raw_score[li],
            hd * 4,
            hd * 4,
            keep,
        )?;
        if full == 0 {
            // a one-row chunk (a prompt one past a chunk end): its row waits in the store, no new group
            sh.kv_layer = Some(li);
            return Ok(());
        }
        e.exact.compress2(e.s, ch.kvc, ch.scc, ch.lat2, full, hd)?;
        e.exact.rms_norm(e.s, ch.lat2, hd, lay.comp_norm, ch.lat, hd, full, hd, c.eps)?;
    }
    sh.kv_layer = Some(li);
    // groups first // r .. and their positions group * r (the rotations _rot reads)
    let mut g_host = [0i64; MAX_PASS_ROWS];
    let mut p_host = [0i64; MAX_PASS_ROWS];
    if full > g_host.len() {
        return Err(EngineError::ChunkTooLong);
    }
    for j in 0..full {
        g_host[j] = (start / r + j) as i64;
        p_host[j] = ((start / r + j) * r) as i64;
    }
    upload(e, ch.groups, &g_host[..full], full * 8)?;
    upload(e, ch.gpos, &p_host[..full], full * 8)?;
    let rot = e.compressed;
    if let Some(iwk) = lay.idx_wk {
        let id = c.index_dim as usize;
        mm_rows(e, ch, full, &iwk, ch.lat, hd, ch.lat2, OutType::Bf16, id)?;
        e.exact.rms_norm(e.s, ch.lat2, id, lay.idx_k_norm, ch.ik, id, full, id, c.eps)?;
        e.exact.rope(
            e.s,
            ch.ik,
            id,
            id - rd,
            rot.cos,
            rot.sin,
            ch.gpos,
            full,
            rd / 2,
            false,
        )?;
        // switch "comp": the packed cache's rows in one launch (fp4_store: store_rows' bytes)
        let l = tri_attn::fp4_store(
            e.t,
            ch.ik,
            id,
            cs.idx_codes[li],
            cs.idx_scales[li],
            ch.groups,
            full,
            id,
            32,
            false,
        );
        e.run_triton(&l)?;
    }
    e.ops
        .copy_rows(e.s, ch.lat, hd * 2, ch.lat2, hd * 2, hd * 2, full)?;
    e.exact.rope(
        e.s,
        ch.lat2,
        hd,
        hd - rd,
        rot.cos,
        rot.sin,
        ch.gpos,
        full,
        rd / 2,
        false,
    )?;
    let l = tri_attn::fp4_store(
        e.t,
        ch.lat2,
        hd,
        cs.comp_codes[li],
        cs.comp_scales[li],
        ch.groups,
        full,
        hd,
        16,
        true,
    );
    e.run_triton(&l)?;
    Ok(())
}

/// vis[r0..][0..m] at a 16-byte-aligned address, as the kit's indexer variants take VIS: the view, else a copy.
fn vis_block(e: &Engine<'_>, ch: &Chunk, r0: usize, m: usize) -> Result<u64, EngineError> {
    let view = ch.vis + (r0 * 8) as u64;
    if view % 16 == 0 {
        return Ok(view);
    }
    e.ops
        .copy_rows(e.s, view, m * 8, ch.vis_blk, m * 8, m * 8, 1)?;
    Ok(ch.vis_blk)
}

/// The indexer of a layer with index queries (switch "prompt_keys", layers before the candidate source): the
/// queries (idx_wq_b of q's latent, RoPE, fp4_qd's bytes), the heads' weights (x.float() @ idx_proj.t() through cuBLAS,
/// to bf16, times idx_dim ** -0.5 * idx_heads ** -0.5), each row's int64 keys of the kv source's index keys and the
/// top-k selection into cidx.
#[allow(clippy::too_many_arguments)]
fn indexer(
    e: &Engine<'_>,
    ch: &mut Chunk,
    cs: &Caches,
    sh: &mut Shared,
    li: usize,
    wqb: &Linear,
    src: usize,
    n_comp_end: usize,
    rope: Rope,
) -> Result<(), EngineError> {
    let lay = &e.w.layers[li];
    let c = e.c;
    let n = ch.n;
    let ih = c.index_heads as usize;
    let id = c.index_dim as usize;
    if n_comp_end == 0 {
        // cidx [n, 0]: no compressed entry yet (a one-token prompt), the attention reads none
        sh.kk = Some(0);
        return Ok(());
    }
    if n_comp_end > ch.max_comp {
        return Err(EngineError::ChunkTooLong);
    }
    mm(
        e,
        ch,
        wqb,
        ch.qr,
        lay.wq_a.n as usize,
        ch.iq,
        OutType::Bf16,
        ih * id,
    )?;
    let l = tri_norm::rope_heads(
        e.t,
        ch.iq,
        rope.cos,
        rope.sin,
        ch.pos,
        c.rope_dim as usize,
        false,
        n,
        ih,
        id,
    );
    e.run_triton(&l)?;
    // switch "idx": fp4_qd's bytes in one launch
    let l = tri_attn::fp4_qd_p2(e.t, ch.iq, ch.iq4, n * ih * id);
    e.run_triton(&l)?;
    if n <= tri::decode_rows() {
        // a decode-sized chunk: the row-invariant matmul of the fp16 projection (rowmm2)
        let l = tri_norm::rowmm2(
            e.t,
            ch.x,
            c.hidden as usize,
            lay.idx_proj_h,
            ch.wl,
            n,
            c.hidden as usize,
            ih,
        );
        e.run_triton(&l)?;
    } else {
        e.ops.to_f32(e.s, ch.x, ch.xf, n * c.hidden as usize)?;
        e.blas
            .xw_t_rows(ch.xf, lay.idx_proj, ch.wl, n, c.hidden as usize, ih, GEMM_ROWS)?;
    }
    e.exact
        .bf16_scale(e.s, ch.wl, ch.iw, n * ih, exact::index_scale(id, ih))?;
    let kk = (c.index_topk as usize).min(n_comp_end);
    // rows in blocks so the [rows, n_comp] keys stay bounded at long contexts
    let rb = 16.max(n.min((1usize << 26) / (4 * n_comp_end.max(1))));
    if rb * n_comp_end > KEY_ELEMS {
        return Err(EngineError::ChunkTooLong);
    }
    let keyed = li as i64 != c.candidate_source
        && !(c.candidate_source < li as i64)
        && (kk & (kk - 1)) == 0;
    let k = tri_index::IndexK::Fp4 {
        codes: cs.idx_codes[src],
        scales: cs.idx_scales[src],
    };
    let top = tri_index::TopK {
        top: ch.ktop,
        ctx: Some(e as *const Engine<'_> as *mut c_void),
        run: torch_topk,
    };
    if keyed
        && tri_index::prunes(n_comp_end, kk)
        && (rb > PRUNED_ROWS || ch.pbufs.cand == 0)
    {
        return Err(EngineError::ChunkTooLong);
    }
    // TF_DS_IDX_SPLIT: a keyed layer's rows of split_from columns or more, each row seeing k of them, split by columns
    // over the run's nodes in the same row blocks (idx_split.rs): the same k keys, so the same columns out
    let split_from = split_from(e.config).unwrap_or(0);
    let world = e.comm.world() as usize;
    if keyed
        && split_from != 0
        && ch.split_top != 0
        && n_comp_end >= split_from.max(2 * world * kk)
        && (ch.start + 1) / (lay.ratio as usize) >= kk
        && 2 * world * n * kk <= ch.key_cap
    {
        split_keyed(
            e,
            ch,
            k,
            n_comp_end,
            kk,
            lay.ratio as usize,
            rb,
            top,
        )?;
        sh.kk = Some(kk);
        return Ok(());
    }
    // the candidate source and the layers after it: fp32 scores, the pool (_candidates at the source, apply_candidates
    // after it), topk_indices and -1 past vis. While every block of the scores fits in the pool (cand_blocks of them)
    // the pool keeps each block with a finite score (the newest pinned: it holds the row's last visible key) and
    // apply_candidates rewrites only scores already -inf: no launch changes a byte. Past it the source's block maxima
    // (the newest block pinned to +inf) pick the pool's cand_blocks blocks (topk_indices: ties to the lower block), the
    // picked blocks with a finite maximum make the chunk's mask, and the later layers' scores outside it become -inf.
    let cb = c.candidate_block_size as usize;
    let nbk = (n_comp_end + cb - 1) / cb;
    let pooled = !keyed && nbk > c.candidate_blocks as usize;
    if pooled && (ch.pool == 0 || nbk > ch.pool_ms) {
        return Err(EngineError::ChunkTooLong);
    }
    let pk = (c.candidate_blocks as usize).min(nbk);
    let mut r0: usize = 0;
    while r0 < n {
        // the block's rows: iq[r0:r1] and wts[r0:r1] as views (their offsets the served pointers'), vis[r0:r1] at a
        // 16-byte-aligned address (vis_block), its selection into cidx[r0:r1]
        let m = n.min(r0 + rb) - r0;
        let q = ch.iq4 + (r0 * ih * id * 2) as u64;
        let wb = ch.iw + (r0 * ih * 2) as u64;
        let vr = vis_block(e, ch, r0, m)?;
        let out = ch.cidx + (r0 * kk * 8) as u64;
        if keyed {
            let l = tri_index::index_score(
                e.t,
                q,
                k,
                wb,
                vr,
                n_comp_end,
                ch.keys,
                None,
                true,
                Some(ch.tmax),
                false,
                m,
                ih,
                id,
            );
            e.run_triton(&l)?;
            tri_index::topk_select_pruned(
                e.t,
                ch.keys,
                n_comp_end,
                ch.tmax,
                kk,
                vr,
                out,
                ch.pbufs,
                top,
                m,
                n_comp_end,
                &mut |l| {
                    e.run_triton(l)
                        .map_err(|err| Box::new(err) as tri_index::TopKError)
                },
            )?;
        } else {
            let l = tri_index::index_score(
                e.t,
                q,
                k,
                wb,
                vr,
                n_comp_end,
                ch.score,
                None,
                false,
                None,
                false,
                m,
                ih,
                id,
            );
            e.run_triton(&l)?;
            let mrows = ch.pool + (r0 * ch.pool_ms) as u64;
            if pooled && c.candidate_source == li as i64 {
                e.ops
                    .block_max(e.s, ch.score, n_comp_end, n_comp_end, cb, vr, ch.bmax, nbk, m)?;
                e.ops
                    .topk_indices(e.s, ch.bmax, nbk, m, nbk, pk, ch.every, ch.pidx)?;
                e.ops
                    .pool_pick(e.s, ch.bmax, nbk, nbk, ch.pidx, pk, mrows, ch.pool_ms, 0, m)?;
            } else if pooled && c.candidate_source < li as i64 {
                if !sh.pool {
                    return Err(EngineError::NoCandidatePool);
                }
                e.ops
                    .apply_pool(e.s, ch.score, n_comp_end, n_comp_end, cb, mrows, ch.pool_ms, m)?;
            }
            e.ops
                .topk_indices(e.s, ch.score, n_comp_end, m, n_comp_end, kk, vr, out)?;
        }
        r0 += rb;
    }
    if pooled && c.candidate_source == li as i64 {
        sh.pool = true;
    }
    sh.kk = Some(kk);
    Ok(())
}

/// TF_DS_IDX_SPLIT's keyed selection on this node (idx_split.rs): its columns' k largest keys a row in the served row
/// blocks of rb rows, every node's over NCCL into ch.keys, and the k largest of those into cidx.
#[allow(clippy::too_many_arguments)]
fn split_keyed(
    e: &Engine<'_>,
    ch: &mut Chunk,
    k: tri_index::IndexK,
    n_comp_end: usize,
    kk: usize,
    ratio: usize,
    rb: usize,
    top: tri_index::TopK,
) -> Result<(), EngineError> {
    let c = e.c;
    let n = ch.n;
    let world = e.comm.world() as usize;
    let sp = idx_split::span(n_comp_end, world, e.comm.rank() as usize);
    // the node's vis (host-made, as vis: the same integers on every node)
    let mut vis_host = [0i64; MAX_PASS_ROWS];
    if n > vis_host.len() {
        return Err(EngineError::ChunkTooLong);
    }
    for (i, v) in vis_host.iter_mut().enumerate().take(n) {
        *v = idx_split::node_vis((ch.start + i + 1) / ratio, sp);
    }
    upload(e, ch.split_vis, &vis_host[..n], n * 8)?;
    let mut run = |l: &TritonLaunch| -> Result<(), idx_split::SplitError> {
        e.run_triton(l).map_err(|err| idx_split::SplitError::TopK(Box::new(err)))
    };
    idx_split::node_top(
        e.t,
        e.ops,
        e.s,
        ch.iq4,
        k,
        ch.iw,
        ch.split_vis,
        ch.vis_blk,
        sp,
        ch.keys,
        ch.tmax,
        ch.pbufs,
        top,
        ch.split_top,
        n,
        rb,
        kk,
        c.index_heads as usize,
        c.index_dim as usize,
        &mut run,
    )?;
    e.comm
        .all_gather(ch.split_top, ch.keys, n * kk, DataType::I64, e.s)?;
    let merged = ch.keys + (world * n * kk * 8) as u64;
    idx_split::merge(
        e.t,
        e.ops,
        e.s,
        ch.keys,
        merged,
        world,
        n,
        kk,
        ch.vis,
        ch.cidx,
        top,
        &mut run,
    )?;
    Ok(())
}

/// topk_select's torch step, keys.topk(k).values: the top-k set of the unique int64 keys (ops.topk_i64).
pub fn torch_topk(
    ctx: Option<*mut c_void>,
    _t: &Tri,
    keys: u64,
    ks: usize,
    rows: usize,
    n: usize,
    k: usize,
    top: u64,
) -> Result<(), tri_index::TopKError> {
    let e = unsafe { &*(ctx.expect("torch_topk: no engine context") as *const Engine<'_>) };
    e.ops
        .topk_i64(e.s, keys, ks, rows, n, k, top)
        .map_err(|err| Box::new(err) as tri_index::TopKError)
}

/// hd ** -0.5 as Triton passes the Python float: rounded to fp32.
pub fn scale(hd: usize) -> f32 {
    (hd as f64).powf(-0.5) as f32
}

/// Comm.gather of the hidden-size partials: [world, count] fp32 of every rank's partial, in rank order; returns the
/// rank stride in elements (`count`). Off (TF_DSV41_GATHER_BF16=0): one fp32 all-gather, bit-identical to the
/// served exchange. On: round the local partial to bf16 (RNE), all-gather the bf16 partials, widen the gathered
/// buffer back to fp32 (exact), halving the interconnect bytes; the consumer kernels read the same fp32 layout.
pub fn gather_partials(
    e: &Engine<'_>,
    src: u64,
    dst: u64,
    count: usize,
    src_bf16: u64,
    dst_bf16: u64,
) -> Result<usize, EngineError> {
    if !e.gather_bf16 {
        e.comm.all_gather(src, dst, count, DataType::F32, e.s)?;
        return Ok(count);
    }
    e.ops.to_bf16(e.s, src, src_bf16, count)?;
    e.comm
        .all_gather(src_bf16, dst_bf16, count, DataType::Bf16, e.s)?;
    e.ops.to_f32(e.s, dst_bf16, dst, e.world * count)?;
    Ok(count)
}

/// Comm.gather: [world, n, D] fp32 of every rank's partial, in rank order; returns the rank stride in elements, for
/// the posting kernels' RS (TP2: NCCL all-gather; the 2D split's y_sums and quarters are not ported).
pub fn gather(e: &Engine<'_>, ch: &Chunk, src: u64, dst: u64) -> Result<usize, EngineError> {
    let count = ch.n * e.c.hidden as usize;
    let (src_bf16, dst_bf16) = if src == ch.pa {
        (ch.pa_bf16, ch.ga_bf16)
    } else {
        (ch.pm_bf16, ch.gm_bf16)
    };
    gather_partials(e, src, dst, count, src_bf16, dst_bf16)
}

/// Layer `li`'s FFN mixes: hc_pre_pf with the gathered attention partials posted into the streams first; x the MoE's
/// input rows, pre_f / post / comb the FFN's.
pub fn ffn_mixes(e: &Engine<'_>, ch: &mut Chunk, li: usize) -> Result<(), EngineError> {
    let lay = &e.w.layers[li];
    let c = e.c;
    let plan = tri_hc::hc_pre_pf(
        e.t,
        ch.h,
        lay.hc_ffn[0],
        lay.hc_ffn[1],
        lay.hc_ffn[2],
        ch.pre_a,
        lay.ffn_norm,
        c.eps,
        c.hc_eps,
        c.hc_sinkhorn_iters as usize,
        ch.x,
        ch.pre_f,
        ch.post,
        ch.comb,
        ch.part,
        Some(tri_hc::Posted {
            gathered: ch.ga,
            world: e.world,
            h_out: ch.h_alt,
            rs: ch.ga_rs,
        }),
        ch.n,
        c.hidden as usize,
    )?;
    e.run_triton_all(&plan.launches)?;
    swap_streams(ch, plan.src);
    Ok(())
}

/// Model.moe of a prompt chunk: the gate's logits in fp32 (x.float() @ gate_w.float().t(), one cuBLAS GEMM as torch
/// issues it), the routing (the shared expert in every row's last slot) and the routed experts: the partial pm [n, D].
pub fn moe(e: &Engine<'_>, ch: &mut Chunk, li: usize) -> Result<(), EngineError> {
    let lay = &e.w.layers[li];
    let c = e.c;
    let n = ch.n;
    let d = c.hidden as usize;
    let sl = e.slots();
    let shared_id = lay.experts.count as usize - 1;
    let mut kc: usize = 0;
    if n <= tri::decode_rows() {
        // a decode-sized chunk: the row-invariant gate (rowmm_gate's chunk sums) and its routing
        let (l, k) = tri_norm::rowmm_gate(
            e.t,
            ch.x,
            d,
            lay.gate_w,
            ch.gl,
            n,
            d,
            c.experts as usize,
        );
        e.run_triton(&l)?;
        kc = k;
        let l = tri_norm::route(
            e.t,
            ch.gl,
            kc,
            lay.gate_b,
            c.topk as usize,
            c.routed_scale,
            shared_id,
            ch.pick,
            ch.wts,
            n,
            c.experts as usize,
            sl,
        );
        e.run_triton(&l)?;
    } else {
        e.ops.to_f32(e.s, ch.x, ch.xf, n * d)?;
        e.ops
            .f16_to_f32(e.s, lay.gate_w, ch.gate_f, c.experts as usize * d)?;
        e.blas
            .xw_t_rows(ch.xf, ch.gate_f, ch.logits, n, d, c.experts as usize, GEMM_ROWS)?;
        let l = tri_norm::route(
            e.t,
            ch.logits,
            0,
            lay.gate_b,
            c.topk as usize,
            c.routed_scale,
            shared_id,
            ch.pick,
            ch.wts,
            n,
            c.experts as usize,
            sl,
        );
        e.run_triton(&l)?;
    }
    route_spans(e, ch, lay, shared_id, sl, kc)?;
    // routed(): a chunk of fewer than EXACT_ROWS rows takes the decode window's fused path and scratch
    if n < exl3_experts::EXACT_ROWS {
        exl3_experts::decode(
            e.ex,
            e.x3ld,
            e.s,
            &lay.experts,
            &ch.xsd,
            ch.x,
            d,
            ch.pick,
            ch.wts,
            ch.pm,
            n,
            c.swiglu_limit,
            e.x3ld_epi,
            e.x3ld_epi_pd,
        )?;
    } else {
        // x3gm (TF_DSV41_GM_V2 / _V3): the served prefill's routed experts; the old Triton path stays as the fallback
        // for shapes, widths or kernels the x3gm images do not serve
        let ex = &lay.experts;
        let sc = x3gm::Scratch {
            pk: ch.gm_pk,
            w6: ch.gm_w6,
            ticket: ch.gm_ticket,
            masked: ch.gm_masked,
            order: ch.gm_order,
            pe: ch.gm_pe,
            poff: ch.gm_poff,
            pcnt: ch.gm_pcnt,
            npass: ch.gm_npass,
            order2: ch.gm_order2,
            pe2: ch.gm_pe2,
            poff2: ch.gm_poff2,
            pcnt2: ch.gm_pcnt2,
            npass2: ch.gm_npass2,
            xg: ch.xs.xg,
            xu: ch.xs.xu,
            xd: ch.xs.xd,
            y: ch.xs.z,
        };
        let ran = x3gm::prompt(
            e.gm,
            e.ex,
            e.s,
            ex,
            &sc,
            ch.x,
            d,
            ch.pick,
            ch.wts,
            ch.pm,
            n,
            sl,
            c.swiglu_limit,
            e.gm_v2,
            e.gm_v3,
            e.gm_gu2,
        )?;
        if !ran {
            exl3_experts::prompt(
                e.ex,
                e.s,
                ex,
                &ch.xs,
                ch.x,
                d,
                ch.pick,
                ch.wts,
                ch.pm,
                n,
                c.swiglu_limit,
            )?;
        }
    }
    Ok(())
}

/// The VL routing (Gate.forward's bias = where(image_mask, bias_vl, bias)) as the served build runs it (recording v0's
/// launches): every row routed with the text bias, then each span's rows of the gate's output (the logits, or a
/// decode-sized chunk's chunk sums [n, kc, NE]) routed again with the image bias in a launch of their own, their picks
/// and weights put over the text ones. Row by row the routing is independent, so the text rows keep theirs.
fn route_spans(
    e: &Engine<'_>,
    ch: &Chunk,
    lay: &Layer,
    shared_id: usize,
    sl: usize,
    kc: usize,
) -> Result<(), EngineError> {
    if ch.spans.is_empty() {
        return Ok(());
    }
    if lay.gate_b_vl == 0 {
        return Err(EngineError::NoImageRoutingBias);
    }
    let c = e.c;
    let n = ch.n;
    let src = if n <= tri::decode_rows() {
        ch.gl
    } else {
        ch.logits
    };
    let row = kc.max(1) * c.experts as usize * 4;
    for sp in &ch.spans {
        let Some(o) = overlap(*sp, ch.start, n) else {
            continue;
        };
        let rows = o[1] - o[0];
        let l = tri_norm::route(
            e.t,
            src + (o[0] * row) as u64,
            kc,
            lay.gate_b_vl,
            c.topk as usize,
            c.routed_scale,
            shared_id,
            ch.pick_vl,
            ch.wts_vl,
            rows,
            c.experts as usize,
            sl,
        );
        e.run_triton(&l)?;
        let d = e.d;
        d.check(
            unsafe {
                (d.api.cuMemcpyDtoDAsync_v2)(
                    ch.pick + (o[0] * sl * 4) as u64,
                    ch.pick_vl,
                    rows * sl * 4,
                    e.s.handle(),
                )
            },
            "cuMemcpyDtoDAsync",
        )?;
        d.check(
            unsafe {
                (d.api.cuMemcpyDtoDAsync_v2)(
                    ch.wts + (o[0] * sl * 4) as u64,
                    ch.wts_vl,
                    rows * sl * 4,
                    e.s.handle(),
                )
            },
            "cuMemcpyDtoDAsync",
        )?;
    }
    Ok(())
}

/// Engram on the host: the hasher (the compressed token map, the multipliers), this rank's hash columns [lo, hi) of
/// each Engram layer's, its tables and readers, and host buffers for a chunk's rows (model.py's Engram).
pub struct EngramHost {
    pub hasher: engram::Hasher,
    pub tables: Tables,
    pub pool: Pool,
    pub lo: usize,
    pub hi: usize,
    pub hashes: Vec<i64>, // [cap][layers][cols]
    pub flat: Vec<i64>,   // [cap * (hi - lo)]
    pub w: Vec<u8>,       // FP8 rows
    pub s: Vec<u8>,       // their E8M0 scales
    pub rows: Vec<u16>,   // bf16 [cap, (hi - lo) * head_dim]
    /// a chunk read here: the sorted unique row ids and their decoded rows
    pub uniq_ids: Vec<i64>,
    pub uniq_rows: Vec<u16>,
    /// TF_DSV41_ENGRAM_DEDUP: the chunk's n-gram rows deduplicated before read/decode (else every row read)
    pub dedup: bool,
    /// a round's reads by Linux AIO on the tables' O_DIRECT descriptors (else the pool)
    pub aio: Option<Box<Aio>>,
    /// a prompt chunk's reads the same way, on a ring of its own (else the pool)
    pub paio: Option<Box<Aio>>,
    /// a profile reads the prompt Engram split; Some(()) enables pstamp/lap timing
    pub io: Option<()>,
    // the rounds' Engram host time (ns, summed; a profile reads it): hashing, the table reads, the decode, the upload
    pub t_hash: u64,
    pub t_read: u64,
    pub t_decode: u64,
    pub t_upload: u64,
    pub calls: u64,
    // a prompt chunk's rows read ahead on a thread (engram_read_ahead): Engram layer j's rows of the chunk at
    // [ahead_start, ahead_start + ahead_n), ready when ahead_ready[j]
    pub ahead_w: [Vec<u8>; 2],
    pub ahead_s: [Vec<u8>; 2],
    pub ahead_rows: [Vec<u16>; 2],
    pub ahead_flat: [Vec<i64>; 2],
    /// the chunk's sorted unique row ids and their decoded rows (the read-ahead thread's scratch)
    pub ahead_uniq_ids: [Vec<i64>; 2],
    pub ahead_uniq_rows: [Vec<u16>; 2],
    pub ahead_ready: [bool; 2],
    pub ahead_start: usize,
    pub ahead_n: usize,
    pub ahead_err: Option<EngineError>,
    /// The sequence the ahead rows belong to (its first id's address): a different sequence never reuses them.
    pub ahead_seq: usize,
    /// The next chunk's read-ahead thread (`spawn_ahead`): joined by `join_ahead`/`fill_chunk` before `eh` is touched.
    pub ahead_thread: Option<std::thread::JoinHandle<()>>,
    // a profile's prompt Engram split (ns summed, the stream synchronized at each cut): the rows ready on the host,
    // their upload, the projection, the quarters' exchange, the sum and gate
    pub p_rows: u64,
    pub p_upload: u64,
    pub p_mm: u64,
    pub p_x: u64,
    pub p_gate: u64,
    pub p_calls: u64,
}

impl EngramHost {
    #[allow(clippy::too_many_arguments)]
    pub fn init(
        c: &Config,
        hasher: engram::Hasher,
        tables: Tables,
        pool: Pool,
        rank: usize,
        world: usize,
        cap: usize,
        dedup: bool,
    ) -> Result<EngramHost, EngineError> {
        let cols = hasher.cols();
        let lo = rank * cols / world;
        let hi = (rank + 1) * cols / world;
        let k = hi - lo;
        let first = *c
            .engram_layers
            .first()
            .ok_or(EngineError::MissingEngramTable)?;
        let t = *tables
            .layers
            .get(&first)
            .ok_or(EngineError::MissingEngramTable)?;
        let mut aw: [Vec<u8>; 2] = [Vec::new(), Vec::new()];
        let mut as_: [Vec<u8>; 2] = [Vec::new(), Vec::new()];
        let mut ar: [Vec<u16>; 2] = [Vec::new(), Vec::new()];
        let mut af: [Vec<i64>; 2] = [Vec::new(), Vec::new()];
        let mut aui: [Vec<i64>; 2] = [Vec::new(), Vec::new()];
        let mut aur: [Vec<u16>; 2] = [Vec::new(), Vec::new()];
        let layers = hasher.layers();
        for j in 0..layers {
            let tj = *tables
                .layers
                .get(&c.engram_layers[j])
                .ok_or(EngineError::MissingEngramTable)?;
            aw[j] = vec![0u8; cap * k * tj.row_w];
            as_[j] = vec![0u8; cap * k * tj.row_s];
            ar[j] = vec![0u16; cap * k * tj.row_w];
            af[j] = vec![0i64; cap * k];
            aui[j] = vec![0i64; cap * k];
            aur[j] = vec![0u16; cap * k * tj.row_w];
        }
        Ok(EngramHost {
            ahead_w: aw,
            ahead_s: as_,
            ahead_rows: ar,
            ahead_flat: af,
            ahead_uniq_ids: aui,
            ahead_uniq_rows: aur,
            hasher,
            tables,
            pool,
            lo,
            hi,
            hashes: vec![0i64; cap * layers * cols],
            flat: vec![0i64; cap * k],
            w: vec![0u8; cap * k * t.row_w],
            s: vec![0u8; cap * k * t.row_s],
            rows: vec![0u16; cap * k * t.row_w],
            uniq_ids: vec![0i64; cap * k],
            uniq_rows: vec![0u16; cap * k * t.row_w],
            dedup,
            aio: None,
            paio: None,
            io: None,
            t_hash: 0,
            t_read: 0,
            t_decode: 0,
            t_upload: 0,
            calls: 0,
            ahead_ready: [false, false],
            ahead_start: 0,
            ahead_n: 0,
            ahead_err: None,
            ahead_seq: 0,
            ahead_thread: None,
            p_rows: 0,
            p_upload: 0,
            p_mm: 0,
            p_x: 0,
            p_gate: 0,
            p_calls: 0,
        })
    }
}

impl Drop for EngramHost {
    fn drop(&mut self) {
        if let Some(t) = self.ahead_thread.take() {
            let _ = t.join();
        }
    }
}

/// Spawns a prompt chunk's Engram read-ahead on a thread (`engram_read_ahead` for layer `j`, or every layer's when
/// `None`) while the caller's thread runs the GPU layers: the n-grams hashed, the rows read and decoded into
/// `ahead_rows[j]`. `ids` is the sequence up to the chunk's end (the n-grams read the tokens before `start`).
/// The caller joins the handle before touching `eh` again; `eh` and `c` outlive it (the handle is joined in
/// `fill_chunk`, `join_ahead` and `EngramHost::drop`).
pub fn spawn_ahead(
    eh: *mut EngramHost,
    c: *const Config,
    ids: Vec<i32>,
    start: usize,
    n: usize,
    j: Option<usize>,
) -> Option<std::thread::JoinHandle<()>> {
    struct Send2(*mut EngramHost, *const Config);
    // SAFETY: the thread touches only `eh`'s ahead_* / hashes / paio fields, which the caller leaves alone until it
    // joins; `c` is the model's immutable Config.
    unsafe impl Send for Send2 {}
    let p = Send2(eh, c);
    std::thread::Builder::new()
        .name("engram-ahead".to_string())
        .spawn(move || {
            // capture the whole wrapper (so its `Send` applies), then split it
            let p = p;
            // SAFETY: see Send2; the caller joins before touching `eh` again.
            let eh = unsafe { &mut *p.0 };
            let c = unsafe { &*p.1 };
            match j {
                Some(j) => engram_read_ahead(eh, c, &ids, start, n, j),
                None => engram_read_ahead_all(eh, c, &ids, start, n),
            }
        })
        .ok()
}

/// A prompt chunk's Engram layer j rows ahead of its layer, on a thread of the caller's while the GPU runs the layers
/// before it: the n-grams hashed (j 0: every layer's at once), the rows read and decoded into ahead_rows[j], exactly
/// as engram_apply would at the layer. Errors land in ahead_err.
pub fn engram_read_ahead(
    eh: &mut EngramHost,
    c: &Config,
    seq: &[i32],
    start: usize,
    n: usize,
    j: usize,
) {
    if let Err(err) = engram_ahead1(eh, c, seq, start, n, j) {
        eh.ahead_err = Some(err);
    }
}

/// The next chunk's rows of both Engram layers (fillChunk starts it once this chunk's last Engram layer is applied).
pub fn engram_read_ahead_all(
    eh: &mut EngramHost,
    c: &Config,
    seq: &[i32],
    start: usize,
    n: usize,
) {
    for j in 0..eh.hasher.layers() {
        if let Err(err) = engram_ahead1(eh, c, seq, start, n, j) {
            eh.ahead_err = Some(err);
            return;
        }
    }
}

fn engram_ahead1(
    eh: &mut EngramHost,
    c: &Config,
    seq: &[i32],
    start: usize,
    n: usize,
    j: usize,
) -> Result<(), EngineError> {
    let layers = eh.hasher.layers();
    if j >= layers {
        return Err(EngineError::NotAnEngramLayer);
    }
    let li = c.engram_layers[j];
    let t = *eh
        .tables
        .layers
        .get(&li)
        .ok_or(EngineError::MissingEngramTable)?;
    let cols = eh.hasher.cols();
    let k = eh.hi - eh.lo;
    if j == 0 {
        eh.hasher
            .hashes(seq, start, n, &mut eh.hashes[..n * layers * cols]);
    }
    for r in 0..n {
        for q in 0..k {
            eh.ahead_flat[j][r * k + q] = eh.hashes[(r * layers + j) * cols + eh.lo + q];
        }
    }
    let m = n * k;
    // deduplicated (TF_DSV41_ENGRAM_DEDUP): each distinct n-gram read and decoded once, then expanded to the
    // positions in flat order; off: every position's row read and decoded in flat order
    let u = engram_rows_fill(
        t,
        &eh.ahead_flat[j][..m],
        &mut eh.ahead_uniq_ids[j][..m],
        &mut eh.ahead_w[j][..m * t.row_w],
        &mut eh.ahead_s[j][..m * t.row_s],
        &mut eh.ahead_uniq_rows[j][..m * t.row_w],
        &mut eh.ahead_rows[j][..m * t.row_w],
        eh.paio.as_deref_mut(),
        &mut eh.pool,
        eh.dedup,
    )?;
    if j == 0 && eh.dedup {
        eprintln!("engram dedup: rows {} unique {} (saved {})", m, u, m - u);
    }
    eh.ahead_ready[j] = true;
    Ok(())
}

/// Layer li's Engram on the chunk (engram_apply, no image span), as _forward_k runs it before the attention mixes: a
/// pending MoE post into the streams first (hc_post), then the rows of each position's n-grams (hashed on the host from
/// `seq`, the whole sequence's ids so far; read from the tables; decoded to bf16 as Engram._decode does), their
/// projection summed over the ranks in rank order, rounded to bf16, and the gate into the streams.
pub fn engram_apply(
    e: &Engine<'_>,
    ch: &mut Chunk,
    eh: &mut EngramHost,
    li: usize,
    seq: &[i32],
) -> Result<(), EngineError> {
    let lay = &e.w.layers[li];
    let Some(ew) = lay.engram_wkv else {
        return Ok(());
    };
    let c = e.c;
    let n = ch.n;
    if ch.pending {
        let l = tri_basic::hc_post_rs(
            e.t,
            ch.gm,
            ch.gm_rs,
            ch.h,
            ch.post,
            ch.comb,
            ch.h,
            e.world,
            n,
            c.hidden as usize,
        );
        e.run_triton(&l)?;
        ch.pending = false;
    }
    let li32 = li as u32;
    let layers = eh.hasher.layers();
    let l = c.engram_layers[..layers]
        .iter()
        .position(|&x| x == li32)
        .ok_or(EngineError::NotAnEngramLayer)?;
    let t = *eh
        .tables
        .layers
        .get(&li32)
        .ok_or(EngineError::MissingEngramTable)?;
    let cols = eh.hasher.cols();
    let k = eh.hi - eh.lo;
    let m = n * k;
    let prof = eh.io.is_some();
    let mut tq = if prof { pstamp(e, eh) } else { 0 };
    // the rows read ahead (fillChunk's thread) when they start at this chunk and cover it (its first n rows), else
    // read here
    enum Src {
        Ahead(usize),
        AheadSub(usize),
        Own,
    }
    let ahead_end = eh.ahead_start.saturating_add(eh.ahead_n);
    let src_kind;
    if !WAVES.load(Ordering::Relaxed)
        && l < 2
        && eh.ahead_ready[l]
        && eh.ahead_start == ch.start
        && eh.ahead_n >= n
    {
        src_kind = Src::Ahead(l);
        eh.ahead_ready[l] = false;
    } else if WAVES.load(Ordering::Relaxed)
        && l < 2
        && eh.ahead_ready[l]
        && ch.start >= eh.ahead_start
        && ch.start + n <= ahead_end
    {
        src_kind = Src::AheadSub(l);
        if ch.start + n == ahead_end {
            eh.ahead_ready[l] = false;
        }
    } else {
        eh.hasher
            .hashes(seq, ch.start, n, &mut eh.hashes[..n * layers * cols]);
        for r in 0..n {
            for j in 0..k {
                eh.flat[r * k + j] = eh.hashes[(r * layers + l) * cols + eh.lo + j];
            }
        }
        let u = engram_rows_fill(
            t,
            &eh.flat[..m],
            &mut eh.uniq_ids[..m],
            &mut eh.w[..m * t.row_w],
            &mut eh.s[..m * t.row_s],
            &mut eh.uniq_rows[..m * t.row_w],
            &mut eh.rows[..m * t.row_w],
            eh.paio.as_deref_mut(),
            &mut eh.pool,
            e.engram_dedup,
        )?;
        if l == 0 && e.engram_dedup {
            eprintln!("engram dedup: rows {} unique {} (saved {})", m, u, m - u);
        }
        src_kind = Src::Own;
    }
    if m * t.row_w != n * ew.k as usize {
        return Err(EngineError::EngramShape);
    }
    if prof {
        let d = lap(e, eh, &mut tq);
        eh.p_rows += d;
    }
    match src_kind {
        Src::Ahead(l) => upload(
            e,
            ch.eb,
            &eh.ahead_rows[l][..m * t.row_w],
            m * t.row_w * 2,
        )?,
        Src::AheadSub(l) => {
            let off = (ch.start - eh.ahead_start) * k * t.row_w;
            upload(
                e,
                ch.eb,
                &eh.ahead_rows[l][off..off + m * t.row_w],
                m * t.row_w * 2,
            )?;
        }
        Src::Own => upload(e, ch.eb, &eh.rows[..m * t.row_w], m * t.row_w * 2)?,
    }
    if prof {
        let d = lap(e, eh, &mut tq);
        eh.p_upload += d;
    }
    mm(e, ch, &ew, ch.eb, ew.k as usize, ch.ek, OutType::Fp32, ew.n as usize)?;
    if prof {
        let d = lap(e, eh, &mut tq);
        eh.p_mm += d;
    }
    // 2D (model.py esum): this node's columns of its rank's projection; the quarters give both ranks' whole ones
    let en = ew.n as usize;
    e.comm
        .all_gather(ch.ek, ch.ekg, n * en, DataType::F32, e.s)?;
    if prof {
        let d = lap(e, eh, &mut tq);
        eh.p_x += d;
    }
    if e.world != 2 {
        // Comm.sum of more ranks: acc += g[r]
        return Err(EngineError::UnsupportedTopology);
    }
    e.ops
        .add2_bf16(e.s, ch.ekg, ch.ekg + (n * en * 4) as u64, ch.kv, n * en)?;
    let l = tri_basic::engram_gate(
        e.t,
        ch.h,
        ch.kv,
        lay.engram_qk,
        ch.h_alt,
        c.eps,
        n,
        c.hidden as usize,
    );
    e.run_triton(&l)?;
    let h_out = ch.h_alt;
    swap_streams(ch, h_out);
    // image spans take no Engram contribution: their rows keep the streams they came with (engram_mask)
    let rowb = c.hc_mult as usize * c.hidden as usize * 2;
    for sp in &ch.spans {
        let Some(o) = overlap(*sp, ch.start, n) else {
            continue;
        };
        e.ops.copy_rows(
            e.s,
            ch.h_alt + (o[0] * rowb) as u64,
            rowb,
            ch.h + (o[0] * rowb) as u64,
            rowb,
            rowb,
            o[1] - o[0],
        )?;
    }
    if prof {
        let d = lap(e, eh, &mut tq);
        eh.p_gate += d;
        eh.p_calls += 1;
    }
    Ok(())
}

/// A profile's clock after the stream drains (prompt Engram split).
fn pstamp(e: &Engine<'_>, eh: &EngramHost) -> u64 {
    let _ = e.s.synchronize();
    match eh.io {
        Some(()) => std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0),
        None => 0,
    }
}

fn lap(e: &Engine<'_>, eh: &EngramHost, t: &mut u64) -> u64 {
    let now = pstamp(e, eh);
    let prev = *t;
    *t = now;
    now - prev
}

/// Rows `flat` of table `t` decoded to bf16 into `rows` (`[flat.len(), row_w]`): with `dedup` on (the default,
/// TF_DSV41_ENGRAM_DEDUP) the ids are deduplicated (sorted unique, each checked against the table's rows) so every
/// distinct row is read and decoded once, then expanded to the positions in `flat` order; `uniq_ids`
/// (`[flat.len()]`), `w`/`s` (the FP8 rows read) and `urows` (the decoded unique rows, `[flat.len(), row_w]`) are
/// scratch buffers owned by the caller. With no duplicate the rows are read and decoded in `flat` order straight
/// into `rows`. With `dedup` off every position's row is read and decoded in `flat` order as before the dedup.
/// Returns the number of rows read (`flat.len()` with `dedup` off), for the caller's dedup stats log.
#[allow(clippy::too_many_arguments)]
fn engram_rows_fill(
    t: Table,
    flat: &[i64],
    uniq_ids: &mut [i64],
    w: &mut [u8],
    s: &mut [u8],
    urows: &mut [u16],
    rows: &mut [u16],
    aio: Option<&mut Aio>,
    pool: &mut Pool,
    dedup: bool,
) -> Result<usize, EngineError> {
    let m = flat.len();
    if !dedup {
        engram_gather(
            t,
            flat,
            &mut w[..m * t.row_w],
            &mut s[..m * t.row_s],
            aio,
            pool,
        )?;
        engram::decode_rows(
            &w[..m * t.row_w],
            &s[..m * t.row_s],
            &mut rows[..m * t.row_w],
            m,
            t.row_w,
            t.row_s,
            8,
        );
        return Ok(m);
    }
    let u = engram::dedup_ids(&t, flat, &mut uniq_ids[..m])?;
    if u == m {
        engram_gather(t, flat, &mut w[..m * t.row_w], &mut s[..m * t.row_s], aio, pool)?;
        engram::decode_rows(
            &w[..m * t.row_w],
            &s[..m * t.row_s],
            &mut rows[..m * t.row_w],
            m,
            t.row_w,
            t.row_s,
            8,
        );
        return Ok(u);
    }
    let ids = &uniq_ids[..u];
    engram_gather(t, ids, &mut w[..u * t.row_w], &mut s[..u * t.row_s], aio, pool)?;
    engram::decode_rows(
        &w[..u * t.row_w],
        &s[..u * t.row_s],
        &mut urows[..u * t.row_w],
        u,
        t.row_w,
        t.row_s,
        8,
    );
    engram::expand_rows(
        flat,
        ids,
        &urows[..u * t.row_w],
        &mut rows[..m * t.row_w],
        t.row_w,
    )?;
    Ok(u)
}

/// `ids` of table `t` into `out_w` / `out_s`: by the prompt's AIO ring when it is open, else by the pool.
fn engram_gather(
    t: Table,
    ids: &[i64],
    out_w: &mut [u8],
    out_s: &mut [u8],
    aio: Option<&mut Aio>,
    pool: &mut Pool,
) -> Result<(), EngineError> {
    match aio {
        Some(aio) => aio_gather(aio, t, ids, out_w, out_s),
        None => Ok(pool.gather(t, ids, out_w, out_s)?),
    }
}

/// A chunk's rows `ids` of table `t` by AIO (the pool's bytes, at ~0.07 s for 24,576 rows where the pool's preads take
/// ~0.5 s on one GB10 node): batches of a quarter of the ring's slots (two reads a row), all submitted (a submit reaps
/// while the ring is full), then waited for in order.
///
/// The Rust `Aio` keeps its slot count private, so the batch starts at the whole row set and halves on `TooManyRows`
/// (the start call checks before submitting); the first accepted batch size is then kept.
fn aio_gather(
    aio: &mut Aio,
    t: Table,
    ids: &[i64],
    out_w: &mut [u8],
    out_s: &mut [u8],
) -> Result<(), EngineError> {
    let mut per = ids.len().max(1);
    let mut batch: Vec<u64> = Vec::new();
    let mut at = 0usize;
    while at < ids.len() {
        if batch.len() == 64 {
            for id in batch.drain(..) {
                let _ = aio.wait(id);
            }
            return Err(EngineError::TooManyRows);
        }
        let n = per.min(ids.len() - at);
        match aio.start(
            t,
            &ids[at..at + n],
            &mut out_w[at * t.row_w..at * t.row_w + n * t.row_w],
            &mut out_s[at * t.row_s..at * t.row_s + n * t.row_s],
        ) {
            Ok(id) => {
                batch.push(id);
                at += n;
            }
            Err(engram_io::EngramIoError::TooManyRows) if n > 1 => {
                per = n / 2;
            }
            Err(e) => {
                for id in batch.drain(..) {
                    let _ = aio.wait(id);
                }
                return Err(EngineError::EngramIo(e));
            }
        }
    }
    for (i, id) in batch.iter().enumerate() {
        if let Err(e) = aio.wait(*id) {
            for rest in &batch[i + 1..] {
                let _ = aio.wait(*rest);
            }
            return Err(EngineError::EngramIo(e));
        }
    }
    Ok(())
}

/// The decoder's bounded replay at its first layer (_forward_k's `replay`, CED's prefill): the layer's attention mixes
/// (the pending MoE post fused in) and its kv-source update over every row of the chunk, then the chunk cut to its rows
/// at positions >= replay, the streams and their pre copied down (h[first:], pre[first:]) and their positions uploaded
/// (pos[first:]). The decoder layers then run on those rows with no window key before replay and this layer's update
/// done. False: an encoder-only chunk (no row at or past replay), which ends here.
pub fn replay_cut(
    e: &Engine<'_>,
    ch: &mut Chunk,
    cs: &Caches,
    sh: &mut Shared,
    li: usize,
    replay: usize,
    host_pos: &[i64],
) -> Result<bool, EngineError> {
    attn_mixes(e, ch, li)?;
    if e.w.layers[li].comp_wkv.is_none() {
        return Err(EngineError::NoKvSource);
    }
    kv_source_update(e, ch, cs, sh, li)?;
    let first = ch.start.max(replay) - ch.start;
    if first >= ch.n {
        return Ok(false);
    }
    if first == 0 {
        return Ok(true);
    }
    let c = e.c;
    let n = ch.n - first;
    let row_h = c.hc_mult as usize * c.hidden as usize * 2;
    e.ops.copy_rows(
        e.s,
        ch.h + (first * row_h) as u64,
        row_h,
        ch.h_alt,
        row_h,
        row_h,
        n,
    )?;
    std::mem::swap(&mut ch.h, &mut ch.h_alt);
    let row_p = c.hc_mult as usize * 4;
    e.ops.copy_rows(
        e.s,
        ch.pre + (first * row_p) as u64,
        row_p,
        ch.pre_f,
        row_p,
        row_p,
        n,
    )?;
    std::mem::swap(&mut ch.pre, &mut ch.pre_f);
    ch.start += first;
    ch.n = n;
    // pos[first:] into the chunk's own buffer (256-byte aligned), not a view first * 8 bytes in: with first odd the view
    // sits 8 bytes off 16, an alignment the kit's ring-mode attention has no kernel for (MissingTritonVariant on a
    // resumed image prompt). The same positions, written in the stream's order after this layer's reads of the old ones.
    upload(e, ch.pos0, &host_pos[first..], n * 8)?;
    ch.pos = ch.pos0;
    Ok(true)
}

/// DSpark tap j (_forward_k at a tap layer): a pending MoE gather posted into the streams first (hc_post, not fused),
/// then h.to(fp32).mean(1).to(bf16) into tap j's rows.
pub fn tap(e: &Engine<'_>, ch: &mut Chunk, j: usize) -> Result<(), EngineError> {
    let c = e.c;
    if ch.pending {
        let l = tri_basic::hc_post_rs(
            e.t,
            ch.gm,
            ch.gm_rs,
            ch.h,
            ch.post,
            ch.comb,
            ch.h,
            e.world,
            ch.n,
            c.hidden as usize,
        );
        e.run_triton(&l)?;
        ch.pending = false;
    }
    e.exact.hc_mean4(
        e.s,
        ch.h,
        ch.taps + (j * ch.cap * c.hidden as usize * 2) as u64,
        c.hidden as usize,
        ch.n,
        c.hidden as usize,
    )?;
    Ok(())
}

/// Tap j's rows (bf16 [n, D]).
pub fn tap_rows(e: &Engine<'_>, ch: &Chunk, j: usize) -> u64 {
    ch.taps + (j * ch.cap * e.c.hidden as usize * 2) as u64
}

/// The head on the chunk's last row (_forward_k without all_logits): the pending MoE post, collapse_norm of the row with
/// its pre, the head's columns (one row through the head's own group, fp32) and their gather: head_g holds the
/// prompt's logits, the ranks' columns in rank order.
pub fn head(e: &Engine<'_>, ch: &mut Chunk) -> Result<(), EngineError> {
    let c = e.c;
    let n = ch.n;
    if ch.pending {
        let l = tri_basic::hc_post_rs(
            e.t,
            ch.gm,
            ch.gm_rs,
            ch.h,
            ch.post,
            ch.comb,
            ch.h,
            e.world,
            n,
            c.hidden as usize,
        );
        e.run_triton(&l)?;
        ch.pending = false;
    }
    let hc = c.hc_mult as usize;
    let last_h = ch.h + ((n - 1) * hc * c.hidden as usize * 2) as u64;
    let last_pre = ch.pre + ((n - 1) * hc * 4) as u64;
    let l = tri_basic::collapse_norm(
        e.t,
        last_h,
        last_pre,
        e.w.norm,
        ch.head_x,
        c.eps,
        1,
        c.hidden as usize,
    );
    e.run_triton(&l)?;
    let hl = e.w.head;
    mm_rows(
        e,
        ch,
        1,
        &hl,
        ch.head_x,
        c.hidden as usize,
        ch.head_l,
        OutType::Fp32,
        hl.n as usize,
    )?;
    e.comm
        .all_gather(ch.head_l, ch.head_g, hl.n as usize, DataType::F32, e.s)?;
    Ok(())
}

/// A layer's end: the MoE's gather is pending (the next layer's attention mixes post it) and the FFN's pre_out is the
/// next layer's pre (_forward_k's `pre, pre_f = pre_f, pre`).
pub fn end_layer(ch: &mut Chunk) {
    ch.pending = true;
    std::mem::swap(&mut ch.pre, &mut ch.pre_f);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hd_pow_minus_half_as_the_served_build_passes_it() {
        assert_eq!(scale(512).to_bits(), 0x3d3504f3);
    }

    #[test]
    fn overlap_is_relative_to_the_chunk() {
        let sp = Span {
            at: 100,
            len: 10,
            row: 3,
        };
        assert_eq!(overlap(sp, 0, 100), None);
        assert_eq!(overlap(sp, 100, 10), Some([0, 10]));
        assert_eq!(overlap(sp, 95, 10), Some([5, 10]));
        assert_eq!(overlap(sp, 105, 20), Some([0, 5]));
        assert_eq!(overlap(sp, 110, 5), None);
        assert_eq!(overlap(sp, 90, 15), Some([10, 15]));
    }

    #[test]
    fn split_env_parse() {
        let cfg = |raw: Option<&str>| {
            tf_config::EngineConfig::from_env(|name| {
                if name == "TF_DS_IDX_SPLIT" {
                    raw.map(str::to_string)
                } else {
                    None
                }
            })
        };
        assert_eq!(split_from(&cfg(None).unwrap()), None);
        assert_eq!(split_from(&cfg(Some("0")).unwrap()), None);
        assert_eq!(
            split_from(&cfg(Some("1")).unwrap()),
            Some(idx_split::DEFAULT_MIN)
        );
        assert_eq!(split_from(&cfg(Some("4096")).unwrap()), Some(4096));
        assert!(cfg(Some("")).is_err());
        assert!(cfg(Some("x")).is_err());
    }

    #[test]
    fn engram_rows_fill_dedups_reads_and_expands_like_decoding_every_position() {
        use crate::engram_io::test_support::{write_packed, TempDir};
        const ROWS: usize = 32;
        const ROW_W: usize = 256;
        const ROW_S: usize = 8;
        let tmp = TempDir::new("engram-fill");
        let mut data = Vec::with_capacity(ROWS * (ROW_W + ROW_S));
        for r in 0..ROWS {
            for j in 0..ROW_W {
                data.push(((r * 13 + j * 7) % 251) as u8);
            }
            for k in 0..ROW_S {
                data.push((100 + (r + k) % 40) as u8);
            }
        }
        write_packed(&tmp.path, 3, ROWS, ROW_W, ROW_S, &data);
        let tables = Tables::open(&tmp.path, 0, 1).unwrap();
        let t = *tables.layers.get(&3).unwrap();
        let mut pool = Pool::init(3).unwrap();
        let decode_all = |ids: &[i64]| -> Vec<u16> {
            let mut out = vec![0u16; ids.len() * ROW_W];
            for (f, &id) in ids.iter().enumerate() {
                let rec = &data[id as usize * (ROW_W + ROW_S)..][..ROW_W + ROW_S];
                engram::decode_row(
                    &rec[..ROW_W],
                    &rec[ROW_W..],
                    &mut out[f * ROW_W..(f + 1) * ROW_W],
                );
            }
            out
        };
        for ids in [
            // a chunk's size: 8192 positions from 24 ids (structured repeats)
            (0..8192)
                .map(|f| ((f * 5 + f / 3) % 24) as i64)
                .collect::<Vec<_>>(),
            // no duplicates
            vec![7i64, 0, 31, 12, 19, 3],
            // one id repeated
            vec![5i64; 9],
        ] {
            let m = ids.len();
            let mut uniq_ids = vec![0i64; m];
            let u = engram::dedup_ids(&t, &ids, &mut uniq_ids).unwrap();
            if m == 8192 {
                assert!(u <= 24, "{u} unique of {m}");
            }
            let mut w = vec![0u8; m * ROW_W];
            let mut s = vec![0u8; m * ROW_S];
            let mut urows = vec![0u16; m * ROW_W];
            let mut rows = vec![0u16; m * ROW_W];
            let u = engram_rows_fill(
                t,
                &ids,
                &mut uniq_ids,
                &mut w,
                &mut s,
                &mut urows,
                &mut rows,
                None,
                &mut pool,
                true,
            )
            .unwrap();
            assert_eq!(u, engram::dedup_ids(&t, &ids, &mut vec![0i64; m]).unwrap());
            assert_eq!(rows, decode_all(&ids));
            // dedup off: every position's row read and decoded in order, same bf16 result, no dedup
            let mut w = vec![0u8; m * ROW_W];
            let mut s = vec![0u8; m * ROW_S];
            let mut urows = vec![0u16; m * ROW_W];
            let mut rows = vec![0u16; m * ROW_W];
            let u = engram_rows_fill(
                t,
                &ids,
                &mut uniq_ids,
                &mut w,
                &mut s,
                &mut urows,
                &mut rows,
                None,
                &mut pool,
                false,
            )
            .unwrap();
            assert_eq!(u, m);
            assert_eq!(rows, decode_all(&ids));
        }
        // an id outside the shard is refused before any read
        let ids = [0i64, ROWS as i64];
        let mut uniq_ids = [0i64; 2];
        let mut w = vec![0u8; 2 * ROW_W];
        let mut s = vec![0u8; 2 * ROW_S];
        let mut urows = vec![0u16; 2 * ROW_W];
        let mut rows = vec![0u16; 2 * ROW_W];
        assert!(matches!(
            engram_rows_fill(
                t,
                &ids,
                &mut uniq_ids,
                &mut w,
                &mut s,
                &mut urows,
                &mut rows,
                None,
                &mut pool,
                true,
            ),
            Err(EngineError::EngramIo(engram_io::EngramIoError::RowOutOfRange))
        ));
        pool.deinit();
        tables.close();
    }

    #[test]
    fn counter_of_finds_words() {
        let mut ch = Chunk::default();
        ch.counters[0] = Counter {
            words: 7,
            ptr: 0x1000,
        };
        ch.n_counters = 1;
        let l = Linear {
            words: 7,
            ..Linear::default()
        };
        assert_eq!(counter_of(&ch, &l).unwrap(), 0x1000);
        let missing = Linear {
            words: 8,
            ..Linear::default()
        };
        assert!(matches!(
            counter_of(&ch, &missing),
            Err(EngineError::NoCounters)
        ));
    }
}
