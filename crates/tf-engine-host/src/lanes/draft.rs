//! The DSpark drafter of the served lane's concurrent decoder (dspark.py's Drafter, DraftPool and BatchDraftGraph as
//! multi.py runs them) on one TP rank: the streams' window rings in one pool, the target's taps absorbed into them
//! (absorb after a prompt chunk; absorb_many of every drafting stream's window rows after a round's forward, the served
//! TF_DS_EAGER_ABSORB), and N streams' drafts and confidences from one pass: BatchDraftGraph._body with
//! TF_DS_DRAFT_FUSED and the hc switch (the three stages, each sublayer's post fused into the next mixes; q's RMSNorm
//! writing wq_b's rotated rows and q's RoPE in wq_b's epilogue; the block rows' keys normed and roped, stored nowhere;
//! the sparse attention over the stream's 128 newest absorbed positions and its own block rows; wo_a's epilogue
//! rotating wo_b's rows; the MoE at top 3 of the routed experts and the shared one), the Markov loop (markov.py: the
//! vocabulary split over the ranks, the bias rows of 256 frequent tokens cached, each step's bests gathered) and the
//! confidence head (one fp32 GEMV as torch issues it).
//!
//! TP2 only: the Zig engine branches on `e.two` (the four-node 2D split, draft2d.zig) and the RDMA neighbor gather;
//! those fields do not exist in this port, so the non-2D branch is taken (the plain NCCL all-gather and
//! `tri_markov::Markov`). The served L2 prefetch forks move no bytes and are left out; the RDMA gathers are NCCL
//! all-gathers (the same bytes).
//!
//! Mirrors `families/dsv41/draft.zig`.

use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::c_void;

use crate::cuda_abi::CaptureMode;
use crate::cuda_runtime::{self, Event, Exec, Stream};
use crate::dsv41_sampling;
use crate::engine::EngineError;
use crate::environment;
use crate::exl3_experts;
use crate::exl3_linear::{self, DType};
use crate::l2pf::{self, Mode, Site, Table};
use crate::markov_tokens;
use crate::prompt::{self, Arena, Chunk, Engine};
use crate::serve_knobs;
use crate::tri;
use crate::tri_attn;
use crate::tri_basic;
use crate::tri_hc;
use crate::tri_markov;
use crate::tri_norm;
use crate::weights;

pub use crate::draft_plan::{
    choose_k, depth, draft_ms, pass_steps, Pool, DEFAULT_STREAMS, MAX_ABSORB, MAX_BLOCK, MAX_ROWS,
    MAX_STAGES, MAX_STREAMS, PICK_PAD, RING_EXTRA, ROUND_MS,
};

// The constants (MAX_STREAMS, DEFAULT_STREAMS, MAX_ROWS, PICK_PAD, RING_EXTRA, MAX_STAGES, MAX_BLOCK, MAX_ABSORB,
// ROUND_MS, draft_ms) and the pure planning functions (depth, pass_steps, choose_k) are re-exported from draft_plan.

/// `Pool` is the draft pool (`draft_plan::Pool`): one ring plane a stage, bf16 [slots * ring, head_dim]; slot s's rows
/// [s * ring, (s + 1) * ring). Positions below `absorbed[s]` are in slot s's rings.
impl Pool {
    /// Zeros (torch.zeros), as the served pool starts.
    pub fn init(e: &Engine<'_>, a: &mut Arena<'_>, slots: usize) -> Result<Pool, EngineError> {
        let ds = e.w.dspark.as_ref().ok_or(EngineError::NoDrafter)?;
        if ds.blocks.len() > MAX_STAGES || slots > MAX_STREAMS {
            return Err(EngineError::DrafterTooLarge);
        }
        let mut p = Pool::new(
            ds.blocks.len(),
            slots,
            e.c.window as usize,
            e.c.head_dim as usize,
        )
        .map_err(|_| EngineError::DrafterTooLarge)?;
        for j in 0..p.stages {
            let bytes = p.plane_bytes();
            p.rings[j] = a.take(bytes)?;
            prompt::fill(e, p.rings[j], 0, bytes)?;
        }
        Ok(p)
    }
}

/// The points of a pass a checker sees, in the order the served build's recorder takes them (stage j: layer
/// layers + j): each stage's attention input rows and its stage's ring plane, its partial and gather, the MoE's input
/// rows, partial and gather; the streams and pre after the stages; the head's logits (this rank's columns); the drafts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Point {
    AttnIn,
    AttnRing,
    AttnOut,
    AttnGather,
    MoeIn,
    MoeOut,
    MoeGather,
    StagesH,
    StagesPre,
    Local,
    Markov,
}

/// A checker of a pass's buffers between its steps (synchronized first by the checker): false stops the pass.
#[derive(Clone, Copy)]
pub struct Probe {
    pub ctx: *mut c_void,
    pub at: fn(*mut c_void, Point, usize, u64) -> Result<bool, EngineError>,
}

impl Probe {
    fn check(pb: Option<Probe>, what: Point, stage: usize, dev: u64) -> Result<(), EngineError> {
        let Some(p) = pb else { return Ok(()) };
        if !(p.at)(p.ctx, what, stage, dev)? {
            return Err(EngineError::DraftMismatch);
        }
        Ok(())
    }
}

/// An absorb_many item: a drafting stream's slot, its window rows' taps (bf16 [n, taps * D], contiguous rows) and the
/// window's first position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Item {
    pub slot: usize,
    pub taps: u64,
    pub n: usize,
    pub start: usize,
}

/// The per-step gather of the Markov loop's bests: [world, rows, 4] fp32 into dst.
pub struct MarkovGather<'a, 'e> {
    pub e: &'a Engine<'e>,
    pub dst: u64,
}

impl MarkovGather<'_, '_> {
    pub fn run(&self, send: u64, rows: usize) -> Result<u64, EngineError> {
        self.e.gather_f32(send, self.dst, rows * 4)?;
        Ok(self.dst)
    }
}

/// The drafter pass's CUDA graphs (BatchDraftGraph), one a (streams, steps): every pointer it reads is a fixed
/// buffer and every per-pass value (ids, positions, slots, the pick lists) is uploaded ahead of the replay.
pub struct PassGraphs {
    pub map: HashMap<Key, Exec<'static>>,
}

impl PassGraphs {
    pub fn new() -> PassGraphs {
        PassGraphs {
            map: HashMap::new(),
        }
    }

    pub fn deinit(&mut self) {
        self.map.clear();
    }

    /// Drops every captured pass graph (a failed device launch re-captures the host path).
    pub fn clear(&mut self) {
        self.map.clear();
    }

    pub fn count(&self) -> usize {
        self.map.len()
    }

    fn run(
        &mut self,
        dr: &Drafter<'_>,
        e: &Engine<'_>,
        ch: &Chunk,
        pool: &Pool,
        n_streams: usize,
        steps: usize,
    ) -> Result<(), EngineError> {
        let key = Key {
            streams: n_streams as u32,
            steps: steps as u32,
        };
        if let Some(x) = self.map.get(&key) {
            x.launch_on(e.s)?;
            return Ok(());
        }
        cuda_runtime::begin_capture(e.s, CaptureMode::ThreadLocal)?;
        if let Err(err) = dr.body(e, ch, pool, n_streams, steps, None) {
            if let Ok(graph) = cuda_runtime::end_capture(e.s) {
                drop(graph);
            }
            return Err(err);
        }
        let graph = cuda_runtime::end_capture(e.s)?;
        let exec = graph.instantiate()?;
        drop(graph);
        // SAFETY: every graph is created from the engine's driver, which outlives the drafter (the caller deinits the
        // PassGraphs before the driver drops); Exec holds that reference only for its Drop (cuGraphExecDestroy).
        let exec: Exec<'static> = unsafe { std::mem::transmute::<Exec<'_>, Exec<'static>>(exec) };
        self.map.insert(key, exec);
        self.map.get(&key).expect("just inserted").launch_on(e.s)?;
        Ok(())
    }
}

/// The key of a pass graph: its streams and steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    pub streams: u32,
    pub steps: u32,
}

/// The device path a pass takes: the host Markov loop, the native candidate chain, or the full-vocab chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftPath {
    Host,
    Chain,
    Full,
}

/// The device draft-chain state (`dspark_dev.zig`'s `Dev`/`Chain` + `initFull`/`initMarkovFp8`): the arena buffers,
/// the knobs and the symbol availability the pass chooses its path with.
pub struct DraftDev {
    pub chain_enabled: bool,
    pub chain_cuda: bool,
    pub chain_ok: bool,
    pub full_ok: bool,
    pub fp8_on: bool,
    pub nuc_ok: bool,
    pub full_nuc_gamma: f64,
    pub mk_full: u8,
    pub world: usize,
    pub k: usize,
    pub v: usize,
    pub vocab: usize,
    pub vocab_lo: usize,
    pub rank: usize,
    pub hidden: usize,
    pub rows_max: usize,
    pub cand_send: u64,
    pub cand_gather: u64,
    pub cand_scr: u64,
    pub chain_slots: u64,
    pub chain_out: u64,
    pub anchor_scores: u64,
    pub full_params: u64,
    pub full_part: u64,
    pub full_local: u64,
    pub full_gath: u64,
    pub full_nuc_part: u64,
    pub full_nuc_local: u64,
    pub full_nuc_gath: u64,
    pub full_row_ids: u64,
    pub full_pos: u64,
    /// `markov_head` converted from the checkpoint's F16 to bf16 (the Zig's `named.dspark` does this at load; the
    /// device kernels read w2 as bf16 while the host Markov loop reads it as fp16).
    pub mk_w2_bf16: u64,
    pub mk_w2_fp8: u64,
    pub mk_w2_scales: u64,
}

/// The drafter's buffers and the Markov loop's state, and the last pass's drafts and confidences.
pub struct Drafter<'a> {
    pub ds: weights::DSpark,
    pub n: usize, // a stream's block rows: [token, noise x (n - 1)]
    pub noise: i64,
    pub topk: usize,
    pub slots_moe: usize, // the MoE's slots a row: top-k routed and the shared expert
    pub taps_w: usize, // the taps' row width: taps * D
    // the pass's index rows (int64, max_rows a row: ids, positions, window positions, ring bases, zeros, -1), bidx
    // [max_rows, n] (each row's stream's block rows; a single-split pass's padded to 16 columns of -1), wlo int64 [1] =
    // 0 (Model._zero)
    pub rows: u64,
    pub bidx: u64,
    pub wlo: u64,
    // the streams and the mHC state
    pub h: u64,
    pub h_alt: u64,
    pub x: u64,
    pub part: u64,
    pub pre: u64,
    pub pre_a: u64,
    pub pre_f: u64,
    pub post: u64,
    pub comb: u64,
    // attention
    pub qa: u64,
    pub ykv: u64,
    pub qr: u64,
    pub xhq: u64, // fp16 [R, q_lora]: wq_b's rotated input rows (the RMSNorm writes them)
    pub q: u64,
    pub kvb: u64, // bf16 [R, head_dim]: the block rows' keys
    pub o: u64,
    pub pm_: u64,
    pub pl_: u64,
    pub po_: u64,
    pub u: u64,
    pub xb: u64, // fp16 [R, wo_b.k]: wo_b's rotated input rows (wo_a's epilogue writes them)
    pub pa: u64,
    pub ga: u64,
    pub pa_bf16: u64, // bf16 [R, D]: the attention partial rounded (TF_DSV41_GATHER_BF16)
    pub ga_bf16: u64, // bf16 [world, R, D]: its bf16 gather
    // MoE
    pub gl: u64,
    pub xf: u64, // fp32 [R, D]: a wide pass's rows for the gate's cuBLAS matmul
    pub gate_f: [u64; MAX_STAGES], // fp32 [experts, D]: each stage's gate widened (gate_w.float())
    pub pick: u64,
    pub mw: u64,
    pub pm: u64,
    pub gm: u64,
    pub pm_bf16: u64, // bf16 [R, D]: the MoE partial rounded (TF_DSV41_GATHER_BF16)
    pub gm_bf16: u64, // bf16 [world, R, D]: its bf16 gather
    pub xsd: exl3_experts::DecodeScratch,
    pub xs: exl3_experts::Scratch, // a pass of EXACT_ROWS rows or more (13+ streams): the chunk path on a scratch of its own (d48)
    // the head
    pub xc: u64, // bf16 [R, D]: the collapsed streams (pre-norm: the confidence head reads them)
    pub xn: u64,
    pub local: u64, // fp32 [R, this rank's vocabulary columns]
    // the Markov loop
    pub mk: tri_markov::Markov,
    pub msc: tri_markov::Scratch,
    pub mg: u64, // fp32 [world, max_streams, 4]: a step's gathered bests
    pub out: u64, // int64 [max_streams, n + 1]: each stream's last token, then its drafts
    // the confidence head
    pub embs: u64, // bf16 [max_rows, rank]: the Markov embedding rows of the tokens each step read
    pub xcf: u64, // fp32 [max_rows, D]
    pub ef: u64, // fp32 [max_rows, rank]
    pub conf_in: u64, // fp32 [max_rows, D + rank]
    pub confw: u64, // fp32 [D + rank]: the head's weight widened (conf.float())
    pub conf: u64, // fp32 [max_rows]
    // absorbs: the taps rows (one item's or the items' cat), main_proj's rows, main_x, each stage's wkv rows, the
    // keys' normed rows (kv_norm_rope's out, not read), positions and ring rows
    pub at: u64,
    pub ay: u64,
    pub ax: u64,
    pub ak: [u64; MAX_STAGES],
    pub ao: u64,
    pub apos: u64,
    pub arows: u64,
    // the pass's graphs (BatchDraftGraph: one a streams and steps; null: eager)
    pub graphs: Option<*mut PassGraphs>,
    // the device draft chain / full-vocab chain state (None: the host path)
    pub dev: Option<DraftDev>,
    /// A device launch failed: the host path from here on.
    pub dev_off: bool,
    /// The proposal calibration (alpha/beta Markov-score scales, draft top_p override).
    pub cal: dsv41_sampling::ProposalCal,
    // TF_DSV41_L2PF + DS_L2PF_MASK: the draft pass's paced sites' side stream, events and tables
    pub pf: Option<Stream<'a>>,
    pub pf_fork: Option<Event<'a>>,
    pub pf_join: Option<Event<'a>>,
    pub pf_out: Cell<bool>,
    pub pf_sites: Vec<l2pf::Sites>,
    pub pf_head: Table,
    // the last pass on the host: each stream's drafts and confidences (`steps` of them)
    pub streams: usize,
    pub steps: usize,
    pub drafts: [[i64; MAX_BLOCK]; MAX_STREAMS],
    pub confs: [[f32; MAX_BLOCK]; MAX_STREAMS],
}

impl<'a> Drafter<'a> {
    /// Every buffer for passes of up to max_rows rows and absorbs of up to a ring of rows; the Markov loop's cached
    /// bias rows (Markov.fill, at load as served) for rank s.rank of s.world.
    pub fn init(
        e: &Engine<'a>,
        a: &mut Arena<'_>,
        sp: tri_markov::Split,
    ) -> Result<Drafter<'a>, EngineError> {
        let c = e.c;
        let ds = e.w.dspark.clone().ok_or(EngineError::NoDrafter)?;
        if ds.blocks.len() > MAX_STAGES
            || c.dspark_block as usize > MAX_BLOCK
            || c.dspark_block == 0
        {
            return Err(EngineError::DrafterTooLarge);
        }
        let d = c.hidden as usize;
        let hc = c.hc_mult as usize;
        let hd = c.head_dim as usize;
        let r = MAX_ROWS;
        let b0 = &ds.blocks[0];
        let hl = b0.wq_b.n as usize / hd; // the blocks' heads (TP2's on a 2D node too: TP2 inside the pair)
        let n = c.dspark_block as usize;
        let noise = c.dspark_noise_token as i64;
        let topk = c.dspark_topk as usize;
        let slots_moe = topk + 1;
        let taps_w = c.dspark_targets.len() * d;
        let rows = a.take(6 * r * 8)?;
        let bidx = a.take(r * PICK_PAD * 8)?;
        let wlo = a.take(8)?;
        prompt::fill(e, wlo, 0, 8)?;
        let h = a.take(r * hc * d * 2)?;
        let h_alt = a.take(r * hc * d * 2)?;
        let x = a.take(r * d * 2)?;
        let part = a.take(r * tri_basic::HC_BLOCKS * 32 * 4)?;
        let pre = a.take(r * hc * 4)?;
        let pre_a = a.take(r * hc * 4)?;
        let pre_f = a.take(r * hc * 4)?;
        let post = a.take(r * hc * 4)?;
        let comb = a.take(r * hc * hc * 4)?;
        let qa = a.take(r * b0.wq_a.n as usize * 2)?;
        let ykv = a.take(r * hd * 2)?;
        let qr = a.take(r * b0.wq_a.n as usize * 2)?;
        let xhq = a.take(r * b0.wq_b.k as usize * 2)?;
        let q = a.take(r * hl * hd * 2)?;
        let kvb = a.take(r * hd * 2)?;
        let o = a.take(r * hl * hd * 2)?;
        let pm_ = a.take(r * hl * tri_attn::ATTN_SPLITS * 4)?;
        let pl_ = a.take(r * hl * tri_attn::ATTN_SPLITS * 4)?;
        let po_ = a.take(r * hl * tri_attn::ATTN_SPLITS * hd * 4)?;
        let u = a.take(r * b0.groups as usize * b0.wo_a[0].n as usize * 2)?;
        let xb = a.take(r * b0.wo_b.k as usize * 2)?;
        let pa = a.take(r * d * 4)?;
        let ga = a.take(e.world * r * d * 4)?;
        let pa_bf16 = a.take(r * d * 2)?;
        let ga_bf16 = a.take(e.world * r * d * 2)?;
        let ne = b0.experts.count as usize - 1;
        let gl = a.take((16 * (d / 256)).max(r) * ne * 4)?;
        let xf = a.take(r * d * 4)?;
        let mut gate_f = [0u64; MAX_STAGES];
        for (j, lay) in ds.blocks.iter().enumerate() {
            gate_f[j] = a.take(ne * d * 4)?;
            e.ops
                .f16_to_f32(e.s, lay.gate_w, gate_f[j], ne * d)?;
        }
        let pick = a.take(r * slots_moe * 4)?;
        let mw = a.take(r * slots_moe * 4)?;
        let pm = a.take(r * d * 4)?;
        let gm = a.take(e.world * r * d * 4)?;
        let pm_bf16 = a.take(r * d * 2)?;
        let gm_bf16 = a.take(e.world * r * d * 2)?;
        // Model._moe_scratch(("moe", top-k + 1, the stages' experts, decode)): one decode scratch of their own
        let xsd = prompt::decode_scratch(e, a, &b0.experts, slots_moe)?;
        let xs = {
            let ex = &b0.experts;
            let sz = exl3_experts::Scratch::sizes(
                r,
                slots_moe,
                ex.dims as usize,
                ex.width as usize,
                ex.count as usize,
            );
            let mut xs = exl3_experts::Scratch {
                rows: r,
                slots: slots_moe,
                ..Default::default()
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
            xs
        };
        let xc = a.take(r * d * 2)?;
        let xn = a.take(r * d * 2)?;
        let local = a.take(r * e.w.head.n as usize * 4)?;
        // the Markov loop: every token's slot -1 (none), then the cached rows of the first 256 frequent tokens
        let none = a.take(c.vocab as usize * 4)?;
        prompt::fill32(e, none, 0xffff_ffff, c.vocab as usize)?;
        let mut mk = tri_markov::Markov::init(c, sp, ds.markov_head, ds.markov_embed, none)?;
        let k = markov_tokens::CACHED.len();
        let tok = a.take(k * 8)?;
        prompt::upload(e, tok, &markov_tokens::CACHED, k * 8)?;
        let cache = a.take(k * mk.cols * 2)?;
        let slot = a.take(c.vocab as usize * 4)?;
        {
            let mut host = vec![-1i32; c.vocab as usize];
            for (j, &t) in markov_tokens::CACHED.iter().enumerate() {
                host[t as usize] = j as i32;
            }
            prompt::upload(e, slot, &host, c.vocab as usize * 4)?;
            e.s.synchronize()?; // (the host table is freed next)
        }
        let fill_launches = mk.fill(e.t, tok, k, cache, slot)?;
        e.run_triton_all(&fill_launches)?;
        let msc = tri_markov::Scratch {
            pv: a.take(MAX_STREAMS * mk.n_part * 4)?,
            pi: a.take(MAX_STREAMS * mk.n_part * 4)?,
            send: a.take(MAX_STREAMS * 4 * 4)?,
            stage: a.take(MAX_STREAMS * mk.cols * 2)?,
        };
        prompt::fill(e, msc.send, 0, MAX_STREAMS * 4 * 4)?;
        let mg = a.take(mk.world * MAX_STREAMS * 4 * 4)?;
        let out = a.take(MAX_STREAMS * (MAX_BLOCK + 1) * 8)?;
        // the confidence head
        let rank = c.dspark_markov_rank as usize;
        let embs = a.take(r * rank * 2)?;
        let xcf = a.take(r * d * 4)?;
        let ef = a.take(r * rank * 4)?;
        let conf_in = a.take(r * (d + rank) * 4)?;
        let confw = a.take((d + rank) * 4)?;
        e.ops.f16_to_f32(e.s, ds.conf, confw, d + rank)?;
        let conf = a.take(r * 4)?;
        // absorbs
        let ring = c.window as usize + RING_EXTRA;
        let at = a.take(ring * taps_w * 2)?;
        let ay = a.take(ring * d * 2)?;
        let ax = a.take(ring * d * 2)?;
        let mut ak = [0u64; MAX_STAGES];
        for j in 0..ds.blocks.len() {
            ak[j] = a.take(ring * hd * 2)?;
        }
        let ao = a.take(ring * hd * 2)?;
        let apos = a.take(ring * 8)?;
        let arows = a.take(ring * 8)?;
        // The device draft path (`dspark_dev.zig`'s Dev / Chain / initFull / initMarkovFp8): knobs, symbols, buffers.
        let env = environment::ProcessEnv;
        let cal = serve_knobs::proposal_cal(&env)?;
        let device_on = serve_knobs::draft_graphs(&env)? != 0;
        let chain_enabled = serve_knobs::draft_chain(&env)?;
        let chain_cuda = serve_knobs::draft_chain_cuda(&env)?;
        let mk_full = serve_knobs::markov_full(&env)?;
        let mk_fp8 = serve_knobs::markov_fp8(&env)?;
        let ds_nuc_want = serve_knobs::ds_draft_nuc(&env)?;
        let full_nuc_gamma = serve_knobs::ds_nuc_gamma(&env)?;
        let world = e.world;
        let v = e.w.head.n as usize;
        let vocab = c.vocab as usize;
        let vocab_lo = e.w.vocab_lo;
        let k = dsv41_sampling::chain_k(world);
        let rows_max = MAX_ROWS;
        let chain_ok = chain_enabled
            && chain_cuda
            && e.sampling.has_draft_chain()
            && e.glue.has_cands()
            && k > 0
            && rank > 0
            && rank <= 512
            && d > 0;
        let full_ok = mk_full > 0
            && rank == 256
            && world == 2
            && v > 0
            && d > 0
            && e.sampling.has_full_chain()
            && e.glue.has_markov_full();
        let fp8_ok = full_ok && mk_fp8 && rank == 256 && e.glue.has_markov_fp8();
        let nuc_ok = full_ok
            && ds_nuc_want
            && e.sampling.has_full_nuc()
            && (v + dsv41_sampling::FULL_NUC_CHUNK - 1) / dsv41_sampling::FULL_NUC_CHUNK
                <= dsv41_sampling::FULL_NUC_CHUNKS_MAX;
        let mut dev = None;
        if device_on && (chain_ok || full_ok) {
            let cand_send = a.take(rows_max * 2 * k.max(1) * 4)?;
            let cand_gather = a.take(rows_max * 2 * k.max(1) * 4 * world)?;
            let cand_scr = a.take(rows_max * 8 * k.max(1) * 8)?;
            let chain_slots = a.take(
                dsv41_sampling::CHAIN_SLOTS_MAX * std::mem::size_of::<dsv41_sampling::DraftChainSlot>(),
            )?;
            let chain_out = a.take(3 * rows_max * 4)?;
            let anchor_scores = a.take(4 * v * 4)?;
            let full_params = a.take(
                dsv41_sampling::CHAIN_SLOTS_MAX * std::mem::size_of::<dsv41_sampling::FullSlotParam>(),
            )?;
            let full_part = a.take(4 * 128 * 32)?;
            let full_local = a.take(4 * 32)?;
            let full_gath = a.take(world * 256)?;
            let full_nuc_part = a.take(
                4 * dsv41_sampling::FULL_NUC_CHUNKS_MAX * dsv41_sampling::FULL_NUC_RECORD_BYTES,
            )?;
            let full_nuc_local = a.take(4 * dsv41_sampling::FULL_NUC_RECORD_BYTES)?;
            let full_nuc_gath = a.take(world * 4 * dsv41_sampling::FULL_NUC_RECORD_BYTES)?;
            let full_row_ids = a.take(rows_max * 8)?;
            let full_pos = a.take(rows_max * 8)?;
            // The checkpoint stores markov_head.head.weight as F16 (and markov_embed as BF16); the host Markov loop
            // reads HEAD as fp16, the device kernels (chain, full-vocab, FP8 pack) read w2 as bf16. Convert once.
            let w2_elems = vocab * rank;
            let mk_w2_bf16 = a.take(w2_elems * 2)?;
            let conv_chunk = (1usize << 20).min(w2_elems.max(1));
            let conv_tmp = a.take(conv_chunk * 4)?;
            let mut off = 0usize;
            while off < w2_elems {
                let n = (w2_elems - off).min(conv_chunk);
                e.ops.f16_to_f32(
                    e.s,
                    ds.markov_head + (off * 2) as u64,
                    conv_tmp,
                    n,
                )?;
                e.ops.to_bf16(e.s, conv_tmp, mk_w2_bf16 + (off * 2) as u64, n)?;
                off += n;
            }
            e.s.synchronize()?;
            let mut mk_w2_fp8 = 0u64;
            let mut mk_w2_scales = 0u64;
            let mut fp8_on = false;
            if fp8_ok {
                let q_bytes = v * rank;
                let s_bytes = ((v + 31) / 32) * (rank / 32);
                let q = a.take(q_bytes)?;
                let s = a.take(s_bytes)?;
                e.glue
                    .markov_pack_fp8(e.s, mk_w2_bf16, vocab_lo as u32, v, vocab as u32, rank, q, s)?;
                e.s.synchronize()?;
                mk_w2_fp8 = q;
                mk_w2_scales = s;
                fp8_on = true;
            }
            dev = Some(DraftDev {
                chain_enabled,
                chain_cuda,
                chain_ok,
                full_ok,
                fp8_on,
                nuc_ok,
                full_nuc_gamma,
                mk_full,
                world,
                k,
                v,
                vocab,
                vocab_lo,
                rank,
                hidden: d,
                rows_max,
                cand_send,
                cand_gather,
                cand_scr,
                chain_slots,
                chain_out,
                anchor_scores,
                full_params,
                full_part,
                full_local,
                full_gath,
                full_nuc_part,
                full_nuc_local,
                full_nuc_gath,
                full_row_ids,
                full_pos,
                mk_w2_bf16,
                mk_w2_fp8,
                mk_w2_scales,
            });
            eprintln!(
                "draft device path: chain={} full={} fp8={} nuc={} (k={}, V={}, R={})",
                chain_ok, full_ok, fp8_on, nuc_ok, k, v, rank
            );
        } else if device_on {
            if chain_enabled && !chain_ok {
                eprintln!("draft chain: disabled (kernels missing or DRAFT_CHAIN_CUDA=0)");
            }
            if mk_full > 0 && !full_ok {
                eprintln!("draft full: disabled (kernels missing, rank!=256, world!=2 or V=0)");
            }
        }
        // TF_DSV41_L2PF + TF_DSV41_DS_L2PF_MASK: the drafter blocks' own site tables (the head is the model's) and the
        // side stream the paced sites run on
        let set = &e.l2pf_settings;
        let mut pf_sites = Vec::new();
        let mut pf_head = Table::EMPTY;
        let mut pf = None;
        let mut pf_fork = None;
        let mut pf_join = None;
        if set.mode == Mode::Bulk && set.ds_mask != 0 {
            for lay in &ds.blocks {
                pf_sites.push(crate::round::build_sites(e, a, lay, set.ds_mask & 7)?);
            }
            if set.ds_mask & 8 != 0 && set.budget_head >= 16 {
                let spans = l2pf::take(&l2pf::sources_head(&e.w.head), set.budget_head);
                pf_head = crate::round::upload_table(e, a, &spans)?;
            }
            pf = Some(Stream::new(e.d, true)?);
            pf_fork = Some(Event::new(e.d, false)?);
            pf_join = Some(Event::new(e.d, false)?);
        }
        Ok(Drafter {
            ds,
            n,
            noise,
            topk,
            slots_moe,
            taps_w,
            rows,
            bidx,
            wlo,
            h,
            h_alt,
            x,
            part,
            pre,
            pre_a,
            pre_f,
            post,
            comb,
            qa,
            ykv,
            qr,
            xhq,
            q,
            kvb,
            o,
            pm_,
            pl_,
            po_,
            u,
            xb,
            pa,
            ga,
            pa_bf16,
            ga_bf16,
            gl,
            xf,
            gate_f,
            pick,
            mw,
            pm,
            gm,
            pm_bf16,
            gm_bf16,
            xsd,
            xs,
            xc,
            xn,
            local,
            mk,
            msc,
            mg,
            out,
            embs,
            xcf,
            ef,
            conf_in,
            confw,
            conf,
            at,
            ay,
            ax,
            ak,
            ao,
            apos,
            arows,
            graphs: None,
            dev,
            dev_off: false,
            cal,
            pf,
            pf_fork,
            pf_join,
            pf_out: Cell::new(false),
            pf_sites,
            pf_head,
            streams: 0,
            steps: 0,
            drafts: [[0; MAX_BLOCK]; MAX_STREAMS],
            confs: [[0.0; MAX_BLOCK]; MAX_STREAMS],
        })
    }

    fn row(&self, i: usize) -> u64 {
        row_at(self.rows, i)
    }

    /// One paced DS site launch on the draft pass's prefetch stream (the same `paced_kernel` the round's sites use).
    fn pf_paced(&self, e: &Engine<'_>, table: Table, rows: usize) -> Result<(), EngineError> {
        let set = &e.l2pf_settings;
        if table.is_empty() || rows as u32 > set.rows {
            return Ok(());
        }
        let Some(s) = self.pf.as_ref() else {
            return Ok(());
        };
        let ns = set.ns_per_piece();
        self.pf_fork.as_ref().unwrap().record(e.s)?;
        s.wait(self.pf_fork.as_ref().unwrap())?;
        e.l2pf
            .launch_paced(s, table.ptr, table.rows, set.pace_ctas, set.chunk, ns, set.delay_ns)?;
        self.pf_join.as_ref().unwrap().record(s)?;
        self.pf_out.set(true);
        Ok(())
    }

    /// DS site `.o`/`.f`/`.x` of block `j` (mask bits 1/2/4), paced on the prefetch stream; off when the DS mask bit
    /// is off or TF_DS_L2_SKIP's matching fork bit is set.
    fn pf_site(&self, e: &Engine<'_>, j: usize, site: Site, rows: usize) -> Result<(), EngineError> {
        let set = &e.l2pf_settings;
        if set.mode != Mode::Bulk
            || set.ds_mask & site.bit() == 0
            || crate::round::l2_skip() & site.bit() != 0
        {
            return Ok(());
        }
        let table = match site {
            Site::O => self.pf_sites[j].o,
            Site::F => self.pf_sites[j].f,
            Site::X => self.pf_sites[j].x,
        };
        self.pf_paced(e, table, rows)
    }

    /// DS head site (mask bit 8): the lm_head table after the last block's MoE.
    fn pf_head_site(&self, e: &Engine<'_>, rows: usize) -> Result<(), EngineError> {
        let set = &e.l2pf_settings;
        if set.mode != Mode::Bulk
            || set.ds_mask & 8 == 0
            || crate::round::l2_skip() & 4 != 0
        {
            return Ok(());
        }
        self.pf_paced(e, self.pf_head, rows)
    }

    /// The main stream waits for the DS prefetches forked so far (a captured pass holds no open fork).
    fn join_pf(&self, e: &Engine<'_>) -> Result<(), EngineError> {
        if !self.pf_out.get() {
            return Ok(());
        }
        e.s.wait(self.pf_join.as_ref().unwrap())?;
        self.pf_out.set(false);
        Ok(())
    }

    /// Drafter.absorb into slot `slot`'s view: the target's taps rows of positions start .. start + n - 1 (bf16
    /// [n, taps * D], contiguous) into every stage's ring, the last ring rows of them: main_x = RMSNorm(main_proj @
    /// taps), each stage's wkv of it normed and roped into its ring row (position % ring).
    pub fn absorb(
        &self,
        e: &Engine<'_>,
        ch: &Chunk,
        pool: &mut Pool,
        slot: usize,
        taps: u64,
        n: usize,
        start: usize,
    ) -> Result<(), EngineError> {
        if n == 0 || slot >= pool.slots {
            return Err(EngineError::BadAbsorb);
        }
        let keep = n.min(pool.ring);
        if keep > 128 {
            // main_proj's prompt GEMM (the served lane's replay keeps 128 rows)
            return Err(EngineError::UnsupportedAbsorbRows);
        }
        let first = start + n - keep;
        let mut pos = [0i64; MAX_ABSORB * 9];
        let mut rows = [0i64; MAX_ABSORB * 9];
        for r in 0..keep {
            pos[r] = (first + r) as i64;
            rows[r] = ((first + r) % pool.ring) as i64;
        }
        prompt::upload(e, self.apos, &pos, keep * 8)?;
        prompt::upload(e, self.arows, &rows, keep * 8)?;
        self.main_keys(e, ch, taps + ((n - keep) * self.taps_w * 2) as u64, keep)?;
        for (j, lay) in self.ds.blocks.iter().enumerate() {
            let l = tri_norm::kv_norm_rope(
                e.t,
                self.ak[j],
                lay.kv_norm,
                e.plain.cos,
                e.plain.sin,
                self.apos,
                pool.view(j, slot),
                pool.ring,
                self.arows,
                e.c.eps,
                true,
                e.c.rope_dim as usize,
                self.ao,
                keep,
                e.c.head_dim as usize,
            );
            e.run_triton(&l)?;
        }
        pool.absorbed[slot] = start + n;
        Ok(())
    }

    /// Drafter.absorb_many: every item's rows in one pass over the pool's planes (ring row slot * ring + position %
    /// ring); the caller sets each slot's `absorbed` (eager: the kept length, known after sampling).
    pub fn absorb_many(
        &self,
        e: &Engine<'_>,
        ch: &Chunk,
        pool: &Pool,
        items: &[Item],
    ) -> Result<(), EngineError> {
        let mut n: usize = 0;
        let mut pos = [0i64; MAX_ABSORB];
        let mut rows = [0i64; MAX_ABSORB];
        for it in items {
            if it.slot >= pool.slots || n + it.n > MAX_ABSORB {
                return Err(EngineError::BadAbsorb);
            }
            e.ops.copy_rows(
                e.s,
                it.taps,
                self.taps_w * 2,
                self.at + (n * self.taps_w * 2) as u64,
                self.taps_w * 2,
                self.taps_w * 2,
                it.n,
            )?;
            for r in 0..it.n {
                let p = it.start + r;
                pos[n + r] = p as i64;
                rows[n + r] = (it.slot * pool.ring + p % pool.ring) as i64;
            }
            n += it.n;
        }
        if n == 0 {
            return Ok(());
        }
        prompt::upload(e, self.apos, &pos, n * 8)?;
        prompt::upload(e, self.arows, &rows, n * 8)?;
        self.main_keys(e, ch, self.at, n)?;
        for (j, lay) in self.ds.blocks.iter().enumerate() {
            let l = tri_norm::kv_norm_rope(
                e.t,
                self.ak[j],
                lay.kv_norm,
                e.plain.cos,
                e.plain.sin,
                self.apos,
                pool.rings[j],
                pool.slots * pool.ring,
                self.arows,
                e.c.eps,
                true,
                e.c.rope_dim as usize,
                self.ao,
                n,
                e.c.head_dim as usize,
            );
            e.run_triton(&l)?;
        }
        Ok(())
    }

    /// main_x = RMSNorm(main_proj @ taps) of n rows, then every stage's wkv of it (stage_kv: one group).
    fn main_keys(
        &self,
        e: &Engine<'_>,
        ch: &Chunk,
        taps: u64,
        n: usize,
    ) -> Result<(), EngineError> {
        let c = e.c;
        let d = c.hidden as usize;
        let hd = c.head_dim as usize;
        prompt::grouped(
            e,
            ch,
            n,
            &[self.ds.main_proj],
            &[taps],
            &[self.taps_w],
            &[self.ay],
            &[d],
            &[DType::Bf16],
        )?;
        let l = tri_basic::rmsnorm(
            e.t,
            self.ay,
            d,
            self.ds.main_norm,
            self.ax,
            d,
            c.eps,
            n,
            d,
        );
        e.run_triton(&l)?;
        let s = self.ds.blocks.len();
        let ls: Vec<weights::Linear> = self.ds.blocks.iter().map(|l| l.wkv).collect();
        let xs = vec![self.ax; s];
        let ldxs = vec![d; s];
        let ldos = vec![hd; s];
        let types = vec![DType::Bf16; s];
        prompt::grouped(
            e,
            ch,
            n,
            &ls,
            &xs,
            &ldxs,
            &self.ak[..s],
            &ldos,
            &types,
        )?;
        Ok(())
    }

    /// The device path this pass takes (`Host` when the knobs/symbols/shapes refuse it).
    fn device_path(&self, n_streams: usize, probe: Option<Probe>) -> DraftPath {
        if probe.is_some() || self.dev_off {
            return DraftPath::Host;
        }
        let Some(dev) = self.dev.as_ref() else {
            return DraftPath::Host;
        };
        let n = self.n;
        let rows = n_streams * n;
        if n_streams == 0 || n_streams > dsv41_sampling::CHAIN_SLOTS_MAX || rows > MAX_ROWS || n == 0 {
            return DraftPath::Host;
        }
        // The Zig's `use_full` runs the full-vocab chain only for sampled drafts; the Rust drafter is greedy, so its
        // native chain path (the Zig's greedy path) is the fast path and the full-vocab chain is the fallback.
        if dev.chain_enabled
            && dev.chain_ok
            && dsv41_sampling::chain_shape_ok(dev.world, dev.k, n, n_streams)
        {
            return DraftPath::Chain;
        }
        // the full-vocab chain (`Dev.fullReady`): world 2, rank 256, one group (`slots <= min(4, 16 / width)`),
        // width <= FULL_WIDTH_MAX (FULL5 at MARKOV_FULL >= 2), and the gumbel chunks fit `full_part` (128).
        let group_max = dsv41_sampling::full_group_slots(n);
        let chunk_sz = if n_streams == 2 { 1024 } else { 2048 };
        let chunks = (dev.v + chunk_sz - 1) / chunk_sz;
        if dev.mk_full > 0
            && dev.full_ok
            && dev.world == 2
            && dev.rank == 256
            && n <= dsv41_sampling::FULL_WIDTH_MAX
            && (dev.mk_full >= 2 || n <= 3)
            && group_max >= 1
            && n_streams <= group_max
            && chunks <= 128
        {
            return DraftPath::Full;
        }
        DraftPath::Host
    }

    /// Uploads the per-pass chain inputs (`dspark_dev.zig`'s `issueNative` / `launchFull` staging): the chain's
    /// `DraftChainSlot` array, and the full chain's row ids / positions / `FullSlotParam`s.
    fn stage_device(
        &self,
        e: &Engine<'_>,
        tokens: &[i64],
        q0: &[i64],
        n_streams: usize,
        path: DraftPath,
    ) -> Result<(), EngineError> {
        let Some(dev) = self.dev.as_ref() else {
            return Ok(());
        };
        let n = self.n;
        let s_cap = n_streams.min(dsv41_sampling::CHAIN_SLOTS_MAX);
        if s_cap == 0 {
            return Ok(());
        }
        let mut anchors = [0u32; dsv41_sampling::CHAIN_SLOTS_MAX];
        let mut params = [dsv41_sampling::DraftParams::greedy(0); dsv41_sampling::CHAIN_SLOTS_MAX];
        for s in 0..s_cap {
            anchors[s] = tokens[s] as u32;
            params[s] = dsv41_sampling::DraftParams::greedy(q0[s] as u64);
        }
        if path == DraftPath::Chain {
            let mut slots = [dsv41_sampling::DraftChainSlot::default(); dsv41_sampling::CHAIN_SLOTS_MAX];
            let count = dsv41_sampling::stage_chain_slots(
                &anchors[..s_cap],
                &params[..s_cap],
                &self.cal,
                &mut slots,
            )?;
            prompt::upload(
                e,
                dev.chain_slots,
                &slots[..count],
                count * std::mem::size_of::<dsv41_sampling::DraftChainSlot>(),
            )?;
        } else if path == DraftPath::Full {
            let rows = s_cap * n;
            let mut row_ids = [0i64; MAX_ROWS];
            let mut pos = [0i64; MAX_ROWS];
            let mut fp = [dsv41_sampling::FullSlotParam::default(); dsv41_sampling::CHAIN_SLOTS_MAX];
            for s in 0..s_cap {
                for i in 0..n {
                    let idx = s * n + i;
                    row_ids[idx] = if i == 0 { tokens[s] } else { self.noise };
                    pos[idx] = q0[s] + i as i64;
                }
                fp[s] = dsv41_sampling::full_slot_param(&params[s], &self.cal);
            }
            prompt::upload(e, dev.full_row_ids, &row_ids[..rows], rows * 8)?;
            prompt::upload(e, dev.full_pos, &pos[..rows], rows * 8)?;
            prompt::upload(
                e,
                dev.full_params,
                &fp[..s_cap],
                s_cap * std::mem::size_of::<dsv41_sampling::FullSlotParam>(),
            )?;
        }
        Ok(())
    }

    /// `TF_DSV41_DRAFT_CHAIN`: the exact top-k candidates of each rank's logits, their all-gather and the native
    /// CUDA chain over the gathered candidates (one group of `S` slots, the gathered region [W][S n][2k]).
    fn chain_launches(&self, e: &Engine<'_>, n_streams: usize) -> Result<(), EngineError> {
        let dev = self.dev.as_ref().ok_or(EngineError::NoDrafter)?;
        let n = self.n;
        let rows = n_streams * n;
        let k = dev.k;
        let v = dev.v;
        let id0 = dev.vocab_lo as u32;
        let parts = 8usize;
        e.glue
            .cands_fast(e.s, self.local, v, rows, v, k, id0, parts, dev.cand_scr, dev.cand_send)?;
        e.gather_f32(dev.cand_send, dev.cand_gather, rows * 2 * k)?;
        let (out_d, out_c, out_m) = dsv41_sampling::chain_out_ptrs(dev.chain_out, dev.rows_max);
        e.sampling.draft_chain(
            e.s,
            dev.cand_gather,
            dev.world,
            k,
            n,
            n_streams,
            n_streams,
            self.ds.markov_embed,
            dev.mk_w2_bf16,
            self.xc,
            self.confw,
            dev.hidden,
            dev.rank,
            true,
            dev.chain_slots,
            out_d,
            out_c,
            out_m,
            self.cal.alpha,
            self.cal.beta,
            0,
        )?;
        Ok(())
    }

    /// `TF_DSV41_MARKOV_FULL`: the full-vocab keyed Markov-Gumbel chain (`Dev.launchFull`), `full_group_slots(n)`
    /// slots a group, `steps` sequential steps, then the confidence head's `ds_conf_finalize`.
    fn full_launches(&self, e: &Engine<'_>, n_streams: usize, steps: usize) -> Result<(), EngineError> {
        let dev = self.dev.as_ref().ok_or(EngineError::NoDrafter)?;
        let n = self.n;
        let v = dev.v;
        let ld = v;
        let id0 = dev.vocab_lo as u32;
        let world = dev.world;
        let vocab = dev.vocab as u32;
        let rank = dev.rank;
        let d = dev.hidden;
        let w1 = self.ds.markov_embed;
        let w2 = dev.mk_w2_bf16;
        let cw = self.confw;
        let group_max = dsv41_sampling::full_group_slots(n);
        if group_max == 0 {
            return Err(EngineError::BadDraftPass);
        }
        let greedy = dsv41_sampling::DraftParams::greedy(0);
        let fparam = dsv41_sampling::full_slot_param(&greedy, &self.cal);
        let (out_d0, out_c0, out_m0) = dsv41_sampling::chain_out_ptrs(dev.chain_out, dev.rows_max);
        let mut g0 = 0usize;
        while g0 < n_streams {
            let g_slots = (n_streams - g0).min(group_max);
            let row_off = g0 * n;
            let lg = self.local + (row_off * v * 4) as u64;
            let row_ids = dev.full_row_ids + (row_off * 8) as u64;
            let pos = dev.full_pos + (row_off * 8) as u64;
            let sparams = dev.full_params
                + (g0 * std::mem::size_of::<dsv41_sampling::FullSlotParam>()) as u64;
            let out_d = out_d0 + (row_off * 4) as u64;
            let out_c = out_c0 + (row_off * 4) as u64;
            let out_m = out_m0 + (row_off * 4) as u64;
            let hid = self.xc + (row_off * d * 2) as u64;
            let fparams = [fparam; dsv41_sampling::FULL_SLOTS_MAX];
            let alg = dsv41_sampling::full_alg(dev.nuc_ok, &fparams[..g_slots]);
            let chunk_sz = if g_slots == 2 { 1024 } else { 2048 };
            for step_i in 0..steps {
                let (alpha, beta) = if step_i == 0 {
                    (self.cal.alpha, self.cal.beta)
                } else {
                    (self.cal.alpha_tail, self.cal.beta_tail)
                };
                if dev.fp8_on {
                    e.glue.markov_scores_full_fp8(
                        e.s,
                        lg,
                        ld,
                        v,
                        id0,
                        g_slots,
                        n,
                        n,
                        step_i,
                        vocab,
                        row_ids,
                        out_d,
                        w1,
                        dev.mk_w2_fp8,
                        dev.mk_w2_scales,
                        rank,
                        alpha,
                        beta,
                        dev.anchor_scores,
                    )?;
                } else {
                    e.glue.markov_scores_full(
                        e.s,
                        lg,
                        ld,
                        v,
                        id0,
                        g_slots,
                        n,
                        n,
                        step_i,
                        vocab,
                        row_ids,
                        out_d,
                        w1,
                        w2,
                        rank,
                        alpha,
                        beta,
                        dev.anchor_scores,
                    )?;
                }
                if alg == 2 {
                    e.sampling.full_nuc64_local(
                        e.s,
                        dev.anchor_scores,
                        v,
                        dsv41_sampling::FULL_NUC_CHUNK,
                        id0,
                        g_slots,
                        n,
                        step_i,
                        pos,
                        sparams,
                        dev.full_nuc_part,
                        dev.full_nuc_local,
                    )?;
                    e.gather_f64(
                        dev.full_nuc_local,
                        dev.full_nuc_gath,
                        dsv41_sampling::FULL_NUC_RECORD_F64 * g_slots,
                    )?;
                    e.sampling.full_nuc64_merge(
                        e.s,
                        dev.full_nuc_gath,
                        world,
                        g_slots,
                        n,
                        step_i,
                        pos,
                        sparams,
                        dev.full_nuc_gamma,
                        out_d,
                        out_m,
                    )?;
                } else {
                    e.sampling.full_gumbel_top2_local(
                        e.s,
                        dev.anchor_scores,
                        v,
                        chunk_sz,
                        id0,
                        g_slots,
                        n,
                        step_i,
                        pos,
                        sparams,
                        dev.full_part,
                        dev.full_local,
                    )?;
                    e.gather_f64(
                        dev.full_local,
                        dev.full_gath,
                        dsv41_sampling::GUMBEL_TOP2_F64 * g_slots,
                    )?;
                    e.sampling.full_gumbel_top2_merge(
                        e.s,
                        dev.full_gath,
                        world,
                        g_slots,
                        n,
                        step_i,
                        sparams,
                        out_d,
                        out_m,
                    )?;
                }
            }
            e.sampling.full_conf_finalize(
                e.s,
                hid,
                cw,
                w1,
                row_ids,
                out_d,
                d,
                rank,
                g_slots,
                n,
                n,
                steps,
                vocab as usize,
                out_c,
            )?;
            g0 += g_slots;
        }
        Ok(())
    }

    /// BatchDraftGraph.run for N streams (tokens at positions q0 in slots): each stream's `steps` drafts and their
    /// confidences into drafts / confs. Each slot's rings hold its positions before q0 (absorbed).
    #[allow(clippy::too_many_arguments)]
    pub fn pass(
        &mut self,
        e: &Engine<'_>,
        ch: &Chunk,
        pool: &Pool,
        tokens: &[i64],
        q0: &[i64],
        slots: &[i64],
        steps: usize,
        probe: Option<Probe>,
    ) -> Result<(), EngineError> {
        let n_streams = tokens.len();
        let n = self.n;
        let r = n_streams * n;
        if n_streams == 0
            || n_streams > MAX_STREAMS
            || r > MAX_ROWS
            || q0.len() != n_streams
            || slots.len() != n_streams
        {
            return Err(EngineError::BadDraftPass);
        }
        if steps == 0 || steps > n {
            return Err(EngineError::BadDraftPass);
        }
        // _body's index rows: ids [token, noise ...], positions q0 + j, window positions q0 - 1, ring bases
        let mut hv = [0i64; 6 * MAX_ROWS];
        let mut hb = [-1i64; MAX_ROWS * PICK_PAD];
        let bw: usize = if r > tri::decode_rows() { PICK_PAD } else { n }; // the pick list's columns
        for i in 0..n_streams {
            if slots[i] < 0 || slots[i] >= pool.slots as i64 {
                return Err(EngineError::BadSlot);
            }
            for j in 0..n {
                let row = i * n + j;
                hv[row] = if j == 0 { tokens[i] } else { self.noise };
                hv[MAX_ROWS + row] = q0[i] + j as i64;
                hv[2 * MAX_ROWS + row] = q0[i] - 1;
                hv[3 * MAX_ROWS + row] = slots[i] * pool.ring as i64;
                hv[4 * MAX_ROWS + row] = 0;
                hv[5 * MAX_ROWS + row] = -1;
                for k in 0..n {
                    hb[row * bw + k] = (i * n + k) as i64;
                }
            }
        }
        prompt::upload(e, self.rows, &hv, hv.len() * 8)?;
        prompt::upload(e, self.bidx, &hb, r * bw * 8)?;
        // the Markov loop's out [N, steps + 1]: each stream's last token first
        let ts = steps + 1;
        let mut ho = [0i64; MAX_STREAMS * (MAX_BLOCK + 1)];
        for i in 0..n_streams {
            ho[i * ts] = tokens[i];
        }
        prompt::upload(e, self.out, &ho, n_streams * ts * 8)?;
        let path = self.device_path(n_streams, probe);
        if path != DraftPath::Host {
            self.stage_device(e, tokens, q0, n_streams, path)?;
        }
        let run = match self.graphs {
            Some(g) if probe.is_none() => unsafe { (*g).run(self, e, ch, pool, n_streams, steps) },
            _ => self.body(e, ch, pool, n_streams, steps, probe),
        };
        if let Err(err) = run {
            if path != DraftPath::Host && !self.dev_off {
                eprintln!("draft device path failed ({err}); the host path from here on");
                self.dev_off = true;
                if let Some(g) = self.graphs {
                    unsafe { (*g).clear() };
                }
                self.body(e, ch, pool, n_streams, steps, probe)?;
            } else {
                return Err(err);
            }
        }
        let used_device = path != DraftPath::Host && !self.dev_off;
        // one host read: the drafts and the confidences
        e.s.synchronize()?;
        if used_device {
            let dev = self.dev.as_ref().ok_or(EngineError::NoDrafter)?;
            let rows_max = dev.rows_max;
            let mut words = [0u32; 3 * MAX_ROWS];
            e.d.check(
                unsafe {
                    (e.d.api.cuMemcpyDtoH_v2)(
                        words.as_mut_ptr() as *mut c_void,
                        dev.chain_out,
                        dsv41_sampling::chain_out_words(rows_max) * 4,
                    )
                },
                "cuMemcpyDtoH",
            )?;
            for i in 0..n_streams {
                for j in 0..steps {
                    self.drafts[i][j] =
                        dsv41_sampling::draft_of(&words, rows_max, i, j, n) as i64;
                    self.confs[i][j] = dsv41_sampling::conf_of(&words, rows_max, i, j, n);
                }
            }
        } else {
            let mut hc = [0f32; MAX_STREAMS * MAX_BLOCK];
            e.d.check(
                unsafe {
                    (e.d.api.cuMemcpyDtoH_v2)(
                        ho.as_mut_ptr() as *mut c_void,
                        self.out,
                        n_streams * ts * 8,
                    )
                },
                "cuMemcpyDtoH",
            )?;
            e.d.check(
                unsafe {
                    (e.d.api.cuMemcpyDtoH_v2)(
                        hc.as_mut_ptr() as *mut c_void,
                        self.conf,
                        n_streams * steps * 4,
                    )
                },
                "cuMemcpyDtoH",
            )?;
            for i in 0..n_streams {
                for j in 0..steps {
                    self.drafts[i][j] = ho[i * ts + 1 + j];
                    self.confs[i][j] = hc[i * steps + j];
                }
            }
        }
        self.streams = n_streams;
        self.steps = steps;
        Ok(())
    }

    /// The pass's device work for N streams of `steps` drafts, from the rows' embeddings to the confidence head (its
    /// inputs uploaded: the index rows, the pick lists, the Markov loop's first column): what a pass graph captures.
    fn body(
        &self,
        e: &Engine<'_>,
        ch: &Chunk,
        pool: &Pool,
        n_streams: usize,
        steps: usize,
        probe: Option<Probe>,
    ) -> Result<(), EngineError> {
        let c = e.c;
        let t = e.t;
        let n = self.n;
        let r = n_streams * n;
        let d = c.hidden as usize;
        // the streams: every row's token embedding in each stream, pre (1, 0, 0, 0)
        let l = tri_basic::embed_init(
            t,
            e.w.embed,
            self.row(0),
            self.h,
            self.pre,
            r,
            d,
            c.hc_mult as usize,
        );
        e.run_triton(&l)?;
        // _stages_fused
        let mut h = self.h;
        let mut spare = self.h_alt;
        let mut pre = self.pre;
        let mut pre_f = self.pre_f;
        let mut pending: Option<u64> = None;
        for (j, lay) in self.ds.blocks.iter().enumerate() {
            h = self.mix(
                e,
                h,
                &mut spare,
                &mut pending,
                lay.hc_attn,
                pre,
                lay.attn_norm,
                self.pre_a,
                r,
            )?;
            Probe::check(probe, Point::AttnIn, j, self.x)?;
            Probe::check(probe, Point::AttnRing, j, pool.rings[j])?;
            self.attention(e, ch, pool, j, r)?;
            // DS site .f after attention (the router gate and shared expert gate/up), paced on the prefetch stream
            self.pf_site(e, j, Site::F, r)?;
            Probe::check(probe, Point::AttnOut, j, self.pa)?;
            prompt::gather_partials(e, self.pa, self.ga, r * d, self.pa_bf16, self.ga_bf16)?;
            // with TF_DSV41_GATHER_BF16=1 the gathered buffer is bf16-rounded and differs from the f32 reference (opt-in lossy)
            Probe::check(probe, Point::AttnGather, j, self.ga)?;
            pending = Some(self.ga);
            h = self.mix(
                e,
                h,
                &mut spare,
                &mut pending,
                lay.hc_ffn,
                self.pre_a,
                lay.ffn_norm,
                pre_f,
                r,
            )?;
            Probe::check(probe, Point::MoeIn, j, self.x)?;
            self.moe(e, j, r)?;
            // DS site .x for the next block, or the head after the last block, paced on the prefetch stream
            if j + 1 < self.ds.blocks.len() {
                self.pf_site(e, j + 1, Site::X, r)?;
            } else {
                self.pf_head_site(e, r)?;
            }
            Probe::check(probe, Point::MoeOut, j, self.pm)?;
            prompt::gather_partials(e, self.pm, self.gm, r * d, self.pm_bf16, self.gm_bf16)?;
            // with TF_DSV41_GATHER_BF16=1 the gathered buffer is bf16-rounded and differs from the f32 reference (opt-in lossy)
            Probe::check(probe, Point::MoeGather, j, self.gm)?;
            pending = Some(self.gm);
            std::mem::swap(&mut pre, &mut pre_f);
        }
        let l = tri_basic::hc_post(
            t, self.gm, h, self.post, self.comb, h, e.world, r, d,
        );
        e.run_triton(&l)?;
        let s = self.ds.blocks.len();
        Probe::check(probe, Point::StagesH, s, h)?;
        Probe::check(probe, Point::StagesPre, s, pre)?;
        // the head on every row (this rank's columns: the Markov loop scores them without a gather)
        let l = tri_basic::collapse(t, h, pre, self.xc, r, d);
        e.run_triton(&l)?;
        let l = tri_basic::rmsnorm(t, self.xc, d, self.ds.norm, self.xn, d, c.eps, r, d);
        e.run_triton(&l)?;
        prompt::grouped(
            e,
            ch,
            r,
            &[e.w.head],
            &[self.xn],
            &[d],
            &[self.local],
            &[e.w.head.n as usize],
            &[DType::F32],
        )?;
        Probe::check(probe, Point::Local, s, self.local)?;
        match self.device_path(n_streams, probe) {
            DraftPath::Chain => self.chain_launches(e, n_streams)?,
            DraftPath::Full => self.full_launches(e, n_streams, steps)?,
            DraftPath::Host => {
                // the Markov loop: out [N, steps + 1], each stream's last token first
                let ts = steps + 1;
                for i in 0..steps {
                    let (launches, send) =
                        self.mk
                            .local_best(t, self.local, self.out, ts, n_streams, n, i, self.msc)?;
                    e.run_triton_all(&launches)?;
                    if let Some(send) = send {
                        let g = MarkovGather { e, dst: self.mg };
                        let gaddr = g.run(send, n_streams)?;
                        let l = self
                            .mk
                            .pick(t, gaddr, self.mk.world, self.out, ts, n_streams, i)?;
                        e.run_triton(&l)?;
                    }
                }
                Probe::check(probe, Point::Markov, s, self.out)?;
                // the confidence head: [xc (fp32), the embedding rows the steps read (fp32)] @ conf^T
                let rank = c.dspark_markov_rank as usize;
                let w = d + rank;
                prompt::fill(e, ch.invalid, 0, 4)?;
                for i in 0..n_streams {
                    e.ops.gather_rows(
                        e.s,
                        self.ds.markov_embed,
                        c.vocab as usize,
                        self.out + (i * ts * 8) as u64,
                        self.embs + (i * steps * rank * 2) as u64,
                        rank * 2,
                        steps,
                        ch.invalid,
                    )?;
                    e.ops.to_f32(
                        e.s,
                        self.xc + (i * n * d * 2) as u64,
                        self.xcf + (i * steps * d * 4) as u64,
                        steps * d,
                    )?;
                }
                e.ops.to_f32(e.s, self.embs, self.ef, n_streams * steps * rank)?;
                e.ops
                    .copy_rows(e.s, self.xcf, d * 4, self.conf_in, w * 4, d * 4, n_streams * steps)?;
                e.ops.copy_rows(
                    e.s,
                    self.ef,
                    rank * 4,
                    self.conf_in + (d * 4) as u64,
                    w * 4,
                    rank * 4,
                    n_streams * steps,
                )?;
                e.blas
                    .xv(self.conf_in, self.confw, self.conf, n_streams * steps, w)?;
            }
        }
        // the main stream waits for the DS prefetches forked so far (a captured pass holds no open fork)
        self.join_pf(e)?;
        Ok(())
    }

    /// pre_mix of _stages_fused: hc_pre2 of the streams h with the pending gathered partials posted in (into the spare
    /// buffer, which becomes the streams; no side stream in the drafter); returns the streams.
    #[allow(clippy::too_many_arguments)]
    fn mix(
        &self,
        e: &Engine<'_>,
        h: u64,
        spare: &mut u64,
        pending: &mut Option<u64>,
        params: [u64; 3],
        pre_in: u64,
        norm: u64,
        pre_out: u64,
        r: usize,
    ) -> Result<u64, EngineError> {
        let c = e.c;
        if let Some(gp) = *pending {
            let plan = tri_hc::hc_pre2(
                e.t,
                h,
                params[0],
                params[1],
                params[2],
                pre_in,
                norm,
                c.eps,
                c.hc_eps,
                c.hc_sinkhorn_iters as usize,
                self.x,
                pre_out,
                self.post,
                self.comb,
                self.part,
                Some(tri_hc::Posted {
                    gathered: gp,
                    world: e.world,
                    h_out: *spare,
                    rs: 0,
                }),
                None,
                r,
                c.hidden as usize,
            )?;
            e.run_triton_all(&plan.launches)?;
            *pending = None;
            let out = plan.src;
            *spare = h;
            return Ok(out);
        }
        let plan = tri_hc::hc_pre2(
            e.t,
            h,
            params[0],
            params[1],
            params[2],
            pre_in,
            norm,
            c.eps,
            c.hc_eps,
            c.hc_sinkhorn_iters as usize,
            self.x,
            pre_out,
            self.post,
            self.comb,
            self.part,
            None,
            None,
            r,
            c.hidden as usize,
        )?;
        e.run_triton_all(&plan.launches)?;
        Ok(plan.src)
    }

    /// BatchDraftGraph._attention (fused): stage j's attention partial pa [R, D] fp32 from its mixed rows x.
    fn attention(
        &self,
        e: &Engine<'_>,
        ch: &Chunk,
        pool: &Pool,
        j: usize,
        r: usize,
    ) -> Result<(), EngineError> {
        let c = e.c;
        let t = e.t;
        let lay = &self.ds.blocks[j];
        let hd = c.head_dim as usize;
        let rd = c.rope_dim as usize;
        let hl = lay.wq_b.n as usize / hd; // the block's heads (TP2's on a 2D node too)
        let rope = e.plain; // a window-only stage (Model._cs: ratio 0)
        let pos = self.row(1);
        // attn_in(comp=False): wq_a and wkv, one group
        prompt::grouped(
            e,
            ch,
            r,
            &[lay.wq_a, lay.wkv],
            &[self.x, self.x],
            &[c.hidden as usize, c.hidden as usize],
            &[self.qa, self.ykv],
            &[lay.wq_a.n as usize, hd],
            &[DType::Bf16, DType::Bf16],
        )?;
        // q_proj with rope (rot_q): q's RMSNorm writes wq_b's rotated rows; wq_b's epilogue applies q's RoPE
        let rot = [tri_norm::Rot {
            suh: lay.wq_b.suh,
            h: self.xhq,
        }];
        let l = tri_norm::rmsnorm_rot(
            t,
            self.qa,
            lay.wq_a.n as usize,
            lay.q_norm,
            c.eps,
            &rot,
            self.qr,
            lay.wq_a.n as usize,
            r,
            lay.wq_a.n as usize,
        )?;
        e.run_triton(&l)?;
        let mut qc = [exl3_linear::Call {
            layer: lay.wq_b,
            x: 0,
            ldx: 0,
            x_dtype: DType::Bf16,
            xh: self.xhq,
            y: self.q,
            ldy: lay.wq_b.n as i64,
            y_dtype: DType::Bf16,
            counters: 0,
            rot: None,
            rope: Some(exl3_linear::RopeOut {
                cos: rope.cos,
                sin: rope.sin,
                pos,
                hd: hd as u32,
                rd: rd as u32,
            }),
        }];
        prompt::grouped_rotated(e, ch, r, &mut qc)?;
        // DS site .o after q's linear (wo_a's groups, then wo_b), paced on the prefetch stream
        self.pf_site(e, j, Site::O, r)?;
        // the block rows' keys: normed and roped, stored nowhere (ring row -1)
        let plane_rows = pool.slots * pool.ring;
        let l = tri_norm::kv_norm_rope(
            t,
            self.ykv,
            lay.kv_norm,
            rope.cos,
            rope.sin,
            pos,
            pool.rings[j],
            plane_rows,
            self.row(5),
            c.eps,
            true,
            rd,
            self.kvb,
            r,
            hd,
        );
        e.run_triton(&l)?;
        // each row sees its stream's 128 newest absorbed positions (to q0 - 1) and every block row of its stream
        let attn = tri_attn::Attn {
            q: self.q,
            out: self.o,
            rows: r,
            h: hl,
            hd,
            sink: lay.sink,
            wsrc: pool.rings[j],
            wsrc_rows: plane_rows,
            wlo: self.wlo,
            ring: true,
            comp: tri_attn::Comp::Bf16(self.kvb),
            idx: self.bidx,
            n_idx: self.n,
            pos: self.row(2),
            scale: prompt::scale(hd),
            window: c.window as usize,
            wbase: Some(self.row(3)),
            cbase: Some(self.row(4)),
            ring_rows: pool.ring,
            rot: None,
            parts: tri_attn::Parts {
                pm: self.pm_,
                pl: self.pl_,
                po: self.po_,
            },
            one_split: false,
        };
        let ls = tri_attn::sparse_attn(t, &attn)?;
        e.run_triton_all(&ls)?;
        let l = tri_norm::rope_heads(
            t, self.o, rope.cos, rope.sin, pos, rd, true, r, hl, hd,
        );
        e.run_triton(&l)?;
        // wo_ab: wo_a's inputs rotated from o's column blocks, its epilogue writing wo_b's rotated rows; wo_b (fp32)
        let uw = lay.groups as usize * lay.wo_a[0].n as usize;
        let gw = hl * hd / lay.groups as usize;
        let mut calls = Vec::with_capacity(lay.groups as usize);
        let mut col: usize = 0;
        let mut off: usize = 0;
        for gi in 0..lay.groups as usize {
            let wo = lay.wo_a[gi];
            calls.push(exl3_linear::Call {
                layer: wo,
                x: self.o + (gi * gw * 2) as u64,
                ldx: (hl * hd) as i64,
                x_dtype: DType::Bf16,
                xh: ch.gxh + (off * 2) as u64,
                y: self.u + (col * 2) as u64,
                ldy: uw as i64,
                y_dtype: DType::Bf16,
                counters: prompt::counter_of(ch, &wo)?,
                rot: Some(exl3_linear::RotOut {
                    suh: lay.wo_b.suh,
                    xh: self.xb,
                    ldr: lay.wo_b.k as i64,
                    off: col as u32,
                }),
                rope: None,
            });
            col += wo.n as usize;
            off += r * wo.k as usize;
        }
        exl3_linear::rot_many(e.lin, e.s, &calls, r, true)?;
        exl3_linear::glinear(e.lin, e.s, &calls, r, ch.gz, true, true)?;
        let mut cb = [exl3_linear::Call {
            layer: lay.wo_b,
            x: 0,
            ldx: 0,
            x_dtype: DType::Bf16,
            xh: self.xb,
            y: self.pa,
            ldy: lay.wo_b.n as i64,
            y_dtype: DType::F32,
            counters: 0,
            rot: None,
            rope: None,
        }];
        prompt::grouped_rotated(e, ch, r, &mut cb)?;
        Ok(())
    }

    /// Model.moe(lay, x, topk) of a pass's rows: the gate's chunk sums (rowmm_gate; past decode_rows rows the gate's fp32
    /// matmul), the routing at the stages' top-k with the shared expert in every row's last slot, the routed experts'
    /// decode path on the stages' own scratch.
    fn moe(&self, e: &Engine<'_>, j: usize, r: usize) -> Result<(), EngineError> {
        let c = e.c;
        let lay = &self.ds.blocks[j];
        let ne: usize = lay.experts.count as usize - 1;
        let mut kc: usize = 0;
        if r <= tri::decode_rows() {
            let (l, k) = tri_norm::rowmm_gate(
                e.t,
                self.x,
                c.hidden as usize,
                lay.gate_w,
                self.gl,
                r,
                c.hidden as usize,
                ne,
            );
            e.run_triton(&l)?;
            kc = k;
        } else {
            // x.float() @ gate_w.float().t() through cuBLAS, then the plain routing
            e.ops.to_f32(e.s, self.x, self.xf, r * c.hidden as usize)?;
            e.blas
                .xw_t(self.xf, self.gate_f[j], self.gl, r, c.hidden as usize, ne)?;
        }
        let l = tri_norm::route(
            e.t,
            self.gl,
            kc,
            lay.gate_b,
            self.topk,
            c.routed_scale,
            lay.experts.count as usize - 1,
            self.pick,
            self.mw,
            r,
            ne,
            self.slots_moe,
        );
        e.run_triton(&l)?;
        // routed(): fewer than EXACT_ROWS rows take the decode window's fused path, more the chunk's (13+ streams)
        if r < exl3_experts::EXACT_ROWS {
            exl3_experts::decode(
                e.ex,
                e.x3ld,
                e.s,
                &lay.experts,
                &self.xsd,
                self.x,
                c.hidden as usize,
                self.pick,
                self.mw,
                self.pm,
                r,
                c.swiglu_limit,
                e.x3ld_epi,
                e.x3ld_epi_pd,
            )?;
        } else {
            exl3_experts::prompt(
                e.ex,
                e.s,
                &lay.experts,
                &self.xs,
                self.x,
                c.hidden as usize,
                self.pick,
                self.mw,
                self.pm,
                r,
                c.swiglu_limit,
            )?;
        }
        Ok(())
    }
}

/// `rows + i * max_rows * 8`: the i-th of the pass's index rows (Drafter.row).
fn row_at(rows: u64, i: usize) -> u64 {
    rows + (i * MAX_ROWS * 8) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_mirror_the_zig_drafter() {
        assert_eq!(MAX_STREAMS, 32);
        assert_eq!(DEFAULT_STREAMS, 4);
        assert_eq!(MAX_ROWS, 160);
        assert_eq!(PICK_PAD, 16);
        assert_eq!(RING_EXTRA, 16);
        assert_eq!(MAX_STAGES, 4);
        assert_eq!(MAX_BLOCK, 8);
        assert_eq!(MAX_ABSORB, 64);
        assert_eq!(draft_ms(1), 4.015);
        assert_eq!(ROUND_MS.len(), 24);
        assert_eq!(ROUND_MS[0], 25.5);
        assert_eq!(ROUND_MS[23], 130.7);
    }

    #[test]
    fn draft_depths_and_pass_steps_as_multi_py_takes_them() {
        // 16-row rounds, 5 drafts: 5 alone or beside one other stream, 3 at three or four
        assert_eq!(depth(1, 5, 16), 5);
        assert_eq!(depth(2, 5, 16), 5);
        assert_eq!(depth(3, 5, 16), 3);
        assert_eq!(depth(4, 5, 16), 3);
        assert_eq!(pass_steps(1, 4, 5, 16, 5), 5);
        assert_eq!(pass_steps(2, 4, 5, 16, 5), 5);
        assert_eq!(pass_steps(3, 4, 5, 16, 5), 3);
        assert_eq!(pass_steps(4, 4, 5, 16, 5), 3);
    }

    #[test]
    fn pool_plane_bytes_and_views() {
        let mut p = Pool::new(2, 4, 112, 128).unwrap();
        assert_eq!(p.stages, 2);
        assert_eq!(p.slots, 4);
        assert_eq!(p.ring, 128);
        assert_eq!(p.hd, 128);
        assert_eq!(p.plane_bytes(), 4 * 128 * 128 * 2);
        p.rings[0] = 0x1000;
        p.rings[1] = 0x9000;
        assert_eq!(p.view(0, 0), 0x1000);
        assert_eq!(p.view(1, 2), 0x9000 + 2 * 128 * 128 * 2);
        assert_eq!(p.view(0, 3), 0x1000 + 3 * 128 * 128 * 2);
    }

    #[test]
    fn row_offsets_are_max_rows_rows_apart() {
        assert_eq!(row_at(0x1000, 0), 0x1000);
        assert_eq!(row_at(0x1000, 1), 0x1000 + (MAX_ROWS * 8) as u64);
        assert_eq!(row_at(0x1000, 5), 0x1000 + (5 * MAX_ROWS * 8) as u64);
    }

    #[test]
    fn choose_k_balances_expected_tokens_and_round_cost() {
        let high = [10.0f32; 5];
        assert_eq!(choose_k(&high, 5, 1, 5, 16), 5);
        let low = [-10.0f32; 5];
        assert_eq!(choose_k(&low, 5, 1, 5, 16), 0);
        assert_eq!(choose_k(&high, 0, 1, 5, 16), 0);
        assert_eq!(choose_k(&high, 5, 4, 5, 16), 5);
        assert_eq!(choose_k(&low, 5, 4, 5, 16), 0);
    }

    #[test]
    fn probe_checks_only_when_present_and_stops_on_false() {
        fn yes(_: *mut c_void, _: Point, _: usize, _: u64) -> Result<bool, EngineError> {
            Ok(true)
        }
        fn no(_: *mut c_void, _: Point, _: usize, _: u64) -> Result<bool, EngineError> {
            Ok(false)
        }
        let ok = Probe {
            ctx: std::ptr::null_mut(),
            at: yes,
        };
        assert!(Probe::check(None, Point::AttnIn, 0, 0).is_ok());
        assert!(Probe::check(Some(ok), Point::AttnIn, 0, 0).is_ok());
        let stop = Probe {
            ctx: std::ptr::null_mut(),
            at: no,
        };
        assert!(Probe::check(Some(stop), Point::AttnIn, 0, 0).is_err());
    }
}
