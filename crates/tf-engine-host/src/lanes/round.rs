//! A decode round on one TP rank: the served build's RoundDecoder (rounds.py) for the rows of one or more streams'
//! windows, with the served switches (hc fused with the Sinkhorn half deferred and the posted mixes' dots on it; glue,
//! rot_q, rot_attn, rot_wob, idx, comp, rowmm on; hc_rot and SHARED_OVERLAP off): the rows' streams from their token
//! ids (embed_init), then a stretch at a time (cut before each Engram layer) every layer's attention mixes with the
//! last sublayer's post fused in, its DSpark tap, attention (the q norm with the window KV into the ring and the
//! rotations folded in, q's RoPE in wq_b's epilogue, the compressor and the indexer, the sparse attention whose merge
//! applies the inverse RoPE and rotates wo_a's inputs, wo_a's epilogue rotating wo_b's), its gather, the FFN mixes,
//! the MoE and its gather; a stretch's last post alone; the head on every row. The served side streams (the Sinkhorn
//! half, the L2 prefetches) run in this stream's order here, and the round's index arithmetic (rounds.py _ix: integer
//! ops on the positions and the stream's extent) is made on the host.
//!
//! TP2 only: the four-node 2D split (`round2d.zig`, `exl3_experts2d.zig`) and the parity split (`usePar` / `rd.par`)
//! are not ported. The non-2D branch is taken everywhere: NCCL all-gathers, `exl3_experts::decode` and the plain
//! `wo_a` / `wo_b` rotations. Not yet: compress ratios other than 1 and 2, the indexer's all-scanned path past 512
//! keys, the padded candidate path, and the scores' non-power-of-two top-k; those are refused with
//! `EngineError::UnsupportedCompressionRatio`, `UnsupportedIndexBlocks`, `UnsupportedPaddedCandidates` and
//! `UnsupportedTopK`.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use tf_config::Config;

use crate::cuda_abi::CaptureMode;
use crate::cuda_driver::Driver;
use crate::cuda_runtime::{begin_capture, end_capture, launch_count, Event, Exec, Stream};
use crate::engram;
use crate::engine::EngineError;
use crate::exact;
use crate::exl3_experts;
use crate::exl3_linear::{self, DType};
use crate::l2pf::{self, Mode, Site, Sites, Span, Table};
use crate::ops::Prefetch;
use crate::prompt::{self, Arena, Caches, Chunk, EngramHost, Engine, Rope, Shared};
use crate::round_glue;
use crate::router_gemv;
use crate::tri::{self, TritonLaunch};
use crate::tri_attn;
use crate::tri_basic;
use crate::tri_hc;
use crate::tri_index;
use crate::tri_norm;
use crate::weights::{Layer, Linear};

pub use crate::model_plan::{Rows, Window};
pub use crate::round_plan::Phase;

/// kernels.ROUND_ROWS (TF_DS_ROUND_ROWS unset: TF_DS_DECODE_ROWS, 16): a round's rows at most.
pub const MAX_ROWS: usize = 64; // the most rows any round-row setting (Engine.round_rows) gives a round
/// The served round-row bound when TF_DS_ROUND_ROWS is unset (kernels.DECODE_ROWS); the four-node lane serves 48.
pub const DEFAULT_ROWS: usize = 16;
/// graph.py BUCKET_MIN (TF_DS_BUCKET_MIN unset).
pub const BUCKET_MIN: usize = 1024;
/// The window ring's rows a slot (model.py: window + RING_EXTRA).
pub const RING_EXTRA: usize = prompt::RING_EXTRA;
/// The compressor's positional store's rows a slot (model.py RAW).
pub const RAW_ROWS: usize = prompt::RAW_ROWS;

/// graph.py bucket_for: the context bucket of a round whose deepest row sees n positions, in a pool of `cap`.
pub fn bucket_for(n: usize, cap: usize) -> usize {
    let mut b = BUCKET_MIN;
    while b < n {
        b *= 2;
    }
    b.min(cap.max(BUCKET_MIN))
}

/// The points a round exchanges or ends with, in the order the served build's recorder sees them (a checker's hook).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Point {
    EngramProj,
    EngramGather,
    AttnIn,
    AttnOut,
    AttnGather,
    MoeIn,
    MoeOut,
    MoeGather,
    HeadCols,
    HeadGather,
    Logits,
    Taps,
}

/// A checker of a round's buffers between its steps (synchronized first by the checker): false stops the round.
pub struct Probe {
    pub ctx: *mut c_void,
    pub at: fn(*mut c_void, Point, usize, u64) -> Result<bool, EngineError>,
}

impl Probe {
    fn check(pb: Option<&Probe>, what: Point, layer: usize, dev: u64) -> Result<(), EngineError> {
        let Some(p) = pb else {
            return Ok(());
        };
        if (p.at)(p.ctx, what, layer, dev)? {
            Ok(())
        } else {
            Err(EngineError::RoundMismatch)
        }
    }
}

/// The index tensors rounds.py's _ix makes from a round's inputs, by row (int64 [R] each, gi [R, 2]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum Glue {
    Wslot = 0,
    Wbase = 1,
    Cbase1 = 2,
    Ctarget1 = 3,
    Gpos1 = 4,
    Vis1 = 5,
    Cbase2 = 6,
    Ctarget2 = 7,
    Gpos2 = 8,
    Vis2 = 9,
    Rslot = 10,
    Gi = 11,
}
/// gi (the last) takes two rows.
const GLUE_N: usize = round_glue::GLUE_N;

/// A round's buffers for up to MAX_ROWS rows (Python allocates them a round; their contents never carry over).
pub struct Round<'a> {
    pub r: usize,
    pub bucket: usize,
    pub glue: u64, // int64 [GLUE_N, MAX_ROWS]
    // RoundDecoder.inputs: one int64 [5, R] buffer (ids, positions, slots, the extent's base and end), so a round's
    // positions sit R * 8 bytes in: the alignment its kernels were specialized for (16-byte at even R only)
    pub inputs: u64,
    pub ids: u64,
    pub pos: u64,
    pub zero: u64, // int64 [1] = 0: m._zero, sparse_attn's WLO in ring mode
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
    pub qa: u64,   // bf16 [R, q_lora]
    pub ykv: u64,  // bf16 [R, head_dim]
    pub ckv: u64,  // the compressor's kv projection: bf16 (ratio 1) or fp32 [R, head_dim]
    pub cgate: u64, // fp32 [R, head_dim]
    pub qr: u64,   // bf16 [R, q_lora]
    pub kout: u64, // bf16 [R, head_dim]: q_kv_norm's KV rows
    pub xhq: u64,  // fp16 [wq_b, idx_wq_b][R, q_lora]: their rotated input rows (q_proj's group buffers)
    pub q: u64,    // bf16 [R, heads, head_dim]
    pub iq: u64,   // bf16 [R, index_heads, index_dim]
    pub iq4: u64,  // its fp4_qd bytes
    pub iw: u64,   // bf16 [R, index_heads]
    pub keys: u64, // int64 [R, nb]
    pub score: u64, // fp32 [R, nb]
    pub cand: u64, // u8 [R, nb / candidate_block]
    pub has_cand: bool,
    // past candidate_blocks blocks (TF_DS_CAND_ONLY, served on): the candidate source's block maxima, their top blocks
    // and the pool as block ids (int32 [R, candidate_blocks], -1 none) the later layers score alone
    pub bmax: u64, // fp32 [R, nb / candidate_block]
    pub pidx: u64, // int64 [R, candidate_blocks]
    pub cblk: u64, // int32 [R, candidate_blocks]
    pub has_cblk: bool,
    pub cidx: u64, // int64 [R, index_topk]
    pub kk: usize,
    pub ktop: u64, // int64 [R, index_topk]: torch's top-k values
    pub tmax: u64, // int64 [R, nb / 64]: each 64-key tile's largest key (past TOPK_FUSED_MAX keys)
    pub pbufs: tri_index::PrunedBufs, // topk_select_pruned's tpos [R, k], cand [R, k * 64] and every [R]
    pub kvg: u64,  // fp32 [R, 2, head_dim]: the group's positional-store rows
    pub sg: u64,
    pub lat2: u64, // bf16 [R, head_dim]: the pair's weighted sum
    pub lat: u64,  // bf16 [R, head_dim]: the compressed latent
    pub ikp: u64,  // bf16 [R, index_dim]: idx_wk's projection
    pub ik: u64,   // bf16 [R, index_dim]: the index key
    pub o: u64,    // bf16 [R, heads, head_dim]
    pub pm_: u64,  // fp32 [R, heads, 8]: the split keys' partials
    pub pl_: u64,
    pub po_: u64, // fp32 [R, heads, 8, head_dim]
    pub xhwo: u64, // fp16 [wo_a group][R, K]: wo_a's rotated input rows (the merge writes them)
    pub xb: u64,  // fp16 [R, wo_b.k]: wo_b's rotated input rows (wo_a's epilogue writes them)
    pub u: u64,   // bf16 [R, groups * o_lora]
    pub pa: u64,  // fp32 [R, D]
    pub ga: u64,  // fp32 [world, R, D]
    pub pa_bf16: u64, // bf16 [R, D]: the attention partial rounded (TF_DSV41_GATHER_BF16)
    pub ga_bf16: u64, // bf16 [world, R, D]: its bf16 gather
    // MoE
    pub gl: u64,   // fp32 [R, D / 256, experts]: the gate's chunk sums (the gemv router's [R, E] logits fit)
    pub pick: u64, // int32 [R, slots]
    pub mw: u64,   // fp32 [R, slots]
    pub router_cnt: u64, // int32 [128]: the gemv router's per-row-tile counters, 0 between launches
    pub pm: u64,   // fp32 [R, D]
    pub gm: u64,   // fp32 [world, R, D]
    pub pm_bf16: u64, // bf16 [R, D]: the MoE partial rounded (TF_DSV41_GATHER_BF16)
    pub gm_bf16: u64, // bf16 [world, R, D]: its bf16 gather
    // Engram
    pub e_in: u64, // bf16 [R, cols * engram_head_dim]: the rows read for this rank's hash columns
    pub ek: u64,   // fp32 [R, engram_wkv.n]
    pub ekg: u64,  // fp32 [world, R, engram_wkv.n]
    pub ekv: u64,  // bf16 [R, engram_wkv.n]
    // the head and the taps
    pub xc: u64,     // bf16 [R, D]
    pub hl: u64,     // fp32 [R, columns]
    pub hg: u64,     // fp32 [world, R, columns]
    pub logits: u64, // fp32 [R, world * columns]: the rows' logits, the ranks' columns in rank order
    pub taps: u64,   // bf16 [R, taps * D]
    // wo_a's suh concatenated a layer (wo_a_rot: torch.cat of the slices' suh, cached on the layer)
    pub wo_suh: Vec<u64>,
    pub sink: tri_hc::Sink,
    // the mixes' side work (their dots and the Sinkhorn: useSide) on a stream of its own, joined at the next mix
    pub side: Option<Stream<'a>>,
    pub join: Option<Event<'a>>,
    pub side_out: bool,
    /// The Sinkhorn fork event (`rd.sink.fork` in Zig; Rust's `tri_hc::Sink` is a marker and cannot hold it).
    pub sink_fork: Event<'a>,
    // the paced L2 prefetch (usePrefetch): the next kernels' weights touched into L2 on a stream of its own
    pub pf: Option<Stream<'a>>,
    pub pf_fork: Option<Event<'a>>,
    pub pf_join: Option<Event<'a>>,
    pub pf_out: bool,
    // TF_DSV41_L2PF: each layer's site tables (empty unless mode is Bulk) and the head's
    pub pf_sites: Vec<Sites>,
    pub pf_head: Table,
    pub timer: Option<*mut PhaseTimer<'a>>, // eager rounds' GPU time by phase (a profile)
    // a profile's kernel launches by the phase they end in (eager rounds: in a graph only its capture launches)
    pub launches: [u64; 32],
    pub launch_mark: u64,
    pub clk_layers: bool, // a clock at each layer's end alone (tag 64 + the layer), TF_DS_CLOCK_MARKS=2
    pub clk_marks: bool,
    pub clk_ratio: Option<u8>, // phase clocks only in the layers of this compress ratio (TF_DS_CLOCK_MARKS=3: ratio 2)
    pub cur_ratio: u8,         // the layer a stretch is on (its compress ratio)
    pub clk: u64, // [1 + 2 * MAX_CLOCKS] u64: the count, then each clock and its phase (PhaseTimer.Phase or clock_*)
}

impl<'a> Round<'a> {
    pub fn init<'e, 'b>(
        e: &Engine<'e>,
        a: &mut Arena<'b>,
        pool_cap: usize,
    ) -> Result<Round<'e>, EngineError> {
        let c = e.c;
        let w = e.w;
        let rows = e.round_rows;
        if !(DEFAULT_ROWS..=MAX_ROWS).contains(&rows) {
            return Err(EngineError::BadRoundRows);
        }
        let d = c.hidden as usize;
        let hc = c.hc_mult as usize;
        let hd = c.head_dim as usize;
        let hl = e.heads();
        let l0 = &w.layers[0];
        let nb_max = bucket_for(pool_cap, pool_cap);
        let cb = c.candidate_block_size as usize;
        let mut wo_k = 0usize;
        for wo in &l0.wo_a[..l0.groups as usize] {
            wo_k += wo.k as usize;
        }
        let sink_fork = Event::new(e.d, false)?;
        let mut rd = Round {
            r: 0,
            bucket: 0,
            glue: a.take(GLUE_N * MAX_ROWS * 8)?,
            inputs: a.take(5 * rows * 8)?,
            ids: 0,
            pos: 0,
            zero: a.take(8)?,
            h: a.take(rows * hc * d * 2)?,
            h_alt: a.take(rows * hc * d * 2)?,
            x: a.take(rows * d * 2)?,
            part: a.take(rows * tri_basic::HC_BLOCKS * 32 * 4)?,
            pre: a.take(rows * hc * 4)?,
            pre_a: a.take(rows * hc * 4)?,
            pre_f: a.take(rows * hc * 4)?,
            post: a.take(rows * hc * 4)?,
            comb: a.take(rows * hc * hc * 4)?,
            qa: a.take(rows * c.q_lora as usize * 2)?,
            ykv: a.take(rows * hd * 2)?,
            ckv: a.take(rows * hd * 4)?,
            cgate: a.take(rows * hd * 4)?,
            qr: a.take(rows * c.q_lora as usize * 2)?,
            kout: a.take(rows * hd * 2)?,
            xhq: a.take(2 * rows * c.q_lora as usize * 2)?,
            q: a.take(rows * hl * hd * 2)?,
            iq: a.take(rows * c.index_heads as usize * c.index_dim as usize * 2)?,
            iq4: a.take(rows * c.index_heads as usize * c.index_dim as usize * 2)?,
            iw: a.take(rows * c.index_heads as usize * 2)?,
            keys: a.take(rows * nb_max * 8)?,
            score: a.take(rows * nb_max * 4)?,
            cand: a.take(rows * (nb_max / cb + 1))?,
            has_cand: false,
            bmax: a.take(rows * (nb_max / cb + 1) * 4)?,
            pidx: a.take(rows * c.candidate_blocks as usize * 8)?,
            cblk: a.take(rows * c.candidate_blocks as usize * 4)?,
            has_cblk: false,
            cidx: a.take(rows * c.index_topk as usize * 8)?,
            kk: 0,
            ktop: a.take(rows * c.index_topk as usize * 8)?,
            tmax: a.take(rows * (nb_max / tri_index::TILE + 1) * 8)?,
            pbufs: tri_index::PrunedBufs {
                tpos: a.take(rows * c.index_topk as usize * 8)?,
                cand: a.take(rows * c.index_topk as usize * tri_index::TILE * 8)?,
                every: a.take(rows * 8)?,
            },
            kvg: a.take(rows * 2 * hd * 4)?,
            sg: a.take(rows * 2 * hd * 4)?,
            lat2: a.take(rows * hd * 2)?,
            lat: a.take(rows * hd * 2)?,
            ikp: a.take(rows * c.index_dim as usize * 2)?,
            ik: a.take(rows * c.index_dim as usize * 2)?,
            o: a.take(rows * hl * hd * 2)?,
            pm_: a.take(rows * hl * tri_attn::ATTN_SPLITS * 4)?,
            pl_: a.take(rows * hl * tri_attn::ATTN_SPLITS * 4)?,
            po_: a.take(rows * hl * tri_attn::ATTN_SPLITS * hd * 4)?,
            xhwo: a.take(rows * wo_k * 2)?,
            xb: a.take(rows * l0.wo_b.k as usize * 2)?,
            u: a.take(rows * l0.groups as usize * l0.wo_a[0].n as usize * 2)?,
            pa: a.take(rows * d * 4)?,
            ga: a.take(e.world * rows * d * 4)?,
            pa_bf16: a.take(rows * d * 2)?,
            ga_bf16: a.take(e.world * rows * d * 2)?,
            gl: a.take(rows * (d / 256) * c.experts as usize * 4)?,
            pick: a.take(rows * e.slots() * 4)?,
            mw: a.take(rows * e.slots() * 4)?,
            router_cnt: a.take(router_gemv::CNT_MAX * 4)?,
            pm: a.take(rows * d * 4)?,
            gm: a.take(e.world * rows * d * 4)?,
            pm_bf16: a.take(rows * d * 2)?,
            gm_bf16: a.take(e.world * rows * d * 2)?,
            e_in: 0,
            ek: 0,
            ekg: 0,
            ekv: 0,
            xc: 0,
            hl: 0,
            hg: 0,
            logits: 0,
            taps: 0,
            wo_suh: Vec::with_capacity(w.layers.len()),
            sink: tri_hc::Sink,
            side: None,
            join: None,
            side_out: false,
            sink_fork,
            pf: None,
            pf_fork: None,
            pf_join: None,
            pf_out: false,
            pf_sites: Vec::new(),
            pf_head: Table::EMPTY,
            timer: None,
            launches: [0; 32],
            launch_mark: 0,
            clk_layers: false,
            clk_marks: false,
            clk_ratio: None,
            cur_ratio: 0,
            clk: 0,
        };
        rd.ids = rd.inputs;
        rd.pos = rd.inputs;
        prompt::fill(e, rd.zero, 0, 8)?;
        prompt::fill(e, rd.router_cnt, 0, router_gemv::CNT_MAX * 4)?;
        {
            // topk_select_pruned's `every`: a visible count past every tile position (torch.full, each call)
            let ev = [tri_index::EVERY_VIS; MAX_ROWS];
            prompt::upload(e, rd.pbufs.every, &ev[..rows], rows * 8)?;
        }
        for lay in &w.layers {
            let Some(ew) = lay.engram_wkv else {
                continue;
            };
            let en = ew.n as usize;
            rd.e_in = a.take(rows * ew.k as usize * 2)?;
            rd.ek = a.take(rows * ew.n as usize * 4)?;
            rd.ekg = a.take(e.world * rows * en * 4)?;
            rd.ekv = a.take(rows * en * 2)?;
            break;
        }
        rd.xc = a.take(rows * d * 2)?;
        let hh = w.head.n as usize;
        rd.hl = a.take(rows * w.head.n as usize * 4)?;
        rd.hg = a.take(e.world * rows * hh * 4)?;
        rd.logits = a.take(rows * e.world * hh * 4)?;
        rd.taps = a.take(rows * c.dspark_targets.len().max(1) * d * 2)?;
        // wo_a_rot's suh: the slices' suh one after another (torch.cat's bytes)
        for lay in &w.layers {
            let mut k = 0usize;
            for wo in &lay.wo_a[..lay.groups as usize] {
                k += wo.k as usize;
            }
            let dst = a.take(k * 2)?;
            let mut off = 0usize;
            for wo in &lay.wo_a[..lay.groups as usize] {
                e.d.check(
                    unsafe {
                        (e.d.api.cuMemcpyDtoDAsync_v2)(
                            dst + (off * 2) as u64,
                            wo.suh,
                            wo.k as usize * 2,
                            e.s.handle(),
                        )
                    },
                    "cuMemcpyDtoDAsync",
                )?;
                off += wo.k as usize;
            }
            rd.wo_suh.push(dst);
        }
        // TF_DSV41_L2PF: the layer sites' tables, built once (the weights never move) like the Zig's boot fill
        if e.l2pf_settings.mode == Mode::Bulk {
            for lay in &w.layers {
                let sites = build_sites(e, a, lay, e.l2pf_settings.site_mask)?;
                rd.pf_sites.push(sites);
            }
            if e.l2pf_settings.budget_head >= 16 {
                let spans = l2pf::take(&l2pf::sources_head(&w.head), e.l2pf_settings.budget_head);
                rd.pf_head = upload_table(e, a, &spans)?;
            }
        }
        Ok(rd)
    }

    /// The mixes' side work (the dots of the stored streams and the Sinkhorn) on a stream of its own, as the served
    /// build runs it: forked behind each mix's finish, joined before the next mix reads what it wrote. Its kernels and
    /// their inputs are the same, so the bytes are.
    pub fn use_side(&mut self, e: &Engine<'a>) -> Result<(), EngineError> {
        if self.side.is_some() {
            return Ok(());
        }
        let s = Stream::new(e.d, true)?;
        let join = Event::new(e.d, false)?;
        self.join = Some(join);
        self.side = Some(s);
        // Zig sets rd.sink.s = s; Rust's Sink is a marker and the side stream is rd.side.
        Ok(())
    }

    pub fn drop_side(&mut self, _e: &Engine<'a>) {
        self.join = None;
        self.side = None;
        // Zig resets rd.sink.s = e.s; Rust's Sink carries no stream.
    }

    /// The paced L2 prefetch, as the served build's trace shows it: three launches a layer on a stream of its own, each
    /// touching the next kernels' weights into L2 while the current ones run. It writes nothing.
    pub fn use_prefetch(&mut self, e: &Engine<'a>) -> Result<(), EngineError> {
        if self.pf.is_some() {
            return Ok(());
        }
        let s = Stream::new(e.d, true)?;
        let fork = Event::new(e.d, false)?;
        let join = Event::new(e.d, false)?;
        self.pf_fork = Some(fork);
        self.pf_join = Some(join);
        self.pf = Some(s);
        Ok(())
    }

    pub fn drop_prefetch(&mut self) {
        self.pf_fork = None;
        self.pf_join = None;
        self.pf = None;
    }

    /// One paced L2 prefetch launch on its stream: `ranges` in order, the last one cut where the launch reaches
    /// `budget` bytes (the served launches move at most 16 MiB, 8 MiB behind wo_b).
    fn prefetch(
        &mut self,
        e: &Engine<'a>,
        ranges: &[[u64; 2]],
        budget: u64,
    ) -> Result<(), EngineError> {
        let Some(s) = self.pf.as_ref() else {
            return Ok(());
        };
        let mut a = Prefetch::default();
        let mut left = budget;
        for r in ranges {
            if r[1] == 0 || a.n == 16 || left == 0 {
                continue;
            }
            let take = r[1].min(left);
            let i = a.n as usize;
            a.ptr[i] = r[0];
            a.bytes[i] = take;
            a.n += 1;
            left -= take;
        }
        if a.n == 0 {
            return Ok(());
        }
        self.pf_fork.as_ref().unwrap().record(e.s)?;
        s.wait(self.pf_fork.as_ref().unwrap())?;
        e.ops.l2_prefetch(s, a)?;
        self.pf_join.as_ref().unwrap().record(s)?;
        self.pf_out = true;
        Ok(())
    }

    /// The main stream waits for the prefetches forked so far (a stretch ends joined: its graph's every stream).
    fn join_prefetch(&mut self, e: &Engine<'a>) -> Result<(), EngineError> {
        if !self.pf_out {
            return Ok(());
        }
        e.s.wait(self.pf_join.as_ref().unwrap())?;
        self.pf_out = false;
        Ok(())
    }

    /// TF_DSV41_L2PF_ROWS: a window wider than `rows` skips every table site (the Zig runner's `r.rows > p.rows`).
    fn pf_rows_ok(&self, e: &Engine<'_>) -> bool {
        self.r as u32 <= e.l2pf_settings.rows
    }

    /// One `tfl2pf::segments_kernel` launch (bulk) of `table` on the prefetch stream, forked behind the main stream.
    fn prefetch_segments(&mut self, e: &Engine<'a>, table: Table) -> Result<(), EngineError> {
        if table.is_empty() || !self.pf_rows_ok(e) {
            return Ok(());
        }
        let Some(s) = self.pf.as_ref() else {
            return Ok(());
        };
        let set = &e.l2pf_settings;
        let grid = l2pf::segments_grid(table.bytes, set.chunk, e.sms);
        self.pf_fork.as_ref().unwrap().record(e.s)?;
        s.wait(self.pf_fork.as_ref().unwrap())?;
        e.l2pf
            .launch_segments(s, table.ptr, table.rows, grid, 128, set.chunk, true)?;
        self.pf_join.as_ref().unwrap().record(s)?;
        self.pf_out = true;
        Ok(())
    }

    /// One `dsv41_l2pace::paced_kernel` launch of `table` on the prefetch stream, forked behind the main stream.
    fn prefetch_paced(&mut self, e: &Engine<'a>, table: Table) -> Result<(), EngineError> {
        if table.is_empty() || !self.pf_rows_ok(e) {
            return Ok(());
        }
        let Some(s) = self.pf.as_ref() else {
            return Ok(());
        };
        let set = &e.l2pf_settings;
        let ns = set.ns_per_piece();
        self.pf_fork.as_ref().unwrap().record(e.s)?;
        s.wait(self.pf_fork.as_ref().unwrap())?;
        e.l2pf.launch_paced(
            s,
            table.ptr,
            table.rows,
            set.pace_ctas,
            set.chunk,
            ns,
            set.delay_ns,
        )?;
        self.pf_join.as_ref().unwrap().record(s)?;
        self.pf_out = true;
        Ok(())
    }

    /// The short-context indexer skip for layer `nxt`: the same predicate as `attention`'s `idx_all` (the indexer
    /// selects every scanned key, so its projection is unused).
    fn skip_index_for(&self, e: &Engine<'_>, nxt: usize) -> bool {
        let c = e.c;
        let lay = &e.w.layers[nxt];
        let ratio = lay.ratio as usize;
        let has_idx = ratio != 0 && lay.idx_wq_b.is_some();
        let nb = if ratio != 0 { self.bucket / ratio } else { 0 };
        has_idx && nxt as i64 != c.candidate_source && nb <= c.index_topk as usize
    }

    /// Site `.x` for layer `nxt` (the next layer's attention input linears), paced on the prefetch stream: `.x.noix`
    /// when the short-context indexer skip runs and TF_DSV41_L2PF_SKIP_IX is on, else `.x`.
    fn prefetch_x(&mut self, e: &Engine<'a>, nxt: usize) -> Result<(), EngineError> {
        let set = &e.l2pf_settings;
        if set.mode != Mode::Bulk || !set.site_on(Site::X) || l2_skip() & 4 != 0 {
            return Ok(());
        }
        let table = if set.skip_ix && self.skip_index_for(e, nxt) {
            self.pf_sites[nxt].x_noix
        } else {
            self.pf_sites[nxt].x
        };
        self.prefetch_paced(e, table)
    }

    /// The head (lm_head) prefetch after the last layer's MoE, paced on the prefetch stream.
    fn prefetch_head(&mut self, e: &Engine<'a>) -> Result<(), EngineError> {
        let set = &e.l2pf_settings;
        if set.mode != Mode::Bulk || set.budget_head < 16 || l2_skip() & 4 != 0 {
            return Ok(());
        }
        self.prefetch_paced(e, self.pf_head)
    }

    /// A clock kernel on the main stream (captured into a graph like any kernel, its slot fixed by the round's order).
    fn clock(&mut self, e: &Engine<'a>, ph: u8) -> Result<(), EngineError> {
        if self.clk == 0 {
            return Ok(());
        }
        e.ops
            .gpu_clock(e.s, self.clk, ph as u32, ph == CLOCK_START, MAX_CLOCKS as u32)?;
        Ok(())
    }

    fn mark(&mut self, e: &Engine<'a>, p: Phase) -> Result<(), EngineError> {
        if self.clk != 0
            && self.clk_marks
            && (self.clk_ratio.is_none() || self.clk_ratio == Some(self.cur_ratio))
        {
            let now = launch_count();
            self.launches[p.index()] += now.wrapping_sub(self.launch_mark);
            self.launch_mark = now;
            self.clock(e, p.index() as u8)?;
        }
        if let Some(t) = self.timer {
            // The timer is a raw pointer in Zig; the caller keeps it alive (and synchronized) around the round.
            unsafe {
                (*t).mark(e.s, p)?;
            }
        }
        Ok(())
    }

    /// The main stream waits for the side work forked so far.
    fn join_side(&mut self, e: &Engine<'a>) -> Result<(), EngineError> {
        if !self.side_out {
            return Ok(());
        }
        e.s.wait(self.join.as_ref().unwrap())?;
        self.side_out = false;
        Ok(())
    }

    fn g(&self, k: Glue) -> u64 {
        self.glue + (k as u64) * MAX_ROWS as u64 * 8
    }
}

/// The forward's start clock tag.
pub const CLOCK_START: u8 = 250;
/// Before a stretch: the GPU waiting on the host since the last clock.
pub const CLOCK_WAIT: u8 = 251;
/// After a stretch: its work past its last phase.
pub const CLOCK_TAIL: u8 = 252;
/// The clock buffer's slots.
pub const MAX_CLOCKS: usize = 512;

/// A measurement's L2 prefetches left out (TF_DS_L2_SKIP, read at Model.open: bit 1 the "attn" fork after q, 2 the
/// "moe" fork after wo_b, 4 the "next" fork after the experts); 0 in service.
pub static L2_SKIP: AtomicU8 = AtomicU8::new(0);

/// The forks' MiB (the served L2_ATTN_MB, L2_MOE_MB, L2_NEXT_MB and L2_STRETCH_END_MB: 16, 8, 16, 4).
pub static L2_MB: [AtomicU64; 4] = [
    AtomicU64::new(16),
    AtomicU64::new(8),
    AtomicU64::new(16),
    AtomicU64::new(4),
];

pub(crate) fn l2_skip() -> u8 {
    L2_SKIP.load(Ordering::Relaxed)
}

fn l2_mb(i: usize) -> u64 {
    L2_MB[i].load(Ordering::Relaxed)
}

/// Uploads `spans` as a table of `(address, bytes)` int64 rows into the arena: a `Table` for `l2pf`'s launches.
pub fn upload_table(
    e: &Engine<'_>,
    a: &mut Arena<'_>,
    spans: &[Span],
) -> Result<Table, EngineError> {
    if spans.is_empty() {
        return Ok(Table::EMPTY);
    }
    let mut words: Vec<i64> = Vec::with_capacity(2 * spans.len());
    for sp in spans {
        words.push(sp.addr as i64);
        words.push(sp.bytes as i64);
    }
    let ptr = a.take(16 * spans.len())?;
    prompt::upload(e, ptr, &words, 16 * spans.len())?;
    Ok(Table {
        ptr,
        rows: spans.len(),
        bytes: spans.iter().map(|s| s.bytes).sum(),
    })
}

/// A layer's L2PF site tables (`.o`, `.f`, `.x` and `.x.noix`), filled from its weights within the site budgets for
/// the sites `mask` names (bit0 `.o`, bit1 `.f`, bit2 `.x`).
pub fn build_sites(
    e: &Engine<'_>,
    a: &mut Arena<'_>,
    lay: &Layer,
    mask: u8,
) -> Result<Sites, EngineError> {
    let s = &e.l2pf_settings;
    let mut st = Sites::default();
    if s.mode != Mode::Bulk {
        return Ok(st);
    }
    if mask & Site::O.bit() != 0 {
        let spans = l2pf::take(&l2pf::sources_o(lay), s.site_budget(Site::O));
        st.o = upload_table(e, a, &spans)?;
    }
    if mask & Site::F.bit() != 0 {
        let spans = l2pf::take(&l2pf::sources_f(lay, e.c, s), s.site_budget(Site::F));
        st.f = upload_table(e, a, &spans)?;
    }
    if mask & Site::X.bit() != 0 {
        let spans = l2pf::take(
            &l2pf::sources_x(lay, s.x_reorder),
            s.site_budget(Site::X),
        );
        st.x = upload_table(e, a, &spans)?;
        if lay.idx_wq_b.is_some() {
            let spans = l2pf::take(&l2pf::sources_x_noix(lay), s.site_budget(Site::X));
            st.x_noix = upload_table(e, a, &spans)?;
        }
    }
    Ok(st)
}

/// rounds.py _ix's tensors for these rows (each row's slot and extent), made on the host and uploaded in one copy.
fn set_glue(e: &Engine<'_>, rd: &mut Round<'_>, rows: &Rows) -> Result<(), EngineError> {
    let r = rows.ids.len();
    let g = round_glue::glue(rows, e.c.window as usize, RING_EXTRA, RAW_ROWS);
    let hg = g.to_buffer(MAX_ROWS);
    prompt::upload(e, rd.glue, &hg, hg.len() * 8)?;
    // RoundDecoder.set: [ids, pos, slots, base, end] in one [5, R] copy
    let inp = round_glue::inputs(rows);
    prompt::upload(e, rd.inputs, &inp, 5 * r * 8)?;
    rd.ids = rd.inputs;
    rd.pos = rd.inputs + (r * 8) as u64;
    Ok(())
}

/// The layer's RoPE table rows (model.py _cs: the compressed table for a compressed layer).
fn rope_of(e: &Engine<'_>, lay: &Layer) -> Rope {
    if lay.ratio != 0 {
        e.compressed
    } else {
        e.plain
    }
}

/// _attention2 with _kv_idx (kv_done: q_kv_norm wrote the window KV), the served switches, xh none (hc_rot off): the
/// layer's attention partial pa [R, D] fp32 from its mixed rows x.
#[allow(clippy::too_many_arguments)]
fn attention<'a>(
    e: &Engine<'a>,
    rd: &mut Round<'a>,
    ch: &Chunk,
    cs: &Caches,
    rings: &[u64],
    sh: &mut Shared,
    li: usize,
) -> Result<(), EngineError> {
    let lay = e.w.layers[li];
    let c = e.c;
    let r = rd.r;
    let hd = c.head_dim as usize;
    let rd_dim = c.rope_dim as usize;
    let hl = e.heads();
    let ratio = lay.ratio as usize;
    let rope = rope_of(e, &lay);
    let ring = rings[li];
    let ring_rows = c.window as usize + RING_EXTRA;
    let pos = rd.pos;
    let groups = lay.groups as usize;
    // attn_in: wq_a, wkv and (a kv source of a compressed layer) the compressor's, one group
    let has_comp = ratio != 0 && lay.comp_wkv.is_some();
    let ck_dt = if ratio == 1 { DType::Bf16 } else { DType::F32 };
    {
        let mut ls = [Linear::default(); 4];
        let mut outs = [0u64; 4];
        let mut lds = [0usize; 4];
        let mut dts = [DType::Bf16; 4];
        let mut n = 0usize;
        ls[n] = lay.wq_a;
        outs[n] = rd.qa;
        lds[n] = lay.wq_a.n as usize;
        dts[n] = DType::Bf16;
        n += 1;
        ls[n] = lay.wkv;
        outs[n] = rd.ykv;
        lds[n] = hd;
        dts[n] = DType::Bf16;
        n += 1;
        if has_comp {
            ls[n] = lay.comp_wkv.unwrap();
            outs[n] = rd.ckv;
            lds[n] = hd;
            dts[n] = ck_dt;
            n += 1;
            if let Some(cg) = lay.comp_wgate {
                ls[n] = cg;
                outs[n] = rd.cgate;
                lds[n] = hd;
                dts[n] = DType::F32;
                n += 1;
            }
        }
        let xs = [rd.x; 4];
        let ldxs = [c.hidden as usize; 4];
        prompt::grouped(
            e,
            ch,
            r,
            &ls[..n],
            &xs[..n],
            &ldxs[..n],
            &outs[..n],
            &lds[..n],
            &dts[..n],
        )?;
    }
    rd.mark(e, Phase::AIn)?;
    // the indexer's top-k takes every entry it scans (short contexts): its selection needs no scores
    let has_idx = ratio != 0 && lay.idx_wq_b.is_some();
    let nb: usize = if ratio != 0 { rd.bucket / ratio } else { 0 };
    let idx_all = has_idx && li as i64 != c.candidate_source && nb <= c.index_topk as usize;
    let need_iq = has_idx && !idx_all;
    // q_proj with kv (rot_q): q's RMSNorm writes wq_b's (and the indexer wq_b's) rotated rows and the window KV into
    // the ring in one launch; wq_b's epilogue applies q's RoPE
    {
        let mut rot = [tri_norm::Rot { suh: 0, h: 0 }; 2];
        let mut calls = [exl3_linear::Call {
            layer: Linear::default(),
            x: 0,
            ldx: 0,
            x_dtype: DType::Bf16,
            xh: 0,
            y: 0,
            ldy: 0,
            y_dtype: DType::Bf16,
            counters: 0,
            rot: None,
            rope: None,
        }; 2];
        let mut n = 0usize;
        let qls: [Option<Linear>; 2] = [
            Some(lay.wq_b),
            if need_iq { lay.idx_wq_b } else { None },
        ];
        let outs = [rd.q, rd.iq];
        for ol in qls {
            let Some(l) = ol else {
                continue;
            };
            let xh = rd.xhq + (n * r * c.q_lora as usize * 2) as u64;
            rot[n] = tri_norm::Rot { suh: l.suh, h: xh };
            calls[n] = exl3_linear::Call {
                layer: l,
                x: 0,
                ldx: 0,
                x_dtype: DType::Bf16,
                xh,
                y: outs[n],
                ldy: l.n as i64,
                y_dtype: DType::Bf16,
                counters: 0,
                rot: None,
                rope: if n == 0 {
                    Some(exl3_linear::RopeOut {
                        cos: rope.cos,
                        sin: rope.sin,
                        pos,
                        hd: hd as u32,
                        rd: rd_dim as u32,
                    })
                } else {
                    None
                },
            };
            n += 1;
        }
        let l = tri_norm::q_kv_norm(
            e.t,
            rd.qa,
            lay.wq_a.n as usize,
            lay.q_norm,
            c.eps,
            &rot[..n],
            rd.ykv,
            lay.kv_norm,
            rope.cos,
            rope.sin,
            pos,
            ring,
            ring_rows,
            rd.g(Glue::Wslot),
            true,
            rd_dim,
            rd.qr,
            rd.kout,
            r,
            lay.wq_a.n as usize,
            hd,
        )?;
        e.run_triton(&l)?;
        prompt::grouped_rotated(e, ch, r, &mut calls[..n])?;
    }
    // the prefetch: this layer's wo_a and wo_b behind q's linears
    if e.l2pf_settings.mode == Mode::Bulk {
        let pf = &e.l2pf_settings;
        if pf.site_on(Site::O) && l2_skip() & 1 == 0 && !(pf.o_no_ix && lay.idx_wq_b.is_some()) {
            let t = rd.pf_sites[li].o;
            rd.prefetch_segments(e, t)?;
        }
    } else {
        let mut ranges = [[0u64; 2]; 5];
        for (j, wo) in lay.wo_a[..groups].iter().enumerate() {
            ranges[j] = linear_bytes(wo);
        }
        ranges[4] = linear_bytes(&lay.wo_b);
        if l2_skip() & 1 == 0 {
            rd.prefetch(e, &ranges, l2_mb(0) << 20)?;
        }
    }
    rd.mark(e, Phase::AQ)?;
    // _kv_idx: the compressor's caches (a kv source) and the indexer's selection
    let mut comp = tri_attn::Comp::None;
    let mut cbase: Option<u64> = None;
    if ratio != 0 {
        let cb_k = if ratio == 1 {
            Glue::Cbase1
        } else {
            Glue::Cbase2
        };
        cbase = Some(rd.g(cb_k));
        if lay.comp_wkv.is_some() {
            if ratio == 1 {
                let l = tri_basic::rmsnorm(
                    e.t,
                    rd.ckv,
                    hd,
                    lay.comp_norm,
                    rd.lat,
                    hd,
                    c.eps,
                    r,
                    hd,
                );
                e.run_triton(&l)?;
            } else if ratio == 2 {
                // rk[rslot] = kv, rs[rslot] = score; the group's two rows back (rk[gi], rs[gi]); the pair's softmax-
                // weighted sum to bf16 (torch's ops: exact.compress2's bytes), then the RMSNorm (Triton's)
                e.ops.scatter_rows(
                    e.s,
                    rd.ckv,
                    hd * 4,
                    rd.g(Glue::Rslot),
                    cs.raw_kv[li],
                    hd * 4,
                    hd * 4,
                    r,
                )?;
                e.ops.scatter_rows(
                    e.s,
                    rd.cgate,
                    hd * 4,
                    rd.g(Glue::Rslot),
                    cs.raw_score[li],
                    hd * 4,
                    hd * 4,
                    r,
                )?;
                e.d.check(
                    unsafe { (e.d.api.cuMemsetD8Async)(ch.invalid, 0, 4, e.s.handle()) },
                    "cuMemsetD8Async",
                )?;
                e.ops.gather_rows(
                    e.s,
                    cs.raw_kv[li],
                    cs.slots * RAW_ROWS,
                    rd.g(Glue::Gi),
                    rd.kvg,
                    hd * 4,
                    2 * r,
                    ch.invalid,
                )?;
                e.ops.gather_rows(
                    e.s,
                    cs.raw_score[li],
                    cs.slots * RAW_ROWS,
                    rd.g(Glue::Gi),
                    rd.sg,
                    hd * 4,
                    2 * r,
                    ch.invalid,
                )?;
                e.exact.compress2(e.s, rd.kvg, rd.sg, rd.lat2, r, hd)?;
                let l = tri_basic::rmsnorm(
                    e.t,
                    rd.lat2,
                    hd,
                    lay.comp_norm,
                    rd.lat,
                    hd,
                    c.eps,
                    r,
                    hd,
                );
                e.run_triton(&l)?;
            } else {
                return Err(EngineError::UnsupportedCompressionRatio);
            }
            sh.kv_layer = Some(li);
            let ctarget = rd.g(if ratio == 1 {
                Glue::Ctarget1
            } else {
                Glue::Ctarget2
            });
            let gpos = rd.g(if ratio == 1 {
                Glue::Gpos1
            } else {
                Glue::Gpos2
            });
            if let Some(iwk) = lay.idx_wk {
                let id = c.index_dim as usize;
                prompt::grouped(
                    e,
                    ch,
                    r,
                    &[iwk],
                    &[rd.lat],
                    &[hd],
                    &[rd.ikp],
                    &[id],
                    &[DType::Bf16],
                )?;
                let l = tri_basic::rmsnorm(
                    e.t,
                    rd.ikp,
                    id,
                    lay.idx_k_norm,
                    rd.ik,
                    id,
                    c.eps,
                    r,
                    id,
                );
                e.run_triton(&l)?;
                let l = tri_norm::rope_heads(
                    e.t, rd.ik, rope.cos, rope.sin, gpos, rd_dim, false, r, 1, id,
                );
                e.run_triton(&l)?;
                let l = tri_attn::fp4_store(
                    e.t,
                    rd.ik,
                    id,
                    cs.idx_codes[li],
                    cs.idx_scales[li],
                    ctarget,
                    r,
                    id,
                    32,
                    false,
                );
                e.run_triton(&l)?;
            }
            // the latent rotated in place (it is not read again), then stored
            let l = tri_norm::rope_heads(
                e.t, rd.lat, rope.cos, rope.sin, gpos, rd_dim, false, r, 1, hd,
            );
            e.run_triton(&l)?;
            let l = tri_attn::fp4_store(
                e.t,
                rd.lat,
                hd,
                cs.comp_codes[li],
                cs.comp_scales[li],
                ctarget,
                r,
                hd,
                16,
                true,
            );
            e.run_triton(&l)?;
        }
        let src = sh.kv_layer.ok_or(EngineError::NoKvSource)?;
        let vis = rd.g(if ratio == 1 { Glue::Vis1 } else { Glue::Vis2 });
        if idx_all {
            // topk_indices of every scanned key is 0 .. nb - 1 whatever the scores, then the visible mask (on the
            // device: no host round trip in the round)
            if nb > 512 {
                return Err(EngineError::UnsupportedIndexBlocks);
            }
            e.ops.iota_vis(e.s, vis, rd.cidx, nb, r)?;
            rd.kk = nb;
        } else if lay.idx_wq_b.is_some() {
            let ih = c.index_heads as usize;
            let id = c.index_dim as usize;
            let k = tri_index::IndexK::Fp4 {
                codes: cs.idx_codes[src],
                scales: cs.idx_scales[src],
            };
            let l = tri_norm::rope_heads(
                e.t, rd.iq, rope.cos, rope.sin, pos, rd_dim, false, r, ih, id,
            );
            e.run_triton(&l)?;
            let l = tri_attn::fp4_qd_p2(e.t, rd.iq, rd.iq4, r * ih * id);
            e.run_triton(&l)?;
            let l = tri_norm::rowmm_wts(
                e.t,
                rd.x,
                c.hidden as usize,
                lay.idx_proj_h,
                exact::index_scale(c.index_dim as usize, c.index_heads as usize),
                rd.iw,
                r,
                c.hidden as usize,
                ih,
            );
            e.run_triton(&l)?;
            let kk = (c.index_topk as usize).min(nb);
            let pow2 = kk & kk.wrapping_sub(1) == 0;
            let after_src = c.candidate_source < li as i64;
            let top = tri_index::TopK {
                top: rd.ktop,
                ctx: Some(e as *const Engine<'_> as *mut c_void),
                run: prompt::torch_topk,
            };
            let cb = c.candidate_block_size as usize;
            if pow2 && after_src && rd.has_cblk {
                // past the pool's width: the pool's blocks scored alone (the same keys there; the -inf keys elsewhere
                // left out: the same top-k), then the selection
                let nblk = c.candidate_blocks as usize;
                let l = tri_index::index_keys_cand(
                    e.t,
                    rd.iq4,
                    k,
                    rd.iw,
                    vis,
                    nb,
                    rd.cblk,
                    nblk,
                    nblk,
                    cb,
                    cbase,
                    rd.keys,
                    r,
                    ih,
                    id,
                );
                e.run_triton(&l)?;
                let ls = tri_index::topk_select(
                    e.t,
                    rd.keys,
                    nblk * cb,
                    kk,
                    vis,
                    rd.cidx,
                    top,
                    r,
                    nblk * cb,
                )?;
                e.run_triton_all(&ls)?;
            } else if pow2 && li as i64 != c.candidate_source {
                // scores -> (the pool's mask) -> top-k keys in one launch, then the selection
                if after_src && nb > c.candidate_blocks as usize * cb {
                    return Err(EngineError::NoCandidatePool);
                }
                let cand: Option<tri_index::Cand> = if after_src {
                    if rd.has_cand {
                        Some(tri_index::Cand {
                            mask: rd.cand,
                            stride: nb / cb,
                        })
                    } else {
                        return Err(EngineError::NoCandidatePool);
                    }
                } else {
                    None
                };
                if nb > tri_index::TOPK_FUSED_MAX {
                    // long buckets: each 64-key tile's maximum too; topk_select_pruned (the k best tiles, or torch's
                    // top-k of every key when there are no more tiles than k)
                    let l = tri_index::index_keys(
                        e.t,
                        rd.iq4,
                        k,
                        rd.iw,
                        vis,
                        nb,
                        cbase,
                        cand,
                        cb,
                        Some(rd.tmax),
                        kk,
                        rd.keys,
                        r,
                        ih,
                        id,
                    );
                    e.run_triton(&l)?;
                    tri_index::topk_select_pruned(
                        e.t,
                        rd.keys,
                        nb,
                        rd.tmax,
                        kk,
                        vis,
                        rd.cidx,
                        rd.pbufs,
                        top,
                        r,
                        nb,
                        &mut |l| {
                            e.run_triton(l)
                                .map_err(|err| Box::new(err) as tri_index::TopKError)
                        },
                    )?;
                } else {
                    let l = tri_index::index_keys(
                        e.t,
                        rd.iq4,
                        k,
                        rd.iw,
                        vis,
                        nb,
                        cbase,
                        cand,
                        cb,
                        None,
                        kk,
                        rd.keys,
                        r,
                        ih,
                        id,
                    );
                    e.run_triton(&l)?;
                    let ls = tri_index::topk_select(
                        e.t, rd.keys, nb, kk, vis, rd.cidx, top, r, nb,
                    )?;
                    e.run_triton_all(&ls)?;
                }
            } else if pow2 && li as i64 == c.candidate_source {
                // the candidate source: the scores, the pool from them, then their keys' top-k
                let l = tri_index::index_score(
                    e.t,
                    rd.iq4,
                    k,
                    rd.iw,
                    vis,
                    nb,
                    rd.score,
                    cbase,
                    false,
                    None,
                    false,
                    r,
                    ih,
                    id,
                );
                e.run_triton(&l)?;
                if nb > c.candidate_blocks as usize * cb {
                    // _candidate_blocks: the block maxima (the newest pinned), their candidate_blocks best (ties to the
                    // lower block, ascending), those with a finite maximum as block ids, the rest -1
                    let nbk = (nb + cb - 1) / cb;
                    e.ops
                        .block_max(e.s, rd.score, nb, nb, cb, vis, rd.bmax, nbk, r)?;
                    e.ops.topk_indices(
                        e.s,
                        rd.bmax,
                        nbk,
                        r,
                        nbk,
                        c.candidate_blocks as usize,
                        rd.pbufs.every,
                        rd.pidx,
                    )?;
                    e.ops.pool_pick(
                        e.s,
                        rd.bmax,
                        nbk,
                        nbk,
                        rd.pidx,
                        c.candidate_blocks as usize,
                        0,
                        0,
                        rd.cblk,
                        r,
                    )?;
                    rd.has_cblk = true;
                } else {
                    if nb % cb != 0 {
                        // _candidates' padded path (buckets are whole blocks)
                        return Err(EngineError::UnsupportedPaddedCandidates);
                    }
                    e.ops.cand_fast(
                        e.s,
                        rd.score,
                        nb,
                        nb / cb,
                        cb,
                        vis,
                        rd.cand,
                        nb / cb,
                        r,
                    )?;
                    rd.has_cand = true;
                }
                if nb > tri_index::TOPK_FUSED_MAX {
                    let l = tri_index::score_keys(e.t, rd.score, Some(rd.tmax), rd.keys, r, nb);
                    e.run_triton(&l)?;
                    tri_index::topk_select_pruned(
                        e.t,
                        rd.keys,
                        nb,
                        rd.tmax,
                        kk,
                        vis,
                        rd.cidx,
                        rd.pbufs,
                        top,
                        r,
                        nb,
                        &mut |l| {
                            e.run_triton(l)
                                .map_err(|err| Box::new(err) as tri_index::TopKError)
                        },
                    )?;
                } else {
                    let l = tri_index::score_keys(e.t, rd.score, None, rd.keys, r, nb);
                    e.run_triton(&l)?;
                    let ls = tri_index::topk_select(
                        e.t, rd.keys, nb, kk, vis, rd.cidx, top, r, nb,
                    )?;
                    e.run_triton_all(&ls)?;
                }
            } else {
                // the scores' topk_indices path (a top-k of no power of two)
                return Err(EngineError::UnsupportedTopK);
            }
            rd.kk = kk;
        }
        comp = tri_attn::Comp::Fp4 {
            codes: cs.comp_codes[src],
            scales: cs.comp_scales[src],
        };
    }
    rd.mark(e, Phase::AIdx)?;
    // rot_attn: the merge applies the inverse RoPE and writes wo_a's rotated input rows; wo_ab with its fold
    let gk = lay.wo_a[0].k as usize;
    let attn = tri_attn::Attn {
        q: rd.q,
        out: rd.o,
        rows: r,
        h: hl,
        hd,
        sink: lay.sink,
        wsrc: ring,
        wsrc_rows: ring_rows,
        wlo: rd.zero,
        ring: true,
        comp,
        idx: if ratio != 0 { rd.cidx } else { 0 },
        n_idx: if ratio != 0 { rd.kk } else { 0 },
        pos,
        scale: prompt::scale(hd),
        window: c.window as usize,
        wbase: Some(rd.g(Glue::Wbase)),
        cbase,
        ring_rows,
        rot: Some(tri_attn::Rot {
            cos: rope.cos,
            sin: rope.sin,
            rd: rd_dim,
            suh: rd.wo_suh[li],
            xh: rd.xhwo,
            gh: gk / hd,
        }),
        parts: tri_attn::Parts {
            pm: rd.pm_,
            pl: rd.pl_,
            po: rd.po_,
        },
        one_split: false,
    };
    let launches = tri_attn::sparse_attn(e.t, &attn)?;
    e.run_triton_all(&launches)?;
    rd.mark(e, Phase::ACore)?;
    let uw = groups * lay.wo_a[0].n as usize;
    let mut calls: Vec<exl3_linear::Call> = Vec::with_capacity(groups);
    let mut col = 0usize;
    let mut off = 0usize;
    for gi in 0..groups {
        let wo = lay.wo_a[gi];
        let rot = exl3_linear::RotOut {
            suh: lay.wo_b.suh,
            xh: rd.xb,
            ldr: lay.wo_b.k as i64,
            off: col as u32,
        };
        calls.push(exl3_linear::Call {
            layer: wo,
            x: 0,
            ldx: 0,
            x_dtype: DType::Bf16,
            xh: rd.xhwo + (off * 2) as u64,
            y: rd.u + (col * 2) as u64,
            ldy: uw as i64,
            y_dtype: DType::Bf16,
            counters: 0,
            rot: Some(rot),
            rope: None,
        });
        col += wo.n as usize;
        off += r * wo.k as usize;
    }
    prompt::grouped_rotated(e, ch, r, &mut calls)?;
    rd.mark(e, Phase::AWoa)?;
    rd.mark(e, Phase::AX)?;
    let mut cb_call = [exl3_linear::Call {
        layer: lay.wo_b,
        x: 0,
        ldx: 0,
        x_dtype: DType::Bf16,
        xh: rd.xb,
        y: rd.pa,
        ldy: lay.wo_b.n as i64,
        y_dtype: DType::F32,
        counters: 0,
        rot: None,
        rope: None,
    }];
    prompt::grouped_rotated(e, ch, r, &mut cb_call)?;
    // the prefetch behind wo_b: site .f's table (router bias/gate, shared expert gate/up) or the old ranges
    if e.l2pf_settings.mode == Mode::Bulk {
        let pf = &e.l2pf_settings;
        if pf.site_on(Site::F) && l2_skip() & 2 == 0 {
            let t = rd.pf_sites[li].f;
            rd.prefetch_paced(e, t)?;
        }
    } else if l2_skip() & 2 == 0 {
        let ranges = [
            [lay.hc_ffn[0], hc_fn_bytes(c)],
            [
                lay.gate_w,
                c.experts as u64 * c.hidden as u64 * 2,
            ],
            lay.experts.shared_gate,
            lay.experts.shared_up,
            lay.experts.shared_down,
        ];
        rd.prefetch(e, &ranges, l2_mb(1) << 20)?;
    }
    Ok(())
}

/// Model.moe of a decode window (shared_side off: SHARED_OVERLAP unset in the served lane): the gate's chunk sums
/// (rowmm_gate), the routing with the shared expert in every row's last slot, the routed experts' decode path.
fn moe<'a>(
    e: &Engine<'a>,
    rd: &mut Round<'a>,
    ch: &Chunk,
    li: usize,
) -> Result<(), EngineError> {
    let lay = e.w.layers[li];
    let c = e.c;
    let r = rd.r;
    let sl = e.slots();
    let mut routed = false;
    // TF_DSV41_ROUTER / TF_DSV41_EXPERT_TOPP: the native gemv router (gate GEMV + top-K + the folded prune) when its
    // image loaded and the shape fits; otherwise the Triton rowmm_gate + route below.
    if let Some(k) = e.router_gemv {
        let want = router_gemv::use_gemv(
            e.router_mode,
            router_gemv::DEFAULT_GEMV,
            e.expert_topp.is_some(),
        );
        let topk = c.topk as usize;
        let experts = c.experts as usize;
        let table = lay.experts.count as usize;
        if want
            && lay.gate_w_bf16 != 0
            && router_gemv::plan(r, experts, topk, sl, c.hidden as usize, c.hidden as usize, table).is_ok()
        {
            let prune = match e.expert_topp {
                Some(topp) => router_gemv::Prune {
                    min_w: 0.0,
                    topp: topp as f32,
                    scale: c.routed_scale,
                    min_k: 3,
                    orig: 0,
                    drop: table as i32,
                    dup: 0,
                    on: 1,
                },
                None => router_gemv::Prune::default(),
            };
            // no prune: the weights stay fp32, the Triton route's contract; prune: prune_row then the kit rounding
            let kit = prune.on != 0;
            router_gemv::route(
                k,
                e.s,
                rd.x,
                c.hidden as usize,
                lay.gate_w_bf16,
                lay.gate_b,
                rd.pick,
                rd.mw,
                rd.gl,
                rd.router_cnt,
                r,
                experts,
                topk,
                sl,
                c.routed_scale,
                kit,
                prune,
                0.0,
            )?;
            routed = true;
        }
    }
    if !routed {
        let (l, kc) = tri_norm::rowmm_gate(
            e.t,
            rd.x,
            c.hidden as usize,
            lay.gate_w,
            rd.gl,
            r,
            c.hidden as usize,
            c.experts as usize,
        );
        e.run_triton(&l)?;
        let l = tri_norm::route(
            e.t,
            rd.gl,
            kc,
            lay.gate_b,
            c.topk as usize,
            c.routed_scale,
            lay.experts.count as usize - 1,
            rd.pick,
            rd.mw,
            r,
            c.experts as usize,
            sl,
        );
        e.run_triton(&l)?;
    }
    rd.mark(e, Phase::MRt)?;
    exl3_experts::decode(
        e.ex,
        e.x3ld,
        e.s,
        &lay.experts,
        &ch.xsd,
        rd.x,
        c.hidden as usize,
        rd.pick,
        rd.mw,
        rd.pm,
        r,
        c.swiglu_limit,
        e.x3ld_epi,
        e.x3ld_epi_pd,
    )?;
    // the prefetch behind the experts: the next layer's `.x` table (an Engram layer's is deferred to after its wkv
    // GEMM with ENGRAM_LATE), after the last layer the head; old path: the next layer's mixes / the Engram wkv
    if e.l2pf_settings.mode == Mode::Bulk {
        if li + 1 < e.w.layers.len() {
            let nxt = li + 1;
            if !(e.l2pf_settings.engram_late && e.w.layers[nxt].engram_wkv.is_some()) {
                rd.prefetch_x(e, nxt)?;
            }
        } else {
            rd.prefetch_head(e)?;
        }
    } else if li + 1 < e.w.layers.len() {
        let nx = e.w.layers[li + 1];
        if let Some(ew) = nx.engram_wkv {
            if l2_skip() & 4 == 0 {
                rd.prefetch(e, &[linear_bytes(&ew)], l2_mb(3) << 20)?;
            }
        } else if l2_skip() & 4 == 0 {
            let ranges = [
                [nx.hc_attn[0], hc_fn_bytes(c)],
                linear_bytes(&nx.wq_a),
                linear_bytes(&nx.wkv),
                nx.comp_wkv.as_ref().map_or([0, 0], linear_bytes),
                nx.comp_wgate.as_ref().map_or([0, 0], linear_bytes),
                linear_bytes(&nx.wq_b),
            ];
            rd.prefetch(e, &ranges, l2_mb(2) << 20)?;
        }
    } else {
        rd.prefetch(e, &[linear_bytes(&e.w.head)], l2_mb(2) << 20)?;
    }
    Ok(())
}

/// An EXL3 linear's words: their first byte and length (k * n values of k2 / 2 bits).
pub fn linear_bytes(l: &Linear) -> [u64; 2] {
    [l.words, l.k as u64 * l.n as u64 * l.k2 as u64 / 16]
}

/// An mHC mix's weights hc_*_fn: fp32 [24, hc * d].
pub fn hc_fn_bytes(c: &Config) -> u64 {
    24 * c.hc_mult as u64 * c.hidden as u64 * 4
}

/// A round's GPU time by phase (tf-dsv41-lanes --profile 2): a timing event on the main stream at each phase's end,
/// the elapsed times read after the round. Eager rounds only (in a graph the events would be captured).
pub struct PhaseTimer<'a> {
    events: Vec<Event<'a>>,
    inner: crate::round_plan::PhaseTimer,
}

impl<'a> PhaseTimer<'a> {
    pub fn init(d: &'a Driver) -> Result<PhaseTimer<'a>, EngineError> {
        let mut events = Vec::with_capacity(crate::round_plan::MAX_MARKS);
        for _ in 0..crate::round_plan::MAX_MARKS {
            events.push(Event::new(d, true)?);
        }
        Ok(PhaseTimer {
            events,
            inner: crate::round_plan::PhaseTimer::new(),
        })
    }

    pub fn deinit(&mut self) {
        self.events.clear();
    }

    pub fn mark(&mut self, s: &Stream<'_>, p: Phase) -> Result<(), EngineError> {
        let n = self.inner.marks();
        if n == crate::round_plan::MAX_MARKS {
            return Ok(());
        }
        self.events[n].record(s)?;
        self.inner.mark(p);
        Ok(())
    }

    /// The round's marks read: each phase's time is from the mark before it to its own.
    pub fn finish(&mut self) -> Result<(), EngineError> {
        let n = self.inner.marks();
        if n == 0 {
            return Ok(());
        }
        self.events[n - 1].synchronize()?;
        let events = &self.events;
        let mut err: Option<EngineError> = None;
        self.inner.finish(|i| {
            match Event::elapsed_ms(&events[i], &events[i + 1]) {
                Ok(ms) => ms as f64,
                Err(e) => {
                    if err.is_none() {
                        err = Some(EngineError::Cuda(e));
                    }
                    0.0
                }
            }
        });
        match err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    pub fn ms(&self) -> &[f64; crate::round_plan::PHASE_COUNT] {
        &self.inner.ms
    }

    pub fn rounds(&self) -> u64 {
        self.inner.rounds
    }
}

/// What a stretch of a round leaves the next on the host: the stream buffers' roles, the taps written, the latest kv
/// source and selection, the indexer's pool flags and k. Every round starts from the same roles (the buffers' contents
/// never carry over), so a stretch's launches and what it leaves depend on its rows and bucket alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Carry {
    pub h: u64,
    pub spare: u64,
    pub pre: u64,
    pub pre_f: u64,
    pub ntap: usize,
    pub sh: Shared,
    pub kk: usize,
    pub has_cand: bool,
    pub has_cblk: bool,
}

/// The rounds' stretches as CUDA graphs (the served graph.py: one capture a rows and context bucket, the round cut
/// before each Engram layer, whose rows the host reads between the stretches): a stretch is captured the first time
/// its (rows, bucket, stretch) comes up and replayed after, with what it leaves. The same launches with the same
/// arguments as the eager round, so the same bytes.
pub struct Graphs<'a> {
    map: HashMap<Key, Entry<'a>>,
}

/// A captured stretch's key: its rows, context bucket and stretch index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    pub rows: u32,
    pub bucket: u64,
    pub stretch: u32,
}

struct Entry<'a> {
    exec: Exec<'a>,
    start: Carry,
    end: Carry,
}

impl<'a> Graphs<'a> {
    pub fn new() -> Self {
        Graphs {
            map: HashMap::new(),
        }
    }

    /// The captured stretches.
    pub fn count(&self) -> usize {
        self.map.len()
    }

    fn run(
        &mut self,
        key: Key,
        e: &Engine<'a>,
        rd: &mut Round<'a>,
        ch: &Chunk,
        cs: &Caches,
        rings: &[u64],
        cy: &mut Carry,
        li: usize,
        end: usize,
    ) -> Result<(), EngineError> {
        if let Some(en) = self.map.get(&key) {
            if en.start != *cy {
                return Err(EngineError::GraphStateMismatch);
            }
            en.exec.launch_on(e.s)?;
            *cy = en.end;
            rd.kk = cy.kk;
            rd.has_cand = cy.has_cand;
            rd.has_cblk = cy.has_cblk;
            return Ok(());
        }
        let start = *cy;
        begin_capture(e.s, CaptureMode::ThreadLocal)?;
        if let Err(err) = stretch(e, rd, ch, cs, rings, cy, li, end, None) {
            if let Ok(got) = end_capture(e.s) {
                drop(got);
            }
            return Err(err);
        }
        let graph = end_capture(e.s)?;
        let exec = graph.instantiate()?;
        drop(graph);
        self.map.insert(
            key,
            Entry {
                exec,
                start,
                end: *cy,
            },
        );
        let en = self.map.get(&key).unwrap();
        en.exec.launch_on(e.s)?;
        Ok(())
    }
}

impl Default for Graphs<'_> {
    fn default() -> Self {
        Self::new()
    }
}

/// A round of these rows through every layer and the head: rd.logits [R, vocab] and rd.taps. The caches (ring, the
/// compressed rows, the positional store) are the prompt's, extended by the rows; eh: the Engram host (the rows'
/// n-grams hashed from `seq`, the whole sequence's ids through the rows'). With `graphs` each stretch runs as its
/// graph and a probe sees only the round's end (its logits and taps).
#[allow(clippy::too_many_arguments)]
pub fn forward<'a>(
    e: &Engine<'a>,
    rd: &mut Round<'a>,
    ch: &Chunk,
    cs: &Caches,
    rings: &[u64],
    mut eh: Option<&mut EngramHost>,
    seq: &[i32],
    rows: Rows,
    pool_cap: usize,
    probe: Option<&Probe>,
    mut graphs: Option<&mut Graphs<'a>>,
) -> Result<(), EngineError> {
    let w = e.w;
    let r = rows.ids.len();
    if r == 0 || r > e.round_rows || rows.pos.len() != r {
        return Err(EngineError::BadRound);
    }
    rd.r = r;
    // kernels.round_rows(): up to the round's bound its rows take the row-invariant decode kernels
    let bound = tri::decode_rows();
    tri::set_decode_rows(e.round_rows);
    struct Restore(usize);
    impl Drop for Restore {
        fn drop(&mut self) {
            tri::set_decode_rows(self.0);
        }
    }
    let _restore = Restore(bound);
    let mut deepest = 0usize;
    for &p in &rows.pos {
        let p = usize::try_from(p).map_err(|_| EngineError::BadRound)?;
        deepest = deepest.max(p + 1);
    }
    rd.bucket = bucket_for(deepest, pool_cap);
    rd.has_cand = false;
    rd.has_cblk = false;
    rd.kk = 0;
    set_glue(e, rd, &rows)?;
    let mut cy = Carry {
        h: rd.h,
        spare: rd.h_alt,
        pre: rd.pre,
        pre_f: rd.pre_f,
        ntap: 0,
        sh: Shared::default(),
        kk: 0,
        has_cand: false,
        has_cblk: false,
    };
    // the round's Engram reads, every layer's at once (AIO): hashed and submitted once the first stretch is issued
    // (its GPU time covers the reads), landed on the host before each Engram layer's stretch
    let mut ah = Ahead::default();
    let mut ahead = e.c.engram_layers.is_empty();
    // the stretches: cut before each Engram layer (TF_DS_ENGRAM_SPLIT on), its rows read on the host before it
    let mut li = 0usize;
    let mut sn: u32 = 0;
    rd.clock(e, CLOCK_START)?;
    rd.launch_mark = launch_count();
    while li < w.layers.len() {
        let mut end = li + 1;
        while end < w.layers.len() && w.layers[end].engram_wkv.is_none() {
            end += 1;
        }
        if w.layers[li].engram_wkv.is_some() {
            if !ahead {
                let h = eh.as_deref_mut().ok_or(EngineError::NoEngramTables)?;
                engram_ahead(e, h, seq, &rows, &mut ah)?;
            }
            ahead = true;
            let h = eh.as_deref_mut().ok_or(EngineError::NoEngramTables)?;
            engram_land(e, rd, h, &ah, li)?;
        }
        rd.clock(e, CLOCK_WAIT)?;
        if let Some(g) = graphs.as_deref_mut() {
            g.run(
                Key {
                    rows: r as u32,
                    bucket: rd.bucket as u64,
                    stretch: sn,
                },
                e,
                rd,
                ch,
                cs,
                rings,
                &mut cy,
                li,
                end,
            )?;
        } else {
            stretch(e, rd, ch, cs, rings, &mut cy, li, end, probe)?;
        }
        rd.clock(e, CLOCK_TAIL)?;
        if !ahead {
            let h = eh.as_deref_mut().ok_or(EngineError::NoEngramTables)?;
            engram_ahead(e, h, seq, &rows, &mut ah)?;
        }
        ahead = true;
        li = end;
        sn += 1;
    }
    if graphs.is_some() {
        Probe::check(probe, Point::Logits, w.layers.len(), rd.logits)?;
        if cy.ntap > 0 {
            Probe::check(probe, Point::Taps, w.layers.len(), rd.taps)?;
        }
    }
    Ok(())
}

/// Layers li .. end of a round (the first stretch starts with the rows' streams, the last ends with the head), from
/// what the stretch before left (cy), which it updates. No host step: the Engram rows are in rd.e_in already.
#[allow(clippy::too_many_arguments)]
fn stretch<'a>(
    e: &Engine<'a>,
    rd: &mut Round<'a>,
    ch: &Chunk,
    cs: &Caches,
    rings: &[u64],
    cy: &mut Carry,
    li: usize,
    end: usize,
    probe: Option<&Probe>,
) -> Result<(), EngineError> {
    let c = e.c;
    let w = e.w;
    let r = rd.r;
    let d = c.hidden as usize;
    if li == 0 {
        rd.mark(e, Phase::Start)?;
        let l = tri_basic::embed_init(
            e.t,
            w.embed,
            rd.ids,
            cy.h,
            cy.pre,
            r,
            d,
            c.hc_mult as usize,
        );
        e.run_triton(&l)?;
        rd.mark(e, Phase::Embed)?;
    }
    let mut sh = cy.sh;
    let mut h = cy.h;
    let mut spare = cy.spare;
    let mut pre = cy.pre;
    let mut pre_f = cy.pre_f;
    let mut ntap = cy.ntap;
    let mut pending: Option<u64> = None;
    for l_idx in li..end {
        let lay = w.layers[l_idx];
        rd.cur_ratio = lay.ratio;
        if let Some(ew) = lay.engram_wkv {
            if let Some(gp) = pending {
                let l = tri_basic::hc_post(e.t, gp, h, rd.post, rd.comb, h, e.world, r, d);
                e.run_triton(&l)?;
                pending = None;
            }
            prompt::grouped(
                e,
                ch,
                r,
                &[ew],
                &[rd.e_in],
                &[ew.k as usize],
                &[rd.ek],
                &[ew.n as usize],
                &[DType::F32],
            )?;
            // ENGRAM_LATE: the Engram layer's `.x` prefetch waits for its wkv GEMM (block_moe.engram's prefetchXDecode)
            if e.l2pf_settings.mode == Mode::Bulk && e.l2pf_settings.engram_late {
                rd.prefetch_x(e, l_idx)?;
            }
            Probe::check(probe, Point::EngramProj, l_idx, rd.ek)?;
            let en = ew.n as usize;
            e.gather_f32(rd.ek, rd.ekg, r * ew.n as usize)?;
            Probe::check(probe, Point::EngramGather, l_idx, rd.ekg)?;
            if e.world != 2 {
                return Err(EngineError::UnsupportedTopology);
            }
            e.ops
                .add2_bf16(e.s, rd.ekg, rd.ekg + (r * en * 4) as u64, rd.ekv, r * en)?;
            let l = tri_basic::engram_gate(e.t, h, rd.ekv, lay.engram_qk, spare, c.eps, r, d);
            e.run_triton(&l)?;
            std::mem::swap(&mut h, &mut spare);
            rd.mark(e, Phase::Engram)?;
        }
        // the attention mixes, the pending post fused in (pre_mix)
        h = mix(
            e,
            rd,
            h,
            &mut spare,
            &mut pending,
            lay.hc_attn,
            pre,
            lay.attn_norm,
            rd.pre_a,
            r,
        )?;
        rd.mark(e, Phase::MixAttn)?;
        if c.dspark_targets.contains(&(l_idx as u32)) {
            // one launch a tap, straight into its block of the taps buffer
            let l = tri_basic::tap(
                e.t,
                h,
                rd.taps + (ntap * d * 2) as u64,
                c.dspark_targets.len() * d,
                r,
                d,
            );
            e.run_triton(&l)?;
            ntap += 1;
        }
        Probe::check(probe, Point::AttnIn, l_idx, rd.x)?;
        attention(e, rd, ch, cs, rings, &mut sh, l_idx)?;
        rd.mark(e, Phase::Attn)?;
        Probe::check(probe, Point::AttnOut, l_idx, rd.pa)?;
        prompt::gather_partials(e, rd.pa, rd.ga, r * d, rd.pa_bf16, rd.ga_bf16)?;
        rd.mark(e, Phase::GatherA)?;
        // with TF_DSV41_GATHER_BF16=1 the gathered buffer is bf16-rounded and differs from the f32 reference (opt-in lossy)
        Probe::check(probe, Point::AttnGather, l_idx, rd.ga)?;
        pending = Some(rd.ga);
        h = mix(
            e,
            rd,
            h,
            &mut spare,
            &mut pending,
            lay.hc_ffn,
            rd.pre_a,
            lay.ffn_norm,
            pre_f,
            r,
        )?;
        rd.mark(e, Phase::MixFfn)?;
        Probe::check(probe, Point::MoeIn, l_idx, rd.x)?;
        moe(e, rd, ch, l_idx)?;
        rd.mark(e, Phase::Moe)?;
        Probe::check(probe, Point::MoeOut, l_idx, rd.pm)?;
        prompt::gather_partials(e, rd.pm, rd.gm, r * d, rd.pm_bf16, rd.gm_bf16)?;
        rd.mark(e, Phase::GatherM)?;
        if rd.clk_layers {
            rd.clock(e, (64 + l_idx) as u8)?;
        }
        // with TF_DSV41_GATHER_BF16=1 the gathered buffer is bf16-rounded and differs from the f32 reference (opt-in lossy)
        Probe::check(probe, Point::MoeGather, l_idx, rd.gm)?;
        pending = Some(rd.gm);
        std::mem::swap(&mut pre, &mut pre_f);
    }
    rd.join_side(e)?; // (a stretch ends joined: the post reads the side work's post and comb)
    rd.join_prefetch(e)?;
    if let Some(gp) = pending {
        let l = tri_basic::hc_post(e.t, gp, h, rd.post, rd.comb, h, e.world, r, d);
        e.run_triton(&l)?;
    }
    rd.mark(e, Phase::Post)?;
    *cy = Carry {
        h,
        spare,
        pre,
        pre_f,
        ntap,
        sh,
        kk: rd.kk,
        has_cand: rd.has_cand,
        has_cblk: rd.has_cblk,
    };
    if end < w.layers.len() {
        return Ok(());
    }
    // the head on every row: the logits, the ranks' columns in rank order (g.permute(1, 0, 2))
    let l = tri_basic::collapse_norm(e.t, h, pre, w.norm, rd.xc, c.eps, r, d);
    e.run_triton(&l)?;
    let hn = w.head.n as usize;
    prompt::grouped(
        e,
        ch,
        r,
        &[w.head],
        &[rd.xc],
        &[d],
        &[rd.hl],
        &[hn],
        &[DType::F32],
    )?;
    Probe::check(probe, Point::HeadCols, w.layers.len(), rd.hl)?;
    let hh = hn;
    e.gather_f32(rd.hl, rd.hg, r * hn)?;
    Probe::check(probe, Point::HeadGather, w.layers.len(), rd.hg)?;
    for k in 0..e.world {
        e.ops.copy_rows(
            e.s,
            rd.hg + (k * r * hh * 4) as u64,
            hh * 4,
            rd.logits + (k * hh * 4) as u64,
            e.world * hh * 4,
            hh * 4,
            r,
        )?;
    }
    rd.mark(e, Phase::Head)?;
    Probe::check(probe, Point::Logits, w.layers.len(), rd.logits)?;
    if ntap > 0 {
        Probe::check(probe, Point::Taps, w.layers.len(), rd.taps)?;
    }
    Ok(())
}

/// Whether a planned hc_pre2 launch is the sink's side-stream work (the Sinkhorn half and, with the deferred split, the
/// stored streams' mixes). Rust's `tri_hc::Sink` is a marker: the plan carries no stream, so the side launches are the
/// ones `sink_tri` cleared PDL on (`_hc_mix_part` with PDL 0) and `_hc_sinkhorn`.
fn is_side_launch(l: &TritonLaunch) -> bool {
    l.name == "_hc_sinkhorn"
        || (l.name == "_hc_mix_part"
            && l.consts
                .iter()
                .any(|c| c.name == "PDL" && c.int == Some(0)))
}

/// rounds.py pre_mix: hc_pre2 of the streams h with the pending gathered partials posted in (into the spare buffer,
/// which becomes the streams), the Sinkhorn half deferred to the side stream (this one); returns the streams.
#[allow(clippy::too_many_arguments)]
fn mix<'a>(
    e: &Engine<'a>,
    rd: &mut Round<'a>,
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
    rd.join_side(e)?;
    let posted = (*pending).map(|gp| tri_hc::Posted {
        gathered: gp,
        world: e.world,
        h_out: *spare,
        rs: 0,
    });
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
        rd.x,
        pre_out,
        rd.post,
        rd.comb,
        rd.part,
        posted,
        Some(&rd.sink),
        r,
        c.hidden as usize,
    )?;
    let run_res = (|| -> Result<(), EngineError> {
        let mut forked = false;
        for l in &plan.launches {
            if rd.side.is_some() && is_side_launch(l) {
                let side = rd.side.as_ref().unwrap();
                if !forked {
                    rd.sink_fork.record(e.s)?;
                    side.wait(&rd.sink_fork)?;
                    forked = true;
                }
                e.aot.run(side, &l.name, l.grid, &l.args, &l.consts)?;
            } else {
                e.run_triton(l)?;
            }
        }
        Ok(())
    })();
    // Zig's defer: with a side stream, record the join on it (even if a launch failed)
    if let Some(side) = rd.side.as_ref() {
        if rd.join.as_ref().unwrap().record(side).is_ok() {
            rd.side_out = true;
        }
    }
    run_res?;
    if posted.is_some() {
        pending.take();
        *spare = h;
    }
    Ok(plan.src)
}

/// A round's Engram reads, ahead of the stretches that use them: every window's n-grams hashed once (all the Engram
/// layers), each layer's ids in its own part of the host buffers (two layers in flight); with AIO every layer's reads
/// go out at the round's start, else each layer's when its stretch comes (the reader pool).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ahead {
    pub ids: [u64; 2],
    pub aio: bool,
    pub r: usize,
}

/// Layer slot j's first row in the Engram host's buffers (a round's rows of each Engram layer apart).
pub fn ahead_row(j: usize) -> usize {
    j * MAX_ROWS
}

fn engram_ahead(
    e: &Engine<'_>,
    eh: &mut EngramHost,
    seq: &[i32],
    rows: &Rows,
    ah: &mut Ahead,
) -> Result<(), EngineError> {
    let c = e.c;
    let r = rows.ids.len();
    let cols = eh.hasher.cols();
    let k = eh.hi - eh.lo;
    let layers = c.engram_layers.len();
    if layers > 2 || eh.flat.len() < 2 * MAX_ROWS * k {
        return Err(EngineError::EngramShape);
    }
    let t0 = stamp(eh);
    let hash_window =
        |eh: &mut EngramHost, w_row: usize, w_n: usize, w_seq: &[i32]| -> Result<(), EngineError> {
            let start = rows.pos[w_row] as usize;
            if w_row + w_n > r || w_seq.len() < start + w_n {
                return Err(EngineError::ShortSequence);
            }
            let per = layers * cols;
            eh.hasher
                .hashes(w_seq, start, w_n, &mut eh.hashes[w_row * per..(w_row + w_n) * per]);
            Ok(())
        };
    if let Some(windows) = &rows.windows {
        for w in windows {
            hash_window(eh, w.row, w.n, &w.seq)?;
        }
    } else {
        hash_window(eh, 0, r, seq)?;
    }
    ah.aio = eh.aio.is_some();
    ah.r = r;
    let m = r * k;
    for (j, &li) in c.engram_layers.iter().enumerate() {
        let tbl = *eh
            .tables
            .layers
            .get(&li)
            .ok_or(EngineError::MissingEngramTable)?;
        let f0 = ahead_row(j) * k;
        for rr in 0..r {
            for q in 0..k {
                eh.flat[f0 + rr * k + q] = eh.hashes[(rr * layers + j) * cols + eh.lo + q];
            }
        }
        if ah.aio {
            let aio = eh.aio.as_deref_mut().expect("aio present when ah.aio");
            ah.ids[j] = aio.start(
                tbl,
                &eh.flat[f0..f0 + m],
                &mut eh.w[f0 * tbl.row_w..f0 * tbl.row_w + m * tbl.row_w],
                &mut eh.s[f0 * tbl.row_s..f0 * tbl.row_s + m * tbl.row_s],
            )?;
        }
    }
    if eh.io.is_some() {
        let t = stamp(eh);
        eh.t_hash += t - t0;
    }
    Ok(())
}

/// Layer li's Engram rows of the round's rows (Engram.hashes of each row's stream's ids through the row, this rank's
/// columns, the tables' FP8 rows decoded to bf16 as Engram._decode does) into rd.e_in: their reads landed (or made
/// now), decoded, uploaded.
fn engram_land(
    e: &Engine<'_>,
    rd: &mut Round<'_>,
    eh: &mut EngramHost,
    ah: &Ahead,
    li: usize,
) -> Result<(), EngineError> {
    let c = e.c;
    let j = c
        .engram_layers
        .iter()
        .position(|&x| x == li as u32)
        .ok_or(EngineError::NotAnEngramLayer)?;
    let tbl = *eh
        .tables
        .layers
        .get(&(li as u32))
        .ok_or(EngineError::MissingEngramTable)?;
    let k = eh.hi - eh.lo;
    let f0 = ahead_row(j) * k;
    let m = ah.r * k;
    let t1 = stamp(eh);
    if ah.aio {
        let aio = eh.aio.as_deref_mut().expect("aio present when ah.aio");
        aio.wait(ah.ids[j])?;
    } else {
        let w0 = f0 * tbl.row_w;
        let s0 = f0 * tbl.row_s;
        eh.pool.gather(
            tbl,
            &eh.flat[f0..f0 + m],
            &mut eh.w[w0..w0 + m * tbl.row_w],
            &mut eh.s[s0..s0 + m * tbl.row_s],
        )?;
    }
    let t2 = stamp(eh);
    let w0 = f0 * tbl.row_w;
    let s0 = f0 * tbl.row_s;
    for i in 0..m {
        let wo = w0 + i * tbl.row_w;
        let so = s0 + i * tbl.row_s;
        engram::decode_row(
            &eh.w[wo..wo + tbl.row_w],
            &eh.s[so..so + tbl.row_s],
            &mut eh.rows[wo..wo + tbl.row_w],
        );
    }
    let t3 = stamp(eh);
    prompt::upload(
        e,
        rd.e_in,
        &eh.rows[w0..w0 + m * tbl.row_w],
        m * tbl.row_w * 2,
    )?;
    if eh.io.is_some() {
        let t4 = stamp(eh);
        eh.t_read += t2 - t1;
        eh.t_decode += t3 - t2;
        eh.t_upload += t4 - t3;
        eh.calls += 1;
    }
    Ok(())
}

/// The host clock (ns) when the Engram host keeps time (0 when it does not).
fn stamp(eh: &EngramHost) -> u64 {
    if eh.io.is_none() {
        return 0;
    }
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_buckets_as_graph_py_makes_them() {
        assert_eq!(bucket_for(1, 1 << 20), 1024);
        assert_eq!(bucket_for(2230, 1 << 20), 4096);
        assert_eq!(bucket_for(4096, 1 << 20), 4096);
        assert_eq!(bucket_for(4097, 1 << 20), 8192);
        assert_eq!(bucket_for(5000, 4096), 4096);
    }

    #[test]
    fn bucket_for_clamps_to_cap_and_never_below_the_minimum() {
        assert_eq!(bucket_for(1, 0), 1024);
        assert_eq!(bucket_for(1024, 0), 1024);
        assert_eq!(bucket_for(1025, 0), 1024);
        assert_eq!(bucket_for(1025, 2048), 2048);
        assert_eq!(bucket_for(5000, 2048), 2048);
        assert_eq!(bucket_for(1 << 30, 1 << 20), 1 << 20);
    }

    #[test]
    fn linear_bytes_are_the_trellis_first_byte_and_length() {
        let l = Linear {
            words: 0x1234,
            k: 16,
            n: 32,
            k2: 4,
            ..Linear::default()
        };
        assert_eq!(linear_bytes(&l), [0x1234, 16 * 32 * 4 / 16]);
    }

    #[test]
    fn hc_fn_bytes_are_24_hc_d_fp32() {
        let c = Config {
            hidden: 5120,
            hc_mult: 4,
            ..Config::default()
        };
        assert_eq!(hc_fn_bytes(&c), 24 * 4 * 5120 * 4);
    }

    #[test]
    fn ahead_row_slots_are_a_round_apart() {
        assert_eq!(ahead_row(0), 0);
        assert_eq!(ahead_row(1), MAX_ROWS);
        assert_eq!(ahead_row(2), 2 * MAX_ROWS);
    }

    #[test]
    fn rows_slot_base_and_end_fall_back_to_the_round_extent() {
        let rows = Rows {
            ids: vec![1, 2],
            pos: vec![3, 4],
            base: 10,
            end: 20,
            slots: None,
            bases: None,
            ends: None,
            windows: None,
        };
        assert_eq!(rows.slot_of(0), 0);
        assert_eq!(rows.slot_of(1), 0);
        assert_eq!(rows.base_of(0), 10);
        assert_eq!(rows.end_of(1), 20);

        let multi = Rows {
            slots: Some(vec![1, 2]),
            bases: Some(vec![100, 200]),
            ends: Some(vec![300, 400]),
            ..rows
        };
        assert_eq!(multi.slot_of(1), 2);
        assert_eq!(multi.base_of(0), 100);
        assert_eq!(multi.base_of(1), 200);
        assert_eq!(multi.end_of(0), 300);
        assert_eq!(multi.end_of(1), 400);
    }

    #[test]
    fn probe_none_accepts_and_false_rejects() {
        assert!(Probe::check(None, Point::Logits, 0, 0).is_ok());
        fn at(_: *mut c_void, _: Point, _: usize, _: u64) -> Result<bool, EngineError> {
            Ok(false)
        }
        let p = Probe {
            ctx: std::ptr::null_mut(),
            at,
        };
        assert!(matches!(
            Probe::check(Some(&p), Point::Logits, 0, 0),
            Err(EngineError::RoundMismatch)
        ));
    }
}
