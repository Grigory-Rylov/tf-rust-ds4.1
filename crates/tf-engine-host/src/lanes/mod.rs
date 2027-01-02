//! DeepSeek-V4.1-Flash behind TensorFold's lane core: the round loop picks each round's streams and windows and
//! keeps the accepted rows; this backend runs them on the port's model with the served lane's arithmetic.
//! Port of `ref/lanes.zig` (the `Lanes` backend; the follower rank lives in `lanes_follow.rs`).

use std::collections::HashMap;
use std::ffi::c_void;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};

use tf_lanes::backend::{
    Backend, BackendResult, DraftRequest, EngineStats, Feed, Stop, Verified, Window,
};
use tf_lanes::config::Model as Facts;
use tf_lanes::prompt_cache;
use tf_lanes::stream::{LaneImage, Stream};

use crate::cuda_memory::DeviceBuffer;
use self::draft_plan::{draft_ms, MAX_BLOCK, MAX_STREAMS as DRAFT_STREAMS};
use self::lanes_plan::{
    draw, draw_masked, mask_words, place_soft, room_after, survivals, LanesError as PlanError,
    CHUNK_ROWS, GROWTH_ROWS, IMAGE_PIECE, PASS_FROM_DEFAULT, WINDOW_ROWS,
};
use self::lanes_wire::{Body, Frame, WindowWire};
use self::model::{Model};
use self::model_plan::{Rows, Window as RoundWindow};
use self::prompt::Span;
use crate::sampling::Sampling;
use crate::vision::Vision;

pub const MAX_STREAMS: usize = model::MAX_STREAMS;
pub const MAX_ROWS: usize = round::MAX_ROWS;
pub const RESUME_ROWS: usize = model::RESUME_ROWS;
pub const PASS_ROWS: usize = crate::lanes_plan::PASS_ROWS;
pub const PASS_FROM: usize = PASS_FROM_DEFAULT;
pub const GROWTH: usize = GROWTH_ROWS;

/// A gate's diagnostic (the tools' `--logits-sha 1`): each prompt's logits' sha256 on stderr.
pub static LOGITS_SHA: AtomicBool = AtomicBool::new(false);

/// First tokens a handle names (each prompt's draw, read back right after its prefill).
const RING: usize = 1024;
/// Kept states this long or longer say so in the log when they go stale.
const NOTE_ROWS: usize = 32 * RESUME_ROWS;
/// How long a request waits for the live stream that holds the kept state it resumes from to end.
const HELD_WAIT_NS: u64 = 10 * 1_000_000_000;

/// Where rank 0's backend calls spend their time (ns, summed; `--profile`).
#[derive(Clone, Copy, Debug, Default)]
pub struct Profile {
    pub send: u64,
    pub enqueue: u64,
    pub forward: u64,
    pub absorb: u64,
    pub logits: u64,
    pub sample: u64,
    pub pass: u64,
    pub prefill: u64,
    pub rounds: u64,
    pub rows: u64,
    pub passes: u64,
    pub pass_streams: u64,
    pub prefills: u64,
}

/// The backend's error: control-flow stops are returned as `tf_lanes::backend::Stop`; the rest here.
#[derive(thiserror::Error, Clone, Debug, PartialEq, Eq)]
pub enum LanesError {
    /// A model/kernel error, in words.
        #[error("{0}")]
    Model(String),
    #[error("no draft head")]
    NoDraftHead,
    #[error("not pipelined")]
    NotPipelined,
    #[error("trees not built")]
    TreesNotBuilt,
    #[error("unknown stream")]
    UnknownStream,
    #[error("position mismatch")]
    PositionMismatch,
    #[error("window too wide")]
    WindowTooWide,
    #[error("held mismatch")]
    HeldMismatch,
    #[error("bad masks")]
    BadMasks,
    #[error("no prompt row")]
    NoPromptRow,
    #[error("no prompt logits")]
    NoPromptLogits,
    #[error("fill busy")]
    FillBusy,
    #[error("fill unfinished")]
    FillUnfinished,
    #[error("empty prompt")]
    EmptyPrompt,
    #[error("prompt too long")]
    PromptTooLong,
    #[error("no free slot")]
    NoFreeSlot,
    #[error("no vision")]
    NoVision,
    #[error("no vision tower")]
    NoVisionTower,
    #[error("bad image span")]
    BadImageSpan,
    #[error("bad image rows")]
    BadImageRows,
    #[error("bad slot")]
    BadSlot,
    #[error("bad frame")]
    BadFrame,
    #[error("out of step")]
    OutOfStep,
    #[error("bad chunk")]
    BadChunk,
    #[error("no such token")]
    NoSuchToken,
    #[error("not a chunk end")]
    NotAChunkEnd,
    #[error("backend restores")]
    BackendRestores,
    #[error("empty path")]
    EmptyPath,
    #[error("too many streams")]
    TooManyStreams,
    #[error("no follow token")]
    NoFollowToken,
    #[error("no first token")]
    NoFirstToken,
    #[error("bad round")]
    BadRound,
    #[error("sequence gap")]
    SequenceGap,
    #[error("no stream")]
    NoStream,
    #[error("link: {0}")]
    Link(String),
    #[error("vision: {0}")]
    Vision(String),
    #[error("cuda: {0}")]
    Cuda(String),
    #[error("sha: {0}")]
    Sha(String),
}


impl From<PlanError> for LanesError {
    fn from(e: PlanError) -> Self {
        match e {
            PlanError::BadRoundMs => LanesError::BadRound,
            PlanError::BadNumber => LanesError::BadFrame,
            PlanError::ShortFrame => LanesError::BadFrame,
            PlanError::RowWidth => LanesError::WindowTooWide,
            PlanError::NoAllowedToken => LanesError::Model("no allowed token".to_string()),
            PlanError::EmptyRow => LanesError::Model("empty row".to_string()),
        }
    }
}

type BoxError = tf_lanes::backend::BoxError;
type Res<T> = Result<T, BoxError>;

fn err<T>(e: LanesError) -> Res<T> {
    Err(Box::new(e))
}

fn model_err(e: impl fmt::Display) -> LanesError {
    LanesError::Model(e.to_string())
}

/// The served lane's served-k choice (`TF_DS_SERVED_K`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServedK {
    Off,
    All,
    Solo,
}

/// A kept prompt state (the prompt cache's saved state, kept at a chunk end the prompt pass reached before its
/// replay): the slot's own part on the device, and the extent its compressed rows stay in.
pub struct Snap {
    pub id: u64,
    pub at: usize,
    pub base: usize,
    pub buf: DeviceBuffer<'static>,
    pub stale: bool,
    pub wanted: u64,
    pub end: usize,
}

/// Why a kept state does not restore for a prompt (`Lanes::refusal`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    Dropped,
    Stale,
    Short,
    OffChunk,
    NearEnd,
}

impl Refusal {
    pub fn says(self) -> &'static str {
        match self {
            Refusal::Dropped => "it was dropped",
            Refusal::Stale => "a stream wrote over its rows",
            Refusal::Short => "the prompt ends at or before it",
            Refusal::OffChunk => "it is not at a chunk end",
            Refusal::NearEnd => "the prompt ends within the window past it",
        }
    }
}

fn note_stale(sn: &Snap, why: &str) {
    if sn.at >= NOTE_ROWS {
        eprintln!(
            "dsv41: the kept state of {} tokens at {} goes stale: {why}",
            sn.at, sn.base
        );
    }
}

fn note_refusal(sn: &Snap, len: usize, why: Refusal, then: &str) {
    if why == Refusal::Dropped {
        eprintln!(
            "dsv41: a prompt of {len} tokens resumes no kept state: {}; {then}",
            why.says()
        );
    } else {
        eprintln!(
            "dsv41: a prompt of {len} tokens does not resume the kept state of {} tokens at {}: {}; {then}",
            sn.at,
            sn.base,
            why.says()
        );
    }
}

/// A stream's place in the pool and the drafts it holds.
struct Lane {
    slot: usize,
    base: usize,
    end: usize,
    first: u64,
    held: [u32; MAX_BLOCK],
    confs: [f32; MAX_BLOCK],
    nheld: usize,
}

/// A prompt pass between its pieces: the chunk it runs next and what its chunk loop reads.
#[derive(Clone, Copy)]
struct Fill {
    s: *const Stream,
    slot: usize,
    len: usize,
    replay: usize,
    last_end: usize,
    start: usize,
    head: bool,
}

/// A parked pass's image spans and rows (`TF_FILL_MANY`).
#[derive(Default)]
struct Images {
    spans: Vec<Span>,
    rows: Vec<u8>,
}

/// A window of a round as both ranks build it: its stream's slot and extent, its first position, whether its rows'
/// taps go into the drafter, its rows' ids.
pub struct Win {
    pub slot: usize,
    pub base: usize,
    pub end: usize,
    pub start: usize,
    pub absorb: bool,
    pub ids: Vec<i32>,
}

/// The rows of a round (`model_plan::Rows`' slices point here).
pub struct Built {
    pub wins: Vec<RoundWindow>,
    pub absorb: Vec<bool>,
    pub r: usize,
    pub n: usize,
}

impl Built {
    pub fn new() -> Built {
        Built {
            wins: Vec::new(),
            absorb: Vec::new(),
            r: 0,
            n: 0,
        }
    }

    /// Each window's ids written at its positions in its slot's sequence (the rows past them dropped), then the
    /// round's rows in window order.
    pub fn build(&mut self, seqs: &mut [Vec<i32>; MAX_STREAMS], wins: &[Win]) -> Result<Rows, LanesError> {
        if wins.is_empty() || wins.len() > MAX_STREAMS {
            return Err(LanesError::BadRound);
        }
        self.r = 0;
        self.n = wins.len();
        self.wins.clear();
        self.absorb.clear();
        let mut ids: Vec<i64> = Vec::new();
        let mut pos: Vec<i64> = Vec::new();
        let mut slots: Vec<i64> = Vec::new();
        let mut bases: Vec<i64> = Vec::new();
        let mut ends: Vec<i64> = Vec::new();
        for w in wins {
            if w.slot >= MAX_STREAMS || w.ids.is_empty() {
                return Err(LanesError::BadRound);
            }
            if self.r + w.ids.len() > MAX_ROWS {
                return Err(LanesError::WindowTooWide);
            }
            let seq = &mut seqs[w.slot];
            if seq.len() < w.start {
                return Err(LanesError::SequenceGap);
            }
            let end = w.start + w.ids.len();
            seq.truncate(end);
            seq.resize(end, 0);
            seq[w.start..end].copy_from_slice(&w.ids);
            let row0 = self.r;
            for (j, &id) in w.ids.iter().enumerate() {
                ids.push(id as i64);
                pos.push((w.start + j) as i64);
                slots.push(w.slot as i64);
                bases.push(w.base as i64);
                ends.push(w.end as i64);
            }
            self.wins.push(RoundWindow {
                row: row0,
                n: w.ids.len(),
                seq: seq[..end].to_vec(),
            });
            self.absorb.push(w.absorb);
            self.r += w.ids.len();
        }
        let r = self.r;
        Ok(Rows {
            ids: ids[..r].to_vec(),
            pos: pos[..r].to_vec(),
            base: 0,
            end: 0,
            slots: Some(slots),
            bases: Some(bases),
            ends: Some(ends),
            windows: Some(self.wins.clone()),
        })
    }
}

fn align_forward(v: usize, align: usize) -> usize {
    v.div_ceil(align) * align
}

/// Whether [lo, hi) meets any of `used`.
fn clashes(used: &[[usize; 2]], lo: usize, hi: usize) -> bool {
    used.iter().any(|u| lo < u[1] && u[0] < hi)
}

/// Whether one of the prompt cache's marks has its resume point at `at`.
fn mark_ends(marks: &[u32], at: usize) -> bool {
    marks
        .iter()
        .any(|&w| (w as usize / RESUME_ROWS) * RESUME_ROWS == at)
}

/// A pass of `n` rows from `start` cut to end at the first state it keeps (the last resume point or a mark's), so
/// that state stands at a pass end.
pub fn cut_at_keep(marks: &[u32], last_end: usize, replay: usize, len: usize, start: usize, n: usize) -> usize {
    let mut end = start + n;
    if last_end > start && last_end < end {
        end = last_end;
    }
    for &w in marks {
        let k = (w as usize / RESUME_ROWS) * RESUME_ROWS;
        if k > start && k < end && k <= replay && k < len {
            end = k;
        }
    }
    end - start
}

/// A window's masks: none, or each row's bits (rows x words).
fn masks_fit(w: &Window<'_>, words: usize) -> bool {
    w.masks.is_empty() || w.masks.len() == w.rows() * words
}

fn to_sampling(s: Option<&tf_lanes::sampling::Sampling>) -> Option<Sampling> {
    s.map(|sm| Sampling {
        seed: sm.seed,
        temperature: sm.temperature,
        top_k: sm.top_k as usize,
        top_p: sm.top_p,
        min_p: sm.min_p,
    })
}

/// A row's draw among a grammar's allowed tokens, written into `buf` (the row's width).
fn draw_allowed(buf: &mut Vec<f32>, row: &[f32], position: u64, s: Option<&tf_lanes::sampling::Sampling>, mask: &[u32]) -> Result<u32, LanesError> {
    buf.resize(row.len(), 0.0);
    let sm = to_sampling(s);
    draw_masked(buf, row, position, sm.as_ref(), mask).map_err(Into::into)
}

pub struct Lanes {
    pub m: *mut Model<'static>,
    has_peer: bool,
    pub vision: Option<*mut Vision<'static>>,
    step: u64,
    streams: HashMap<*const Stream, Lane>,
    wc: Vec<tf_lanes::config::Cost>,
    sc: Vec<tf_lanes::config::Cost>,
    used: [bool; MAX_STREAMS],
    seqs: [Vec<i32>; MAX_STREAMS],
    built: Built,
    pub prof: Profile,
    /// `TF_DS_PROFILE` > 0: the timings in `prof` are synced (GPU wall) and printed on exit.
    pub prof_on: bool,
    /// `TF_DS_STATS=off`: `stats()` reports nothing (the counters stay collected either way).
    pub stats_off: bool,
    pub fix_k: Option<usize>,
    pub served_k: ServedK,
    /// Minimum drafts per stream in a shared round (0: the allocator's own choice).
    pub draft_floor: u32,
    pub solo_overhead: bool,
    pub no_copies: bool,
    drawn: [u32; RING],
    next: u64,
    snaps: Vec<*mut Snap>,
    next_snap: u64,
    fills: [Option<Fill>; MAX_STREAMS],
    cur: Option<usize>,
    pub fill_many: bool,
    imgs: [Images; MAX_STREAMS],
    pub fill_chunks: usize,
    pub fill_first: usize,
    pub pass_rows: usize,
    pub pass_from: usize,
    first_row: Vec<f32>,
    first_of: Option<*const Stream>,
    masked: Vec<f32>,
}

impl Lanes {
    pub fn init(m: *mut Model<'static>) -> Lanes {
        let (round_ms, has_peer) = if m.is_null() {
            (Vec::new(), false)
        } else {
            // SAFETY: the caller keeps the model alive for the Lanes lifetime.
            let mm = unsafe { &*m };
            (mm.round_ms.clone(), mm.world > 1 && mm.peer().is_some())
        };
        let cost = |i: usize| tf_lanes::config::Cost {
            width: (i + 1) as u32,
            ms: round_ms
                .get(i.min(round_ms.len().saturating_sub(1)))
                .copied()
                .unwrap_or(0.0),
        };
        let wc = (0..WINDOW_ROWS).map(cost).collect();
        let sc = (0..MAX_ROWS).map(cost).collect();
        let prof_mode: u8 = match std::env::var("TF_DS_PROFILE") {
            Ok(v) if v == "yes" => 1,
            Ok(v) => v.parse().unwrap_or(0),
            Err(_) => 0,
        };
        // TF_DS_STATS (off | counters | phases; default counters): the live analytics the status routes read.
        // `phases` runs the round/prefill CUDA-event phase timer, which needs eager rounds (graphs off).
        let stats_mode: u8 = match std::env::var("TF_DS_STATS").ok().as_deref() {
            Some("off") => 0,
            Some("phases") => 2,
            Some("counters") => 1,
            _ => 1,
        };
        let prof_on = prof_mode > 0;
        let phases = prof_mode >= 2 || (stats_mode > 0 && stats_mode >= 2);
        if !m.is_null() {
            // SAFETY: the caller keeps the model alive for the Lanes lifetime; the engine thread owns it.
            unsafe {
                if prof_on {
                    (*m).prof = true;
                }
                if phases {
                    // phase timers are CUDA events on the main stream: eager rounds only
                    (*m).graphs = None;
                    if let Err(e) = (*m).use_phase_timer() {
                        eprintln!("profile: phase timer unavailable: {e}");
                    }
                }
            }
        }
        Lanes {
            m,
            has_peer,
            vision: None,
            step: 0,
            streams: HashMap::new(),
            wc,
            sc,
            used: [false; MAX_STREAMS],
            seqs: std::array::from_fn(|_| Vec::new()),
            built: Built::new(),
            prof: Profile::default(),
            prof_on,
            stats_off: stats_mode == 0,
            fix_k: None,
            served_k: ServedK::Off,
            draft_floor: 0,
            solo_overhead: false,
            no_copies: false,
            drawn: [0; RING],
            next: 0,
            snaps: Vec::new(),
            next_snap: 1,
            fills: std::array::from_fn(|_| None),
            cur: None,
            fill_many: false,
            imgs: std::array::from_fn(|_| Images::default()),
            fill_chunks: 0,
            fill_first: 0,
            pass_rows: CHUNK_ROWS,
            pass_from: PASS_FROM,
            first_row: Vec::new(),
            first_of: None,
            masked: Vec::new(),
        }
    }

    /// Tells rank 1 to stop, then frees the host state (the model is the caller's).
    pub fn deinit(&mut self) {
        for &p in &self.snaps {
            // SAFETY: each pointer came from Box::into_raw in `snap_save`.
            drop(unsafe { Box::from_raw(p) });
        }
        self.snaps.clear();
        if self.has_peer {
            if let Some(m) = self.model_mut() {
                m.unwatch();
            }
            let _ = self.send_frame(Body::Done);
        }
        self.streams.clear();
        for q in &mut self.seqs {
            q.clear();
        }
        self.first_row.clear();
        self.masked.clear();
        for im in &mut self.imgs {
            im.spans.clear();
            im.rows.clear();
        }
        if self.prof_on {
            let p = &self.prof;
            let ms = |ns: u64| ns as f64 / 1e6;
            let per = |total: f64, n: u64| if n > 0 { total / n as f64 } else { 0.0 };
            eprintln!(
                "profile: rounds {} rows {} (avg {:.2}/round); forward {:.1} ms ({:.2}/round), send {:.1} ms, logits {:.1} ms, sample {:.1} ms; draft passes {} ({} streams, avg {:.1}) {:.1} ms ({:.2}/pass); prefills {} {:.1} ms ({:.1}/each)",
                p.rounds,
                p.rows,
                per(p.rows as f64, p.rounds),
                ms(p.forward),
                per(ms(p.forward), p.rounds),
                ms(p.send),
                ms(p.logits),
                ms(p.sample),
                p.passes,
                p.pass_streams,
                per(p.pass_streams as f64, p.passes),
                ms(p.pass),
                per(ms(p.pass), p.passes),
                p.prefills,
                ms(p.prefill),
                per(ms(p.prefill), p.prefills),
            );
        }
        if let Some(mm) = self.model() {
            let phases = |t: &round::PhaseTimer<'_>| -> String {
                let ms = t.ms();
                let mut parts: Vec<String> = Vec::new();
                for (i, name) in round_plan::PHASES.iter().enumerate() {
                    if ms[i] > 0.0 {
                        parts.push(format!("{name}={:.1}", ms[i]));
                    }
                }
                format!(
                    "{} rounds, {:.1} ms total, {:.1} ms/round: {}",
                    t.rounds(),
                    ms.iter().sum::<f64>(),
                    if t.rounds() > 0 {
                        ms.iter().sum::<f64>() / t.rounds() as f64
                    } else {
                        0.0
                    },
                    parts.join(" ")
                )
            };
            if let Some(t) = mm.timer.as_deref() {
                if t.rounds() > 0 {
                    eprintln!("profile phases (round): {}", phases(t));
                }
            }
            if let Some(t) = mm.ptimer.as_deref() {
                if t.rounds() > 0 {
                    eprintln!("profile phases (prefill): {}", phases(t));
                }
            }
        }
    }

    fn model(&self) -> Option<&Model<'static>> {
        if self.m.is_null() {
            None
        } else {
            // SAFETY: the caller keeps the model alive for the Lanes lifetime.
            Some(unsafe { &*self.m })
        }
    }

    fn model_mut(&self) -> Option<&mut Model<'static>> {
        if self.m.is_null() {
            None
        } else {
            // SAFETY: the caller keeps the model alive for the Lanes lifetime; calls are on the engine thread.
            Some(unsafe { &mut *self.m })
        }
    }

    /// The facts the round loop reads.
    pub fn facts(&self) -> Facts {
        let Some(m) = self.model() else {
            return Facts::default();
        };
        let drafting = m.drafting();
        Facts {
            solo_head_overhead_ms: if drafting && self.solo_overhead {
                Some(draft_ms(1))
            } else {
                None
            },
            copy_proposals: !(drafting && self.no_copies),
            exact_width: WINDOW_ROWS as u32,
            gpu_tokens: false,
            mtp: drafting,
            speculate: drafting,
            speculate_early: false,
            drafts: m.dr.as_ref().map(|d| d.n as u32).unwrap_or(1),
            window_costs: self.wc.clone(),
            mtp_step_ms: draft_ms(1),
            streams_exact: true,
            hidden_rows: true,
            batch_rows: m.round_rows as u32,
            max_streams: m.streams as u32,
            shared_costs: self.sc[..m.round_rows.min(self.sc.len())].to_vec(),
            draft_probabilities: drafting,
            draft_streams: drafting,
            draft_floor: self.draft_floor,
            ..Facts::default()
        }
    }

    /// The prompt cache's `Snapshots` functions for this backend.
    pub fn snapshots(ln: *mut Lanes) -> prompt_cache::Snapshots {
        prompt_cache::Snapshots {
            ptr: ln as *mut c_void,
            vtable: &SNAPS_VTABLE,
        }
    }

    fn take(&mut self, token: u32) -> u64 {
        let h = self.next;
        self.drawn[(h % RING as u64) as usize] = token;
        self.next += 1;
        h
    }

    fn value(&self, feed: Feed) -> u32 {
        match feed {
            Feed::Handle(h) => self.drawn[(h % RING as u64) as usize],
            Feed::Value(v) => v,
        }
    }

    /// The frame being built goes to rank 1 (after `begin` and the fields), or to ranks 1-3 on the four-node split.
    fn send_frame(&mut self, body: Body) -> Result<(), LanesError> {
        if !self.has_peer {
            return Ok(());
        }
        let step = self.step;
        self.step += 1;
        let bytes = Frame { step, body }
            .encode()
            .map_err(|_| LanesError::BadFrame)?;
        let m = self.model().ok_or(LanesError::NoStream)?;
        for l in m.followers() {
            if let Some(l) = l {
                l.send(&bytes).map_err(|e| LanesError::Link(e.to_string()))?;
            }
        }
        Ok(())
    }

    fn fill_of(&self, s: *const Stream) -> Option<Fill> {
        self.fills
            .iter()
            .flatten()
            .copied()
            .find(|f| f.s == s)
    }

    fn any_fill(&self) -> bool {
        self.fills.iter().any(|f| f.is_some())
    }

    /// Slot `slot`'s pass ends (done, failed or released): its parked images go.
    fn drop_fill(&mut self, slot: usize) {
        self.fills[slot] = None;
        if self.cur == Some(slot) {
            self.cur = None;
        }
        self.imgs[slot].spans.clear();
        self.imgs[slot].rows.clear();
    }

    /// The model's fill state set to `f`'s pass again after another pass's pieces (`TF_FILL_MANY`).
    fn fill_switch(&mut self, f: &Fill) -> Res<()> {
        let base = self
            .streams
            .get(&f.s)
            .ok_or_else(|| Box::new(LanesError::UnknownStream) as BoxError)?
            .base;
        let slot = f.slot;
        if let Some(m) = self.model_mut() {
            m.join_ahead();
        }
        self.send_frame(Body::FillSwitch {
            slot: slot as u32,
            base: base as u64,
        })?;
        self.model_mut()
            .ok_or_else(|| Box::new(LanesError::NoStream) as BoxError)?
            .fill_begin(slot, base)
            .map_err(|e| Box::new(model_err(e)) as BoxError)?;
        if !self.imgs[slot].spans.is_empty() {
            let spans = self.imgs[slot].spans.clone();
            let rows = self.imgs[slot].rows.clone();
            self.send_images(&spans, &rows)?;
            self.model_mut()
                .ok_or_else(|| Box::new(LanesError::NoStream) as BoxError)?
                .set_images(&spans, &rows)
                .map_err(|e| Box::new(model_err(e)) as BoxError)?;
        }
        self.cur = Some(slot);
        Ok(())
    }

    /// A pass's image spans and their rows to rank 1, `IMAGE_PIECE` bytes of rows a frame.
    fn send_images(&mut self, spans: &[Span], rows: &[u8]) -> Res<()> {
        let mut off = 0usize;
        while off < rows.len() {
            let n = IMAGE_PIECE.min(rows.len() - off);
            let sp: Vec<(u64, u64)> = spans
                .iter()
                .map(|sp| (sp.at as u64, sp.len as u64))
                .collect();
            self.send_frame(Body::FillImages {
                spans: sp,
                off: off as u64,
                piece: rows[off..off + n].to_vec(),
            })?;
            off += n;
        }
        Ok(())
    }

    /// A prompt pass's rows at most when it starts at `start`.
    pub fn pass_cap(&self, start: usize) -> usize {
        if start < self.pass_from {
            RESUME_ROWS
        } else {
            self.pass_rows
        }
    }

    fn prefill_part(&mut self, s: &mut Stream, chunks: usize) -> Res<bool> {
        let t0 = self.model().map(|m| m.now()).unwrap_or(0);
        let key = s as *const Stream;
        let mut f = match self.fill_of(key) {
            Some(f) => f,
            None => {
                if !self.fill_many && self.any_fill() {
                    return err(LanesError::FillBusy);
                }
                self.fill_open(s)?;
                self.fill_of(key).ok_or_else(|| Box::new(LanesError::UnknownStream) as BoxError)?
            }
        };
        let res = self.prefill_loop(s, &mut f, chunks);
        let t1 = self.model().map(|m| m.now()).unwrap_or(0);
        if self.prof_on {
            self.prof.prefill += t1.saturating_sub(t0);
        }
        if res.is_err() {
            self.drop_fill(f.slot);
        }
        res
    }

    fn prefill_loop(&mut self, s: &mut Stream, f: &mut Fill, chunks: usize) -> Res<bool> {
        if self.cur != Some(f.slot) {
            let ff = *f;
            self.fill_switch(&ff)?;
        }
        let seq_ptr = self.seqs[f.slot].as_ptr();
        let mut ran = 0usize;
        while f.start < f.len && (ran < chunks || !s.shares()) {
            let start = f.start;
            let len = f.len;
            if start > 0 && s.is_cancelled() {
                return Err(Box::new(Stop::Cancelled));
            }
            let cap = self.pass_cap(start).min(len - start);
            let n = cut_at_keep(&s.reuse.marks, f.last_end, f.replay, len, start, cap);
            self.send_frame(Body::FillChunk {
                start: start as u64,
                n: n as u32,
                replay: f.replay as u64,
            })?;
            // SAFETY: `seqs[f.slot]` is not resized while the pass runs; it has `len` entries (the prompt's ids, the
            // next chunk's Engram read-ahead included).
            let seq = unsafe { std::slice::from_raw_parts(seq_ptr, len) };
            let head = self
                .model_mut()
                .ok_or_else(|| Box::new(LanesError::NoStream) as BoxError)?
                .fill_chunk(seq, len, start, n, f.replay)
                .map_err(|e| Box::new(model_err(e)) as BoxError)?;
            f.head = head;
            f.start += n;
            if let Some(k) = s.reuse.hook {
                if f.start < len
                    && f.start <= f.replay
                    && (f.start == f.last_end || mark_ends(&s.reuse.marks, f.start))
                {
                    (k.at)(k.ptr, s, f.start as u32);
                }
            }
            ran += 1;
        }
        if f.start < f.len {
            self.fills[f.slot] = Some(*f);
            return Ok(false);
        }
        let done = *f;
        self.drop_fill(done.slot);
        self.prof.prefills += 1;
        if !done.head {
            return err(LanesError::NoPromptLogits);
        }
        let (ptr, len) = {
            let m = self
                .model_mut()
                .ok_or_else(|| Box::new(LanesError::NoStream) as BoxError)?;
            let l = m
                .prompt_logits_host()
                .map_err(|e| Box::new(model_err(e)) as BoxError)?;
            (l.as_ptr(), l.len())
        };
        // SAFETY: `logits` lives in the model's `logits` buffer until the next model call; none runs below.
        let logits: &[f32] = unsafe { std::slice::from_raw_parts(ptr, len) };
        if LOGITS_SHA.load(Ordering::Relaxed) {
            use sha2::{Digest, Sha256};
            let mut dg = Sha256::new();
            for x in logits {
                dg.update(x.to_ne_bytes());
            }
            let dg = dg.finalize();
            let hex: String = dg.iter().map(|b| format!("{b:02x}")).collect();
            println!("{{\"prompt_logits\": \"{}\", \"sha256\": \"{hex}\"}}", s.id);
        }
        let sm = s.sampling;
        let token = draw(logits, done.len as u64, to_sampling(sm.as_ref()).as_ref())
            .map_err(|e| Box::new(LanesError::from(e)) as BoxError)?;
        let first = self.take(token);
        if let Some(l) = self.streams.get_mut(&(s as *const Stream)) {
            l.first = first;
        }
        if s.grammar.is_some() {
            self.first_row = logits.to_vec();
            self.first_of = Some(s as *const Stream);
        }
        Ok(true)
    }

    /// A prompt pass's start: its slot and extent, its images, rank 1's fill and the kept state it resumes from.
    fn fill_open(&mut self, s: &mut Stream) -> Res<()> {
        let (round_rows, ctx_cap, pool_cap, image_token, hidden) = {
            let m = self.model().ok_or_else(|| Box::new(LanesError::NoStream) as BoxError)?;
            (
                m.round_rows,
                m.ctx_cap,
                m.pool_cap,
                m.image_token,
                m.cfg.hidden as usize,
            )
        };
        let ids: Vec<u32> = s.prompt().to_vec();
        let len = ids.len();
        if len == 0 {
            return err(LanesError::EmptyPrompt);
        }
        let size = align_forward(len + s.max_new as usize + round_rows + 2, CHUNK_ROWS);
        if size > ctx_cap {
            return err(LanesError::PromptTooLong);
        }
        let key = s as *const Stream;
        if let Some(old) = self.streams.remove(&key) {
            self.used[old.slot] = false;
        }
        let streams = self.model().map(|m| m.streams).unwrap_or(0);
        let slot = match (0..streams.min(MAX_STREAMS)).find(|&i| !self.used[i]) {
            Some(slot) => slot,
            None => return err(LanesError::NoFreeSlot),
        };
        let taken: Vec<[usize; 2]> = self.streams.values().map(|l| [l.base, l.end]).collect();
        s.cached = 0;
        let mut kept: Option<*mut Snap> = None;
        let mut moved = false;
        if let Some(p) = s.reuse.saved {
            let sn = p as *mut Snap;
            // SAFETY: `reuse.saved` is a Snap kept by this backend's prompt cache.
            let snr = unsafe { &*sn };
            if let Some(why) = self.refusal(sn, len) {
                note_refusal(snr, len, why, "it runs from 0");
                s.reuse_failed = true;
            } else {
                kept = Some(sn);
                moved = snr.base + size > pool_cap
                    || clashes(&taken, snr.base, snr.base + size)
                    || self.kept_over(snr.base + snr.at, snr.base + size, sn);
            }
        }
        let base = match kept {
            Some(sn) if !moved => unsafe { (*sn).base },
            _ => self.place_kept(&taken, size, kept)?,
        };
        if let Some(sn) = kept {
            // SAFETY: kept is a live Snap pointer.
            let snr = unsafe { &mut *sn };
            snr.wanted = 0;
            if !moved {
                snr.end = snr.end.max(base + size);
            }
            if moved && snr.stale {
                if snr.at >= NOTE_ROWS {
                    eprintln!(
                        "dsv41: the kept state of {} tokens at {} found no room to move to ({} positions); the prompt runs from 0",
                        snr.at, snr.base, size
                    );
                }
                kept = None;
                s.reuse_failed = true;
            }
        }
        let stale_lo = match kept {
            Some(sn) if !moved => base + unsafe { (*sn).at },
            _ => base,
        };
        self.stale_over(stale_lo, base + size, kept);
        self.streams.insert(
            key,
            Lane {
                slot,
                base,
                end: base + size,
                first: 0,
                held: [0; MAX_BLOCK],
                confs: [0.0; MAX_BLOCK],
                nheld: 0,
            },
        );
        self.used[slot] = true;
        self.seqs[slot] = ids.iter().map(|&x| x as i32).collect();
        let res = self.fill_open_images(s, &ids, len, slot, base, kept, image_token, hidden);
        if let Err(e) = res {
            self.streams.remove(&key);
            self.used[slot] = false;
            return Err(e);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_open_images(
        &mut self,
        s: &mut Stream,
        ids: &[u32],
        len: usize,
        slot: usize,
        base: usize,
        kept: Option<*mut Snap>,
        image_token: Option<u32>,
        hidden: usize,
    ) -> Res<()> {
        let mut spans: Vec<Span> = Vec::new();
        let mut rows: Vec<u8> = Vec::new();
        if !s.lane_images.is_empty() {
            let image_id = image_token.ok_or_else(|| Box::new(LanesError::NoVision) as BoxError)?;
            let row_bytes = hidden * 2;
            let resume_at: usize = match kept {
                Some(sn) => unsafe { (*sn).at },
                None => 0,
            };
            let imgs: Vec<LaneImage> = s.lane_images.clone();
            let mut at_row = 0usize;
            for img in &imgs {
                if img.tokens == 0 || img.at as usize + img.tokens as usize > len {
                    return err(LanesError::BadImageSpan);
                }
                for q in &mut self.seqs[slot][img.at as usize..img.at as usize + img.tokens as usize] {
                    if *q != image_id as i32 {
                        return err(LanesError::BadImageSpan);
                    }
                    *q = -1;
                }
                if img.at as usize + img.tokens as usize <= resume_at {
                    continue;
                }
                if img.rows {
                    if img.bytes.len() != img.tokens as usize * row_bytes {
                        return err(LanesError::BadImageRows);
                    }
                    rows.extend_from_slice(&img.bytes);
                } else {
                    let v = self
                        .vision
                        .ok_or_else(|| Box::new(LanesError::NoVisionTower) as BoxError)?;
                    // SAFETY: the vision tower lives in the caller's State while the Lanes lives.
                    let got = unsafe { (&mut *v).rows(&img.bytes, &mut rows) }
                        .map_err(|e| Box::new(LanesError::Vision(e.to_string())) as BoxError)?;
                    if got != img.tokens as usize {
                        return err(LanesError::BadImageSpan);
                    }
                }
                spans.push(Span {
                    at: img.at as usize,
                    len: img.tokens as usize,
                    row: at_row,
                });
                at_row += img.tokens as usize;
            }
        }
        let _ = ids;
        let seq = self.seqs[slot].clone();
        self.send_frame(Body::FillBegin {
            slot: slot as u32,
            base: base as u64,
            ids: seq,
        })?;
        self.model_mut()
            .ok_or_else(|| Box::new(LanesError::NoStream) as BoxError)?
            .fill_begin(slot, base)
            .map_err(|e| Box::new(model_err(e)) as BoxError)?;
        self.cur = Some(slot);
        if !spans.is_empty() {
            self.send_images(&spans, &rows)?;
            self.model_mut()
                .ok_or_else(|| Box::new(LanesError::NoStream) as BoxError)?
                .set_images(&spans, &rows)
                .map_err(|e| Box::new(model_err(e)) as BoxError)?;
            if self.fill_many {
                self.imgs[slot].spans = spans.clone();
                self.imgs[slot].rows = rows.clone();
            }
        }
        let window = self.model().map(|m| m.cfg.window as usize).unwrap_or(0);
        let replay = len.saturating_sub(window);
        let mut start = 0usize;
        if let Some(sn) = kept {
            // SAFETY: kept is a live Snap pointer.
            let snr = unsafe { &*sn };
            self.send_frame(Body::SnapRestore {
                id: snr.id,
                slot: slot as u32,
                from: snr.base as u64,
                to: base as u64,
                at: snr.at as u64,
            })?;
            if base != snr.base {
                self.model_mut()
                    .ok_or_else(|| Box::new(LanesError::NoStream) as BoxError)?
                    .copy_extent(snr.base, base, snr.at)
                    .map_err(|e| Box::new(model_err(e)) as BoxError)?;
            }
            self.model_mut()
                .ok_or_else(|| Box::new(LanesError::NoStream) as BoxError)?
                .snap_copy(slot, snr.buf.ptr(), false)
                .map_err(|e| Box::new(model_err(e)) as BoxError)?;
            start = snr.at;
            s.cached = snr.at as u32;
        }
        let last_end = replay.min(len - 1) / RESUME_ROWS * RESUME_ROWS;
        self.fills[slot] = Some(Fill {
            s: s as *const Stream,
            slot,
            len,
            replay,
            last_end,
            start,
            head: false,
        });
        Ok(())
    }

    /// `first` among a grammar's tokens: the prompt's last row drawn again with the other tokens at -inf.
    fn first_masked_impl(
        &mut self,
        s: &mut Stream,
        position: u64,
        mask: &[u32],
    ) -> Result<u64, LanesError> {
        let key = s as *const Stream;
        if !self.streams.contains_key(&key) {
            return Err(LanesError::UnknownStream);
        }
        if position != s.prompt_len as u64 {
            return Err(LanesError::PositionMismatch);
        }
        if self.first_of != Some(key) {
            return Err(LanesError::NoPromptRow);
        }
        let row = self.first_row.clone();
        let token = draw_allowed(&mut self.masked, &row, position, s.sampling.as_ref(), mask)?;
        Ok(self.take(token))
    }

    fn held_impl(&mut self, s: &Stream, out: &mut [u32]) -> Result<(), LanesError> {
        let l = self
            .streams
            .get(&(s as *const Stream))
            .ok_or(LanesError::UnknownStream)?;
        if out.len() > l.nheld {
            return Err(LanesError::HeldMismatch);
        }
        out.copy_from_slice(&l.held[..out.len()]);
        Ok(())
    }

    fn verify_impl(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> Res<()> {
        // a prompt chunk's Engram read-ahead (the next chunk's rows) ends before a round touches the host tables
        if let Some(m) = self.model_mut() {
            m.join_ahead();
        }
        if windows.len() > MAX_STREAMS {
            return err(LanesError::WindowTooWide);
        }
        if out.len() < windows.len() {
            return err(LanesError::BadRound);
        }
        let (vocab, drafting) = {
            let m = self.model().ok_or_else(|| Box::new(LanesError::NoStream) as BoxError)?;
            (m.vocab, m.drafting())
        };
        let words = mask_words(vocab);
        let mut masked = false;
        let mut wins: Vec<Win> = Vec::with_capacity(windows.len());
        for w in windows {
            if w.parents.is_some() {
                return err(LanesError::TreesNotBuilt);
            }
            let l = self
                .streams
                .get(&(w.stream as *const Stream))
                .ok_or_else(|| Box::new(LanesError::UnknownStream) as BoxError)?;
            let rows = w.rows();
            if rows > WINDOW_ROWS {
                return err(LanesError::WindowTooWide);
            }
            let start = w.stream.cache_len as usize;
            for (r, &p) in w.positions.iter().enumerate() {
                if p != (start + 1 + r) as u64 {
                    return err(LanesError::PositionMismatch);
                }
            }
            if w.held > l.nheld as u32 {
                return err(LanesError::HeldMismatch);
            }
            if !masks_fit(w, words) {
                return err(LanesError::BadMasks);
            }
            masked = masked || !w.masks.is_empty();
            let mut ids: Vec<i32> = Vec::with_capacity(rows);
            ids.push(w.pending as i32);
            for &t in &l.held[..w.held as usize] {
                ids.push(t as i32);
            }
            for &t in w.tokens {
                ids.push(t as i32);
            }
            wins.push(Win {
                slot: l.slot,
                base: l.base,
                end: l.end,
                start,
                absorb: drafting && w.stream.drafts,
                ids,
            });
        }
        let absorb: Vec<bool> = wins.iter().map(|w| w.absorb).collect();
        let t0 = self.model().map(|m| m.now()).unwrap_or(0);
        if self.has_peer {
            let ww: Vec<WindowWire> = wins
                .iter()
                .map(|w| WindowWire {
                    slot: w.slot as u32,
                    base: w.base as u64,
                    end: w.end as u64,
                    start: w.start as u64,
                    absorb: w.absorb,
                    ids: w.ids.clone(),
                })
                .collect();
            self.send_frame(Body::Verify { windows: ww })?;
        }
        let t1 = self.model().map(|m| m.now()).unwrap_or(0);
        let rows = self.built.build(&mut self.seqs, &wins)?;
        let rows_len = rows.ids.len();
        self.model_mut()
            .ok_or_else(|| Box::new(LanesError::NoStream) as BoxError)?
            .verify(rows, &absorb)
            .map_err(|e| Box::new(model_err(e)) as BoxError)?;
        let t2 = self.model().map(|m| m.now()).unwrap_or(0);
        let greedy = !masked
            && windows.iter().all(|w| {
                w.stream
                    .sampling
                    .as_ref()
                    .map_or(true, |sm| sm.temperature <= 0.0)
            });
        let (tokens_ptr, tokens_len, logits_ptr, logits_len) = if greedy {
            let m = self.model_mut().ok_or_else(|| Box::new(LanesError::NoStream) as BoxError)?;
            let t = m
                .round_argmax(rows_len)
                .map_err(|e| Box::new(model_err(e)) as BoxError)?;
            (t.as_ptr(), t.len(), std::ptr::null(), 0usize)
        } else {
            let m = self.model_mut().ok_or_else(|| Box::new(LanesError::NoStream) as BoxError)?;
            let l = m
                .round_logits(rows_len)
                .map_err(|e| Box::new(model_err(e)) as BoxError)?;
            (std::ptr::null(), 0usize, l.as_ptr(), l.len())
        };
        // SAFETY: both slices live in the model's host buffers until the next model call; none runs below.
        let tokens: &[u32] = if greedy {
            unsafe { std::slice::from_raw_parts(tokens_ptr, tokens_len) }
        } else {
            &[]
        };
        let logits: &[f32] = if greedy {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(logits_ptr, logits_len) }
        };
        let t3 = self.model().map(|m| m.now()).unwrap_or(0);
        for (k, w) in windows.iter().enumerate() {
            let row0 = self.built.wins[k].row;
            let o = &mut out[k];
            let n = w.rows();
            let l = self
                .streams
                .get_mut(&(w.stream as *const Stream))
                .ok_or_else(|| Box::new(LanesError::UnknownStream) as BoxError)?;
            for r in 0..n {
                o.sampled[r] = if greedy {
                    tokens[row0 + r]
                } else if !w.masks.is_empty() {
                    draw_allowed(
                        &mut self.masked,
                        &logits[(row0 + r) * vocab..(row0 + r + 1) * vocab],
                        w.positions[r],
                        w.stream.sampling.as_ref(),
                        &w.masks[r * words..(r + 1) * words],
                    )
                    .map_err(|e| Box::new(e) as BoxError)?
                } else {
                    draw(
                        &logits[(row0 + r) * vocab..(row0 + r + 1) * vocab],
                        w.positions[r],
                        to_sampling(w.stream.sampling.as_ref()).as_ref(),
                    )
                    .map_err(|e| Box::new(LanesError::from(e)) as BoxError)?
                };
            }
            let held = w.held as usize;
            o.drafts[..held].copy_from_slice(&l.held[..held]);
            o.drafts[held..held + w.tokens.len()].copy_from_slice(w.tokens);
            l.nheld = 0;
        }
        let t4 = self.model().map(|m| m.now()).unwrap_or(t3);
        if self.prof_on {
            let p = &mut self.prof;
            p.send += t1.saturating_sub(t0);
            p.forward += t2.saturating_sub(t1);
            p.logits += t3.saturating_sub(t2);
            p.sample += t4.saturating_sub(t3);
        }
        self.prof.rounds += 1;
        self.prof.rows += rows_len as u64;
        Ok(())
    }

    fn keep_impl(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> Result<(), LanesError> {
        let _ = windows;
        for path in paths {
            if path.is_empty() {
                return Err(LanesError::EmptyPath);
            }
            for (i, &r) in path.iter().enumerate() {
                if r != i as u32 {
                    return Err(LanesError::TreesNotBuilt);
                }
            }
        }
        Ok(())
    }

    fn draft_impl(&mut self, requests: &[DraftRequest<'_>]) -> Res<()> {
        if let Some(m) = self.model_mut() {
            m.join_ahead();
        }
        let (block, dr_n) = {
            let m = self.model().ok_or_else(|| Box::new(LanesError::NoDraftHead) as BoxError)?;
            match m.dr.as_ref() {
                Some(dr) => (dr.n, dr.n),
                None => return err(LanesError::NoDraftHead),
            }
        };
        let _ = dr_n;
        let mut tokens: Vec<i64> = Vec::new();
        let mut q0: Vec<i64> = Vec::new();
        let mut slots: Vec<i64> = Vec::new();
        let mut depths: Vec<usize> = Vec::new();
        let mut asked: Vec<*const Stream> = Vec::new();
        let mut steps = 0usize;
        for r in requests {
            if r.lanes.is_some() || r.early {
                return err(LanesError::TreesNotBuilt);
            }
            let key = r.stream as *const Stream;
            let slot = {
                let l = self
                    .streams
                    .get_mut(&key)
                    .ok_or_else(|| Box::new(LanesError::UnknownStream) as BoxError)?;
                l.nheld = 0;
                l.slot
            };
            if r.depth == 0 {
                continue;
            }
            if tokens.len() == MAX_STREAMS || tokens.len() == DRAFT_STREAMS {
                return err(LanesError::TooManyStreams);
            }
            if r.position != r.stream.cache_len + 1 {
                return err(LanesError::PositionMismatch);
            }
            let token: u32 = if r.rows.is_none() {
                self.value(r.first.ok_or_else(|| Box::new(LanesError::NoFirstToken) as BoxError)?)
            } else {
                match r.follow.last() {
                    Some(&t) => t,
                    None => return err(LanesError::NoFollowToken),
                }
            };
            tokens.push(token as i64);
            q0.push((r.position - 1) as i64);
            slots.push(slot as i64);
            let depth = (r.depth as usize).min(block);
            depths.push(depth);
            asked.push(key);
            steps = steps.max(depth);
        }
        if tokens.is_empty() {
            return Ok(());
        }
        // a pass runs PASS_ROWS rows a stream through the decode window's linears, so more streams draft in passes
        let per = (PASS_ROWS / block.max(1)).max(1);
        let mut g0 = 0usize;
        while g0 < tokens.len() {
            let g1 = tokens.len().min(g0 + per);
            self.send_frame(Body::Pass {
                steps: steps as u32,
                tokens: tokens[g0..g1].to_vec(),
                q0: q0[g0..g1].to_vec(),
                slots: slots[g0..g1].to_vec(),
            })?;
            let t0 = self.model().map(|m| m.now()).unwrap_or(0);
            self.model_mut()
                .ok_or_else(|| Box::new(LanesError::NoDraftHead) as BoxError)?
                .pass(&tokens[g0..g1], &q0[g0..g1], &slots[g0..g1], steps)
                .map_err(|e| Box::new(model_err(e)) as BoxError)?;
            let t1 = self.model().map(|m| m.now()).unwrap_or(t0);
            if self.prof_on {
                self.prof.pass += t1.saturating_sub(t0);
            }
            self.prof.passes += 1;
            self.prof.pass_streams += (g1 - g0) as u64;
            let (drafts, confs) = {
                let m = self.model().ok_or_else(|| Box::new(LanesError::NoDraftHead) as BoxError)?;
                let d = m.dr.as_ref().ok_or_else(|| Box::new(LanesError::NoDraftHead) as BoxError)?;
                (d.drafts, d.confs)
            };
            for (idx, &key) in asked[g0..g1].iter().enumerate() {
                let k = depths[g0 + idx];
                let l = self
                    .streams
                    .get_mut(&key)
                    .ok_or_else(|| Box::new(LanesError::UnknownStream) as BoxError)?;
                for j in 0..k {
                    l.held[j] = drafts[idx][j] as u32;
                    l.confs[j] = confs[idx][j];
                }
                l.nheld = k;
            }
            g0 = g1;
        }
        Ok(())
    }

    fn probabilities_impl(&mut self, s: &Stream, out: &mut [f64]) -> Res<bool> {
        let Some(l) = self.streams.get(&(s as *const Stream)) else {
            return Ok(false);
        };
        if out.len() > l.nheld {
            return Ok(false);
        }
        if let Some(k) = self.fix_k {
            for (j, o) in out.iter_mut().enumerate() {
                *o = if j < k { 1.0 } else { 0.0 };
            }
            return Ok(true);
        }
        survivals(&l.confs[..out.len()], out);
        let live = self.streams.len().max(1);
        if self.served_k == ServedK::All || (self.served_k == ServedK::Solo && live == 1) {
            let Some(m) = self.model() else {
                return Ok(true);
            };
            let drafts = m.dr.as_ref().map(|dr| dr.n).unwrap_or(1);
            let kmax = out.len().min(draft_plan::depth(live, drafts, m.round_rows));
            let k = draft_plan::choose_k(&l.confs[..out.len()], kmax, live, drafts, m.round_rows);
            for o in &mut out[k..] {
                *o = 0.0;
            }
        }
        Ok(true)
    }

    /// Why a kept state does not restore for a prompt of `len` tokens (None: it does).
    pub fn refusal(&self, sn: *mut Snap, len: usize) -> Option<Refusal> {
        if !self.snaps.iter().any(|&p| p == sn) {
            return Some(Refusal::Dropped);
        }
        // SAFETY: sn is in self.snaps, so it is a live Snap.
        let sn = unsafe { &*sn };
        if sn.stale {
            return Some(Refusal::Stale);
        }
        if sn.at == 0 || sn.at >= len {
            return Some(Refusal::Short);
        }
        if sn.at % RESUME_ROWS != 0 {
            return Some(Refusal::OffChunk);
        }
        let window = self.model().map(|m| m.cfg.window as usize).unwrap_or(0);
        if sn.at > len.saturating_sub(window) {
            return Some(Refusal::NearEnd);
        }
        None
    }

    /// The first extent that fits around the live streams and the kept states.
    fn place_kept(
        &mut self,
        live: &[[usize; 2]],
        size: usize,
        source: Option<*mut Snap>,
    ) -> Res<usize> {
        let pool_cap = self.model().map(|m| m.pool_cap).unwrap_or(0);
        let held = match source {
            // SAFETY: source is a live Snap pointer.
            Some(sn) => {
                let sn = unsafe { &*sn };
                !sn.stale && clashes(live, sn.base, sn.base + sn.at)
            }
            None => false,
        };
        loop {
            let mut kept: Vec<[usize; 3]> = Vec::new();
            let mut rows: Vec<[usize; 2]> = live.to_vec();
            for &p in &self.snaps {
                // SAFETY: snaps holds live Snap pointers.
                let sn = unsafe { &*p };
                if !sn.stale {
                    kept.push([sn.base, sn.at, sn.end]);
                    rows.push([sn.base, sn.base + sn.at]);
                }
            }
            let got = place_soft(live, &kept, size, pool_cap);
            if held {
                // SAFETY: held implies source is Some.
                let src = unsafe { &mut *source.unwrap() };
                if self.patient(src) {
                    let b = got.ok_or_else(|| Box::new(Stop::ContextFull) as BoxError)?;
                    return if room_after(&rows, b, size, pool_cap) {
                        Ok(b)
                    } else {
                        Err(Box::new(Stop::ContextFull))
                    };
                }
            }
            if let Some(b) = got {
                return Ok(b);
            }
            let mut victim: Option<*mut Snap> = None;
            for &p in &self.snaps {
                // SAFETY: snaps holds live Snap pointers.
                let sn = unsafe { &*p };
                if !sn.stale && Some(p) != source && !clashes(live, sn.base, sn.base + sn.at) {
                    victim = Some(p);
                    break;
                }
            }
            if victim.is_none() {
                if let Some(src) = source {
                    // SAFETY: src is a live Snap pointer.
                    let sn = unsafe { &*src };
                    if !sn.stale && !clashes(live, sn.base, sn.base + sn.at) {
                        victim = Some(src);
                    }
                }
            }
            let v = victim.ok_or_else(|| Box::new(Stop::ContextFull) as BoxError)?;
            // SAFETY: v is a live Snap pointer from self.snaps (or source).
            let sn = unsafe { &mut *v };
            note_stale(sn, "a placement needed its room (oldest first)");
            sn.stale = true;
        }
    }

    /// Whether a kept state other than `except` and its shorter siblings has rows in [lo, hi).
    fn kept_over(&self, lo: usize, hi: usize, except: *mut Snap) -> bool {
        // SAFETY: except is a live Snap pointer.
        let ex = unsafe { &*except };
        for &p in &self.snaps {
            if p == except {
                continue;
            }
            // SAFETY: snaps holds live Snap pointers.
            let sn = unsafe { &*p };
            if !sn.stale
                && (sn.base != ex.base || sn.at > ex.at)
                && sn.base < hi
                && lo < sn.base + sn.at
            {
                return true;
            }
        }
        false
    }

    /// Whether a request still waits for the live stream that holds `sn` (`HELD_WAIT_NS` from its first wait).
    fn patient(&self, sn: &mut Snap) -> bool {
        let t = self.model().map(|m| m.now()).unwrap_or(0);
        if sn.wanted == 0 {
            sn.wanted = t;
        }
        t.saturating_sub(sn.wanted) < HELD_WAIT_NS
    }

    /// Kept states with rows in [lo, hi) go stale (a stream writes there), `except` aside.
    fn stale_over(&mut self, lo: usize, hi: usize, except: Option<*mut Snap>) {
        for &p in &self.snaps {
            if Some(p) == except {
                continue;
            }
            // SAFETY: snaps holds live Snap pointers.
            let sn = unsafe { &mut *p };
            if sn.base < hi && lo < sn.base + sn.at {
                if !sn.stale {
                    note_stale(sn, "a stream writes over its rows");
                }
                sn.stale = true;
            }
        }
    }

    pub fn snap_bytes_impl(&self) -> u64 {
        self.model().map(|m| m.snap_bytes() as u64).unwrap_or(0)
    }

    /// The live state at `at`: the slot's own part copied, the extent's rows kept.
    pub fn snap_save_impl(&mut self, owner: Option<*mut c_void>, at: u32) -> Res<prompt_cache::Saved> {
        let s_ptr = owner.ok_or_else(|| Box::new(LanesError::NoStream) as BoxError)? as *const Stream;
        // SAFETY: owner is the lane core's stream pointer (valid while the pass runs).
        let s = unsafe { &*s_ptr };
        let (slot, base, end) = {
            let l = self
                .streams
                .get(&s_ptr)
                .ok_or_else(|| Box::new(LanesError::UnknownStream) as BoxError)?;
            (l.slot, l.base, l.end)
        };
        let (window, snap_bytes, driver) = {
            let m = self.model().ok_or_else(|| Box::new(LanesError::NoStream) as BoxError)?;
            (m.cfg.window as usize, m.snap_bytes(), m.d)
        };
        if at == 0 || (at as usize) % RESUME_ROWS != 0 || at as usize > s.prompt_len.saturating_sub(window) {
            return err(LanesError::NotAChunkEnd);
        }
        let buf = DeviceBuffer::alloc(driver, snap_bytes)
            .map_err(|e| Box::new(LanesError::Cuda(format!("{e:?}"))) as BoxError)?;
        let id = self.next_snap;
        self.next_snap += 1;
        let sn = Box::into_raw(Box::new(Snap {
            id,
            at: at as usize,
            base,
            buf,
            stale: false,
            wanted: 0,
            end,
        }));
        self.snaps.push(sn);
        let res = (|| -> Res<()> {
            self.send_frame(Body::SnapSave {
                id,
                slot: slot as u32,
            })?;
            self.model_mut()
                .ok_or_else(|| Box::new(LanesError::NoStream) as BoxError)?
                .snap_copy(slot, unsafe { &(*sn).buf }.ptr(), true)
                .map_err(|e| Box::new(model_err(e)) as BoxError)?;
            Ok(())
        })();
        if let Err(e) = res {
            if let Some(pos) = self.snaps.iter().position(|&p| p == sn) {
                self.snaps.remove(pos);
            }
            // SAFETY: sn came from Box::into_raw above and is no longer in self.snaps.
            drop(unsafe { Box::from_raw(sn) });
            return Err(e);
        }
        Ok(sn as prompt_cache::Saved)
    }

    pub fn snap_restore_impl(&mut self) -> Res<()> {
        err(LanesError::BackendRestores)
    }

    /// Whether a kept state restores for a prompt of `len` tokens.
    pub fn snap_resumes_impl(&mut self, saved: prompt_cache::Saved, len: u32) -> bool {
        let sn = saved as *mut Snap;
        let Some(why) = self.refusal(sn, len as usize) else {
            return true;
        };
        // SAFETY: saved is a live Snap pointer when refusal did not say Dropped.
        let snr = unsafe { &*sn };
        note_refusal(snr, len as usize, why, "the prompt cache looks for an earlier one");
        false
    }

    /// Whether a kept state still holds its rows.
    pub fn snap_live_impl(&self, saved: prompt_cache::Saved) -> bool {
        let sn = saved as *mut Snap;
        self.snaps.iter().any(|&p| p == sn) && !unsafe { &*sn }.stale
    }

    pub fn snap_drop_impl(&mut self, saved: prompt_cache::Saved) {
        let sn = saved as *mut Snap;
        let Some(pos) = self.snaps.iter().position(|&p| p == sn) else {
            return;
        };
        self.snaps.remove(pos);
        let id = unsafe { (*sn).id };
        let _ = self.send_frame(Body::SnapDrop { id });
        // SAFETY: sn came from Box::into_raw in snap_save and was just removed from self.snaps.
        drop(unsafe { Box::from_raw(sn) });
    }

    fn release_stream(&mut self, s: &Stream) {
        let key = s as *const Stream;
        if let Some(f) = self.fill_of(key) {
            if let Some(m) = self.model_mut() {
                m.join_ahead();
            }
            self.drop_fill(f.slot);
        }
        if self.first_of == Some(key) {
            self.first_of = None;
        }
        if let Some(l) = self.streams.remove(&key) {
            self.used[l.slot] = false;
        }
    }
}

static SNAPS_VTABLE: prompt_cache::VTable = prompt_cache::VTable {
    bytes: Some(snap_bytes_fn),
    save: Some(snap_save_fn),
    restore: Some(snap_restore_fn),
    drop: Some(snap_drop_fn),
    resumes: Some(snap_resumes_fn),
    live: Some(snap_live_fn),
    charged: None,
    spare: None,
    trim: None,
    reuses: None,
    write: None,
    read: None,
    reclaim: None,
    peer_other_used: None,
    peer_need: None,
    peer_reclaim: None,
    peer_reserve: None,
    peer_finish: None,
    peer_other_next: None,
    peer_other_bytes: None,
    peer_other_remove: None,
    forget_checked: None,
    forget: None,
    rows: None,
};

fn snap_bytes_fn(ptr: *mut c_void, _at: u32) -> u64 {
    // SAFETY: ptr is the Lanes passed to Lanes::snapshots.
    unsafe { &*(ptr as *const Lanes) }.snap_bytes_impl()
}

fn snap_save_fn(
    ptr: *mut c_void,
    owner: Option<*mut c_void>,
    at: u32,
) -> Result<prompt_cache::Saved, BoxError> {
    // SAFETY: ptr is the Lanes passed to Lanes::snapshots; the engine thread owns it.
    unsafe { (&mut *(ptr as *mut Lanes)).snap_save_impl(owner, at) }
}

fn snap_restore_fn(
    ptr: *mut c_void,
    _owner: Option<*mut c_void>,
    _saved: prompt_cache::Saved,
) -> Result<(), BoxError> {
    // SAFETY: ptr is the Lanes passed to Lanes::snapshots.
    unsafe { (&mut *(ptr as *mut Lanes)).snap_restore_impl() }
}

fn snap_drop_fn(ptr: *mut c_void, saved: prompt_cache::Saved) {
    // SAFETY: ptr is the Lanes passed to Lanes::snapshots.
    unsafe { (&mut *(ptr as *mut Lanes)).snap_drop_impl(saved) };
}

fn snap_resumes_fn(ptr: *mut c_void, saved: prompt_cache::Saved, len: u32) -> bool {
    // SAFETY: ptr is the Lanes passed to Lanes::snapshots.
    unsafe { (&mut *(ptr as *mut Lanes)).snap_resumes_impl(saved, len) }
}

fn snap_live_fn(ptr: *mut c_void, saved: prompt_cache::Saved) -> bool {
    // SAFETY: ptr is the Lanes passed to Lanes::snapshots.
    unsafe { (&*(ptr as *const Lanes)).snap_live_impl(saved) }
}

impl Backend for Lanes {
    fn prefill(&mut self, s: &mut Stream) -> BackendResult<()> {
        if !self.prefill_part(s, usize::MAX)? {
            return Err(Box::new(LanesError::FillUnfinished));
        }
        Ok(())
    }

    fn prefill_step(&mut self, s: &mut Stream) -> BackendResult<bool> {
        let chunks = if self.fill_of(s as *const Stream).is_none() && self.fill_first > 0 {
            self.fill_first
        } else {
            self.fill_chunks
        };
        self.prefill_part(s, chunks)
    }

    fn has_prefill_step(&self) -> bool {
        self.fill_chunks > 0
    }

    fn prefill_one(&self) -> bool {
        self.fill_chunks > 0 && !self.fill_many
    }

    fn first(&mut self, s: &mut Stream, position: u64) -> BackendResult<u64> {
        let l = self
            .streams
            .get(&(s as *const Stream))
            .ok_or(LanesError::UnknownStream)?;
        if position != s.prompt_len as u64 {
            return Err(Box::new(LanesError::PositionMismatch));
        }
        Ok(l.first)
    }

    fn first_masked(&mut self, s: &mut Stream, position: u64, mask: &[u32]) -> BackendResult<u64> {
        self.first_masked_impl(s, position, mask).map_err(Into::into)
    }

    fn queue(&mut self, _s: &mut Stream, _feed: Feed, _position: u64) -> BackendResult<u64> {
        Err(Box::new(LanesError::NotPipelined))
    }

    fn read(&mut self, handle: u64) -> BackendResult<u32> {
        if handle >= self.next || self.next - handle > RING as u64 {
            return Err(Box::new(LanesError::NoSuchToken));
        }
        Ok(self.drawn[(handle % RING as u64) as usize])
    }

    fn verify(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> BackendResult<()> {
        self.verify_impl(windows, out)
    }

    fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> BackendResult<()> {
        self.keep_impl(windows, paths).map_err(Into::into)
    }

    fn draft(&mut self, requests: &[DraftRequest<'_>]) -> BackendResult<()> {
        self.draft_impl(requests)
    }

    fn probabilities(&mut self, s: &Stream, out: &mut [f64]) -> BackendResult<bool> {
        self.probabilities_impl(s, out)
    }

    fn held(&mut self, s: &Stream, out: &mut [u32]) -> BackendResult<()> {
        self.held_impl(s, out).map_err(Into::into)
    }

    fn release(&mut self, s: &mut Stream) {
        self.release_stream(s);
    }

    fn reports_fill(&self) -> bool {
        true
    }

    fn stats(&self) -> EngineStats {
        if self.stats_off {
            return EngineStats::default();
        }
        let p = &self.prof;
        let mut st = EngineStats {
            rounds: p.rounds,
            rows: p.rows,
            forward_ns: p.forward,
            send_ns: p.send,
            logits_ns: p.logits,
            sample_ns: p.sample,
            draft_passes: p.passes,
            draft_streams: p.pass_streams,
            draft_pass_ns: p.pass,
            prefills: p.prefills,
            prefill_ns: p.prefill,
            ..Default::default()
        };
        if let Some(m) = self.model() {
            if let Some(t) = m.timer.as_deref() {
                st.round_phases = t.ms().to_vec();
                st.phase_rounds = t.rounds();
            }
            if let Some(t) = m.ptimer.as_deref() {
                st.prefill_phases = t.ms().to_vec();
                st.prefill_phase_rounds = t.rounds();
            }
        }
        st
    }
}

impl Drop for Lanes {
    fn drop(&mut self) {
        self.deinit();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tf_lanes::grammar;

    #[test]
    fn cut_at_keep_ends_a_long_pass_at_the_resume_point_it_keeps() {
        let r = RESUME_ROWS;
        let c = CHUNK_ROWS;
        assert_eq!(cut_at_keep(&[], 0, 10 * r, 10 * r, 0, c), c);
        assert_eq!(cut_at_keep(&[], 3 * r, 10 * r, 10 * r, 2 * r, c), r);
        assert_eq!(cut_at_keep(&[(3 * r + 5) as u32], 9 * r, 10 * r, 10 * r, 2 * r, c), r);
        assert_eq!(cut_at_keep(&[r as u32], 0, r - 1, 10 * r, 0, c), c);
        assert_eq!(cut_at_keep(&[c as u32], c, 10 * r, 10 * r, 0, c), c);
    }

    #[test]
    fn a_placement_leaves_a_kept_state_room_to_grow_while_one_fits_so() {
        let c = CHUNK_ROWS;
        let kept = [[0usize, 48 * c, 50 * c]];
        assert_eq!(place_soft(&[], &kept, 4 * c, 128 * c), Some(50 * c + GROWTH_ROWS));
        assert_eq!(place_soft(&[], &kept, 4 * c, 50 * c + GROWTH_ROWS), Some(50 * c));
    }

    #[test]
    fn a_kept_state_tail_stays_free_while_a_placement_fits_elsewhere() {
        let c = CHUNK_ROWS;
        let kept = [[0usize, 4 * c, 5 * c]];
        assert_eq!(place_soft(&[], &kept, 4 * c, 16 * c), Some(5 * c));
        let live = [[9 * c, 16 * c]];
        assert_eq!(place_soft(&live, &kept, 5 * c, 16 * c), Some(4 * c));
        assert_eq!(place_soft(&live, &kept, 6 * c, 16 * c), None);
    }

    #[test]
    fn a_copy_that_fills_the_pool_leaves_no_room_for_another_request_of_its_size() {
        let c = CHUNK_ROWS;
        let used = [[0usize, 4 * c], [4 * c, 8 * c], [8 * c, 12 * c]];
        let b = crate::lanes_plan::place(&used, 4 * c, 16 * c).unwrap();
        assert_eq!(b, 12 * c);
        assert!(!room_after(&used, b, 4 * c, 16 * c));
        let b2 = crate::lanes_plan::place(&used[..2], 4 * c, 16 * c).unwrap();
        assert!(room_after(&used[..2], b2, 4 * c, 16 * c));
    }

    #[test]
    fn a_window_masks_are_none_or_every_rows_bits() {
        let s = Stream::init(tf_lanes::stream::Spec {
            id: "s",
            prompt: &[1],
            max_new: 4,
            ..Default::default()
        });
        let words = mask_words(129280);
        assert_eq!(words, 4040);
        let bits = vec![1u32; 3 * words];
        let w = Window::new(&s, 1, 0, &[2, 3], None, &[2, 3, 4]);
        assert!(masks_fit(&w, words));
        let mut w2 = w;
        w2.masks = &bits;
        assert!(masks_fit(&w2, words));
        w2.masks = &bits[..2 * words];
        assert!(!masks_fit(&w2, words));
    }

    #[test]
    fn pass_cap_resume_rows_below_pass_from_then_pass_rows() {
        let mut ln = Lanes::init(std::ptr::null_mut());
        ln.pass_rows = CHUNK_ROWS;
        ln.pass_from = 0;
        assert_eq!(ln.pass_cap(0), CHUNK_ROWS);
        ln.pass_from = 4 * RESUME_ROWS;
        assert_eq!(ln.pass_cap(0), RESUME_ROWS);
        assert_eq!(ln.pass_cap(3 * RESUME_ROWS), RESUME_ROWS);
        assert_eq!(ln.pass_cap(4 * RESUME_ROWS), CHUNK_ROWS);
    }

    #[test]
    fn fill_many_finds_each_pass_by_stream_and_drop_fill_frees_slot_and_model_state() {
        let mut ln = Lanes::init(std::ptr::null_mut());
        let a = Stream::init(tf_lanes::stream::Spec {
            id: "a",
            prompt: &[1],
            max_new: 4,
            ..Default::default()
        });
        let b = Stream::init(tf_lanes::stream::Spec {
            id: "b",
            prompt: &[1],
            max_new: 4,
            ..Default::default()
        });
        let ap = &a as *const Stream;
        let bp = &b as *const Stream;
        ln.fills[2] = Some(Fill {
            s: ap,
            slot: 2,
            len: 10,
            replay: 0,
            last_end: 0,
            start: 2048,
            head: false,
        });
        ln.cur = Some(2);
        assert_eq!(ln.fill_of(ap).map(|f| f.slot), Some(2));
        assert!(ln.fill_of(bp).is_none());
        ln.fills[5] = Some(Fill {
            s: bp,
            slot: 5,
            len: 99000,
            replay: 0,
            last_end: 0,
            start: 0,
            head: false,
        });
        assert_eq!(ln.fill_of(bp).map(|f| f.slot), Some(5));
        ln.drop_fill(5);
        assert_eq!(ln.cur, Some(2));
        assert!(ln.fill_of(bp).is_none());
        assert!(ln.any_fill());
        ln.drop_fill(2);
        assert!(!ln.any_fill());
        assert_eq!(ln.cur, None);
    }

    #[test]
    fn backend_modes_follow_fill_chunks_and_fill_many() {
        let mut ln = Lanes::init(std::ptr::null_mut());
        assert!(!ln.has_prefill_step());
        ln.fill_chunks = 4;
        assert!(ln.has_prefill_step());
        assert!(ln.prefill_one());
        ln.fill_many = true;
        assert!(ln.has_prefill_step());
        assert!(!ln.prefill_one());
        ln.fill_chunks = 0;
        assert!(!ln.has_prefill_step());
    }

    #[test]
    fn draw_mask_never_draws_a_disallowed_token() {
        let v = 1000usize;
        let mut row = vec![0f32; v];
        for (i, x) in row.iter_mut().enumerate() {
            let mut z: u64 = (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            *x = (((z ^ (z >> 31)) >> 52) as f32) / 256.0 - 8.0;
        }
        let mut mask = vec![0u32; mask_words(v)];
        for i in 0..v {
            if i % 7 == 3 || i % 250 == 1 {
                mask[i / 32] |= 1u32 << (i % 32);
            }
        }
        let mut buf = vec![0f32; v];
        let settings = [
            None,
            Some(Sampling { seed: 5, temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0 }),
            Some(Sampling { seed: 11, temperature: 1.0, top_k: 1, top_p: 1.0, min_p: 0.0 }),
            Some(Sampling { seed: 12, temperature: 1.0, top_k: 20, top_p: 0.95, min_p: 0.0 }),
            Some(Sampling { seed: 13, temperature: 0.7, top_k: 56, top_p: 0.9, min_p: 0.05 }),
            Some(Sampling { seed: 14, temperature: 1.3, top_k: 40, top_p: 1.0, min_p: 0.0 }),
        ];
        for s in settings.iter().flatten() {
            for pos in [0u64, 17, 4096, 1 << 20] {
                let got = draw_masked(&mut buf, &row, pos, Some(s), &mask).unwrap();
                assert!(grammar::allows(&mask, got as usize));
                let mut off = vec![0f32; v];
                for i in 0..v {
                    off[i] = if grammar::allows(&mask, i) { row[i] } else { f32::NEG_INFINITY };
                }
                assert_eq!(draw(&off, pos, Some(s)).unwrap(), got);
            }
        }
        let mut best: Option<usize> = None;
        for i in 0..v {
            if grammar::allows(&mask, i) && (best.is_none() || row[i] > row[best.unwrap()]) {
                best = Some(i);
            }
        }
        assert_eq!(
            draw_masked(&mut buf, &row, 3, None, &mask).unwrap(),
            best.unwrap() as u32
        );
        let mut one = vec![0u32; mask_words(v)];
        one[999 / 32] |= 1u32 << (999 % 32);
        for s in settings.iter().flatten() {
            assert_eq!(
                draw_masked(&mut buf, &row, 9, Some(s), &one).unwrap(),
                999
            );
        }
        let none = vec![0u32; mask_words(v)];
        assert!(draw_masked(&mut buf, &row, 9, None, &none).is_err());
    }

    #[test]
    fn first_masked_draws_from_the_kept_row_and_held_reads_drafts() {
        let mut ln = Lanes::init(std::ptr::null_mut());
        let mut s = Stream::init(tf_lanes::stream::Spec {
            id: "s",
            prompt: &[1, 2, 3],
            max_new: 8,
            sampling: Some(tf_lanes::sampling::Sampling {
                seed: 7,
                temperature: 0.8,
                top_k: 20,
                top_p: 0.95,
                min_p: 0.0,
            }),
            ..Default::default()
        });
        let key = &s as *const Stream;
        ln.streams.insert(
            key,
            Lane {
                slot: 0,
                base: 0,
                end: CHUNK_ROWS,
                first: 0,
                held: [0; MAX_BLOCK],
                confs: [0.0; MAX_BLOCK],
                nheld: 0,
            },
        );
        ln.used[0] = true;
        let v = 1000usize;
        let mut row = vec![0f32; v];
        for (i, x) in row.iter_mut().enumerate() {
            let mut z: u64 = (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            *x = (((z ^ (z >> 31)) >> 52) as f32) / 256.0 - 8.0;
        }
        let mut mask = vec![0u32; mask_words(v)];
        for t in [4usize, 100, 640, 999] {
            mask[t / 32] |= 1u32 << (t % 32);
        }
        // no kept row: no masked draw
        assert!(matches!(
            ln.first_masked_impl(&mut s, 3, &mask),
            Err(LanesError::NoPromptRow)
        ));
        ln.first_row = row.clone();
        ln.first_of = Some(key);
        assert!(matches!(
            ln.first_masked_impl(&mut s, 2, &mask),
            Err(LanesError::PositionMismatch)
        ));
        let mut buf = vec![0f32; v];
        let want = draw_masked(&mut buf, &row, 3, to_sampling(s.sampling.as_ref()).as_ref(), &mask).unwrap();
        let h = ln.first_masked_impl(&mut s, 3, &mask).unwrap();
        assert_eq!(ln.read(h).unwrap(), want);
        let l = ln.streams.get_mut(&key).unwrap();
        l.held[..3].copy_from_slice(&[50, 51, 52]);
        l.nheld = 3;
        let mut out = [0u32; 2];
        ln.held_impl(&s, &mut out).unwrap();
        assert_eq!(out, [50, 51]);
        let mut four = [0u32; 4];
        assert!(matches!(ln.held_impl(&s, &mut four), Err(LanesError::HeldMismatch)));
        ln.release_stream(&s);
        assert_eq!(ln.first_of, None);
    }
}

// Domain submodules.
pub mod draft;
pub mod draft_plan;
pub mod engine;
pub mod env_validate;
pub mod environment;
pub mod environment_rules;
pub mod forward_follow;
pub mod forward_stage;
pub mod forward_types;
pub mod graphs;
pub mod http_conn;
pub mod idx_split;
pub mod knob_types;
pub mod kv_state;
pub mod lanes_follow;
pub mod lanes_plan;
pub mod lanes_wire;
pub mod model;
pub mod model_host;
pub mod model_plan;
pub mod native;
pub mod prompt;
pub mod prompt_plan;
pub mod round;
pub mod round_glue;
pub mod round_graph;
pub mod round_plan;
pub mod round_progress;
pub mod sched_verdict;
pub mod serve_knobs;
pub mod serve_line;
pub mod session_codec;
pub mod session_identity;
pub mod session_protocol;
pub mod session_snapshot;
pub mod slots;
