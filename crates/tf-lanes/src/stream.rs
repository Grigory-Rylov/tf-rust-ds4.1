//! One stream (Python LaneStream) and the round loop's state for it (Python's dicts keyed by stream id).
//! Port of `ref/lanes/stream.zig`.

use std::ffi::c_void;
use std::fmt;
use std::sync::atomic::AtomicU32;

use crate::depth::State;
use crate::grammar::{self, Constraint};
use crate::logprob::Row;
use crate::novelty::Novelty;
use crate::plan_lanes;
use crate::proposer::Proposer;
use crate::recall::Reader;
use crate::sampling::Sampling;
use crate::shape;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    None,
    Stop,
    Length,
    Error,
    Cancelled,
}

impl Reason {
    pub fn name(self) -> &'static str {
        match self {
            Reason::None => "",
            Reason::Stop => "stop",
            Reason::Length => "length",
            Reason::Error => "error",
            Reason::Cancelled => "cancelled",
        }
    }
}

impl Default for Reason {
    fn default() -> Self {
        Reason::None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Pipe,
    Drain,
    Verify,
    Exit,
}

/// One depth of the head's chains: rounds whose chain drafted that deep, those that reached it (kept every draft above
/// it), and those that kept its draft too (engine_api.DraftDepth).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Depth {
    pub drafted: u32,
    pub reached: u32,
    pub kept: u32,
}

pub const LOOP_MAX_PERIOD: usize = 8;
pub const LOOP_MIN_RUN: usize = 256;
pub const LOOP_WARM_IN: usize = 64;

/// Return the shortest exact cycle at the end of a combined token prefix.
fn cycle_at(head: &[u32], tail: &[u32], n: usize) -> Option<u32> {
    if n < LOOP_MIN_RUN + 1 {
        return None;
    }
    for period in 1..=LOOP_MAX_PERIOD {
        if n < LOOP_MIN_RUN + period {
            break;
        }
        if n - LOOP_MIN_RUN - period < LOOP_WARM_IN {
            break;
        }
        let mut matches = true;
        for k in 1..=LOOP_MIN_RUN {
            let right = n - k;
            let left = right - period;
            let right_token = if right < head.len() {
                head[right]
            } else {
                tail[right - head.len()]
            };
            let left_token = if left < head.len() {
                head[left]
            } else {
                tail[left - head.len()]
            };
            if right_token != left_token {
                matches = false;
                break;
            }
        }
        if matches {
            return Some(period as u32);
        }
    }
    None
}

/// Return the first token index in a candidate batch that would fire the guard.
pub fn loop_cut(s: &Stream, tokens: &[u32]) -> Option<usize> {
    if !s.guarding() {
        return None;
    }
    let dry = match &s.novelty {
        Some(n) => n.fires_at(s.emitted(), tokens),
        None => None,
    };
    for (i, &token) in tokens.iter().enumerate() {
        if token as i64 == s.think_end {
            return None;
        }
        if cycle_at(s.emitted(), tokens, s.emitted().len() + i + 1).is_some() {
            return Some(i);
        }
        if let Some(at) = dry {
            if at == i {
                return Some(i);
            }
        }
    }
    None
}

/// Return the detected period at the end of committed tokens, or none.
pub fn detect_loop(emitted: &[u32]) -> Option<u32> {
    cycle_at(emitted, &[], emitted.len())
}

/// A stop-string check over the emitted tokens (the server's StopPolicy decodes their tail).
#[derive(Clone, Copy)]
pub struct StopCheck {
    pub ptr: *mut c_void,
    pub check: fn(*mut c_void, &[u32]) -> bool,
}

/// The host's answer to whether the stream's request was cancelled, asked between prompt chunks.
#[derive(Clone, Copy)]
pub struct CancelCheck {
    pub ptr: *mut c_void,
    pub check: fn(*mut c_void) -> bool,
}

/// A kept prompt state the backend restores before its prompt pass (core/prompt_cache.zig), and where it keeps new ones.
pub struct Reuse {
    pub saved: Option<*mut c_void>, // the backend's copy of the state after `at` prompt tokens (null: start at 0)
    pub at: u32,
    pub marks: Vec<u32>, // ascending: the pass cuts a chunk at each and calls `hook` there
    pub hook: Option<MarkHook>,
}

impl Default for Reuse {
    fn default() -> Self {
        Self { saved: None, at: 0, marks: Vec::new(), hook: None }
    }
}

/// Called between prompt chunks, the pass standing at `at` (the GPU done with the chunk that ends there).
#[derive(Clone, Copy)]
pub struct MarkHook {
    pub ptr: *mut c_void,
    pub at: fn(*mut c_void, &mut Stream, u32),
}

/// Drafts the backend holds for the stream's next round; a tree keeps its tokens and parents on the host.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Held {
    pub count: u32,
    pub tokens: Option<Vec<u32>>,
    pub parents: Option<Vec<i32>>,
}

/// An image in the prompt for a lane-vision family (its own image input, as the served lane renders images): the span
/// of `tokens` positions from `at` it fills (each position carries the image token id), and the payload its family's
/// LaneVision.prepare made, or with `rows` its span's embedding rows ready (a gate's input).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LaneImage {
    pub at: u32,
    pub tokens: u32,
    pub bytes: Vec<u8>,
    pub rows: bool,
}

/// The payload `LaneVision.prepare` makes for an image.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Prepared {
    pub tokens: u32,
    pub payload: Vec<u8>,
}

/// Why `LaneVision.prepare` refused an image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrepareError {
    BadImage,
    OutOfMemory,
}

impl fmt::Display for PrepareError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PrepareError::BadImage => f.write_str("bad image"),
            PrepareError::OutOfMemory => f.write_str("out of memory"),
        }
    }
}

impl std::error::Error for PrepareError {}

/// A lane-vision family's image input as a server renders it (engine_api.Info.lane_vision): each image part becomes
/// `placeholder` (one token: `token`) in the template's text, and `prepare` turns the image's bytes into its span's
/// length and the payload the backend reads (LaneImage.bytes), on the request's thread; on BadImage `problem` says why.
#[derive(Clone, Copy)]
pub struct LaneVision {
    pub ctx: *mut c_void,
    pub placeholder: &'static str,
    pub token: u32,
    pub prepare: fn(*mut c_void, &[u8], &mut &'static str) -> Result<Prepared, PrepareError>,
}

/// One image of a prompt: tower input (patches [gh * gw, width]) for the `tokens` placeholder rows from `at`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Image {
    pub pixels: Vec<f32>,
    pub gh: u32,
    pub gw: u32,
    pub at: u32,
    pub tokens: u32,
}

pub struct Spec<'a> {
    pub id: &'a str,
    pub prompt: &'a [u32],
    pub max_new: u32,
    pub eos: &'a [u32],
    pub sampling: Option<Sampling>,
    pub drafts: bool,
    pub proposer: Option<Box<dyn Proposer>>,
    pub recall: Option<*mut Reader>, // copies and grafts from the record of earlier requests (lanes/recall.zig)
    pub stop_check: Option<StopCheck>,
    pub cancel_check: Option<CancelCheck>,
    pub yield_check: Option<CancelCheck>, // a background prompt pass: real work waits, so it keeps what it has and stops
    pub share_check: Option<CancelCheck>, // a stepped prompt pass: other work waits, so its step ends after its chunks
    pub think_budget: u32,
    pub think_close: &'a [u32],
    pub think_end: i64,
    pub think_open: Option<bool>, // none: open when a budget is set (the server's rule)
    pub loop_guard: bool,
    pub loop_windows: u32, // the guard's novelty signal: this many dry windows in a row close thinking (0: cycles only)
    pub chunks: &'a [u32], // where prefill chunks start after 0 (Python's PrefillPlan); empty: the backend's step
    pub history_len: u32, // prompt prefix lengths a backend may keep for a later turn: the rendered history,
    pub shared_prefixes: &'a [u32], // then shared system blocks
    pub reuse: Reuse,
    pub decide: Option<u32>, // the prompt row where living lessons decide whether they act on the reply
    pub untaught: bool, // no learned neuron acts on its rows: the model as shipped (Request.untaught)
    pub logprobs: Option<u8>, // the target's log probabilities for each committed token, with this many best tokens
    pub prompt_logprobs: Option<u8>, // and for each prompt token after the first, with ranks (the prompt pass starts at 0)
    pub grammar: Option<*mut Constraint>, // structured output: the reply stays in it (the creator frees it)
    pub decode_spans: &'a [[u32; 2]], // prompt rows an earlier reply decoded (Request.decode_spans), for backends that keep their bits
    pub images: &'a [Image], // in prompt order; the backend's tower fills their rows
    pub key: &'a [u32], // the prompt as the cache matches it (image rows by their image); empty: the prompt
    pub lane_images: &'a [LaneImage], // a lane-vision family's, in prompt order; the caller's until the stream is released
}

impl<'a> Default for Spec<'a> {
    fn default() -> Self {
        Self {
            id: "",
            prompt: &[],
            max_new: 0,
            eos: &[],
            sampling: None,
            drafts: true,
            proposer: None,
            recall: None,
            stop_check: None,
            cancel_check: None,
            yield_check: None,
            share_check: None,
            think_budget: 0,
            think_close: &[],
            think_end: -1,
            think_open: None,
            loop_guard: false,
            loop_windows: 0,
            chunks: &[],
            history_len: 0,
            shared_prefixes: &[],
            reuse: Reuse::default(),
            decide: None,
            untaught: false,
            logprobs: None,
            prompt_logprobs: None,
            grammar: None,
            decode_spans: &[],
            images: &[],
            key: &[],
            lane_images: &[],
        }
    }
}

/// The pick that shaped the held window, at its table price.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Priced {
    pub choice: usize,
    pub ms: f64,
}

/// Why a stream's `commit` refused its batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamError {
    LogprobRowsMismatch,
    Grammar(grammar::GrammarError),
}

impl fmt::Display for StreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StreamError::LogprobRowsMismatch => f.write_str("logprob rows mismatch"),
            StreamError::Grammar(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for StreamError {}

impl From<grammar::GrammarError> for StreamError {
    fn from(e: grammar::GrammarError) -> Self {
        StreamError::Grammar(e)
    }
}

pub struct Stream {
    pub id: String,
    pub prompt_len: usize,
    pub max_new: u32,
    pub eos: Vec<u32>,
    pub sampling: Option<Sampling>,
    pub drafts: bool,
    pub proposer: Option<Box<dyn Proposer>>,
    pub recall: Option<*mut Reader>,
    pub stop_check: Option<StopCheck>,
    pub cancel_check: Option<CancelCheck>,
    pub yield_check: Option<CancelCheck>,
    pub share_check: Option<CancelCheck>,
    pub think_budget: u32,
    pub think_close: Vec<u32>,
    pub think_end: i64,
    pub think_open: bool,
    pub loop_guard: bool,
    pub loop_period: Option<u32>,
    pub novelty: Option<Novelty>, // the guard's novelty signal (Spec.loop_windows)
    pub loop_novelty: Option<f64>, // the dry window's share of new grams, when that signal closed the think block
    pub chunks: Vec<u32>,
    pub history_len: u32,
    pub shared_prefixes: Vec<u32>,
    pub logprobs: Option<u8>,
    pub grammar: Option<*mut Constraint>, // follows each committed token; its masks keep the draws inside it
    pub problem: &'static str, // why a stream finished with `error` (static text)
    pub rows: Vec<Row>, // with `logprobs`: one a token of emitted(), in order
    pub prompt_logprobs: Option<u8>,
    pub prompt_rows: Vec<Row>, // with `prompt_logprobs`: one a prompt token after the first, in order
    pub reuse: Reuse,
    pub decode_spans: Vec<[u32; 2]>,
    pub decide: Option<u32>,
    pub untaught: bool,
    pub images: Vec<Image>,
    pub key: Vec<u32>,
    pub lane_images: Vec<LaneImage>,
    pub cached: u32, // prompt tokens the backend restored from `reuse` (its prompt pass started there)
    pub fill_at: AtomicU32, // prompt tokens the pass has prefilled; the engine thread writes
    pub reuse_failed: bool, // the backend's restore of `reuse` failed: it prefilled from 0
    pub context: Vec<u32>,
    pub pending: Option<u32>,
    pub force: Vec<u32>,
    pub cache_len: u64,
    pub finished: bool,
    pub reason: Reason,
    pub rounds: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub depths: [Depth; shape::MAX_DEPTH], // the head's chains by depth (noteDepths)
    pub branch_rows: u64, // suffix-match branch rows verified (lanes/fill.zig)
    pub branch_accepted: u64, // of those, rows on the accepted path
    pub graft_hit: f64, // recent share of grafted rows kept; a read of the chain that grafted none counts as a miss
    pub recall_hit: f64, // the same for rows Recall's candidates grafted, kept apart
    pub odds: Option<shape::Odds>, // how often the target took the head's rank-r lane at each depth (head trees)
    pub lanes: Option<shape::Shape>, // the shape of the held tree drafts
    pub landed: [[[u32; 2]; shape::RANKS]; shape::MAX_DEPTH], // tree lanes verified and taken
    pub picks: [u32; plan_lanes::SIZES.len() + 1], // the planner's picks: each tree size, then chain + grafts
    pub graft_room: Option<u32>, // grafted rows the planner left this round's window (none: no planner)
    pub held_levels: u32, // head levels drafted for the held window
    pub round_over: Option<f64>, // the stream's round time beyond its window and head levels (ms, recent): chains
    pub tree_over: Option<f64>, // and trees
    pub measured: [plan_lanes::Measured; plan_lanes::SIZES.len() + 1], // each pick's round times past its table price
    pub priced: Option<Priced>, // the pick that shaped the held window, at its table price
    pub min_rows: u32,
    pub paused: bool,
    pub depth: Option<State>,
    pub mode: Option<Mode>,
    pub next: Option<Held>,
    pub inflight: Option<u64>,
    pub served: Option<u64>,
    pub granted: Option<u32>,
    pub copy_width: Option<u32>,
}

impl Stream {
    pub fn init(spec: Spec<'_>) -> Stream {
        let prompt_len = spec.prompt.len();
        let think_open =
            spec.think_open.unwrap_or(spec.think_budget > 0 || (spec.loop_guard && spec.think_end >= 0));
        let mut think_close = spec.think_close.to_vec();
        // under a grammar a forced close ends at the think end: the grammar takes the reply from the next token
        if let Some(g) = spec.grammar {
            let after = unsafe { (*g).after };
            if let Some(end) = after {
                if let Some(at) = think_close.iter().position(|&t| t == end) {
                    think_close.truncate(at + 1);
                }
            }
        }
        let fill_at = if spec.reuse.saved.is_some() { spec.reuse.at } else { 0 };
        let drafts = spec.drafts;
        let novelty = if spec.loop_guard && spec.loop_windows > 0 {
            Some(Novelty::new(spec.loop_windows))
        } else {
            None
        };
        Stream {
            id: spec.id.to_string(),
            prompt_len,
            max_new: spec.max_new,
            eos: spec.eos.to_vec(),
            sampling: spec.sampling,
            drafts,
            proposer: if drafts { spec.proposer } else { None },
            recall: if drafts { spec.recall } else { None },
            stop_check: spec.stop_check,
            cancel_check: spec.cancel_check,
            yield_check: spec.yield_check,
            share_check: spec.share_check,
            think_budget: spec.think_budget,
            think_close,
            think_end: spec.think_end,
            think_open,
            loop_guard: spec.loop_guard,
            loop_period: None,
            novelty,
            loop_novelty: None,
            chunks: spec.chunks.to_vec(),
            history_len: spec.history_len,
            shared_prefixes: spec.shared_prefixes.to_vec(),
            logprobs: spec.logprobs,
            grammar: spec.grammar,
            problem: "",
            rows: Vec::new(),
            prompt_logprobs: spec.prompt_logprobs,
            prompt_rows: Vec::new(),
            reuse: spec.reuse,
            decode_spans: spec.decode_spans.to_vec(),
            decide: spec.decide,
            untaught: spec.untaught,
            images: spec.images.to_vec(),
            key: spec.key.to_vec(),
            lane_images: spec.lane_images.to_vec(),
            cached: 0,
            fill_at: AtomicU32::new(fill_at),
            reuse_failed: false,
            context: spec.prompt.to_vec(),
            pending: None,
            force: Vec::new(),
            cache_len: 0,
            finished: false,
            reason: Reason::None,
            rounds: 0,
            drafted: 0,
            accepted: 0,
            depths: [Depth::default(); shape::MAX_DEPTH],
            branch_rows: 0,
            branch_accepted: 0,
            graft_hit: 1.0,
            recall_hit: 1.0,
            odds: None,
            lanes: None,
            landed: [[[0u32; 2]; shape::RANKS]; shape::MAX_DEPTH],
            picks: [0u32; plan_lanes::SIZES.len() + 1],
            graft_room: None,
            held_levels: 0,
            round_over: None,
            tree_over: None,
            measured: [plan_lanes::Measured::default(); plan_lanes::SIZES.len() + 1],
            priced: None,
            min_rows: 0,
            paused: false,
            depth: None,
            mode: None,
            next: None,
            inflight: None,
            served: None,
            granted: None,
            copy_width: None,
        }
    }

    pub fn deinit(&mut self) {
        self.context.clear();
        self.rows.clear();
        self.prompt_rows.clear();
        self.force.clear();
        self.novelty = None;
        self.drop_round_state();
    }

    /// Forget the round loop's state (Python `_release_stream_state`).
    pub fn drop_round_state(&mut self) {
        if let Some(d) = self.depth.as_mut() {
            d.deinit();
        }
        self.drop_held();
        self.depth = None;
        self.mode = None;
        self.inflight = None;
        self.served = None;
        self.granted = None;
        self.copy_width = None;
    }

    pub fn drop_held(&mut self) {
        self.next = None;
        self.lanes = None;
    }

    pub fn prompt(&self) -> &[u32] {
        &self.context[0..self.prompt_len]
    }

    pub fn emitted(&self) -> &[u32] {
        &self.context[self.prompt_len..]
    }

    pub fn budget_left(&self) -> i64 {
        self.max_new as i64 - self.emitted().len() as i64
    }

    /// Whether the request was cancelled (false with no hook); a prompt pass asks before each chunk.
    pub fn is_cancelled(&self) -> bool {
        match self.cancel_check {
            Some(c) => (c.check)(c.ptr),
            None => false,
        }
    }

    /// Whether a background prompt pass should step aside now (false with no hook); asked before each chunk.
    pub fn yields(&self) -> bool {
        match self.yield_check {
            Some(c) => (c.check)(c.ptr),
            None => false,
        }
    }

    /// Whether a stepped prompt pass ends its step after its chunks (true with no hook: every step ends there);
    /// false while nothing else waits, so a pass alone runs on as a whole pass does. Asked after each chunk.
    pub fn shares(&self) -> bool {
        match self.share_check {
            Some(c) => (c.check)(c.ptr),
            None => true,
        }
    }

    fn budget_active(&self) -> bool {
        self.think_open && self.think_budget > 0 && !self.think_close.is_empty()
    }

    /// The index the thinking budget replaces with `think_close[0]`, or none if the block closed first.
    pub fn think_cut(&self, tokens: &[u32]) -> Option<usize> {
        if !self.budget_active() {
            return None;
        }
        let done = self.emitted().len();
        for (i, &t) in tokens.iter().enumerate() {
            if done + i + 1 >= self.think_budget as usize {
                return Some(i);
            }
            if t as i64 == self.think_end {
                return None;
            }
        }
        None
    }

    /// The thinking budget's cut falls within the next `rows` tokens.
    pub fn budget_within(&self, rows: usize) -> bool {
        self.budget_active() && self.emitted().len() + rows >= self.think_budget as usize
    }

    /// Python `think_cut([-1]) == 0`: the next position is the budget's cut.
    pub fn cuts_next(&self) -> bool {
        self.budget_active() && self.emitted().len() + 1 >= self.think_budget as usize
    }

    /// Begin the thinking budget's close: its first token now, the rest forced after it.
    pub fn start_close(&mut self) -> u32 {
        self.think_open = false;
        self.force.clear();
        self.force.extend_from_slice(&self.think_close[1..]);
        self.think_close[0]
    }

    /// Tokens a round may commit before the length limit or the thinking budget's cut.
    pub fn draft_room(&self) -> i64 {
        let mut room = self.budget_left();
        if self.budget_active() {
            room = room.min(self.think_budget as i64 - self.emitted().len() as i64);
        }
        room
    }

    pub fn is_eos(&self, token: u32) -> bool {
        self.eos.contains(&token)
    }

    /// One head chain of `drafted` drafts, the target keeping its first `kept`, counted at each depth it drafted (a
    /// draft deeper than the counts counts at the last).
    pub fn note_depths(&mut self, drafted: usize, kept: usize) {
        for j in 0..drafted {
            let d = &mut self.depths[j.min(self.depths.len() - 1)];
            d.drafted += 1;
            d.reached += u32::from(kept >= j);
            d.kept += u32::from(kept > j);
        }
    }

    /// Each held tree lane whose parent row the round reached: the target took it or not (its depth and rank).
    pub fn observe_lanes(&mut self, l: &shape::Shape, path: &[u32]) {
        let mut on = [false; 256];
        for &r in path {
            if (r as usize) < on.len() {
                on[r as usize] = true;
            }
        }
        for (i, ((&par, &d), &r)) in
            l.parents.iter().zip(l.depths.iter()).zip(l.ranks.iter()).enumerate()
        {
            let parent_row: usize = if par < 0 { 0 } else { 1 + par as usize };
            if !on[parent_row] {
                continue;
            }
            let took = on[1 + i];
            self.odds.as_mut().expect("observeLanes without odds").observe(
                d as usize,
                r as usize,
                took,
            );
            if (d as usize) < shape::MAX_DEPTH && (r as usize) < shape::RANKS {
                self.landed[d as usize][r as usize][0] += 1;
                self.landed[d as usize][r as usize][1] += u32::from(took);
            }
        }
    }

    /// Append tokens, and with `logprobs` their rows, until the stream finishes; how many landed.
    pub fn commit(&mut self, tokens: &[u32], rows: &[Row]) -> Result<usize, StreamError> {
        if rows.len() != if self.logprobs.is_some() { tokens.len() } else { 0 } {
            return Err(StreamError::LogprobRowsMismatch);
        }
        let mut landed: usize = 0;
        let mut ended = false; // a novelty window ended in this batch: only its first end may fire, as loop_cut reads it
        for (i, &t) in tokens.iter().enumerate() {
            if self.finished {
                break;
            }
            self.context.push(t);
            if !rows.is_empty() {
                self.rows.push(rows[i]);
            }
            landed += 1;
            if t as i64 == self.think_end {
                self.think_open = false;
            }
            if let Some(gp) = self.grammar {
                let g = unsafe { &mut *gp };
                if !g.follow(t)? {
                    self.finished = true;
                    self.reason = Reason::Error;
                    self.problem = "the reply's grammar rejected a chosen token";
                    break;
                }
                if g.finished() && !self.is_eos(t) {
                    // the grammar's stop token ends the reply (eos ignored or not)
                    self.finished = true;
                    self.reason = Reason::Stop;
                    break;
                }
            }
            let watch = self.guarding();
            let period = if watch { detect_loop(self.emitted()) } else { None };
            let dry = if watch && period.is_none() { self.dry_window(&mut ended) } else { None };
            if self.is_eos(t) || self.stopped() {
                self.finished = true;
                self.reason = Reason::Stop;
            } else if period.is_some() || dry.is_some() {
                self.loop_period = period;
                self.loop_novelty = dry;
                if self.emitted().len() >= self.max_new as usize {
                    self.finished = true;
                    self.reason = Reason::Length;
                } else if self.think_close.is_empty() {
                    self.finished = true;
                    self.reason = Reason::Stop;
                } else {
                    self.think_open = false;
                    self.force.clear();
                    self.force.extend_from_slice(&self.think_close);
                }
                break;
            } else if self.emitted().len() >= self.max_new as usize {
                self.finished = true;
                self.reason = Reason::Length;
            }
        }
        Ok(landed)
    }

    fn stopped(&self) -> bool {
        match self.stop_check {
            Some(c) => (c.check)(c.ptr, self.emitted()),
            None => false,
        }
    }

    /// The loop guard watches the open think block until one of its signals fires.
    fn guarding(&self) -> bool {
        self.loop_guard
            && self.think_open
            && self.think_end >= 0
            && self.loop_period.is_none()
            && self.loop_novelty.is_none()
    }

    /// The novelty signal after the newest token: the share of new grams of the window it ends, when that window fires
    /// and is the batch's first to end (`ended`).
    fn dry_window(&mut self, ended: &mut bool) -> Option<f64> {
        let reply = &self.context[self.prompt_len..];
        let n = self.novelty.as_mut()?;
        let new = n.observe(reply)?;
        let fire = !*ended && n.fires();
        *ended = true;
        if fire {
            Some(new)
        } else {
            None
        }
    }

    pub fn pop_force(&mut self) -> Option<u32> {
        if self.force.is_empty() {
            None
        } else {
            Some(self.force.remove(0))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::novelty::reference;

    #[test]
    fn commit_stops_at_eos_and_length() {
        let mut s = Stream::init(Spec {
            id: "a",
            prompt: &[1, 2],
            max_new: 3,
            eos: &[9],
            ..Default::default()
        });
        assert_eq!(s.commit(&[5, 9, 7], &[]).unwrap(), 2);
        assert_eq!(s.emitted(), &[5, 9]);
        assert!(s.finished && s.reason == Reason::Stop);
        s.deinit();
    }

    #[test]
    fn a_head_chain_counts_at_each_depth_it_drafted() {
        let mut s = Stream::init(Spec {
            id: "a",
            prompt: &[1, 2],
            max_new: 3,
            eos: &[9],
            ..Default::default()
        });
        s.note_depths(3, 1); // the second draft missed: the third was drafted, never reached
        s.note_depths(2, 2); // both kept
        s.note_depths(4, 0); // the first missed
        let want = [
            Depth { drafted: 3, reached: 3, kept: 2 },
            Depth { drafted: 3, reached: 2, kept: 1 },
            Depth { drafted: 2, reached: 0, kept: 0 },
            Depth { drafted: 1, reached: 0, kept: 0 },
        ];
        assert_eq!(&s.depths[0..4], &want);
        assert_eq!(s.depths[4], Depth::default());
        // a chain deeper than the counts adds its deeper drafts at the last depth
        s.note_depths(shape::MAX_DEPTH + 2, shape::MAX_DEPTH + 2);
        assert_eq!(
            s.depths[shape::MAX_DEPTH - 1],
            Depth { drafted: 3, reached: 3, kept: 3 }
        );
        s.deinit();
    }

    #[test]
    fn a_logprob_stream_lands_a_row_with_each_token_it_lands_and_refuses_tokens_without_rows() {
        let mut s = Stream::init(Spec {
            id: "a",
            prompt: &[1, 2],
            max_new: 3,
            eos: &[9],
            logprobs: Some(0),
            ..Default::default()
        });
        assert_eq!(
            s.commit(&[5], &[]),
            Err(StreamError::LogprobRowsMismatch)
        );
        let rows = [
            Row { token: 5, logprob: -0.5, ..Default::default() },
            Row { token: 9, logprob: -1.0, ..Default::default() },
            Row { token: 7, logprob: -2.0, ..Default::default() },
        ];
        assert_eq!(s.commit(&[5, 9, 7], &rows).unwrap(), 2);
        assert_eq!(s.rows.len(), 2);
        assert_eq!(s.rows[1].token, 9);
        s.deinit();
    }

    #[test]
    fn loop_guard_stops_at_the_cap_even_when_no_cycle_fires() {
        let tokens: [u32; 20] = std::array::from_fn(|i| 100 + i as u32);
        let mut guarded = Stream::init(Spec {
            id: "guarded",
            prompt: &[1],
            max_new: 10,
            think_close: &[90, 91, 92],
            think_end: 91,
            loop_guard: true,
            ..Default::default()
        });
        assert_eq!(guarded.commit(&tokens, &[]).unwrap(), 10);
        assert!(guarded.finished && guarded.reason == Reason::Length);
        guarded.deinit();
    }

    #[test]
    fn loop_guard_fires_closes_thinking_and_latches_once() {
        let mut tokens: Vec<u32> = Vec::new();
        for i in 0..LOOP_WARM_IN {
            tokens.push(1000 + i as u32);
        }
        for _ in 0..257 {
            tokens.push(7);
        }
        let mut s = Stream::init(Spec {
            id: "loop",
            prompt: &[1],
            max_new: 400,
            think_close: &[90, 91, 92],
            think_end: 91,
            loop_guard: true,
            ..Default::default()
        });
        assert_eq!(s.commit(&tokens, &[]).unwrap(), 321);
        assert_eq!(s.loop_period, Some(1));
        assert!(!s.finished && !s.think_open && s.force.len() == 3);
        while let Some(token) = s.pop_force() {
            let _ = s.commit(&[token], &[]).unwrap();
        }
        assert!(!s.finished && s.force.is_empty());
        let _ = s.commit(&[8], &[]).unwrap();
        assert!(!s.finished && s.loop_period == Some(1));
        s.deinit();
    }

    /// Commit `tokens` `batch` at a time as the lane core's rounds do, cut where loop_cut cuts, until the guard fires
    /// or the stream finishes; how many landed. With rounds of 7 or 50 a window ends inside a round: only loop_cut
    /// ends it there.
    fn rounds(s: &mut Stream, tokens: &[u32], batch: usize) -> usize {
        let mut at: usize = 0;
        while at < tokens.len() && !s.finished && s.force.is_empty() {
            let mut next = &tokens[at..tokens.len().min(at + batch)];
            if let Some(cut) = loop_cut(s, next) {
                next = &next[0..cut + 1];
            }
            let landed = s.commit(next, &[]).unwrap();
            at += landed;
            if landed < next.len() {
                assert!(s.finished); // a guard that fires mid-batch fires where loop_cut cut
                break;
            }
        }
        at
    }

    #[derive(Debug, PartialEq)]
    struct Fire {
        at: usize,
        share: f64,
    }

    /// Where the novelty signal fires on `tokens` (the reply index of its last token) and the window's share of new
    /// grams.
    fn novel_fire(tokens: &[u32], windows: u32, batch: usize) -> Option<Fire> {
        let mut s = Stream::init(Spec {
            id: "novel",
            prompt: &[1],
            max_new: 1 << 20,
            think_close: &[90, 91, 92],
            think_end: 91,
            loop_guard: true,
            loop_windows: windows,
            ..Default::default()
        });
        let landed = rounds(&mut s, tokens, batch);
        assert!(s.loop_period.is_none() && !s.finished);
        let share = match s.loop_novelty {
            Some(share) => share,
            None => {
                assert_eq!(tokens.len(), landed);
                return None;
            }
        };
        assert!(!s.think_open && s.force == [90, 91, 92]);
        Some(Fire { at: landed - 1, share })
    }

    #[test]
    fn the_novelty_signal_fires_where_the_python_guard_does_a_token_or_a_round_at_a_time() {
        let mut a: Vec<u32> = Vec::new();
        reference::fresh(&mut a, 0, 2500);
        reference::loop13(&mut a, 20000);
        let mut b: Vec<u32> = Vec::new();
        reference::fresh(&mut b, 0, 2048);
        reference::loop13(&mut b, 5 * 1024);
        reference::fresh(&mut b, 10000, 20 * 1024);
        let mut c: Vec<u32> = Vec::new(); // the think block closes before the loop's fifth window ends
        reference::fresh(&mut c, 0, 2500);
        reference::loop13(&mut c, 3000);
        c.push(91);
        reference::loop13(&mut c, 20000);
        let mut d: Vec<u32> = Vec::new();
        reference::lcg(&mut d, 60 * 1024);
        let cases: [(&[u32], u32, Option<Fire>); 9] = [
            (a.as_slice(), 3, Some(Fire { at: 6143, share: 0.0 })),
            (a.as_slice(), 10, Some(Fire { at: 13311, share: 0.0 })),
            (b.as_slice(), 3, Some(Fire { at: 6143, share: 0.0 })),
            (b.as_slice(), 10, None),
            (c.as_slice(), 3, None),
            (c.as_slice(), 10, None),
            (d.as_slice(), 3, Some(Fire { at: 30719, share: 5.0 / 1024.0 })),
            (d.as_slice(), 10, Some(Fire { at: 37887, share: 2.0 / 1024.0 })),
            (a.as_slice(), 0, None), // the exact-cycle check alone: a loop of 13 is no cycle
        ];
        for (tokens, windows, want) in cases {
            for batch in [1usize, 7, 50] {
                assert_eq!(novel_fire(tokens, windows, batch), want);
            }
        }
    }

    #[test]
    fn the_novelty_signal_closes_thinking_reports_the_windows_share_and_latches_once() {
        let mut tokens: Vec<u32> = Vec::new();
        reference::fresh(&mut tokens, 0, 1024);
        reference::loop13(&mut tokens, 4 * 1024);
        fn spec() -> Spec<'static> {
            Spec {
                id: "templated",
                prompt: &[1],
                max_new: 8000,
                think_close: &[90, 91, 92],
                think_end: 91,
                loop_guard: true,
                loop_windows: 1,
                ..Default::default()
            }
        }
        let mut s = Stream::init(spec());
        assert_eq!(rounds(&mut s, &tokens, 50), 3 * 1024);
        assert!(s.loop_period.is_none() && s.loop_novelty == Some(0.0));
        assert!(!s.finished && !s.think_open && s.force.len() == 3);
        while let Some(token) = s.pop_force() {
            let _ = s.commit(&[token], &[]).unwrap();
        }
        assert_eq!(
            rounds(&mut s, &tokens[3 * 1024..], 50),
            tokens.len() - 3 * 1024
        );
        assert!(!s.finished && s.loop_novelty == Some(0.0) && s.force.is_empty());

        // one batch: only its first window end may fire, as loop_cut reads it, and that window is fresh
        let mut whole = Stream::init(spec());
        assert_eq!(loop_cut(&whole, &tokens), None);
        assert_eq!(whole.commit(&tokens, &[]).unwrap(), tokens.len());
        assert!(whole.loop_novelty.is_none() && whole.think_open);
        whole.deinit();
        s.deinit();
    }

    fn flag_check(ptr: *mut c_void) -> bool {
        unsafe { *(ptr as *const bool) }
    }

    #[test]
    fn shares_a_stepped_pass_ends_its_step_with_no_hook_runs_on_while_its_hook_says_nothing_waits() {
        let mut waits = false;
        let mut s = Stream::init(Spec::default());
        s.share_check = None;
        assert!(s.shares());
        s.share_check = Some(CancelCheck {
            ptr: &mut waits as *mut bool as *mut c_void,
            check: flag_check,
        });
        assert!(!s.shares());
        waits = true;
        assert!(waits);
        assert!(s.shares());
        s.deinit();
    }
}
