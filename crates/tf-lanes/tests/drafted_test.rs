//! Integration tests ported from `ref/lanes/drafted_test.zig`.
//! An external drafter in front of the fake target: drafted rounds equal one-token rounds, the contract holds.

use std::collections::HashMap;
use std::ffi::c_void;
use std::fmt;

use tf_lanes::backend::{
    Backend, BackendError, BackendResult, DraftRequest, Dtype, Features, Feed, Fence, Space, Verified,
    Window,
};
use tf_lanes::config::{Config, Cost, Model};
use tf_lanes::drafted::Drafted;
use tf_lanes::drafter::{Absorb, Drafter, Facts, Hold};
use tf_lanes::engine::Engine;
use tf_lanes::fake::{self, Fake, FixedClock, VOCAB};
use tf_lanes::proposer::{Params, SuffixLookup};
use tf_lanes::sampling::Sampling;
use tf_lanes::stream::{CancelCheck, Reuse, Spec, Stream};

static P1: [u32; 11] = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5];
static P2: [u32; 13] = [2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9];
static LONG: [u32; 20] = [
    3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4,
];
static EOS: [u32; 1] = [96];
static TAPS: [u32; 3] = [44, 47, 49];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FailMode {
    None,
    Open,
    Absorb,
}

#[derive(Default)]
struct Lane {
    history: Vec<u32>, // the stream's cache: prompt and fed tokens
    held: Vec<u32>,    // drafts for the next round
}

/// Rebuilds a stream's history from the target's features and drafts its next tokens, now and then wrong.
struct FakeDrafter {
    lanes: HashMap<*const Stream, Lane>,
    fail: FailMode,
    facts_: Facts<'static>,
    opens: u32,
    absorbs: u32,
    holds: u32,
    helds: u32,
    releases: u32,
    widest_hold: usize,
    rows: u64,
    first_start: Option<u64>, // the last opened stream's first absorbed row
}

impl FakeDrafter {
    const UNSEEN: u32 = VOCAB + 1; // a row the drafter has no state for (restored by prompt reuse)

    fn new(facts: Facts<'static>) -> FakeDrafter {
        FakeDrafter {
            lanes: HashMap::new(),
            fail: FailMode::None,
            facts_: facts,
            opens: 0,
            absorbs: 0,
            holds: 0,
            helds: 0,
            releases: 0,
            widest_hold: 0,
            rows: 0,
            first_start: None,
        }
    }

    fn key(s: &Stream) -> *const Stream {
        s as *const Stream
    }
}

impl Default for FakeDrafter {
    fn default() -> Self {
        FakeDrafter::new(Facts { depth: 6, step_ms: 0.5, ..Default::default() })
    }
}

impl Drafter for FakeDrafter {
    fn taps(&self) -> &[u32] {
        &TAPS
    }

    fn facts(&self) -> Facts<'_> {
        self.facts_
    }

    fn open(&mut self, s: &mut Stream) -> BackendResult<()> {
        self.opens += 1;
        if self.fail == FailMode::Open {
            return Err("injected".into());
        }
        if self.lanes.contains_key(&Self::key(s)) {
            return Err("opened twice".into());
        }
        self.lanes.insert(Self::key(s), Lane::default());
        self.first_start = None;
        Ok(())
    }

    fn absorb(&mut self, items: &[Absorb<'_>]) -> BackendResult<()> {
        self.absorbs += 1;
        if self.fail == FailMode::Absorb {
            return Err("injected".into());
        }
        for it in items {
            let key = Self::key(it.stream);
            let l = self.lanes.get_mut(&key).ok_or("unknown stream")?;
            let f = it.features;
            if f.space != Space::Host
                || f.dtype != Dtype::U32
                || f.row_bytes != 4
                || it.follow.len() != f.rows as usize
                || f.ready != Fence::None
            {
                return Err("shape".into());
            }
            let rows: &[u32] = unsafe {
                std::slice::from_raw_parts((f.buffer + f.offset) as *const u32, f.rows as usize)
            };
            if self.first_start.is_none() {
                self.first_start = Some(it.start);
            }
            while l.history.len() < it.start as usize {
                l.history.push(Self::UNSEEN);
            }
            l.history.truncate(it.start as usize);
            l.history.extend_from_slice(rows);
            for (a, b) in it.follow[..it.follow.len() - 1].iter().zip(rows[1..].iter()) {
                if a != b {
                    return Err("follow mismatch".into());
                }
            }
            self.rows += f.rows as u64;
        }
        Ok(())
    }

    fn hold(&mut self, items: &[Hold<'_>]) -> BackendResult<()> {
        self.holds += 1;
        self.widest_hold = self.widest_hold.max(items.len());
        for it in items {
            let key = Self::key(it.stream);
            let l = self.lanes.get_mut(&key).ok_or("unknown stream")?;
            // the row before `pending` must be one it absorbed (hold's contract): no drafting from nothing
            if l.history.len() + 1 != it.position as usize {
                return Err("position mismatch".into());
            }
            if *l.history.last().unwrap() == Self::UNSEEN {
                return Err("no row to draft from".into());
            }
            let mut guess = l.history.clone();
            guess.push(it.pending);
            l.held.clear();
            for j in 0..it.depth {
                let at = it.position + j as u64;
                let mut t = fake::next(&guess, it.stream.sampling, at);
                if (at.wrapping_mul(2654435761).wrapping_add(j as u64)) % 5 == 0 {
                    t = (t + 1) % VOCAB;
                }
                l.held.push(t);
                guess.push(t);
            }
        }
        Ok(())
    }

    fn held(&mut self, streams: &[&Stream], out: &mut [&mut [u32]]) -> BackendResult<()> {
        self.helds += 1;
        for (s, o) in streams.iter().zip(out.iter_mut()) {
            let l = self.lanes.get(&Self::key(s)).ok_or("unknown stream")?;
            if l.held.len() < o.len() {
                return Err("too few drafts".into());
            }
            o.copy_from_slice(&l.held[..o.len()]);
        }
        Ok(())
    }

    fn release(&mut self, s: &mut Stream) {
        self.releases += 1;
        self.lanes.remove(&Self::key(s));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StrictError {
    TapsNotPrepared,
    RowsNotHeld,
    HeldReachedTarget,
    PreparedAfterForward,
    TargetDraftCalled,
    UnknownStream,
}

impl fmt::Display for StrictError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str(match self {
            StrictError::TapsNotPrepared => "taps not prepared",
            StrictError::RowsNotHeld => "rows not held",
            StrictError::HeldReachedTarget => "held reached target",
            StrictError::PreparedAfterForward => "prepared after forward",
            StrictError::TargetDraftCalled => "target draft called",
            StrictError::UnknownStream => "unknown stream",
        })
    }
}

impl std::error::Error for StrictError {}

#[derive(Default)]
struct Snap {
    start: u64,
    rows: Vec<u32>,
    valid: usize,
}

/// The fake target holding features as `Features` promises (a keep overwrites what it drops), refusing anything else.
struct Strict {
    inner: *mut Fake,
    snaps: HashMap<*const Stream, Snap>,
    refused: u32,
    taps: [u32; 8],
    tap_count: usize, // the layers it keeps, told before any forward
    features_enabled: bool,
}

impl Strict {
    const POISON: u32 = 0xdead;

    fn new(inner: *mut Fake) -> Strict {
        Strict {
            inner,
            snaps: HashMap::new(),
            refused: 0,
            taps: [0; 8],
            tap_count: 0,
            features_enabled: true,
        }
    }

    fn inner_mut(&mut self) -> &mut Fake {
        unsafe { &mut *self.inner }
    }

    fn snap(&mut self, s: &Stream) -> &mut Snap {
        self.snaps.entry(s as *const Stream).or_default()
    }
}

impl Backend for Strict {
    fn prefill(&mut self, s: &mut Stream) -> BackendResult<()> {
        self.inner_mut().prefill(s)?;
        let sn = self.snap(s);
        sn.start = s.cached as u64;
        sn.rows = s.prompt()[s.cached as usize..].to_vec();
        sn.valid = sn.rows.len();
        Ok(())
    }

    fn first(&mut self, s: &mut Stream, position: u64) -> BackendResult<u64> {
        self.inner_mut().first(s, position)
    }

    fn first_masked(&mut self, s: &mut Stream, position: u64, mask: &[u32]) -> BackendResult<u64> {
        self.inner_mut().first_masked(s, position, mask)
    }

    fn queue(&mut self, s: &mut Stream, feed: Feed, position: u64) -> BackendResult<u64> {
        self.snap(s).valid = 0;
        self.inner_mut().queue(s, feed, position)
    }

    fn read(&mut self, handle: u64) -> BackendResult<u32> {
        self.inner_mut().read(handle)
    }

    fn verify(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> BackendResult<()> {
        self.inner_mut().verify(windows, out)?;
        for w in windows {
            if w.held != 0 {
                return Err(StrictError::HeldReachedTarget.into()); // Drafted hands host tokens
            }
            let sn = self.snap(w.stream);
            sn.start = w.positions[0] - 1;
            sn.rows.clear();
            sn.rows.push(w.pending);
            sn.rows.extend_from_slice(w.tokens);
            sn.valid = sn.rows.len();
        }
        Ok(())
    }

    fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> BackendResult<()> {
        self.inner_mut().keep(windows, paths)?;
        for (w, path) in windows.iter().zip(paths.iter()) {
            let sn = self.snap(w.stream);
            sn.valid = sn.valid.min(path.len());
            for x in &mut sn.rows[sn.valid..] {
                *x = Self::POISON;
            }
        }
        Ok(())
    }

    fn draft(&mut self, _requests: &[DraftRequest<'_>]) -> BackendResult<()> {
        Err(StrictError::TargetDraftCalled.into())
    }

    fn prepare_features(&mut self, taps: &[u32]) -> BackendResult<()> {
        if !self.snaps.is_empty() {
            return Err(StrictError::PreparedAfterForward.into());
        }
        self.taps[..taps.len()].copy_from_slice(taps);
        self.tap_count = taps.len();
        Ok(())
    }

    fn has_features(&self) -> bool {
        self.features_enabled
    }

    fn features(
        &mut self,
        s: &Stream,
        taps: &[u32],
        start: u64,
        count: u32,
    ) -> BackendResult<Features> {
        if !self.features_enabled {
            return Err(BackendError::NoFeatures.into());
        }
        if taps != &self.taps[..self.tap_count] {
            return Err(StrictError::TapsNotPrepared.into());
        }
        let key = s as *const Stream;
        let Some(sn) = self.snaps.get(&key) else {
            return Err(StrictError::UnknownStream.into());
        };
        let sn_start = sn.start;
        let sn_valid = sn.valid as u64;
        let ptr = sn.rows.as_ptr();
        if start < sn_start || start + count as u64 > sn_start + sn_valid {
            self.refused += 1;
            return Err(StrictError::RowsNotHeld.into());
        }
        Ok(Features {
            buffer: ptr as u64,
            offset: (start - sn_start) * 4,
            rows: count,
            row_bytes: 4,
            space: Space::Host,
            device: 0,
            dtype: Dtype::U32,
            ready: Fence::None,
        })
    }

    fn release(&mut self, s: &mut Stream) {
        self.inner_mut().release(s);
        self.snaps.remove(&(s as *const Stream));
    }
}

/// A boxed `Drafted` wrapper, so the engine can own a `'static` backend.
struct EngineBackend {
    drafted: Drafted<'static>,
}

impl Backend for EngineBackend {
    fn prefill(&mut self, s: &mut Stream) -> BackendResult<()> {
        self.drafted.prefill(s)
    }

    fn first(&mut self, s: &mut Stream, position: u64) -> BackendResult<u64> {
        self.drafted.first(s, position)
    }

    fn first_masked(&mut self, s: &mut Stream, position: u64, mask: &[u32]) -> BackendResult<u64> {
        self.drafted.first_masked(s, position, mask)
    }

    fn queue(&mut self, s: &mut Stream, feed: Feed, position: u64) -> BackendResult<u64> {
        self.drafted.queue(s, feed, position)
    }

    fn read(&mut self, handle: u64) -> BackendResult<u32> {
        self.drafted.read(handle)
    }

    fn verify(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> BackendResult<()> {
        self.drafted.verify(windows, out)
    }

    fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> BackendResult<()> {
        self.drafted.keep(windows, paths)
    }

    fn draft(&mut self, requests: &[DraftRequest<'_>]) -> BackendResult<()> {
        self.drafted.draft(requests)
    }

    fn release(&mut self, s: &mut Stream) {
        self.drafted.release(s)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Plain,
    Wrapped,
}

#[derive(Clone, Copy)]
struct DraftCase {
    prompt: &'static [u32],
    max_new: u32,
    sampling: Option<Sampling>,
    drafts: bool,
    restored: u32,
}

impl Default for DraftCase {
    fn default() -> Self {
        DraftCase { prompt: &[], max_new: 40, sampling: None, drafts: true, restored: 0 }
    }
}

#[derive(Clone, Copy, Default)]
struct HeadStats {
    opens: u32,
    absorbs: u32,
    holds: u32,
    helds: u32,
    releases: u32,
    widest_hold: usize,
    rows: u64,
    first_start: Option<u64>,
}

struct Out {
    tokens: Vec<Vec<u32>>,
    drafted: u64,
    accepted: u64,
    cached: u32,
    head: HeadStats,
    rounds: u64,
}

fn base() -> Model {
    let mut costs = Vec::with_capacity(16);
    for w in 1..=16u32 {
        costs.push(Cost { width: w, ms: 5.0 + 0.8 * w as f64 });
    }
    Model {
        exact_width: 16,
        gpu_tokens: true,
        window_costs: costs,
        hidden_rows: true,
        batch_rows: 32,
        max_streams: 8,
        ..Default::default()
    }
}

fn head_stats(h: &FakeDrafter) -> HeadStats {
    HeadStats {
        opens: h.opens,
        absorbs: h.absorbs,
        holds: h.holds,
        helds: h.helds,
        releases: h.releases,
        widest_hold: h.widest_hold,
        rows: h.rows,
        first_start: h.first_start,
    }
}

fn build_streams(
    cases: &[DraftCase],
    saved_for: &[Option<*mut c_void>],
) -> Vec<Stream> {
    let mut streams = Vec::with_capacity(cases.len());
    for (c, saved) in cases.iter().zip(saved_for.iter()) {
        let proposer = SuffixLookup::init(Params { min_match: 4, ..Default::default() }).unwrap();
        let reuse = if c.restored > 0 {
            Reuse { saved: *saved, at: c.restored, ..Default::default() }
        } else {
            Reuse::default()
        };
        streams.push(Stream::init(Spec {
            id: "s",
            prompt: c.prompt,
            max_new: c.max_new,
            eos: &EOS,
            sampling: c.sampling,
            drafts: c.drafts,
            proposer: Some(Box::new(proposer)),
            reuse,
            ..Spec::default()
        }));
    }
    streams
}

fn save_restored(fake: &mut Fake, cases: &[DraftCase]) -> (Vec<Option<*mut c_void>>, Vec<*mut c_void>) {
    let mut saved_for = Vec::with_capacity(cases.len());
    let mut saved_list = Vec::new();
    for c in cases {
        if c.restored > 0 {
            let mut early = Stream::init(Spec {
                id: "early",
                prompt: &c.prompt[..c.restored as usize],
                max_new: 1,
                eos: &EOS,
                ..Spec::default()
            });
            fake.prefill(&mut early).unwrap();
            let saved = fake.save(&early, c.restored).unwrap();
            fake.release(&mut early);
            saved_for.push(Some(saved));
            saved_list.push(saved);
        } else {
            saved_for.push(None);
        }
    }
    (saved_for, saved_list)
}

fn run(cases: &[DraftCase], mode: Mode, batched: bool) -> Out {
    match mode {
        Mode::Plain => run_plain(cases),
        Mode::Wrapped => run_wrapped(cases, batched),
    }
}

fn run_plain(cases: &[DraftCase]) -> Out {
    let mut fake = Box::new(Fake::new());
    let fake_ptr: *const Fake = &*fake;
    let (saved_for, saved_list) = save_restored(&mut fake, cases);
    let cfg = Config::init(base(), 16, 15).unwrap();
    let mut streams = build_streams(cases, &saved_for);
    let mut engine = Engine::init(&cfg, fake, Box::new(FixedClock::default()));
    for s in &mut streams {
        engine.add_stream(s).unwrap();
    }
    while engine.active_count() > 0 {
        engine.step().unwrap();
    }
    let rounds = unsafe { (*fake_ptr).rounds };
    let out = Out {
        tokens: streams.iter().map(|s| s.emitted().to_vec()).collect(),
        drafted: streams.iter().map(|s| s.drafted).sum(),
        accepted: streams.iter().map(|s| s.accepted).sum(),
        cached: streams[0].cached,
        head: HeadStats::default(),
        rounds,
    };
    drop(engine);
    for saved in saved_list {
        Fake::drop_saved(saved);
    }
    out
}

fn run_wrapped(cases: &[DraftCase], batched: bool) -> Out {
    let mut fake = Box::new(Fake::new());
    let fake_ptr: *mut Fake = &mut *fake;
    let (saved_for, saved_list) = save_restored(&mut fake, cases);
    let mut strict = Box::new(Strict::new(fake_ptr));
    let mut head = Box::new(FakeDrafter::new(Facts {
        depth: 6,
        step_ms: 0.5,
        batched,
        ..Default::default()
    }));
    // SAFETY: `strict` and `head` are declared before `engine` and drop after it, so the `'static`
    // borrows held by `Drafted` stay valid for its whole lifetime; neither is moved (they are boxed).
    let strict_ref: &'static mut dyn Backend = unsafe { &mut *(&mut *strict as *mut Strict) };
    let head_ref: &'static mut dyn Drafter = unsafe { &mut *(&mut *head as *mut FakeDrafter) };
    let wrapped = Drafted::init(strict_ref, head_ref).unwrap();
    let cfg = Config::init(wrapped.facts(base()), 16, 15).unwrap();
    let mut streams = build_streams(cases, &saved_for);
    let mut engine = Engine::init(
        &cfg,
        Box::new(EngineBackend { drafted: wrapped }),
        Box::new(FixedClock::default()),
    );
    for s in &mut streams {
        engine.add_stream(s).unwrap();
    }
    while engine.active_count() > 0 {
        engine.step().unwrap();
    }
    let tokens: Vec<Vec<u32>> = streams.iter().map(|s| s.emitted().to_vec()).collect();
    let drafted: u64 = streams.iter().map(|s| s.drafted).sum();
    let accepted: u64 = streams.iter().map(|s| s.accepted).sum();
    let cached = streams[0].cached;
    drop(engine);
    // No borrows of `head`/`fake` remain once the engine (and `Drafted`) is dropped.
    let out = Out {
        tokens,
        drafted,
        accepted,
        cached,
        head: head_stats(&head),
        rounds: fake.rounds,
    };
    for saved in saved_list {
        Fake::drop_saved(saved);
    }
    out
}

#[test]
fn an_external_drafters_rounds_commit_the_one_token_decode_greedy_and_sampled_and_its_drafts_land() {
    let sampled = Sampling { seed: 5, temperature: 0.7, top_k: 0, top_p: 0.95, min_p: 0.0 };
    for s in [None, Some(sampled)] {
        let drafted = run(&[DraftCase { prompt: &P1, sampling: s, ..Default::default() }], Mode::Wrapped, false);
        let plain = run(
            &[DraftCase { prompt: &P1, sampling: s, drafts: false, ..Default::default() }],
            Mode::Plain,
            false,
        );
        assert_eq!(plain.tokens[0], drafted.tokens[0]);
        // four in five of its drafts are the target's, so far more than chance (1 in 97) land
        assert!(drafted.drafted > 0 && drafted.accepted * 3 > drafted.drafted);
        assert!(
            drafted.head.rows
                >= (P1.len() as u64 - 1) + drafted.tokens[0].len() as u64 - 1
        );
    }
}

#[test]
fn drafts_off_on_the_wrapped_backend_never_reach_the_drafter() {
    let sampled = Sampling { seed: 5, temperature: 0.7, top_k: 0, top_p: 0.95, min_p: 0.0 };
    for s in [None, Some(sampled)] {
        let off = run(
            &[DraftCase { prompt: &P1, sampling: s, drafts: false, ..Default::default() }],
            Mode::Wrapped,
            false,
        );
        let plain = run(
            &[DraftCase { prompt: &P1, sampling: s, drafts: false, ..Default::default() }],
            Mode::Plain,
            false,
        );
        assert_eq!(plain.tokens[0], off.tokens[0]);
        let h = off.head;
        assert_eq!(h.opens + h.absorbs + h.holds + h.helds + h.releases, 0);
    }
}

#[test]
fn shared_rounds_commit_what_each_stream_commits_alone_and_reach_the_drafter_as_one_batch() {
    let sampled = Sampling { seed: 5, temperature: 0.7, top_k: 0, top_p: 0.95, min_p: 0.0 };
    let together = run(
        &[
            DraftCase { prompt: &P1, ..Default::default() },
            DraftCase { prompt: &P2, sampling: Some(sampled), max_new: 30, ..Default::default() },
        ],
        Mode::Wrapped,
        true,
    );
    let one = run(
        &[DraftCase { prompt: &P1, drafts: false, ..Default::default() }],
        Mode::Plain,
        false,
    );
    let two = run(
        &[DraftCase { prompt: &P2, sampling: Some(sampled), max_new: 30, drafts: false, ..Default::default() }],
        Mode::Plain,
        false,
    );
    assert_eq!(one.tokens[0], together.tokens[0]);
    assert_eq!(two.tokens[0], together.tokens[1]);
    assert!(together.head.widest_hold >= 2); // both streams' drafts in one hold
    assert!(together.head.helds as u64 <= together.rounds); // at most one readback a verify
}

#[test]
fn a_restored_prompt_part_or_whole_the_drafter_starts_past_it_and_the_output_is_the_one_token_decode() {
    let sampled = Sampling { seed: 5, temperature: 0.7, top_k: 0, top_p: 0.95, min_p: 0.0 };
    for at in [12u32, LONG.len() as u32] {
        for s in [None, Some(sampled)] {
            let drafted = run(
                &[DraftCase { prompt: &LONG, sampling: s, restored: at, ..Default::default() }],
                Mode::Wrapped,
                false,
            );
            let plain = run(
                &[DraftCase { prompt: &LONG, sampling: s, drafts: false, ..Default::default() }],
                Mode::Plain,
                false,
            );
            assert_eq!(at, drafted.cached);
            assert_eq!(plain.tokens[0], drafted.tokens[0]);
            assert!(drafted.head.first_start.unwrap() >= at as u64);
        }
    }
}

#[test]
fn the_depth_rule_reads_the_drafters_facts_not_the_targets() {
    static PRIOR: [f64; 3] = [0.7, 0.5, 0.3];
    let mut fake = Fake::new();
    let mut head = FakeDrafter::new(Facts {
        depth: 3,
        step_ms: 1.25,
        prior: &PRIOR,
        plain_guard: true,
        batched: true,
        stream_bytes: 0,
    });
    let mut t = base();
    t.mtp_step_ms = 0.1;
    t.plain_guard = false;
    t.draft_streams = false;
    {
        let wrapped = Drafted {
            target: &mut fake,
            drafter: &mut head,
            lanes: HashMap::new(),
            windows: Vec::new(),
            tokens: Vec::new(),
            firsts: Vec::new(),
        };
        let m = wrapped.facts(t);
        assert_eq!(m.mtp_step_ms, 1.25);
        assert!(m.plain_guard && m.draft_streams && m.mtp && !m.speculate_early);
        assert_eq!(m.draft_prior, PRIOR.to_vec());
        assert_eq!(m.drafts, 3);
    }
    head.facts_.stream_bytes = 4096;
    let wrapped = Drafted {
        target: &mut fake,
        drafter: &mut head,
        lanes: HashMap::new(),
        windows: Vec::new(),
        tokens: Vec::new(),
        firsts: Vec::new(),
    };
    assert_eq!(wrapped.stream_bytes(1000), 1000 + 4096); // admission counts both
}

fn always(_: *mut c_void) -> bool {
    true
}

#[test]
fn every_failure_around_the_prompt_pass_cleans_up_once() {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Fail {
        Open,
        Absorb,
        Features,
        Cancel,
    }
    for which in [Fail::Open, Fail::Absorb, Fail::Features, Fail::Cancel] {
        let mut fake = Box::new(Fake::new());
        let fake_ptr: *mut Fake = &mut *fake;
        let mut strict = Box::new(Strict::new(fake_ptr));
        if which == Fail::Features {
            strict.features_enabled = false;
        }
        let mut head = Box::new(FakeDrafter::default());
        if which == Fail::Open {
            head.fail = FailMode::Open;
        }
        if which == Fail::Absorb {
            head.fail = FailMode::Absorb;
        }
        // SAFETY: `strict` and `head` are declared before `engine` and drop after it; boxed, never moved.
        let strict_ref: &'static mut dyn Backend = unsafe { &mut *(&mut *strict as *mut Strict) };
        let head_ref: &'static mut dyn Drafter = unsafe { &mut *(&mut *head as *mut FakeDrafter) };
        let wrapped = Drafted::init(strict_ref, head_ref).unwrap();
        let cfg = Config::init(wrapped.facts(base()), 16, 15).unwrap();
        let backend = Box::new(EngineBackend { drafted: wrapped });
        let backend_ptr: *const EngineBackend = &*backend;
        let mut engine = Engine::init(&cfg, backend, Box::new(FixedClock::default()));
        let mut dummy: u8 = 0;
        let cancel = if which == Fail::Cancel {
            Some(CancelCheck { ptr: &mut dummy as *mut u8 as *mut c_void, check: always })
        } else {
            None
        };
        let mut s = Stream::init(Spec {
            id: "s",
            prompt: &P1,
            max_new: 8,
            eos: &EOS,
            cancel_check: cancel,
            ..Spec::default()
        });
        let got = engine.add_stream(&mut s);
        assert!(got.is_err());
        // API gap: Fake.lanes is private in the Rust port, so the Zig check `target.lanes.count() == 0`
        // cannot be observed from an integration test.
        assert_eq!(unsafe { (*backend_ptr).drafted.lanes.len() }, 0);
        drop(engine);
        assert_eq!(head.lanes.len(), 0);
        // the drafter is released only if it opened the stream, and then once
        let want = if which == Fail::Absorb || which == Fail::Features { 1 } else { 0 };
        assert_eq!(head.releases, want);
    }
}

#[test]
fn the_strict_target_holds_only_what_features_promises_a_keep_drops_the_rejected_rows() {
    let mut target = Fake::new();
    let mut strict = Strict::new(&mut target as *mut Fake);
    strict.prepare_features(&[49]).unwrap();
    let mut s = Stream::init(Spec {
        id: "s",
        prompt: &P1,
        max_new: 8,
        eos: &EOS,
        ..Spec::default()
    });
    strict.prefill(&mut s).unwrap();
    strict.features(&s, &[49], 0, P1.len() as u32).unwrap();
    let err = strict.features(&s, &[44, 49], 0, 1).unwrap_err();
    assert_eq!(err.downcast_ref::<StrictError>(), Some(&StrictError::TapsNotPrepared));
    let h = strict.first(&mut s, P1.len() as u64).unwrap();
    let t = strict.read(h).unwrap();
    let drafts = [1u32, 2, 3];
    let positions = [
        P1.len() as u64 + 1,
        P1.len() as u64 + 2,
        P1.len() as u64 + 3,
        P1.len() as u64 + 4,
    ];
    let w = [Window {
        stream: &s,
        pending: t,
        held: 0,
        tokens: &drafts,
        parents: None,
        positions: &positions,
        early: false,
        masks: &[],
    }];
    let mut drawn = [0u32; 4];
    let mut echo = [0u32; 3];
    {
        let mut out = [Verified::new(&mut drawn, &mut echo)];
        strict.verify(&w, &mut out).unwrap();
    }
    let err = strict.features(&s, &[49], 0, 1).unwrap_err();
    assert_eq!(err.downcast_ref::<StrictError>(), Some(&StrictError::RowsNotHeld));
    strict.features(&s, &[49], P1.len() as u64, 4).unwrap(); // the verify's rows, all held until a keep
    let path: &[u32] = &[0, 1];
    strict.keep(&w, &[path]).unwrap();
    strict.features(&s, &[49], P1.len() as u64, 2).unwrap(); // the kept rows stay after the keep
    let err = strict.features(&s, &[49], P1.len() as u64, 3).unwrap_err();
    assert_eq!(err.downcast_ref::<StrictError>(), Some(&StrictError::RowsNotHeld));
    strict.release(&mut s);
}

#[test]
fn a_copy_round_after_a_whole_restore_does_not_leave_fillers_in_place_of_the_drafters_first_real_drafts() {
    let mut target = Fake::new();
    let mut strict = Strict::new(&mut target as *mut Fake);
    let mut head = FakeDrafter::default();
    let mut echo2 = [0u32; 3];
    let stream_key: *const Stream;
    {
        let mut wrapped = Drafted::init(&mut strict, &mut head).unwrap();
        let b: &mut dyn Backend = &mut wrapped;

        // the whole prompt as a kept state
        let mut early = Stream::init(Spec {
            id: "early",
            prompt: &LONG,
            max_new: 1,
            eos: &EOS,
            ..Spec::default()
        });
        target.prefill(&mut early).unwrap();
        let saved = target.save(&early, LONG.len() as u32).unwrap();
        target.release(&mut early);

        let mut s = Stream::init(Spec {
            id: "s",
            prompt: &LONG,
            max_new: 32,
            eos: &EOS,
            reuse: Reuse { saved: Some(saved), at: LONG.len() as u32, ..Default::default() },
            ..Spec::default()
        });
        stream_key = &s as *const Stream;
        b.prefill(&mut s).unwrap();
        let n = LONG.len() as u64;
        let h = b.first(&mut s, n).unwrap();
        let t = b.read(h).unwrap();
        // the head is asked for 3 drafts but has no row: fillers
        b.draft(&[DraftRequest {
            stream: &s,
            follow: &[],
            first: Some(Feed::Value(t)),
            rows: None,
            start: n,
            position: n + 1,
            depth: 3,
            early: false,
            lanes: None,
            ranks: false,
        }])
        .unwrap();
        // the round loop takes a copy proposal instead: the fillers are never asked for
        let copy = [7u32, 8];
        let mut drawn = [0u32; 3];
        let mut echo = [0u32; 2];
        let positions1 = [n + 1, n + 2, n + 3];
        let w1 = [Window {
            stream: &s,
            pending: t,
            held: 0,
            tokens: &copy,
            parents: None,
            positions: &positions1,
            early: false,
            masks: &[],
        }];
        {
            let mut o1 = [Verified::new(&mut drawn, &mut echo)];
            b.verify(&w1, &mut o1).unwrap();
        }
        let path: &[u32] = &[0, 1];
        b.keep(&w1, &[path]).unwrap();
        // the next request has real rows: the drafter holds real drafts
        let follow = [copy[0], drawn[1]];
        let rows = [0u32, 1];
        b.draft(&[DraftRequest {
            stream: &s,
            follow: &follow,
            first: None,
            rows: Some(&rows),
            start: n,
            position: n + 3,
            depth: 3,
            early: false,
            lanes: None,
            ranks: false,
        }])
        .unwrap();
        let mut drawn2 = [0u32; 4];
        let positions2 = [n + 3, n + 4, n + 5, n + 6];
        let w2 = [Window {
            stream: &s,
            pending: drawn[1],
            held: 3,
            tokens: &[],
            parents: None,
            positions: &positions2,
            early: false,
            masks: &[],
        }];
        {
            let mut o2 = [Verified::new(&mut drawn2, &mut echo2)];
            b.verify(&w2, &mut o2).unwrap();
        }
        Fake::drop_saved(saved);
    }
    // the verify read the drafter (not stale fillers) and the target saw its drafts
    assert_eq!(head.holds, 1);
    assert_eq!(head.helds, 1);
    assert_eq!(&head.lanes[&stream_key].held[..3], &echo2);
}
