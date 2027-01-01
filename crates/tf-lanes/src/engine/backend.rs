//! Port of `ref/lanes/backend.zig`.
//!
//! What the round loop asks a backend (Metal, CUDA or the fake) to compute; drawn tokens stay on the GPU behind
//! handles.

use std::time::Instant;

pub use crate::logprob::Row;
pub use crate::shape::Shape;
use crate::stream::{Held, Stream};

/// The open error type the backend and drafter traits pass through (Zig's `anyerror`).
pub type BoxError = Box<dyn std::error::Error>;
pub type BackendResult<T> = Result<T, BoxError>;

/// Errors a backend's optional hooks raise when they have nothing to give (Zig's ad-hoc error tags).
#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendError {
    #[error("no features")]
    NoFeatures,
    #[error("logprobs unsupported")]
    LogprobsUnsupported,
    #[error("structured output unsupported")]
    StructuresUnsupported,
    #[error("held drafts unreadable")]
    HeldDraftsUnreadable,
    #[error("no prefill steps")]
    NoPrefillSteps,
}


/// A backend error the lane core treats as control flow (Zig's `error.Cancelled`, `error.Yielded`,
/// `error.ContextFull`, `error.LaneMemory`): backends return these values directly (or an error that
/// wraps one) so the host classifies them by type, not by text.
#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    #[error("cancelled")]
    Cancelled,
    #[error("yielded")]
    Yielded,
    #[error("context full")]
    ContextFull,
    #[error("lane memory")]
    LaneMemory,
}


/// Classifies a backend error as one of the lane core's control-flow stops: by type first (`Stop`, the fake
/// backend's `FakeError`, `open::Cancelled`), then by Display text as a fallback for foreign backends.
pub fn stop_of(err: &(dyn std::error::Error + 'static)) -> Option<Stop> {
    if let Some(s) = err.downcast_ref::<Stop>() {
        return Some(*s);
    }
    if let Some(e) = err.downcast_ref::<crate::fake::FakeError>() {
        return match e {
            crate::fake::FakeError::Cancelled => Some(Stop::Cancelled),
            crate::fake::FakeError::Yielded => Some(Stop::Yielded),
            crate::fake::FakeError::ContextFull => Some(Stop::ContextFull),
            crate::fake::FakeError::LaneMemory => Some(Stop::LaneMemory),
            _ => None,
        };
    }
    if err.downcast_ref::<crate::open::Cancelled>().is_some() {
        return Some(Stop::Cancelled);
    }
    match err.to_string().as_str() {
        "cancelled" => Some(Stop::Cancelled),
        "yielded" => Some(Stop::Yielded),
        "context full" => Some(Stop::ContextFull),
        "lane memory" => Some(Stop::LaneMemory),
        _ => None,
    }
}

/// A token to feed: one the backend drew and holds (a handle), or a host value (forced or pending).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Feed {
    Handle(u64),
    Value(u32),
}

/// One stream's verify window: its pending row, then its drafts, each row drawn at its own keyed position.
#[derive(Clone, Copy)]
pub struct Window<'a> {
    pub stream: &'a Stream,
    pub pending: u32,
    /// Rows after the pending one taken from the drafts the backend holds for the stream.
    pub held: u32,
    /// Drafts known on the host (forced, copied, tree); empty when held > 0.
    pub tokens: &'a [u32],
    /// Each row's parent row (row 0: -1) for a tree; None for a chain.
    pub parents: Option<&'a [i32]>,
    /// The absolute position each row's draw is keyed at.
    pub positions: &'a [u64],
    /// Also draft each row's first head draft behind the verify (speculate_early).
    pub early: bool,
    /// Structured output: each row's allowed-token bits (rows x words, lanes/grammar.zig); empty: none.
    pub masks: &'a [u32],
}

impl<'a> Window<'a> {
    /// A window with `early` false and no masks (the Zig defaults).
    pub fn new(
        stream: &'a Stream,
        pending: u32,
        held: u32,
        tokens: &'a [u32],
        parents: Option<&'a [i32]>,
        positions: &'a [u64],
    ) -> Window<'a> {
        Window { stream, pending, held, tokens, parents, positions, early: false, masks: &[] }
    }

    pub fn rows(&self) -> usize {
        1 + self.held as usize + self.tokens.len()
    }
}

/// A drafted level's best tokens by the head (the first is the held draft) and the head's probability for each.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Alternative {
    pub tokens: [u32; 4],
    pub probs: [f64; 4],
}

/// A window's results: each row's drawn token, the held drafts the forward verified, and logprob rows when asked.
pub struct Verified<'a> {
    pub sampled: &'a mut [u32],
    pub drafts: &'a mut [u32],
    pub rows: &'a mut [Row],
}

impl<'a> Verified<'a> {
    /// A result without logprob rows (the Zig default).
    pub fn new(sampled: &'a mut [u32], drafts: &'a mut [u32]) -> Verified<'a> {
        Verified { sampled, drafts, rows: &mut [] }
    }

    pub fn with_rows(
        sampled: &'a mut [u32],
        drafts: &'a mut [u32],
        rows: &'a mut [Row],
    ) -> Verified<'a> {
        Verified { sampled, drafts, rows }
    }
}

/// The memory space a `Features` buffer lives in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    Host,
    Device,
}

/// A `Features` row's element type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    Bf16,
    F16,
    F32,
    U32,
}

/// A fence to wait on before reading a `Features` buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fence {
    None,
    CudaEvent(u64),
    MetalEvent(u64),
}

/// Tapped cache rows for a drafter: the prompt's until the first verify, then each verify's kept rows until the next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Features {
    /// A host pointer, or a device pointer on `space == Space::Device`.
    pub buffer: u64,
    /// Bytes into `buffer` where the first row starts.
    pub offset: u64,
    /// Packed rows, row-major.
    pub rows: u32,
    /// A row is the drafter's taps in its `taps` order, each the hidden width of `dtype`.
    pub row_bytes: u32,
    pub space: Space,
    /// The drafter must run on this device.
    pub device: i32,
    pub dtype: Dtype,
    /// `Fence::None`: written; else the fence to wait on before reading, kind naming the backend.
    pub ready: Fence,
}

impl Features {
    /// A host-written `u32`/`f32`-style feature block with offset 0, device 0 and no fence (the Zig defaults).
    pub fn new(buffer: u64, rows: u32, row_bytes: u32, space: Space, dtype: Dtype) -> Features {
        Features {
            buffer,
            offset: 0,
            rows,
            row_bytes,
            space,
            device: 0,
            dtype,
            ready: Fence::None,
        }
    }
}

/// Absorb a stream's kept rows into its draft head and hold `depth` drafts for its next round.
#[derive(Clone, Copy)]
pub struct DraftRequest<'a> {
    pub stream: &'a Stream,
    /// The token after each kept row (the last is the stream's pending token).
    pub follow: &'a [u32],
    /// The prompt's first token when it is still on the device (follow is then empty).
    pub first: Option<Feed>,
    /// The kept rows of the last verify; None: the prompt's last row.
    pub rows: Option<&'a [u32]>,
    /// The cache length the last verify started from.
    pub start: u64,
    /// Where the first draft lands (the new cache length + 1).
    pub position: u64,
    /// Drafts to hold (0: absorb only).
    pub depth: u32,
    /// Settle the drafts the verify began (speculate_early) instead of drafting late.
    pub early: bool,
    /// A tree of drafts to hold, each lane its parent's rank-r head token (depth unused).
    pub lanes: Option<&'a Shape>,
    /// Also keep each chained level's best tokens (alternatives(), for grafts).
    pub ranks: bool,
}

impl<'a> DraftRequest<'a> {
    /// A request with no first feed, no rows, no early drafts, no tree and no ranks (the Zig defaults).
    pub fn new(
        stream: &'a Stream,
        follow: &'a [u32],
        start: u64,
        position: u64,
        depth: u32,
    ) -> DraftRequest<'a> {
        DraftRequest {
            stream,
            follow,
            first: None,
            rows: None,
            start,
            position,
            depth,
            early: false,
            lanes: None,
            ranks: false,
        }
    }
}

/// The number of round/prefill phases (matches `tf-engine-host`'s `round_plan::PHASES`).
pub const PHASE_COUNT: usize = 20;

/// Lifetime counters and phase timings of a backend (live analytics: `/stats`, `/metrics`).
/// The phase vectors are empty while the phase timer is off (`TF_DS_STATS=phases` or `TF_DS_PROFILE=2`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EngineStats {
    pub rounds: u64,
    pub rows: u64,
    pub forward_ns: u64,
    pub send_ns: u64,
    pub logits_ns: u64,
    pub sample_ns: u64,
    pub draft_passes: u64,
    pub draft_streams: u64,
    pub draft_pass_ns: u64,
    pub prefills: u64,
    pub prefill_ns: u64,
    pub round_phases: Vec<f64>,
    pub phase_rounds: u64,
    pub prefill_phases: Vec<f64>,
    pub prefill_phase_rounds: u64,
}

/// What the round loop asks a backend to compute.
///
/// Zig used a pointer plus a vtable; the optional callbacks that were nullable there are default methods here.
/// A backend that has no `features`, `first_row` or `first_masked` inherits a method returning the matching
/// `BackendError`; `probabilities` returns `false`, `tree` returns `None`, `alternatives` returns `0`,
/// `unspeculate` and `prepare_features` do nothing, and `held` returns `HeldDraftsUnreadable`.
pub trait Backend {
    /// Prefill the stream's prompt into its caches (and its draft head's).
    fn prefill(&mut self, s: &mut Stream) -> BackendResult<()>;

    /// One chunk of the prompt pass, false while chunks remain; absent by default (the pass runs whole).
    fn prefill_step(&mut self, _s: &mut Stream) -> BackendResult<bool> {
        Err(BackendError::NoPrefillSteps.into())
    }

    /// Whether `prefill_step` is implemented (Zig's `vtable.prefill_step != null`).
    fn has_prefill_step(&self) -> bool {
        false
    }

    /// Draw the first token from the prompt's last row at `position`; a handle to it.
    fn first(&mut self, s: &mut Stream, position: u64) -> BackendResult<u64>;

    /// Feed one token and queue the draw of the next at `position` (a one-token round); a handle to it.
    fn queue(&mut self, s: &mut Stream, feed: Feed, position: u64) -> BackendResult<u64>;

    /// The value of a drawn token (waits for the GPU).
    fn read(&mut self, handle: u64) -> BackendResult<u32>;

    /// One forward over every window, each row drawn with its stream's sampling at its position.
    fn verify(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> BackendResult<()>;

    /// Roll each stream's caches back to its kept rows (a prefix count, or a tree's path).
    fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> BackendResult<()>;

    /// Absorb kept rows and hold drafts for the next round (one batch for a shared round).
    fn draft(&mut self, requests: &[DraftRequest<'_>]) -> BackendResult<()>;

    /// Undo an early speculation whose round was cut (the drafts come from a late request instead).
    fn unspeculate(&mut self, _s: &Stream) -> BackendResult<()> {
        Ok(())
    }

    /// Each held draft's chance of landing, for heads that give them; false when it has none.
    fn probabilities(&mut self, _s: &Stream, _out: &mut [f64]) -> BackendResult<bool> {
        Ok(false)
    }

    /// A tree head's held drafts as host tokens and parents, read where Python reads them.
    fn tree(&mut self, _s: &Stream) -> BackendResult<Option<Held>> {
        Ok(None)
    }

    /// The head's best tokens and probabilities at each level it drafted for the stream (waits for the drafts).
    fn alternatives(&mut self, _s: &Stream, _out: &mut [Alternative]) -> BackendResult<usize> {
        Ok(0)
    }

    /// The drafter's layers, told once before any forward so the target keeps only those (no-op: built with them).
    fn prepare_features(&mut self, _taps: &[u32]) -> BackendResult<()> {
        Ok(())
    }

    /// Whether `features` is implemented (Zig's `vtable.features != null`).
    fn has_features(&self) -> bool {
        false
    }

    /// Cache rows [start, start + count) of the prepared taps, within what `Features` says is held.
    fn features(
        &mut self,
        _s: &Stream,
        _taps: &[u32],
        _start: u64,
        _count: u32,
    ) -> BackendResult<Features> {
        Err(BackendError::NoFeatures.into())
    }

    /// The first token's logprob row (the prompt's last row) for a stream with `logprobs`; absent by default.
    fn first_row(&mut self, _s: &Stream) -> BackendResult<Row> {
        Err(BackendError::LogprobsUnsupported.into())
    }

    /// `first` with the first token drawn among `mask`'s allowed tokens (structured output).
    fn first_masked(
        &mut self,
        _s: &mut Stream,
        _position: u64,
        _mask: &[u32],
    ) -> BackendResult<u64> {
        Err(BackendError::StructuresUnsupported.into())
    }

    /// The stream's held drafts as host tokens in window order, waiting for the draft (a grammar walks them).
    fn held(&mut self, _s: &Stream, _out: &mut [u32]) -> BackendResult<()> {
        Err(BackendError::HeldDraftsUnreadable.into())
    }

    /// `prefill` fills `Stream.prompt_rows` for a stream with `prompt_logprobs` (it then starts from 0).
    fn prompt_rows(&self) -> bool {
        false
    }

    /// The backend stores `Stream.fill_at` as its pass runs: the status reader may count its fill totals.
    fn reports_fill(&self) -> bool {
        false
    }

    /// Lifetime counters and phase timings for the status routes (`/stats`, `/metrics`).
    fn stats(&self) -> EngineStats {
        EngineStats::default()
    }

    /// `prefill_step` holds one prompt pass at a time: while a pass fills, the host admits no other request, so
    /// the next one comes in (and looks up its kept state) once the pass ends.
    fn prefill_one(&self) -> bool {
        false
    }

    /// The stream left the rounds: free its caches and held drafts.
    fn release(&mut self, s: &mut Stream);

    /// A driver of its own starts a stream: the prompt pass and its first token, committed; a cancel or failure
    /// releases it.
    fn opening(&mut self, s: &mut Stream) -> BackendResult<u32> {
        let result: BackendResult<u32> = (|| {
            self.prefill(s)?;
            let handle = self.first(s, s.prompt_len as u64)?;
            let token = self.read(handle)?;
            s.commit(&[token], &[])?;
            Ok(token)
        })();
        if result.is_err() {
            self.release(s);
        }
        result
    }
}

/// Where the round loop reads time: the depth rule's costs and a shared round's overhead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mark {
    Cost,
    Overhead,
}

/// Where the round loop reads time (Zig's pointer + vtable; a trait here).
pub trait Clock {
    fn start(&mut self);
    fn elapsed_ms(&mut self, mark: Mark) -> f64;
}

/// The monotonic clock production rounds read (Python time.perf_counter: CLOCK_UPTIME_RAW on macOS).
#[derive(Debug)]
pub struct WallClock {
    pub started: Instant,
}

impl WallClock {
    pub fn new() -> WallClock {
        WallClock { started: Instant::now() }
    }

    pub fn clock(&mut self) -> &mut dyn Clock {
        self
    }
}

impl Default for WallClock {
    fn default() -> WallClock {
        WallClock::new()
    }
}

impl Clock for WallClock {
    fn start(&mut self) {
        self.started = Instant::now();
    }

    fn elapsed_ms(&mut self, _mark: Mark) -> f64 {
        self.started.elapsed().as_nanos() as f64 / 1e6
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stream::Spec;

    /// A tiny backend that counts calls and returns a fixed first token, for the `opening` helper.
    struct Mock {
        prefills: u32,
        firsts: u32,
        reads: u32,
        releases: u32,
        fail_prefill: bool,
        stream: Option<*const Stream>,
    }

    impl Mock {
        fn new() -> Mock {
            Mock {
                prefills: 0,
                firsts: 0,
                reads: 0,
                releases: 0,
                fail_prefill: false,
                stream: None,
            }
        }
    }

    impl Backend for Mock {
        fn prefill(&mut self, s: &mut Stream) -> BackendResult<()> {
            self.prefills += 1;
            self.stream = Some(s as *const Stream);
            if self.fail_prefill {
                return Err("injected".into());
            }
            Ok(())
        }

        fn first(&mut self, _s: &mut Stream, position: u64) -> BackendResult<u64> {
            assert_eq!(position, 4);
            self.firsts += 1;
            Ok(7)
        }

        fn queue(&mut self, _s: &mut Stream, _feed: Feed, _position: u64) -> BackendResult<u64> {
            Ok(0)
        }

        fn read(&mut self, handle: u64) -> BackendResult<u32> {
            assert_eq!(handle, 7);
            self.reads += 1;
            Ok(42)
        }

        fn verify(
            &mut self,
            _windows: &[Window<'_>],
            _out: &mut [Verified<'_>],
        ) -> BackendResult<()> {
            Ok(())
        }

        fn keep(&mut self, _windows: &[Window<'_>], _paths: &[&[u32]]) -> BackendResult<()> {
            Ok(())
        }

        fn draft(&mut self, _requests: &[DraftRequest<'_>]) -> BackendResult<()> {
            Ok(())
        }

        fn release(&mut self, _s: &mut Stream) {
            self.releases += 1;
        }
    }

    #[test]
    fn window_rows_counts_the_pending_held_and_host_rows() {
        let s = Stream::init(Spec { id: "a", prompt: &[1, 2], max_new: 4, ..Default::default() });
        let positions = [3u64, 4];
        let tokens = [5u32];
        let w = Window::new(&s, 3, 2, &tokens, None, &positions);
        assert_eq!(w.rows(), 1 + 2 + 1);
        let mut w2 = w;
        w2.held = 0;
        assert_eq!(w2.rows(), 2);
        assert!(!w.early);
        assert!(w.masks.is_empty());
    }

    #[test]
    fn features_new_uses_the_zig_defaults() {
        let f = Features::new(0x1000, 4, 16, Space::Host, Dtype::U32);
        assert_eq!(f.offset, 0);
        assert_eq!(f.device, 0);
        assert_eq!(f.ready, Fence::None);
        assert_eq!(f.rows, 4);
        assert_eq!(f.row_bytes, 16);
    }

    #[test]
    fn optional_hooks_default_to_zigs_null_callbacks() {
        let mut m = Mock::new();
        let mut out = [0f64; 2];
        assert!(!m
            .probabilities(&Stream::init(Spec { id: "a", prompt: &[1], max_new: 1, ..Default::default() }), &mut out)
            .unwrap());
        assert_eq!(
            m.alternatives(
                &Stream::init(Spec { id: "a", prompt: &[1], max_new: 1, ..Default::default() }),
                &mut []
            )
            .unwrap(),
            0
        );
        assert!(m
            .tree(&Stream::init(Spec { id: "a", prompt: &[1], max_new: 1, ..Default::default() }))
            .unwrap()
            .is_none());
        assert!(m.prepare_features(&[1, 2]).is_ok());
        assert!(!m.prompt_rows());
        assert!(!m.reports_fill());
        assert!(!m.prefill_one());
        assert!(!m.has_prefill_step());
        assert!(!m.has_features());
        let s = Stream::init(Spec { id: "a", prompt: &[1], max_new: 1, ..Default::default() });
        let e = m.features(&s, &[], 0, 1).unwrap_err();
        assert_eq!(e.downcast_ref::<BackendError>(), Some(&BackendError::NoFeatures));
        let e = m.first_row(&s).unwrap_err();
        assert_eq!(e.downcast_ref::<BackendError>(), Some(&BackendError::LogprobsUnsupported));
        let e = m.held(&s, &mut []).unwrap_err();
        assert_eq!(e.downcast_ref::<BackendError>(), Some(&BackendError::HeldDraftsUnreadable));
        let mut s = s;
        let e = m.first_masked(&mut s, 1, &[1]).unwrap_err();
        assert_eq!(e.downcast_ref::<BackendError>(), Some(&BackendError::StructuresUnsupported));
        let e = m.prefill_step(&mut s).unwrap_err();
        assert_eq!(e.downcast_ref::<BackendError>(), Some(&BackendError::NoPrefillSteps));
        m.unspeculate(&s).unwrap();
    }

    #[test]
    fn opening_prefills_draws_reads_and_commits_and_releases_on_failure() {
        let mut m = Mock::new();
        let mut s = Stream::init(Spec { id: "a", prompt: &[1, 2, 3, 4], max_new: 4, ..Default::default() });
        let token = m.opening(&mut s).unwrap();
        assert_eq!(token, 42);
        assert_eq!((m.prefills, m.firsts, m.reads, m.releases), (1, 1, 1, 0));
        assert_eq!(s.emitted(), &[42]);

        let mut m = Mock::new();
        m.fail_prefill = true;
        let mut s = Stream::init(Spec { id: "a", prompt: &[1, 2, 3, 4], max_new: 4, ..Default::default() });
        assert!(m.opening(&mut s).is_err());
        assert_eq!((m.prefills, m.firsts, m.reads, m.releases), (1, 0, 0, 1));
        assert!(s.emitted().is_empty());
    }

    #[test]
    fn a_backend_that_counts_nothing_reports_empty_stats() {
        let m = Mock::new();
        assert_eq!(m.stats(), EngineStats::default());
        assert_eq!(m.stats().rounds, 0);
        assert!(m.stats().round_phases.is_empty());
    }

    #[test]
    fn wall_clock_measures_elapsed_milliseconds_after_start() {
        let mut w = WallClock::new();
        w.start();
        std::thread::sleep(std::time::Duration::from_millis(2));
        let ms = w.elapsed_ms(Mark::Cost);
        assert!(ms >= 1.0, "elapsed {ms} ms");
        let c: &mut dyn Clock = w.clock();
        c.start();
        assert!(c.elapsed_ms(Mark::Overhead) >= 0.0);
    }
}
