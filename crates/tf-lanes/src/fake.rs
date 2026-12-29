//! Port of `ref/lanes/fake.zig`.
//!
//! A host-only test backend whose tokens depend on all fed history, so a rollback or position mistake changes them.

use std::collections::HashMap;
use std::ffi::c_void;
use std::fmt;
use std::sync::atomic::Ordering;

use crate::accept;
use crate::backend::{
    Alternative, Backend, BackendError, BackendResult, Clock, DraftRequest, Dtype, Features, Feed,
    Fence, Mark, Space, Verified, Window,
};
use crate::grammar;
use crate::logprob::Row;
use crate::sampling::{key_bits, Sampling};
use crate::stream::Stream;

pub const VOCAB: u32 = 97;

/// The fake target's draw after `history` at `position` (keyed noise when sampled).
pub fn next(history: &[u32], s: Option<Sampling>, position: u64) -> u32 {
    let mut sum: u64 = 0;
    for &t in history {
        sum = sum.wrapping_add(t as u64);
    }
    let mut token = sum
        .wrapping_mul(7)
        .wrapping_add((history.len() as u64).wrapping_mul(3))
        % VOCAB as u64;
    if let Some(st) = s {
        token = (token + key_bits(st.seed, position, 0) % 5) % VOCAB as u64;
    }
    token as u32
}

/// The fake target's row after `history` for `pick`, a function of the history as logits are; best ids from the pick.
pub fn row_at(history: &[u32], pick: u32, count: u8) -> Row {
    let mut sum: u64 = 0;
    for &t in history {
        sum = sum.wrapping_add(t as u64);
    }
    let base = -((sum % 50) as f32) / 64.0;
    let mut r = Row {
        token: pick,
        logprob: base,
        count,
        ..Row::default()
    };
    for i in 0..count as usize {
        r.ids[i] = ((pick as usize + i) % VOCAB as usize) as u32;
        r.logprobs[i] = base - i as f32;
    }
    r
}

/// Errors the fake raises for its ad-hoc Zig error tags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FakeError {
    PositionMismatch,
    SamplingRefused,
    ContextFull,
    LaneMemory,
    Cancelled,
    Yielded,
    GpuFailed,
    NotAtMark,
    NoAllowedToken,
    NotHeld,
    RowsNotHeld,
    UnknownStream,
}

impl fmt::Display for FakeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            FakeError::PositionMismatch => "position mismatch",
            FakeError::SamplingRefused => "sampling refused",
            FakeError::ContextFull => "context full",
            FakeError::LaneMemory => "lane memory",
            FakeError::Cancelled => "cancelled",
            FakeError::Yielded => "yielded",
            FakeError::GpuFailed => "gpu failed",
            FakeError::NotAtMark => "not at mark",
            FakeError::NoAllowedToken => "no allowed token",
            FakeError::NotHeld => "not held",
            FakeError::RowsNotHeld => "rows not held",
            FakeError::UnknownStream => "unknown stream",
        })
    }
}

impl std::error::Error for FakeError {}

/// Which vtable the fake stands for: `Whole` (Zig `backend()`), `Stepped` (`stepped()`) or `SteppedOne`
/// (`steppedOne()`, `prefill_one`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FakeMode {
    #[default]
    Whole,
    Stepped,
    SteppedOne,
}

/// One stream's cache and drafts.
#[derive(Debug, Default)]
pub struct Lane {
    pub history: Vec<u32>, // the stream's cache: prompt and fed tokens
    pub held: Vec<u32>,    // drafts for the next round
    pub base: usize,       // the history length before the last verify
    pub rows: Vec<u32>,    // the last verify's row tokens
    pub filled: usize,     // prompt chunks a stepped prefill has run
    pub filling: bool,
}

pub struct Fake {
    pub lanes: HashMap<*const Stream, Lane>,
    pub drawn: Vec<u32>, // handle -> token
    pub rounds: u64,
    pub cycle_after: Option<usize>,
    pub probe_prompt: usize,
    pub pattern: Vec<u32>,
    pub answer_cycles: bool,
    pub prefill_chunks: usize,
    pub prefill_count: usize,
    pub prefill_hook: Option<fn(*mut c_void, &mut Stream, usize)>,
    pub prefill_hook_ctx: *mut c_void,
    pub refuse_sampled: bool, // prefill refuses a sampled stream with SamplingRefused
    pub refuse_full: usize,   // prefill refuses this many times with ContextFull while another lane is live
    pub ranked: bool,         // the head gives its held chain back (alternatives)
    pub memory_lanes: Option<usize>, // prefill past this many live lanes fails with LaneMemory
    pub fail_round: Option<u64>,     // this round's verify fails with GpuFailed
    pub last_rows: usize,            // the last verify's rows, for test clocks
    pub last_sampled: bool,          // and whether one of its streams drew keyed samples
    pub mode: FakeMode,
}

impl Default for Fake {
    fn default() -> Self {
        Fake {
            lanes: HashMap::new(),
            drawn: Vec::new(),
            rounds: 0,
            cycle_after: None,
            probe_prompt: 0,
            pattern: vec![11, 12, 13],
            answer_cycles: false,
            prefill_chunks: 0,
            prefill_count: 0,
            prefill_hook: None,
            prefill_hook_ctx: std::ptr::null_mut(),
            refuse_sampled: false,
            refuse_full: 0,
            ranked: false,
            memory_lanes: None,
            fail_round: None,
            last_rows: 0,
            last_sampled: false,
            mode: FakeMode::Whole,
        }
    }
}

fn feed_value(drawn: &[u32], feed: Feed) -> u32 {
    match feed {
        Feed::Handle(h) => drawn[h as usize],
        Feed::Value(v) => v,
    }
}

/// The target's draw after `history`, including the cycle probe and answer pattern.
fn target_next_with(
    history: &[u32],
    sampling: Option<Sampling>,
    position: u64,
    cycle_after: Option<usize>,
    probe_prompt: usize,
    answer_cycles: bool,
    pattern: &[u32],
) -> u32 {
    if let Some(start) = cycle_after {
        if history.len() >= probe_prompt {
            let reply = &history[probe_prompt..];
            if let Some(close) = reply.iter().position(|&t| t == 91) {
                if reply.len() == close + 1 {
                    return 92;
                }
                let after = reply.len() - close - 2;
                if answer_cycles {
                    let answer = [21u32, 22, 23];
                    return answer[after % 3];
                }
                let answer = [40u32, 41, 42, 96];
                return answer[after.min(3)];
            }
            if reply.len() >= start {
                return pattern[(reply.len() - start) % pattern.len()];
            }
        }
    }
    next(history, sampling, position)
}

impl Fake {
    pub fn new() -> Fake {
        Fake::default()
    }

    /// The full vtable (Zig `backend()`): the same target without prefill steps.
    pub fn backend(mut self) -> Fake {
        self.mode = FakeMode::Whole;
        self
    }

    /// The same target filling its prompt a chunk a call (`prefill_chunks`), as a backend with `prefill_step`.
    pub fn stepped(mut self) -> Fake {
        self.mode = FakeMode::Stepped;
        self
    }

    /// `stepped` as a backend that holds one prompt pass at a time (`prefill_one`).
    pub fn stepped_one(mut self) -> Fake {
        self.mode = FakeMode::SteppedOne;
        self
    }

    pub fn deinit(&mut self) {
        self.lanes.clear();
        self.drawn.clear();
    }

    fn key(s: &Stream) -> *const Stream {
        s as *const Stream
    }

    fn lane(&self, s: &Stream) -> Result<&Lane, FakeError> {
        self.lanes.get(&Self::key(s)).ok_or(FakeError::UnknownStream)
    }

    fn lane_mut(&mut self, s: &Stream) -> Result<&mut Lane, FakeError> {
        self.lanes.get_mut(&Self::key(s)).ok_or(FakeError::UnknownStream)
    }

    fn draw(&mut self, s: &Stream, position: u64) -> Result<u64, FakeError> {
        let key = Self::key(s);
        let token = {
            let lane = self.lanes.get(&key).ok_or(FakeError::UnknownStream)?;
            if position != lane.history.len() as u64 {
                return Err(FakeError::PositionMismatch);
            }
            self.target_next(&lane.history, s.sampling, position)
        };
        self.drawn.push(token);
        Ok(self.drawn.len() as u64 - 1)
    }

    fn target_next(&self, history: &[u32], sampling: Option<Sampling>, position: u64) -> u32 {
        target_next_with(
            history,
            sampling,
            position,
            self.cycle_after,
            self.probe_prompt,
            self.answer_cycles,
            &self.pattern,
        )
    }

    /// A copy of the stream's cache at `at` tokens (the prompt pass stands there), for core/prompt_cache.zig.
    pub fn save(&self, s: &Stream, at: u32) -> Result<*mut c_void, FakeError> {
        let l = self.lane(s)?;
        if l.history.len() != at as usize {
            return Err(FakeError::NotAtMark);
        }
        Ok(Box::into_raw(Box::new(l.history.clone())) as *mut c_void)
    }

    /// Free a state saved by `save`.
    pub fn drop_saved(saved: *mut c_void) {
        unsafe {
            std::mem::drop(Box::from_raw(saved as *mut Vec<u32>));
        }
    }

    /// Free a state saved by `save`.
    pub fn drop(&mut self, saved: *mut c_void) {
        Self::drop_saved(saved);
    }

    /// The pass's end: the cache holds the prompt, from a kept state where one was restored.
    fn fill_prompt(&mut self, key: *const Stream, s: &mut Stream) -> Result<(), FakeError> {
        let l = self.lanes.get_mut(&key).ok_or(FakeError::UnknownStream)?;
        let h = &mut l.history;
        s.cached = 0;
        if let Some(saved) = s.reuse.saved {
            // the kept state's tokens stand in for the prompt's first `at`
            let kept = unsafe { &*(saved as *const Vec<u32>) };
            h.extend_from_slice(kept);
            s.cached = s.reuse.at;
        }
        assert!(
            h.len() <= s.prompt_len,
            "a kept state cannot be longer than the prompt"
        );
        let mut i = h.len();
        while i < s.prompt_len {
            let t = s.prompt()[i];
            h.push(t);
            let at = i + 1;
            if s.reuse.marks.contains(&(at as u32)) {
                if let Some(k) = s.reuse.hook {
                    (k.at)(k.ptr, s, at as u32);
                }
            }
            i += 1;
        }
        Ok(())
    }

    /// Structured output's draw: the first allowed token from the target's own (a function of the row and its bits).
    fn allowed(token: u32, mask: &[u32]) -> Result<u32, FakeError> {
        if mask.is_empty() {
            return Ok(token);
        }
        for i in 0..VOCAB {
            let t = (token + i) % VOCAB;
            if grammar::allows(mask, t as usize) {
                return Ok(t);
            }
        }
        Err(FakeError::NoAllowedToken)
    }
}

impl Backend for Fake {
    fn prefill(&mut self, s: &mut Stream) -> BackendResult<()> {
        if self.refuse_sampled && s.sampling.is_some() {
            return Err(FakeError::SamplingRefused.into());
        }
        let key = Self::key(s);
        if self.refuse_full > 0 && !self.lanes.is_empty() && !self.lanes.contains_key(&key) {
            self.refuse_full -= 1;
            return Err(FakeError::ContextFull.into());
        }
        if let Some(n) = self.memory_lanes {
            if !self.lanes.contains_key(&key) && self.lanes.len() >= n {
                return Err(FakeError::LaneMemory.into());
            }
        }
        self.lanes.insert(key, Lane::default());
        let chunks = if self.prefill_chunks == 0 { 1 } else { self.prefill_chunks };
        for chunk in 0..chunks {
            self.prefill_count += 1;
            s.fill_at.store(
                (s.prompt_len * (chunk + 1) / chunks) as u32,
                Ordering::Relaxed,
            );
            if let Some(hook) = self.prefill_hook {
                hook(self.prefill_hook_ctx, s, chunk);
            }
            if s.is_cancelled() {
                return Err(FakeError::Cancelled.into());
            }
            if s.yields() {
                return Err(FakeError::Yielded.into());
            }
        }
        self.fill_prompt(key, s)?;
        Ok(())
    }

    fn prefill_step(&mut self, s: &mut Stream) -> BackendResult<bool> {
        if self.mode == FakeMode::Whole {
            return Err(BackendError::NoPrefillSteps.into());
        }
        if self.refuse_sampled && s.sampling.is_some() {
            return Err(FakeError::SamplingRefused.into());
        }
        let key = Self::key(s);
        if let Some(n) = self.memory_lanes {
            if !self.lanes.contains_key(&key) && self.lanes.len() >= n {
                return Err(FakeError::LaneMemory.into());
            }
        }
        let continuing = self.lanes.get(&key).map_or(false, |l| l.filling);
        if !continuing {
            self.lanes.insert(
                key,
                Lane {
                    filling: true,
                    ..Lane::default()
                },
            );
        }
        self.prefill_count += 1;
        let filled = self.lanes.get(&key).map(|l| l.filled).unwrap_or(0);
        if let Some(hook) = self.prefill_hook {
            hook(self.prefill_hook_ctx, s, filled);
        }
        if s.is_cancelled() {
            return Err(FakeError::Cancelled.into());
        }
        let total = self.prefill_chunks.max(1);
        let done = {
            let l = self.lanes.get_mut(&key).ok_or(FakeError::UnknownStream)?;
            l.filled += 1;
            s.fill_at.store(
                (s.prompt_len * l.filled / total) as u32,
                Ordering::Relaxed,
            );
            l.filled >= total
        };
        if !done {
            return Ok(false);
        }
        {
            let l = self.lanes.get_mut(&key).ok_or(FakeError::UnknownStream)?;
            l.filling = false;
        }
        self.fill_prompt(key, s)?;
        Ok(true)
    }

    fn has_prefill_step(&self) -> bool {
        self.mode != FakeMode::Whole
    }

    fn prefill_one(&self) -> bool {
        self.mode == FakeMode::SteppedOne
    }

    fn reports_fill(&self) -> bool {
        true
    }

    fn first(&mut self, s: &mut Stream, position: u64) -> BackendResult<u64> {
        Ok(self.draw(s, position)?)
    }

    fn first_masked(&mut self, s: &mut Stream, position: u64, mask: &[u32]) -> BackendResult<u64> {
        if self.mode != FakeMode::Whole {
            return Err(BackendError::StructuresUnsupported.into());
        }
        let h = self.draw(s, position)?;
        let token = self.drawn[h as usize];
        self.drawn[h as usize] = Self::allowed(token, mask)?;
        Ok(h)
    }

    fn queue(&mut self, s: &mut Stream, feed: Feed, position: u64) -> BackendResult<u64> {
        let v = feed_value(&self.drawn, feed);
        self.lane_mut(s)?.history.push(v);
        Ok(self.draw(s, position)?)
    }

    fn read(&mut self, handle: u64) -> BackendResult<u32> {
        Ok(self.drawn[handle as usize])
    }

    fn verify(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> BackendResult<()> {
        self.rounds += 1;
        if self.fail_round == Some(self.rounds) {
            return Err(FakeError::GpuFailed.into());
        }
        self.last_rows = 0;
        self.last_sampled = false;
        for (w, o) in windows.iter().zip(out.iter_mut()) {
            self.last_rows += w.rows();
            self.last_sampled = self.last_sampled || w.stream.sampling.is_some();
            let key = Self::key(w.stream);
            let lane = self.lanes.get_mut(&key).ok_or(FakeError::UnknownStream)?;
            lane.base = lane.history.len();
            lane.rows.clear();
            lane.rows.push(w.pending);
            lane.rows.extend_from_slice(&lane.held[..w.held as usize]);
            lane.rows.extend_from_slice(w.tokens);
            o.drafts.copy_from_slice(&lane.rows[1..]);
            let parents = accept::row_parents(lane.rows.len(), w.parents);
            for r in 0..lane.rows.len() {
                // each row reads the cache and its own path from the pending row
                lane.history.truncate(lane.base);
                let mut path: Vec<u32> = Vec::new();
                let mut at = r as i32;
                while at >= 0 {
                    path.insert(0, lane.rows[at as usize]);
                    at = parents[at as usize];
                }
                lane.history.extend_from_slice(&path);
                if w.positions[r] != lane.history.len() as u64 {
                    return Err(FakeError::PositionMismatch.into());
                }
                let mut sampled = target_next_with(
                    &lane.history,
                    w.stream.sampling,
                    w.positions[r],
                    self.cycle_after,
                    self.probe_prompt,
                    self.answer_cycles,
                    &self.pattern,
                );
                if !w.masks.is_empty() {
                    let words = w.masks.len() / lane.rows.len();
                    sampled = Self::allowed(sampled, &w.masks[r * words..r * words + words])?;
                }
                o.sampled[r] = sampled;
                if !o.rows.is_empty() {
                    let count = w
                        .stream
                        .logprobs
                        .expect("verify rows without logprobs");
                    o.rows[r] = row_at(&lane.history, sampled, count);
                }
            }
            lane.history.truncate(lane.base);
            lane.history.extend_from_slice(&lane.rows); // a chain keeps every row unless rolled back
        }
        Ok(())
    }

    fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> BackendResult<()> {
        for (w, path) in windows.iter().zip(paths.iter()) {
            let key = Self::key(w.stream);
            let lane = self.lanes.get_mut(&key).ok_or(FakeError::UnknownStream)?;
            lane.history.truncate(lane.base);
            for &r in path.iter() {
                let token = lane.rows[r as usize];
                lane.history.push(token);
            }
        }
        Ok(())
    }

    fn draft(&mut self, requests: &[DraftRequest<'_>]) -> BackendResult<()> {
        for r in requests {
            let key = Self::key(r.stream);
            // the head reads the last verify's kept rows (a shared round drafts before its rollback)
            let lane = self.lanes.get_mut(&key).ok_or(FakeError::UnknownStream)?;
            let mut guess: Vec<u32> = Vec::new();
            if let Some(path) = r.rows {
                guess.extend_from_slice(&lane.history[..lane.base]);
                for &row in path {
                    guess.push(lane.rows[row as usize]);
                }
            } else {
                guess.extend_from_slice(&lane.history);
            }
            if r.position != guess.len() as u64 + 1 {
                return Err(FakeError::PositionMismatch.into());
            }
            let pending = match r.first {
                Some(feed) => feed_value(&self.drawn, feed),
                None => r.follow[r.follow.len() - 1],
            };
            lane.held.clear();
            guess.push(pending);
            for j in 0..r.depth as u64 {
                let at = r.position + j;
                let mut t = target_next_with(
                    &guess,
                    r.stream.sampling,
                    at,
                    self.cycle_after,
                    self.probe_prompt,
                    self.answer_cycles,
                    &self.pattern,
                );
                if at.wrapping_mul(2654435761).wrapping_add(j) % 5 == 0 {
                    t = (t + 1) % VOCAB; // a wrong guess now and then
                }
                lane.held.push(t);
                guess.push(t);
            }
        }
        Ok(())
    }

    fn alternatives(&mut self, s: &Stream, out: &mut [Alternative]) -> BackendResult<usize> {
        if self.mode != FakeMode::Whole || !self.ranked {
            return Ok(0);
        }
        let l = self.lane(s)?;
        let n = out.len().min(l.held.len());
        for (o, &t) in out[..n].iter_mut().zip(l.held[..n].iter()) {
            *o = Alternative {
                tokens: [t, (t + 1) % VOCAB, (t + 2) % VOCAB, (t + 3) % VOCAB],
                probs: [0.5, 0.2, 0.1, 0.1],
            };
        }
        Ok(n)
    }

    fn held(&mut self, s: &Stream, out: &mut [u32]) -> BackendResult<()> {
        if self.mode != FakeMode::Whole {
            return Err(BackendError::HeldDraftsUnreadable.into());
        }
        let h = &self.lane(s)?.held;
        if out.len() > h.len() {
            return Err(FakeError::NotHeld.into());
        }
        out.copy_from_slice(&h[..out.len()]);
        Ok(())
    }

    fn first_row(&mut self, s: &Stream) -> BackendResult<Row> {
        let key = Self::key(s);
        let lane = self.lanes.get(&key).ok_or(FakeError::UnknownStream)?;
        let pick = self.target_next(&lane.history, s.sampling, lane.history.len() as u64);
        let count = s.logprobs.expect("first_row without logprobs");
        Ok(row_at(&lane.history, pick, count))
    }

    fn has_features(&self) -> bool {
        true
    }

    /// A row's "state" is its token (one u32 a row, whatever the taps): enough for a drafter to rebuild the history.
    fn features(
        &mut self,
        s: &Stream,
        _taps: &[u32],
        start: u64,
        count: u32,
    ) -> BackendResult<Features> {
        let l = self.lane(s)?;
        if start + count as u64 > l.history.len() as u64 {
            return Err(FakeError::RowsNotHeld.into());
        }
        Ok(Features {
            buffer: l.history.as_ptr() as u64,
            offset: start * 4,
            rows: count,
            row_bytes: 4,
            space: Space::Host,
            device: 0,
            dtype: Dtype::U32,
            ready: Fence::None,
        })
    }

    fn release(&mut self, s: &mut Stream) {
        self.lanes.remove(&Self::key(s));
    }
}

/// Round times from a fixed cost model, so tests decide depth the same way every run.
#[derive(Default)]
pub struct FixedClock {
    pub calls: u64,
}

impl FixedClock {
    pub fn clock(&mut self) -> &mut dyn Clock {
        self
    }
}

impl Clock for FixedClock {
    fn start(&mut self) {}

    fn elapsed_ms(&mut self, _mark: Mark) -> f64 {
        self.calls += 1;
        6.0 + (self.calls % 7) as f64 * 0.5
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stream::{CancelCheck, MarkHook, Reuse, Spec, Stream};

    fn stream(prompt: &[u32]) -> Stream {
        Stream::init(Spec {
            id: "s",
            prompt,
            max_new: 8,
            eos: &[96],
            ..Spec::default()
        })
    }

    fn fake_error<T>(r: BackendResult<T>) -> FakeError {
        *r.err().unwrap().downcast::<FakeError>().unwrap()
    }

    fn backend_error<T>(r: BackendResult<T>) -> BackendError {
        *r.err().unwrap().downcast::<BackendError>().unwrap()
    }

    fn record_hook(ctx: *mut c_void, s: &mut Stream, chunk: usize) {
        let calls = unsafe { &mut *(ctx as *mut Vec<(usize, u32)>) };
        calls.push((chunk, s.fill_at.load(Ordering::Relaxed)));
    }

    fn mark_hook(ctx: *mut c_void, _s: &mut Stream, at: u32) {
        let marks = unsafe { &mut *(ctx as *mut Vec<u32>) };
        marks.push(at);
    }

    fn always_cancel(_ctx: *mut c_void) -> bool {
        true
    }

    #[test]
    fn next_depends_on_the_whole_history_and_position() {
        assert_eq!(next(&[], None, 0), 0);
        assert_eq!(next(&[1, 2], None, 0), 27);
        assert_eq!(next(&[1, 2, 3], None, 0), 51);
        let sm = Sampling::new(7);
        assert_eq!(
            next(&[1, 2, 3], Some(sm), 4),
            ((51u64 + key_bits(7, 4, 0) % 5) % VOCAB as u64) as u32
        );
        assert_eq!(
            next(&[1, 2, 3], Some(sm), 5),
            ((51u64 + key_bits(7, 5, 0) % 5) % VOCAB as u64) as u32
        );
        let expected = (u64::from(u32::MAX).wrapping_add(u64::from(u32::MAX)))
            .wrapping_mul(7)
            .wrapping_add(2u64.wrapping_mul(3))
            % VOCAB as u64;
        assert_eq!(next(&[u32::MAX, u32::MAX], None, 0), expected as u32);
        for pos in 0..8 {
            assert!(next(&[1, 2, 3], Some(sm), pos) < VOCAB);
        }
    }

    #[test]
    fn row_at_is_a_function_of_the_history() {
        let r = row_at(&[1, 2, 3], 51, 2);
        assert_eq!(r.token, 51);
        assert_eq!(r.logprob, -6.0 / 64.0);
        assert_eq!(r.count, 2);
        assert_eq!(&r.ids[..3], &[51, 52, 0]);
        assert_eq!(&r.logprobs[..3], &[-6.0 / 64.0, -6.0 / 64.0 - 1.0, 0.0]);
        assert_eq!(r.rank, 0);
        let wrap = row_at(&[1, 2, 3], 96, 3);
        assert_eq!(&wrap.ids[..3], &[96, 0, 1]);
        let zero = row_at(&[50], 7, 1);
        assert_eq!(zero.logprob, 0.0);
    }

    #[test]
    fn prefill_then_first_and_queue_advance_history() {
        let mut f = Fake::new();
        let mut s = stream(&[3, 4]);
        f.prefill(&mut s).unwrap();
        assert_eq!(s.fill_at.load(Ordering::Relaxed), 2);
        assert_eq!(s.cached, 0);
        assert_eq!(f.lanes.get(&Fake::key(&s)).unwrap().history, vec![3, 4]);
        let h = f.first(&mut s, 2).unwrap();
        assert_eq!(h, 0);
        assert_eq!(f.read(h).unwrap(), 55);
        let h2 = f.queue(&mut s, Feed::Handle(h), 3).unwrap();
        assert_eq!(f.read(h2).unwrap(), next(&[3, 4, 55], None, 3));
        assert_eq!(h2, 1);
        assert_eq!(f.lanes.get(&Fake::key(&s)).unwrap().history, vec![3, 4, 55]);
        let h3 = f.queue(&mut s, Feed::Value(9), 4).unwrap();
        assert_eq!(f.read(h3).unwrap(), next(&[3, 4, 55, 9], None, 4));
        assert_eq!(f.lanes.get(&Fake::key(&s)).unwrap().history, vec![3, 4, 55, 9]);
    }

    #[test]
    fn draft_holds_wrong_guesses_and_verify_walks_the_chain() {
        let mut f = Fake::new();
        let mut s = stream(&[3, 4]);
        f.prefill(&mut s).unwrap();
        let mut req = DraftRequest::new(&s, &[], 2, 3, 2);
        req.first = Some(Feed::Value(5));
        f.draft(&[req]).unwrap();
        assert_eq!(f.lanes.get(&Fake::key(&s)).unwrap().held, vec![93, 69]);

        let mut held = [0u32; 2];
        f.held(&s, &mut held).unwrap();
        assert_eq!(held, [93, 69]);
        let mut one = [0u32; 1];
        f.held(&s, &mut one).unwrap();
        assert_eq!(one, [93]);
        let mut too_many = [0u32; 3];
        assert_eq!(fake_error(f.held(&s, &mut too_many)), FakeError::NotHeld);

        let mut alts = [Alternative::default(); 2];
        assert_eq!(f.alternatives(&s, &mut alts).unwrap(), 0);
        f.ranked = true;
        assert_eq!(f.alternatives(&s, &mut alts).unwrap(), 2);
        assert_eq!(
            alts[0],
            Alternative {
                tokens: [93, 94, 95, 96],
                probs: [0.5, 0.2, 0.1, 0.1]
            }
        );
        assert_eq!(
            alts[1],
            Alternative {
                tokens: [69, 70, 71, 72],
                probs: [0.5, 0.2, 0.1, 0.1]
            }
        );

        let positions = [3u64, 4, 5];
        let w = Window::new(&s, 5, 2, &[], None, &positions);
        let mut sampled = [0u32; 3];
        let mut drafts = [0u32; 2];
        {
            let mut out = [Verified::new(&mut sampled, &mut drafts)];
            f.verify(&[w], &mut out).unwrap();
        }
        assert_eq!(drafts, [93, 69]);
        assert_eq!(sampled, [93, 68, 69]);
        assert_eq!(f.last_rows, 3);
        assert!(!f.last_sampled);
        assert_eq!(f.rounds, 1);
        assert_eq!(
            f.lanes.get(&Fake::key(&s)).unwrap().history,
            vec![3, 4, 5, 93, 69]
        );

        f.keep(&[Window::new(&s, 5, 2, &[], None, &positions)], &[&[0, 1]])
            .unwrap();
        assert_eq!(
            f.lanes.get(&Fake::key(&s)).unwrap().history,
            vec![3, 4, 5, 93]
        );

        // a draft whose position is not the new cache length + 1 is refused
        let mut bad = DraftRequest::new(&s, &[], 2, 9, 1);
        bad.first = Some(Feed::Value(5));
        assert_eq!(fake_error(f.draft(&[bad])), FakeError::PositionMismatch);
    }

    #[test]
    fn masks_restrict_first_and_verified_draws() {
        let mut f = Fake::new();
        let mut s = stream(&[3, 4]);
        f.prefill(&mut s).unwrap();
        let words = (VOCAB as usize + 31) / 32;
        let mut mask = vec![0u32; words];
        mask[50 / 32] |= 1 << (50 % 32);
        let h = f.first_masked(&mut s, 2, &mask).unwrap();
        assert_eq!(f.read(h).unwrap(), 50);

        let mut s2 = stream(&[3, 4]);
        f.prefill(&mut s2).unwrap();
        let h = f.first_masked(&mut s2, 2, &[]).unwrap();
        assert_eq!(f.read(h).unwrap(), 55);

        let mut s3 = stream(&[3, 4]);
        f.prefill(&mut s3).unwrap();
        let before = f.drawn.len();
        let no_mask = [0u32; 4];
        assert_eq!(
            fake_error(f.first_masked(&mut s3, 2, &no_mask)),
            FakeError::NoAllowedToken
        );
        assert_eq!(f.drawn.len(), before + 1);

        let positions = [3u64];
        let mut w = Window::new(&s2, 5, 0, &[], None, &positions);
        w.masks = &mask;
        let mut sampled = [0u32; 1];
        let mut drafts = [0u32; 0];
        {
            let mut out = [Verified::new(&mut sampled, &mut drafts)];
            f.verify(&[w], &mut out).unwrap();
        }
        assert_eq!(sampled, [50]);
    }

    #[test]
    fn logprob_rows_follow_the_target_distribution() {
        let mut f = Fake::new();
        let mut spec = Spec::default();
        spec.id = "s";
        spec.prompt = &[3, 4];
        spec.max_new = 4;
        spec.logprobs = Some(2);
        let mut s = Stream::init(spec);
        f.prefill(&mut s).unwrap();
        let first = f.first_row(&s).unwrap();
        assert_eq!(first.token, 55);
        assert_eq!(first.logprob, -7.0 / 64.0);
        assert_eq!(first.count, 2);
        assert_eq!(&first.ids[..2], &[55, 56]);
        assert_eq!(&first.logprobs[..2], &[-7.0 / 64.0, -7.0 / 64.0 - 1.0]);
        assert_eq!(first.ids[2], 0);

        let positions = [3u64, 4, 5];
        let w = Window::new(&s, 5, 0, &[7, 8], None, &positions);
        let mut sampled = [0u32; 3];
        let mut drafts = [0u32; 2];
        let mut rows = [Row::default(); 3];
        {
            let mut out = [Verified::with_rows(&mut sampled, &mut drafts, &mut rows)];
            f.verify(&[w], &mut out).unwrap();
        }
        assert_eq!(sampled, [93, 48, 10]);
        assert_eq!(drafts, [7, 8]);
        assert_eq!(rows[0].token, 93);
        assert_eq!(rows[0].logprob, -12.0 / 64.0);
        assert_eq!(&rows[0].ids[..2], &[93, 94]);
        assert_eq!(rows[1].token, 48);
        assert_eq!(rows[1].logprob, -19.0 / 64.0);
        assert_eq!(&rows[1].ids[..2], &[48, 49]);
        assert_eq!(rows[2].token, 10);
        assert_eq!(rows[2].logprob, -27.0 / 64.0);
        assert_eq!(&rows[2].ids[..2], &[10, 11]);
    }

    #[test]
    fn cycle_after_answers_the_probe_pattern() {
        let mut f = Fake::new();
        f.cycle_after = Some(2);
        f.probe_prompt = 2;
        f.pattern = vec![11, 12, 13];
        assert_eq!(f.target_next(&[1, 2], None, 0), next(&[1, 2], None, 0));
        assert_eq!(f.target_next(&[1, 2, 5, 6], None, 0), 11);
        assert_eq!(f.target_next(&[1, 2, 5, 6, 7], None, 0), 12);
        assert_eq!(f.target_next(&[1, 2, 5, 6, 7, 8], None, 0), 13);
        assert_eq!(f.target_next(&[1, 2, 5, 6, 7, 8, 9], None, 0), 11);
        assert_eq!(f.target_next(&[1, 2, 5, 91], None, 0), 92);
        assert_eq!(f.target_next(&[1, 2, 5, 91, 7], None, 0), 40);
        assert_eq!(f.target_next(&[1, 2, 5, 91, 7, 8], None, 0), 41);
        assert_eq!(f.target_next(&[1, 2, 5, 91, 7, 8, 9], None, 0), 42);
        assert_eq!(
            f.target_next(&[1, 2, 5, 91, 7, 8, 9, 10], None, 0),
            96
        );
        assert_eq!(
            f.target_next(&[1, 2, 5, 91, 7, 8, 9, 10, 11], None, 0),
            96
        );
        f.answer_cycles = true;
        assert_eq!(f.target_next(&[1, 2, 5, 91, 7], None, 0), 21);
        assert_eq!(f.target_next(&[1, 2, 5, 91, 7, 8], None, 0), 22);
        assert_eq!(f.target_next(&[1, 2, 5, 91, 7, 8, 9], None, 0), 23);
        assert_eq!(
            f.target_next(&[1, 2, 5, 91, 7, 8, 9, 10], None, 0),
            21
        );
    }

    #[test]
    fn stepped_prefill_runs_one_chunk_a_call() {
        let mut f = Fake::new().stepped();
        f.prefill_chunks = 3;
        let mut s = stream(&[1, 2, 3, 4]);
        assert!(f.has_prefill_step());
        assert!(!f.prefill_one());
        assert!(f.reports_fill());
        assert!(!f.prefill_step(&mut s).unwrap());
        assert_eq!(s.fill_at.load(Ordering::Relaxed), 1);
        assert!(!f.prefill_step(&mut s).unwrap());
        assert_eq!(s.fill_at.load(Ordering::Relaxed), 2);
        assert!(f.prefill_step(&mut s).unwrap());
        assert_eq!(s.fill_at.load(Ordering::Relaxed), 4);
        assert_eq!(f.prefill_count, 3);
        assert_eq!(f.lanes.get(&Fake::key(&s)).unwrap().history, vec![1, 2, 3, 4]);

        // the hook sees each chunk before the step's fill count advances
        let mut g = Fake::new().stepped();
        g.prefill_chunks = 2;
        let mut calls: Vec<(usize, u32)> = Vec::new();
        g.prefill_hook = Some(record_hook);
        g.prefill_hook_ctx = &mut calls as *mut Vec<(usize, u32)> as *mut c_void;
        let mut t = stream(&[1, 2, 3, 4]);
        assert!(!g.prefill_step(&mut t).unwrap());
        assert!(g.prefill_step(&mut t).unwrap());
        assert_eq!(calls, vec![(0, 0), (1, 2)]);
    }

    #[test]
    fn whole_prefill_hook_and_reports_fill() {
        let mut f = Fake::new();
        f.prefill_chunks = 2;
        let mut calls: Vec<(usize, u32)> = Vec::new();
        f.prefill_hook = Some(record_hook);
        f.prefill_hook_ctx = &mut calls as *mut Vec<(usize, u32)> as *mut c_void;
        let mut s = stream(&[1, 2, 3, 4]);
        f.prefill(&mut s).unwrap();
        assert_eq!(calls, vec![(0, 2), (1, 4)]);
        assert_eq!(f.prefill_count, 2);
        assert_eq!(s.fill_at.load(Ordering::Relaxed), 4);
        assert!(f.reports_fill());
        assert!(!f.has_prefill_step());
        assert!(!f.prefill_one());
        assert_eq!(
            backend_error(f.prefill_step(&mut s)),
            BackendError::NoPrefillSteps
        );
    }

    #[test]
    fn modes_expose_the_zig_vtable_hooks() {
        let whole = Fake::new().backend();
        assert_eq!(whole.mode, FakeMode::Whole);
        assert!(!whole.has_prefill_step());
        assert!(whole.has_features());
        assert!(!whole.prefill_one());

        let one = Fake::new().stepped_one();
        assert_eq!(one.mode, FakeMode::SteppedOne);
        assert!(one.has_prefill_step());
        assert!(one.prefill_one());
        assert!(one.has_features());

        let mut stepped = Fake::new().stepped();
        let mut s = stream(&[3, 4]);
        stepped.prefill(&mut s).unwrap();
        assert!(stepped.has_features());
        assert_eq!(
            backend_error(stepped.first_masked(&mut s, 2, &[])),
            BackendError::StructuresUnsupported
        );
        stepped.ranked = true;
        let mut alts = [Alternative::default(); 2];
        assert_eq!(stepped.alternatives(&s, &mut alts).unwrap(), 0);
        let mut out = [0u32; 2];
        assert_eq!(
            backend_error(stepped.held(&s, &mut out)),
            BackendError::HeldDraftsUnreadable
        );
        let features = stepped.features(&s, &[], 0, 2).unwrap();
        assert_eq!(features.rows, 2);

        let mut spec = Spec::default();
        spec.id = "l";
        spec.prompt = &[3, 4];
        spec.max_new = 1;
        spec.logprobs = Some(1);
        let mut ls = Stream::init(spec);
        stepped.prefill(&mut ls).unwrap();
        assert_eq!(stepped.first_row(&ls).unwrap().token, 55);
    }

    #[test]
    fn save_and_reuse_restore_the_kept_prefix() {
        let mut f = Fake::new();
        let mut early = stream(&[1, 2]);
        f.prefill(&mut early).unwrap();
        let saved = f.save(&early, 2).unwrap();
        assert_eq!(f.save(&early, 1).unwrap_err(), FakeError::NotAtMark);

        let mut marks: Vec<u32> = Vec::new();
        let mut spec = Spec::default();
        spec.id = "s2";
        spec.prompt = &[1, 2, 3, 4];
        spec.max_new = 1;
        spec.reuse = Reuse {
            saved: Some(saved),
            at: 2,
            marks: vec![3, 4],
            hook: Some(MarkHook {
                ptr: &mut marks as *mut Vec<u32> as *mut c_void,
                at: mark_hook,
            }),
        };
        let mut s = Stream::init(spec);
        f.prefill(&mut s).unwrap();
        assert_eq!(s.cached, 2);
        assert_eq!(
            f.lanes.get(&Fake::key(&s)).unwrap().history,
            vec![1, 2, 3, 4]
        );
        assert_eq!(marks, vec![3, 4]);
        assert_eq!(s.fill_at.load(Ordering::Relaxed), 4);
        f.drop(saved);

        // without a kept state the pass starts at zero
        let mut s3 = stream(&[1, 2]);
        f.prefill(&mut s3).unwrap();
        assert_eq!(s3.cached, 0);
        assert_eq!(f.lanes.get(&Fake::key(&s3)).unwrap().history, vec![1, 2]);
    }

    #[test]
    fn refusals_and_failures_match_the_fake_target() {
        let mut f = Fake::new();
        f.refuse_sampled = true;
        let mut sampled = Stream::init(Spec {
            id: "a",
            prompt: &[1],
            max_new: 1,
            sampling: Some(Sampling::new(1)),
            ..Spec::default()
        });
        assert_eq!(
            fake_error(f.prefill(&mut sampled)),
            FakeError::SamplingRefused
        );
        f.refuse_sampled = false;

        let mut s1 = stream(&[1]);
        let mut s2 = stream(&[2]);
        f.refuse_full = 1;
        f.prefill(&mut s1).unwrap();
        assert_eq!(fake_error(f.prefill(&mut s2)), FakeError::ContextFull);
        assert_eq!(f.refuse_full, 0);
        f.prefill(&mut s2).unwrap();

        let mut g = Fake::new();
        g.memory_lanes = Some(1);
        let mut a = stream(&[1]);
        let mut b = stream(&[2]);
        g.prefill(&mut a).unwrap();
        assert_eq!(fake_error(g.prefill(&mut b)), FakeError::LaneMemory);
        g.prefill(&mut a).unwrap();

        let mut h = Fake::new();
        let mut hs = stream(&[1, 2]);
        h.prefill(&mut hs).unwrap();
        let positions = [3u64];
        let w = Window::new(&hs, 5, 0, &[], None, &positions);
        let mut sampled = [0u32; 1];
        let mut drafts = [0u32; 0];
        h.fail_round = Some(1);
        {
            let mut out = [Verified::new(&mut sampled, &mut drafts)];
            assert_eq!(
                fake_error(h.verify(&[w], &mut out)),
                FakeError::GpuFailed
            );
        }
        assert_eq!(h.rounds, 1);
        assert!(h.lanes.get(&Fake::key(&hs)).unwrap().rows.is_empty());
        h.fail_round = None;
        {
            let mut out = [Verified::new(&mut sampled, &mut drafts)];
            h.verify(&[w], &mut out).unwrap();
        }
        assert_eq!(h.rounds, 2);
        assert_eq!(sampled, [next(&[1, 2, 5], None, 3)]);
    }

    #[test]
    fn cancellation_and_yield_stop_the_prompt_pass() {
        let mut f = Fake::new();
        let mut spec = Spec::default();
        spec.id = "c";
        spec.prompt = &[1, 2];
        spec.max_new = 1;
        spec.cancel_check = Some(CancelCheck {
            ptr: std::ptr::null_mut(),
            check: always_cancel,
        });
        let mut s = Stream::init(spec);
        assert_eq!(fake_error(f.prefill(&mut s)), FakeError::Cancelled);

        let mut g = Fake::new();
        let mut spec = Spec::default();
        spec.id = "y";
        spec.prompt = &[1, 2];
        spec.max_new = 1;
        spec.yield_check = Some(CancelCheck {
            ptr: std::ptr::null_mut(),
            check: always_cancel,
        });
        let mut s = Stream::init(spec);
        assert_eq!(fake_error(g.prefill(&mut s)), FakeError::Yielded);
    }

    #[test]
    fn features_read_the_history_rows() {
        let mut f = Fake::new();
        let mut s = stream(&[1, 2, 3]);
        f.prefill(&mut s).unwrap();
        assert_eq!(fake_error(f.features(&s, &[], 0, 4)), FakeError::RowsNotHeld);
        let got = f.features(&s, &[], 1, 2).unwrap();
        assert_eq!(got.offset, 4);
        assert_eq!(got.rows, 2);
        assert_eq!(got.row_bytes, 4);
        assert_eq!(got.space, Space::Host);
        assert_eq!(got.device, 0);
        assert_eq!(got.dtype, Dtype::U32);
        assert_eq!(got.ready, Fence::None);
        assert_eq!(
            got.buffer,
            f.lanes.get(&Fake::key(&s)).unwrap().history.as_ptr() as u64
        );
        let whole = f.features(&s, &[49], 0, 2).unwrap();
        assert_eq!(whole.offset, 0);
    }

    #[test]
    fn release_frees_a_lane_and_deinit_clears_the_target() {
        let mut f = Fake::new();
        let mut s = stream(&[1, 2]);
        f.prefill(&mut s).unwrap();
        assert_eq!(f.lanes.len(), 1);
        let h = f.first(&mut s, 2).unwrap();
        assert_eq!(f.drawn.len(), 1);
        f.release(&mut s);
        assert!(f.lanes.is_empty());
        assert_eq!(f.read(h).unwrap(), next(&[1, 2], None, 2));
        f.prefill(&mut s).unwrap();
        f.deinit();
        assert!(f.lanes.is_empty());
        assert!(f.drawn.is_empty());
        assert_eq!(
            fake_error(f.first(&mut s, 2)),
            FakeError::UnknownStream
        );
    }

    #[test]
    fn fixed_clock_steps_through_its_table() {
        let mut c = FixedClock::default();
        assert_eq!(c.calls, 0);
        assert_eq!(c.elapsed_ms(Mark::Cost), 6.5);
        assert_eq!(c.calls, 1);
        assert_eq!(c.elapsed_ms(Mark::Overhead), 7.0);
        assert_eq!(c.calls, 2);
        c.clock().start();
        assert_eq!(c.elapsed_ms(Mark::Cost), 6.0 + 3.0 * 0.5);
        assert_eq!(c.calls, 3);
    }
}
