//! Port of `ref/lanes/drafted.zig`.
//!
//! A target backend with an external drafter in front; deinit releases no stream, so callers release first.

use std::collections::HashMap;
use std::fmt;

use crate::backend::{
    Backend, BackendResult, DraftRequest, Feed, Verified, Window,
};
use crate::config::Model;
use crate::drafter::{Absorb, Drafter, Hold};
use crate::stream::Stream;

/// Errors the wrapper raises around the drafter's contract (Zig's ad-hoc error tags).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftedError {
    MixedDrafts,
    NotDrafting,
    WindowMismatch,
    TreesNotBuilt,
    NoFirstToken,
}

impl fmt::Display for DraftedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DraftedError::MixedDrafts => f.write_str("mixed drafts"),
            DraftedError::NotDrafting => f.write_str("stream is not drafting"),
            DraftedError::WindowMismatch => f.write_str("window mismatch"),
            DraftedError::TreesNotBuilt => f.write_str("trees not built"),
            DraftedError::NoFirstToken => f.write_str("no first token"),
        }
    }
}

impl std::error::Error for DraftedError {}

/// What the wrapper knows of a drafting stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Lane {
    /// The drafter has absorbed the row before the next draft (it can draft).
    pub rows: bool,
    /// Drafts the next verify takes as fillers instead (a prompt restored whole: no row to draft from).
    pub filler: u32,
}

/// One window saved from the last verify: its stream identity and, for a held window, its slot in `Drafted.tokens`.
///
/// Zig stored the whole `Window` list; the borrowed slices of the round loop are rebuilt from the matching `keep`
/// call, so only the stream pointer and the held slot are kept here.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SavedWindow {
    pub stream: usize,
    pub slot: Option<(usize, usize)>,
}

fn stream_key(s: &Stream) -> usize {
    s as *const Stream as usize
}

pub struct Drafted<'a> {
    pub target: &'a mut dyn Backend,
    pub drafter: &'a mut dyn Drafter,
    /// Streams the drafter has opened.
    pub lanes: HashMap<usize, Lane>,
    /// The last verify's windows: stream identity and held-token slot.
    pub windows: Vec<SavedWindow>,
    /// Held drafts, back to back (the slots of the saved windows).
    pub tokens: Vec<u32>,
    /// Each draft request's first token, when it was a host value read from a handle.
    pub firsts: Vec<u32>,
}

impl<'a> Drafted<'a> {
    /// The wrapper, with the target told the drafter's taps before any forward.
    pub fn init(
        target: &'a mut dyn Backend,
        drafter: &'a mut dyn Drafter,
    ) -> BackendResult<Drafted<'a>> {
        target.prepare_features(drafter.taps())?;
        Ok(Drafted {
            target,
            drafter,
            lanes: HashMap::new(),
            windows: Vec::new(),
            tokens: Vec::new(),
            firsts: Vec::new(),
        })
    }

    pub fn deinit(&mut self) {
        self.lanes.clear();
        self.windows.clear();
        self.tokens.clear();
        self.firsts.clear();
    }

    pub fn backend(&mut self) -> &mut dyn Backend {
        self
    }

    /// The target's facts with the drafter's depth, step cost, prior, plain guard and batching; chains drafted late.
    pub fn facts(&self, target: Model) -> Model {
        let d = self.drafter.facts();
        let cap = if target.exact_width > 1 { target.exact_width - 1 } else { 0 };
        let mut m = target;
        m.mtp = true;
        m.speculate = true;
        m.speculate_early = false;
        m.drafts = d.depth.min(cap);
        m.mtp_step_ms = d.step_ms;
        m.draft_prior = d.prior.to_vec();
        m.plain_guard = d.plain_guard;
        m.draft_streams = d.batched;
        m.draft_probabilities = false;
        m.head_trees = false;
        m
    }

    /// Device bytes an admitted stream takes: the target's own and the drafter's for the same stream.
    pub fn stream_bytes(&self, target: usize) -> usize {
        target + self.drafter.facts().stream_bytes
    }

    fn drop_stream(&mut self, s: &mut Stream) {
        if self.lanes.remove(&stream_key(s)).is_some() {
            self.drafter.release(s);
        }
        self.target.release(s);
    }

    /// The target's prompt pass, then the drafter absorbs its rows but the last; a later failure releases both.
    fn prefill_drafted(&mut self, s: &mut Stream) -> BackendResult<()> {
        self.drafter.open(s)?;
        // before open the map had room: a stream opened is always one the wrapper releases
        self.lanes.insert(stream_key(s), Lane::default());
        let ids = s.prompt();
        let from = s.cached as usize;
        if ids.len() < from + 2 {
            return Ok(());
        }
        let n = (ids.len() - 1 - from) as u32;
        let taps = self.drafter.taps();
        let f = self.target.features(s, taps, from as u64, n)?;
        self.drafter.absorb(&[Absorb {
            stream: s,
            features: f,
            start: from as u64,
            follow: &ids[from + 1..],
        }])?;
        Ok(())
    }
}

impl<'a> Backend for Drafted<'a> {
    fn prefill(&mut self, s: &mut Stream) -> BackendResult<()> {
        self.target.prefill(s)?;
        if !s.drafts {
            return Ok(());
        }
        let result = self.prefill_drafted(s);
        if result.is_err() {
            self.drop_stream(s);
        }
        result
    }

    fn first(&mut self, s: &mut Stream, position: u64) -> BackendResult<u64> {
        self.target.first(s, position)
    }

    fn first_masked(
        &mut self,
        s: &mut Stream,
        position: u64,
        mask: &[u32],
    ) -> BackendResult<u64> {
        self.target.first_masked(s, position, mask)
    }

    fn queue(&mut self, s: &mut Stream, feed: Feed, position: u64) -> BackendResult<u64> {
        self.target.queue(s, feed, position)
    }

    fn read(&mut self, handle: u64) -> BackendResult<u32> {
        self.target.read(handle)
    }

    /// Held drafts reach the target as host tokens, all streams read back in one call (fillers: the pending token).
    fn verify(
        &mut self,
        windows: &[Window<'_>],
        out: &mut [Verified<'_>],
    ) -> BackendResult<()> {
        let Self { target, drafter, lanes, windows: saved, tokens, .. } = self;
        saved.clear();
        saved.reserve(windows.len());
        for w in windows {
            saved.push(SavedWindow { stream: stream_key(w.stream), slot: None });
        }
        let mut total: usize = 0;
        for w in windows {
            if w.held > 0 && !w.tokens.is_empty() {
                return Err(DraftedError::MixedDrafts.into());
            }
            total += w.held as usize;
        }
        if total == 0 {
            return target.verify(windows, out);
        }
        tokens.resize(total, 0);
        let mut streams: Vec<&Stream> = Vec::new();
        let mut spans: Vec<(usize, usize, usize)> = Vec::new(); // window index, offset, length
        let mut at: usize = 0;
        for (i, w) in windows.iter().enumerate() {
            if w.held == 0 {
                continue;
            }
            let len = w.held as usize;
            let off = at;
            at += len;
            let lane = lanes.get_mut(&stream_key(w.stream)).ok_or(DraftedError::NotDrafting)?;
            saved[i].slot = Some((off, len));
            if lane.filler > 0 {
                tokens[off..off + len].fill(w.pending);
                lane.filler = 0;
                continue;
            }
            streams.push(w.stream);
            spans.push((i, off, len));
        }
        if !streams.is_empty() {
            let mut outs: Vec<&mut [u32]> = Vec::with_capacity(spans.len());
            let mut rest: &mut [u32] = &mut tokens[..];
            let mut cursor: usize = 0;
            for &(_, off, len) in &spans {
                let (_, tail) = rest.split_at_mut(off - cursor);
                let (slot, tail) = tail.split_at_mut(len);
                outs.push(slot);
                rest = tail;
                cursor = off + len;
            }
            drafter.held(&streams, &mut outs)?;
        }
        let mut built: Vec<Window<'_>> = Vec::with_capacity(windows.len());
        for (i, w) in windows.iter().enumerate() {
            let (held, toks) = match saved[i].slot {
                Some((off, len)) => (0u32, &tokens[off..off + len]),
                None => (w.held, w.tokens),
            };
            built.push(Window {
                stream: w.stream,
                pending: w.pending,
                held,
                tokens: toks,
                parents: w.parents,
                positions: w.positions,
                early: w.early,
                masks: w.masks,
            });
        }
        target.verify(&built, out)
    }

    /// The target keeps from the windows it verified (host tokens): the round loop's, position for position.
    fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> BackendResult<()> {
        if windows.len() != self.windows.len() {
            return Err(DraftedError::WindowMismatch.into());
        }
        for (w, saved) in windows.iter().zip(&self.windows) {
            if stream_key(w.stream) != saved.stream {
                return Err(DraftedError::WindowMismatch.into());
            }
        }
        let Self { target, windows: saved, tokens, .. } = self;
        let mut built: Vec<Window<'_>> = Vec::with_capacity(windows.len());
        for (w, saved) in windows.iter().zip(saved.iter()) {
            let (held, toks) = match saved.slot {
                Some((off, len)) => (0u32, &tokens[off..off + len]),
                None => (w.held, w.tokens),
            };
            built.push(Window {
                stream: w.stream,
                pending: w.pending,
                held,
                tokens: toks,
                parents: w.parents,
                positions: w.positions,
                early: w.early,
                masks: w.masks,
            });
        }
        target.keep(&built, paths)
    }

    /// One absorb for every request's kept rows, then one hold for every request that wants drafts and can draft.
    fn draft(&mut self, requests: &[DraftRequest<'_>]) -> BackendResult<()> {
        let Self { target, drafter, lanes, firsts, .. } = self;
        firsts.resize(requests.len(), 0);
        // The absorbs borrow tokens from `firsts`; resizing is done, so the entries stay put.
        let firsts_ptr = firsts.as_mut_ptr();
        let mut absorbs: Vec<Absorb<'_>> = Vec::new();
        let mut holds: Vec<Hold<'_>> = Vec::new();
        for (i, r) in requests.iter().enumerate() {
            if r.lanes.is_some() {
                return Err(DraftedError::TreesNotBuilt.into());
            }
            let lane = lanes.get_mut(&stream_key(r.stream)).ok_or(DraftedError::NotDrafting)?;
            lane.filler = 0; // a new request supersedes fillers a copy round left unused
            let pending: u32;
            if let Some(rows) = r.rows {
                for (j, &row) in rows.iter().enumerate() {
                    if row != j as u32 {
                        return Err(DraftedError::TreesNotBuilt.into());
                    }
                }
                let n = rows.len();
                let taps = drafter.taps();
                let f = target.features(r.stream, taps, r.start, n as u32)?;
                absorbs.push(Absorb {
                    stream: r.stream,
                    features: f,
                    start: r.start,
                    follow: &r.follow[..n],
                });
                pending = r.follow[n - 1];
                lane.rows = true;
            } else {
                let feed = r.first.ok_or(DraftedError::NoFirstToken)?;
                let tok = match feed {
                    Feed::Handle(h) => target.read(h)?,
                    Feed::Value(v) => v,
                };
                unsafe { *firsts_ptr.add(i) = tok };
                pending = tok;
                let last = r.stream.prompt_len - 1;
                if (r.stream.cached as usize) <= last {
                    // the pass computed the prompt's last row (not restored whole)
                    let taps = drafter.taps();
                    let f = target.features(r.stream, taps, last as u64, 1)?;
                    let follow = unsafe { std::slice::from_raw_parts(firsts_ptr.add(i), 1) };
                    absorbs.push(Absorb {
                        stream: r.stream,
                        features: f,
                        start: last as u64,
                        follow,
                    });
                    lane.rows = true;
                }
            }
            if r.depth == 0 {
                continue;
            }
            if !lane.rows {
                // nothing to draft from yet: fillers this round, the drafter from the next
                lane.filler = r.depth;
                continue;
            }
            holds.push(Hold {
                stream: r.stream,
                pending,
                position: r.position,
                depth: r.depth,
            });
        }
        if !absorbs.is_empty() {
            drafter.absorb(&absorbs)?;
        }
        if !holds.is_empty() {
            drafter.hold(&holds)?;
        }
        Ok(())
    }

    fn release(&mut self, s: &mut Stream) {
        self.drop_stream(s);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{BackendError, DraftRequest, Dtype, Features, Space};
    use crate::drafter::{Drafter, Facts};
    use crate::stream::Spec;
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::rc::Rc;

    /// A target that records what it was asked and holds `Features` as fixed `u32` rows.
    struct Target {
        prefill_calls: u32,
        releases: u32,
        first_handle: u64,
        read_value: u32,
        fail_features: bool,
        feature_rows: [u32; 64],
        features_calls: Vec<(u64, u32)>,
        verify_calls: Vec<Vec<(u32, Vec<u32>)>>, // per verify: each window's (held, tokens)
        keep_calls: Vec<Vec<(u32, Vec<u32>)>>,
        keep_paths: Vec<Vec<u32>>,
        prepared_taps: Vec<u32>,
        first_masked_calls: u32,
    }

    impl Target {
        fn new() -> Target {
            Target {
                prefill_calls: 0,
                releases: 0,
                first_handle: 1,
                read_value: 77,
                fail_features: false,
                feature_rows: [0; 64],
                features_calls: Vec::new(),
                verify_calls: Vec::new(),
                keep_calls: Vec::new(),
                keep_paths: Vec::new(),
                prepared_taps: Vec::new(),
                first_masked_calls: 0,
            }
        }
    }

    impl Backend for Target {
        fn prefill(&mut self, _s: &mut Stream) -> BackendResult<()> {
            self.prefill_calls += 1;
            Ok(())
        }

        fn first(&mut self, _s: &mut Stream, _position: u64) -> BackendResult<u64> {
            Ok(self.first_handle)
        }

        fn queue(&mut self, _s: &mut Stream, _feed: Feed, _position: u64) -> BackendResult<u64> {
            Ok(0)
        }

        fn read(&mut self, _handle: u64) -> BackendResult<u32> {
            Ok(self.read_value)
        }

        fn verify(
            &mut self,
            windows: &[Window<'_>],
            out: &mut [Verified<'_>],
        ) -> BackendResult<()> {
            self.verify_calls.push(
                windows.iter().map(|w| (w.held, w.tokens.to_vec())).collect(),
            );
            for (w, o) in windows.iter().zip(out.iter_mut()) {
                if w.tokens.len() > 0 {
                    let start = w.held as usize;
                    o.drafts[start..start + w.tokens.len()].copy_from_slice(w.tokens);
                }
            }
            if let Some(o) = out.first_mut() {
                if !o.sampled.is_empty() {
                    o.sampled[0] = 99;
                }
            }
            Ok(())
        }

        fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> BackendResult<()> {
            self.keep_calls.push(
                windows.iter().map(|w| (w.held, w.tokens.to_vec())).collect(),
            );
            self.keep_paths = paths.iter().map(|p| p.to_vec()).collect();
            Ok(())
        }

        fn draft(&mut self, _requests: &[DraftRequest<'_>]) -> BackendResult<()> {
            Ok(())
        }

        fn prepare_features(&mut self, taps: &[u32]) -> BackendResult<()> {
            self.prepared_taps = taps.to_vec();
            Ok(())
        }

        fn has_features(&self) -> bool {
            true
        }

        fn features(
            &mut self,
            _s: &Stream,
            _taps: &[u32],
            start: u64,
            count: u32,
        ) -> BackendResult<Features> {
            if self.fail_features {
                return Err(BackendError::NoFeatures.into());
            }
            self.features_calls.push((start, count));
            for i in 0..count as usize {
                self.feature_rows[i] = (start + i as u64) as u32 + 1000;
            }
            Ok(Features {
                buffer: self.feature_rows.as_ptr() as u64,
                offset: 0,
                rows: count,
                row_bytes: 4,
                space: Space::Host,
                device: 0,
                dtype: Dtype::U32,
                ready: crate::backend::Fence::None,
            })
        }

        fn first_masked(
            &mut self,
            _s: &mut Stream,
            _position: u64,
            _mask: &[u32],
        ) -> BackendResult<u64> {
            self.first_masked_calls += 1;
            Ok(self.first_handle)
        }

        fn release(&mut self, _s: &mut Stream) {
            self.releases += 1;
        }
    }

    /// A `Target` shared with the test so assertions can read its counters while `Drafted` borrows it.
    struct SharedTarget(Rc<RefCell<Target>>);

    impl Backend for SharedTarget {
        fn prefill(&mut self, s: &mut Stream) -> BackendResult<()> {
            self.0.borrow_mut().prefill(s)
        }
        fn first(&mut self, s: &mut Stream, p: u64) -> BackendResult<u64> {
            self.0.borrow_mut().first(s, p)
        }
        fn queue(&mut self, s: &mut Stream, f: Feed, p: u64) -> BackendResult<u64> {
            self.0.borrow_mut().queue(s, f, p)
        }
        fn read(&mut self, h: u64) -> BackendResult<u32> {
            self.0.borrow_mut().read(h)
        }
        fn verify(
            &mut self,
            w: &[Window<'_>],
            o: &mut [Verified<'_>],
        ) -> BackendResult<()> {
            self.0.borrow_mut().verify(w, o)
        }
        fn keep(&mut self, w: &[Window<'_>], p: &[&[u32]]) -> BackendResult<()> {
            self.0.borrow_mut().keep(w, p)
        }
        fn draft(&mut self, r: &[DraftRequest<'_>]) -> BackendResult<()> {
            self.0.borrow_mut().draft(r)
        }
        fn prepare_features(&mut self, taps: &[u32]) -> BackendResult<()> {
            self.0.borrow_mut().prepare_features(taps)
        }
        fn has_features(&self) -> bool {
            true
        }
        fn features(
            &mut self,
            s: &Stream,
            taps: &[u32],
            start: u64,
            count: u32,
        ) -> BackendResult<Features> {
            self.0.borrow_mut().features(s, taps, start, count)
        }
        fn first_masked(
            &mut self,
            s: &mut Stream,
            p: u64,
            m: &[u32],
        ) -> BackendResult<u64> {
            self.0.borrow_mut().first_masked(s, p, m)
        }
        fn release(&mut self, s: &mut Stream) {
            self.0.borrow_mut().release(s)
        }
    }

    struct Head {
        taps: [u32; 3],
        facts: Facts<'static>,
        fail_open: bool,
        fail_absorb: bool,
        opens: u32,
        absorbs: u32,
        holds: u32,
        helds: u32,
        releases: u32,
        open_keys: Vec<usize>,
        absorb_calls: Vec<(u64, u32, Vec<u32>)>, // start, rows, follow
        hold_calls: Vec<(u32, u64, u32)>,         // pending, position, depth
        drafts: HashMap<usize, Vec<u32>>,
    }

    impl Head {
        fn new() -> Head {
            Head {
                taps: [44, 47, 49],
                facts: Facts::default(),
                fail_open: false,
                fail_absorb: false,
                opens: 0,
                absorbs: 0,
                holds: 0,
                helds: 0,
                releases: 0,
                open_keys: Vec::new(),
                absorb_calls: Vec::new(),
                hold_calls: Vec::new(),
                drafts: HashMap::new(),
            }
        }
    }

    impl Drafter for Head {
        fn taps(&self) -> &[u32] {
            &self.taps
        }

        fn facts(&self) -> Facts<'_> {
            self.facts
        }

        fn open(&mut self, s: &mut Stream) -> BackendResult<()> {
            self.opens += 1;
            if self.fail_open {
                return Err("injected".into());
            }
            let key = stream_key(s);
            if self.open_keys.contains(&key) {
                return Err("opened twice".into());
            }
            self.open_keys.push(key);
            Ok(())
        }

        fn absorb(&mut self, items: &[Absorb<'_>]) -> BackendResult<()> {
            self.absorbs += 1;
            if self.fail_absorb {
                return Err("injected".into());
            }
            for it in items {
                let f = it.features;
                if f.space != Space::Host || f.dtype != Dtype::U32 || f.row_bytes != 4 {
                    return Err("bad features".into());
                }
                if it.follow.len() != f.rows as usize {
                    return Err("bad follow".into());
                }
                let rows = unsafe {
                    std::slice::from_raw_parts(f.buffer as *const u32, f.rows as usize)
                };
                for i in 0..f.rows as usize {
                    self.drafts
                        .entry(stream_key(it.stream))
                        .or_default()
                        .push(rows[i]);
                }
                self.absorb_calls.push((it.start, f.rows, it.follow.to_vec()));
            }
            Ok(())
        }

        fn hold(&mut self, items: &[Hold<'_>]) -> BackendResult<()> {
            self.holds += 1;
            for it in items {
                let key = stream_key(it.stream);
                let mut held = Vec::new();
                for j in 0..it.depth {
                    held.push(it.pending + 1 + j);
                }
                self.drafts.insert(key, held);
                self.hold_calls.push((it.pending, it.position, it.depth));
            }
            Ok(())
        }

        fn held(&mut self, streams: &[&Stream], out: &mut [&mut [u32]]) -> BackendResult<()> {
            self.helds += 1;
            for (s, o) in streams.iter().zip(out.iter_mut()) {
                let got = self
                    .drafts
                    .get(&stream_key(s))
                    .ok_or_else(|| -> Box<dyn std::error::Error> { "unknown stream".into() })?;
                if got.len() < o.len() {
                    return Err("too few drafts".into());
                }
                o.copy_from_slice(&got[..o.len()]);
            }
            Ok(())
        }

        fn release(&mut self, s: &mut Stream) {
            self.releases += 1;
            self.open_keys.retain(|&k| k != stream_key(s));
            self.drafts.remove(&stream_key(s));
        }
    }

    /// A `Head` shared with the test so assertions can read its counters while `Drafted` borrows it.
    struct SharedHead {
        inner: Rc<RefCell<Head>>,
        taps: [u32; 3],
    }

    impl SharedHead {
        fn new(inner: Rc<RefCell<Head>>) -> SharedHead {
            let taps = inner.borrow().taps;
            SharedHead { inner, taps }
        }
    }

    impl Drafter for SharedHead {
        fn taps(&self) -> &[u32] {
            &self.taps
        }

        fn facts(&self) -> Facts<'_> {
            self.inner.borrow().facts
        }

        fn open(&mut self, s: &mut Stream) -> BackendResult<()> {
            self.inner.borrow_mut().open(s)
        }

        fn absorb(&mut self, items: &[Absorb<'_>]) -> BackendResult<()> {
            self.inner.borrow_mut().absorb(items)
        }

        fn hold(&mut self, items: &[Hold<'_>]) -> BackendResult<()> {
            self.inner.borrow_mut().hold(items)
        }

        fn held(&mut self, streams: &[&Stream], out: &mut [&mut [u32]]) -> BackendResult<()> {
            self.inner.borrow_mut().held(streams, out)
        }

        fn release(&mut self, s: &mut Stream) {
            self.inner.borrow_mut().release(s)
        }
    }

    fn spec<'a>(prompt: &'a [u32], drafts: bool) -> Spec<'a> {
        Spec { id: "s", prompt, max_new: 16, eos: &[96], drafts, ..Default::default() }
    }

    struct Fixture {
        target: Rc<RefCell<Target>>,
        head: Rc<RefCell<Head>>,
        target_backend: SharedTarget,
        head_drafter: SharedHead,
    }

    impl Fixture {
        fn new() -> Fixture {
            let target = Rc::new(RefCell::new(Target::new()));
            let head = Rc::new(RefCell::new(Head::new()));
            let target_backend = SharedTarget(Rc::clone(&target));
            let head_drafter = SharedHead::new(Rc::clone(&head));
            Fixture { target, head, target_backend, head_drafter }
        }

    }

    fn wrap<'a>(
        target_backend: &'a mut SharedTarget,
        head_drafter: &'a mut SharedHead,
    ) -> Drafted<'a> {
        Drafted::init(target_backend, head_drafter).unwrap()
    }

    #[test]
    fn the_depth_rule_reads_the_drafters_facts_not_the_targets() {
        static PRIOR: [f64; 3] = [0.7, 0.5, 0.3];
        let mut f = Fixture::new();
        f.head.borrow_mut().facts = Facts {
            depth: 3,
            step_ms: 1.25,
            prior: &PRIOR,
            plain_guard: true,
            batched: true,
            stream_bytes: 0,
        };
        let wrapped = wrap(&mut f.target_backend, &mut f.head_drafter);
        let mut t = Model::default();
        t.exact_width = 16;
        t.mtp_step_ms = 0.1;
        t.plain_guard = false;
        t.draft_streams = false;
        let m = wrapped.facts(t);
        assert_eq!(m.mtp_step_ms, 1.25);
        assert!(m.mtp && m.speculate && !m.speculate_early);
        assert!(m.plain_guard && m.draft_streams);
        assert_eq!(m.draft_prior, PRIOR);
        assert_eq!(m.drafts, 3);
        assert!(!m.draft_probabilities && !m.head_trees);
        assert_eq!(wrapped.stream_bytes(1000), 1000);
        f.head.borrow_mut().facts.stream_bytes = 4096;
        assert_eq!(wrapped.stream_bytes(1000), 1000 + 4096);
    }

    #[test]
    fn facts_caps_drafts_by_the_targets_exact_width() {
        let mut f = Fixture::new();
        f.head.borrow_mut().facts = Facts { depth: 8, step_ms: 0.5, ..Default::default() };
        let wrapped = wrap(&mut f.target_backend, &mut f.head_drafter);
        let mut t = Model::default();
        t.exact_width = 1;
        assert_eq!(wrapped.facts(t.clone()).drafts, 0);
        t.exact_width = 4;
        assert_eq!(wrapped.facts(t).drafts, 3);
    }

    #[test]
    fn init_tells_the_target_the_drafters_taps_before_any_forward() {
        let mut f = Fixture::new();
        let _wrapped = wrap(&mut f.target_backend, &mut f.head_drafter);
        assert_eq!(f.target.borrow().prepared_taps, vec![44, 47, 49]);
    }

    #[test]
    fn prefill_opens_the_drafter_and_absorbs_the_prompt_but_its_last_row() {
        let mut f = Fixture::new();
        let mut wrapped = wrap(&mut f.target_backend, &mut f.head_drafter);
        let prompt = [3, 1, 4, 1, 5];
        let mut s = Stream::init(spec(&prompt, true));
        wrapped.prefill(&mut s).unwrap();
        assert_eq!(f.target.borrow().prefill_calls, 1);
        assert_eq!(f.head.borrow().opens, 1);
        assert_eq!(wrapped.lanes.len(), 1);
        assert_eq!(f.head.borrow().absorb_calls.len(), 1);
        let (start, rows, follow) = &f.head.borrow().absorb_calls[0];
        assert_eq!(*start, 0);
        assert_eq!(*rows, 4);
        assert_eq!(follow, &prompt[1..]);
        assert_eq!(f.target.borrow().features_calls, vec![(0, 4)]);
        let key = stream_key(&s);
        assert_eq!(f.head.borrow().drafts[&key], vec![1000, 1001, 1002, 1003]);
        s.deinit();
    }

    #[test]
    fn a_restored_prompt_starts_past_its_kept_prefix() {
        let mut f = Fixture::new();
        let mut wrapped = wrap(&mut f.target_backend, &mut f.head_drafter);
        let prompt = [3, 1, 4, 1, 5, 9];
        let mut s = Stream::init(spec(&prompt, true));
        s.cached = 4;
        wrapped.prefill(&mut s).unwrap();
        assert_eq!(f.target.borrow().features_calls, vec![(4, 1)]);
        let (start, rows, follow) = &f.head.borrow().absorb_calls[0];
        assert_eq!((*start, *rows), (4, 1));
        assert_eq!(follow, &[9]);
        s.deinit();
    }

    #[test]
    fn a_short_prompt_opens_the_drafter_without_absorbing() {
        let mut f = Fixture::new();
        let mut wrapped = wrap(&mut f.target_backend, &mut f.head_drafter);
        let mut s = Stream::init(spec(&[1], true));
        wrapped.prefill(&mut s).unwrap();
        assert_eq!(f.head.borrow().opens, 1);
        assert_eq!(wrapped.lanes.len(), 1);
        assert!(f.head.borrow().absorb_calls.is_empty());
        assert!(f.target.borrow().features_calls.is_empty());
        s.deinit();
    }

    #[test]
    fn drafts_off_never_reach_the_drafter() {
        let mut f = Fixture::new();
        let mut wrapped = wrap(&mut f.target_backend, &mut f.head_drafter);
        let mut s = Stream::init(spec(&[1, 2, 3], false));
        wrapped.prefill(&mut s).unwrap();
        assert_eq!(f.target.borrow().prefill_calls, 1);
        let h = f.head.borrow();
        assert_eq!((h.opens, h.absorbs, h.holds, h.helds, h.releases), (0, 0, 0, 0, 0));
        drop(h);
        assert!(wrapped.lanes.is_empty());
        s.deinit();
    }

    #[test]
    fn every_failure_around_the_prompt_pass_cleans_up_once() {
        // open fails: the target is released, the drafter was never opened so it is not released
        {
            let mut f = Fixture::new();
            f.head.borrow_mut().fail_open = true;
            let mut wrapped = wrap(&mut f.target_backend, &mut f.head_drafter);
            let mut s = Stream::init(spec(&[3, 1, 4, 1, 5], true));
            assert!(wrapped.prefill(&mut s).is_err());
            assert_eq!((f.target.borrow().releases, f.head.borrow().releases), (1, 0));
            assert!(wrapped.lanes.is_empty());
            s.deinit();
        }
        // absorb fails: both are released once
        {
            let mut f = Fixture::new();
            f.head.borrow_mut().fail_absorb = true;
            let mut wrapped = wrap(&mut f.target_backend, &mut f.head_drafter);
            let mut s = Stream::init(spec(&[3, 1, 4, 1, 5], true));
            assert!(wrapped.prefill(&mut s).is_err());
            assert_eq!((f.target.borrow().releases, f.head.borrow().releases), (1, 1));
            assert!(wrapped.lanes.is_empty());
            s.deinit();
        }
        // features absent: both are released once and the target's error propagates
        {
            let mut f = Fixture::new();
            f.target.borrow_mut().fail_features = true;
            let mut wrapped = wrap(&mut f.target_backend, &mut f.head_drafter);
            let mut s = Stream::init(spec(&[3, 1, 4, 1, 5], true));
            let err = wrapped.prefill(&mut s).unwrap_err();
            assert_eq!(err.downcast_ref::<BackendError>(), Some(&BackendError::NoFeatures));
            assert_eq!((f.target.borrow().releases, f.head.borrow().releases), (1, 1));
            assert!(wrapped.lanes.is_empty());
            s.deinit();
        }
    }

    #[test]
    fn verify_hands_held_drafts_to_the_target_as_host_tokens_and_keep_reuses_them() {
        let mut f = Fixture::new();
        let mut wrapped = wrap(&mut f.target_backend, &mut f.head_drafter);
        let mut s = Stream::init(spec(&[1, 2, 3], true));
        wrapped.prefill(&mut s).unwrap();
        wrapped
            .draft(&[DraftRequest {
                stream: &s,
                follow: &[2, 3],
                first: None,
                rows: Some(&[0, 1]),
                start: 0,
                position: 4,
                depth: 3,
                early: false,
                lanes: None,
                ranks: false,
            }])
            .unwrap();
        assert_eq!(f.head.borrow().hold_calls, vec![(3, 4, 3)]);
        assert_eq!(f.head.borrow().holds, 1);
        let key = stream_key(&s);
        assert_eq!(f.head.borrow().drafts[&key], vec![4, 5, 6]);
        let positions = [4u64, 5, 6, 7];
        let w = [Window::new(&s, 3, 3, &[], None, &positions)];
        let mut sampled = [0u32; 4];
        let mut drafts = [0u32; 3];
        let mut out = [Verified::new(&mut sampled, &mut drafts)];
        wrapped.verify(&w, &mut out).unwrap();
        assert_eq!(f.head.borrow().helds, 1);
        assert_eq!(drafts, [4, 5, 6]);
        assert_eq!(sampled[0], 99); // the target's verify saw the forwarded result
        assert_eq!(
            f.target.borrow().verify_calls.last().unwrap(),
            &vec![(0u32, vec![4, 5, 6])]
        );
        wrapped.keep(&w, &[&[0, 1]]).unwrap();
        assert_eq!(
            f.target.borrow().keep_calls.last().unwrap(),
            &vec![(0u32, vec![4, 5, 6])]
        );
        assert_eq!(f.target.borrow().keep_paths, vec![vec![0, 1]]);
        s.deinit();
    }

    #[test]
    fn verify_refuses_mixed_drafts_and_unknown_streams_and_keep_refuses_mismatched_windows() {
        let mut f = Fixture::new();
        let mut wrapped = wrap(&mut f.target_backend, &mut f.head_drafter);
        let mut s = Stream::init(spec(&[1, 2, 3], true));
        wrapped.prefill(&mut s).unwrap();
        let positions = [4u64, 5];
        let tokens = [8u32];
        let w = [Window::new(&s, 9, 2, &tokens, None, &positions)];
        let mut sampled = [0u32; 3];
        let mut drafts = [0u32; 2];
        let mut out = [Verified::new(&mut sampled, &mut drafts)];
        let err = wrapped.verify(&w, &mut out).unwrap_err();
        assert_eq!(err.downcast_ref::<DraftedError>(), Some(&DraftedError::MixedDrafts));

        // a held window for a stream the drafter never opened
        let mut other = Stream::init(spec(&[1, 2, 3], true));
        let w2 = [Window::new(&other, 9, 1, &[], None, &positions)];
        let err = wrapped.verify(&w2, &mut out).unwrap_err();
        assert_eq!(err.downcast_ref::<DraftedError>(), Some(&DraftedError::NotDrafting));

        // keep after the failed verify named the other stream: mismatch
        let err = wrapped.keep(&w, &[&[0]]).unwrap_err();
        assert_eq!(err.downcast_ref::<DraftedError>(), Some(&DraftedError::WindowMismatch));

        // verify then keep with another stream: mismatch
        let w3 = [Window::new(&s, 9, 0, &tokens, None, &positions)];
        wrapped.verify(&w3, &mut out).unwrap();
        let w4 = [Window::new(&other, 9, 0, &tokens, None, &positions)];
        let err = wrapped.keep(&w4, &[&[0]]).unwrap_err();
        assert_eq!(err.downcast_ref::<DraftedError>(), Some(&DraftedError::WindowMismatch));
        other.deinit();
        s.deinit();
    }

    #[test]
    fn a_whole_restored_prompt_drafts_fillers_until_real_rows_arrive() {
        let mut f = Fixture::new();
        let mut wrapped = wrap(&mut f.target_backend, &mut f.head_drafter);
        let prompt = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4];
        let mut s = Stream::init(spec(&prompt, true));
        s.cached = prompt.len() as u32;
        wrapped.prefill(&mut s).unwrap();
        assert!(f.head.borrow().absorb_calls.is_empty());
        let n = prompt.len() as u64;
        let t = 55u32;
        // the head is asked for 3 drafts but has no row: fillers
        wrapped
            .draft(&[DraftRequest {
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
        let key = stream_key(&s);
        assert_eq!(wrapped.lanes[&key].filler, 3);
        assert_eq!(f.head.borrow().holds, 0);
        // a copy round takes host tokens instead: the fillers are never read
        let copy = [7u32, 8];
        let positions = [n + 1, n + 2, n + 3];
        let w1 = [Window::new(&s, t, 0, &copy, None, &positions)];
        let mut sampled = [0u32; 3];
        let mut drafts = [0u32; 2];
        let mut out = [Verified::new(&mut sampled, &mut drafts)];
        wrapped.verify(&w1, &mut out).unwrap();
        wrapped.keep(&w1, &[&[0, 1]]).unwrap();
        // the next request has real rows: the drafter holds real drafts
        wrapped
            .draft(&[DraftRequest {
                stream: &s,
                follow: &[copy[0], sampled[1]],
                first: None,
                rows: Some(&[0, 1]),
                start: n,
                position: n + 3,
                depth: 3,
                early: false,
                lanes: None,
                ranks: false,
            }])
            .unwrap();
        assert_eq!(f.head.borrow().holds, 1);
        assert_eq!(wrapped.lanes[&key].filler, 0);
        assert_eq!(
            f.head.borrow().drafts[&key],
            vec![sampled[1] + 1, sampled[1] + 2, sampled[1] + 3]
        );
        // the verify reads the drafter (not stale fillers) and the target sees its drafts
        let positions2 = [n + 3, n + 4, n + 5, n + 6];
        let w2 = [Window::new(&s, 0, 3, &[], None, &positions2)];
        let mut sampled2 = [0u32; 4];
        let mut echo2 = [0u32; 3];
        let mut out2 = [Verified::new(&mut sampled2, &mut echo2)];
        let helds_before = f.head.borrow().helds;
        wrapped.verify(&w2, &mut out2).unwrap();
        assert_eq!(f.head.borrow().helds, helds_before + 1);
        assert_eq!(echo2, [1, 2, 3]);
        assert_eq!(f.target.borrow().verify_calls.last().unwrap()[0].0, 0);
        s.deinit();
    }

    #[test]
    fn verify_fills_a_held_window_with_the_pending_token_when_fillers_remain() {
        let mut f = Fixture::new();
        let mut wrapped = wrap(&mut f.target_backend, &mut f.head_drafter);
        let mut s = Stream::init(spec(&[1, 2, 3, 4], true));
        s.cached = 4;
        wrapped.prefill(&mut s).unwrap();
        wrapped
            .draft(&[DraftRequest {
                stream: &s,
                follow: &[],
                first: Some(Feed::Value(42)),
                rows: None,
                start: 4,
                position: 5,
                depth: 2,
                early: false,
                lanes: None,
                ranks: false,
            }])
            .unwrap();
        let key = stream_key(&s);
        assert_eq!(wrapped.lanes[&key].filler, 2);
        let positions = [5u64, 6, 7];
        let w = [Window::new(&s, 42, 2, &[], None, &positions)];
        let mut sampled = [0u32; 3];
        let mut drafts = [0u32; 2];
        let mut out = [Verified::new(&mut sampled, &mut drafts)];
        wrapped.verify(&w, &mut out).unwrap();
        assert_eq!(f.head.borrow().helds, 0);
        assert_eq!(
            f.target.borrow().verify_calls.last().unwrap(),
            &vec![(0u32, vec![42, 42])]
        );
        assert_eq!(wrapped.lanes[&key].filler, 0);
        s.deinit();
    }

    #[test]
    fn draft_rejects_trees_bad_row_orders_missing_first_and_unknown_streams() {
        let mut f = Fixture::new();
        let mut wrapped = wrap(&mut f.target_backend, &mut f.head_drafter);
        let mut s = Stream::init(spec(&[1, 2, 3], true));
        wrapped.prefill(&mut s).unwrap();
        let shape = crate::shape::Shape {
            parents: vec![-1],
            ranks: vec![0],
            depths: vec![0],
            expected: 0.0,
        };
        let err = wrapped
            .draft(&[DraftRequest {
                stream: &s,
                follow: &[],
                first: None,
                rows: Some(&[0]),
                start: 0,
                position: 4,
                depth: 1,
                early: false,
                lanes: Some(&shape),
                ranks: false,
            }])
            .unwrap_err();
        assert_eq!(err.downcast_ref::<DraftedError>(), Some(&DraftedError::TreesNotBuilt));

        let err = wrapped
            .draft(&[DraftRequest {
                stream: &s,
                follow: &[1, 2],
                first: None,
                rows: Some(&[1, 0]),
                start: 0,
                position: 4,
                depth: 1,
                early: false,
                lanes: None,
                ranks: false,
            }])
            .unwrap_err();
        assert_eq!(err.downcast_ref::<DraftedError>(), Some(&DraftedError::TreesNotBuilt));

        let err = wrapped
            .draft(&[DraftRequest {
                stream: &s,
                follow: &[],
                first: None,
                rows: None,
                start: 0,
                position: 4,
                depth: 1,
                early: false,
                lanes: None,
                ranks: false,
            }])
            .unwrap_err();
        assert_eq!(err.downcast_ref::<DraftedError>(), Some(&DraftedError::NoFirstToken));

        let other = Stream::init(spec(&[1, 2, 3], true));
        let err = wrapped
            .draft(&[DraftRequest {
                stream: &other,
                follow: &[],
                first: Some(Feed::Value(1)),
                rows: None,
                start: 0,
                position: 4,
                depth: 0,
                early: false,
                lanes: None,
                ranks: false,
            }])
            .unwrap_err();
        assert_eq!(err.downcast_ref::<DraftedError>(), Some(&DraftedError::NotDrafting));
        s.deinit();
    }

    #[test]
    fn a_first_handle_is_read_and_depth_zero_absorbs_without_holding() {
        let mut f = Fixture::new();
        f.target.borrow_mut().read_value = 66;
        let mut wrapped = wrap(&mut f.target_backend, &mut f.head_drafter);
        let mut s = Stream::init(spec(&[1, 2, 3], true));
        wrapped.prefill(&mut s).unwrap();
        f.head.borrow_mut().absorb_calls.clear();
        wrapped
            .draft(&[DraftRequest {
                stream: &s,
                follow: &[],
                first: Some(Feed::Handle(9)),
                rows: None,
                start: 3,
                position: 4,
                depth: 0,
                early: false,
                lanes: None,
                ranks: false,
            }])
            .unwrap();
        assert_eq!(f.head.borrow().holds, 0);
        assert_eq!(f.head.borrow().absorb_calls.len(), 1);
        assert_eq!(f.head.borrow().absorb_calls[0].0, 2); // the prompt's last row
        assert_eq!(f.head.borrow().absorb_calls[0].2, vec![66]);
        assert_eq!(f.head.borrow().hold_calls, Vec::new());
        s.deinit();
    }

    #[test]
    fn release_forwards_to_both_only_when_the_drafter_opened_the_stream() {
        let mut f = Fixture::new();
        let mut wrapped = wrap(&mut f.target_backend, &mut f.head_drafter);
        let mut s = Stream::init(spec(&[1, 2, 3], true));
        wrapped.prefill(&mut s).unwrap();
        wrapped.release(&mut s);
        assert_eq!((f.target.borrow().releases, f.head.borrow().releases), (1, 1));
        assert!(wrapped.lanes.is_empty());
        // releasing again: the lane is gone, so only the target is released
        wrapped.release(&mut s);
        assert_eq!((f.target.borrow().releases, f.head.borrow().releases), (2, 1));
        s.deinit();
    }
}
