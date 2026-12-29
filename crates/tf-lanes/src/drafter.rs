//! Port of `ref/lanes/drafter.zig`.
//!
//! A drafter outside the target family reading its tapped states; each call takes a round's streams together.

use crate::backend::{BackendResult, Features};
use crate::stream::Stream;

/// What the round loop's depth rule needs from the drafter itself (not from the target, whose own head may not exist).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Facts<'a> {
    /// Drafts a round at most.
    pub depth: u32,
    /// One more draft's cost (timed at load); the rule prices a round as forward(rows) + step_ms x drafts.
    pub step_ms: f64,
    /// Acceptance by depth until a stream has its own.
    pub prior: &'a [f64],
    /// Plain rounds compete with drafted depths (the rule may choose no drafts).
    pub plain_guard: bool,
    /// `hold()` runs a shared round's streams as one batch.
    pub batched: bool,
    /// Device bytes each opened stream holds (its caches), for memory admission.
    pub stream_bytes: usize,
}

impl Default for Facts<'_> {
    fn default() -> Self {
        Facts {
            depth: 0,
            step_ms: 0.0,
            prior: &[],
            plain_guard: true,
            batched: false,
            stream_bytes: 0,
        }
    }
}

/// Target rows [start, start + features.rows) and the token after each; rows at or past `start` replace what was held.
#[derive(Clone, Copy)]
pub struct Absorb<'a> {
    pub stream: &'a Stream,
    pub features: Features,
    pub start: u64,
    pub follow: &'a [u32],
}

/// Draft `depth` tokens after `pending`, the first at `position`; asked only once row `position - 2` was absorbed.
#[derive(Clone, Copy)]
pub struct Hold<'a> {
    pub stream: &'a Stream,
    pub pending: u32,
    pub position: u64,
    pub depth: u32,
}

/// What the round loop asks an external drafter (Zig's pointer + vtable; a trait here).
pub trait Drafter {
    /// The target's layers the drafter reads, in the order its features concatenate them.
    fn taps(&self) -> &[u32];

    fn facts(&self) -> Facts<'_>;

    /// A new stream: its own caches, empty.
    fn open(&mut self, s: &mut Stream) -> BackendResult<()>;

    fn absorb(&mut self, items: &[Absorb<'_>]) -> BackendResult<()>;

    fn hold(&mut self, items: &[Hold<'_>]) -> BackendResult<()>;

    /// Each stream's held drafts on the host: out[i] gets streams[i]'s first out[i].len (error if it holds fewer).
    fn held(&mut self, streams: &[&Stream], out: &mut [&mut [u32]]) -> BackendResult<()>;

    /// The stream left the rounds (only called for an opened stream).
    fn release(&mut self, s: &mut Stream);
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Counter {
        taps: [u32; 2],
        facts: Facts<'static>,
        opens: u32,
        absorbs: u32,
        holds: u32,
        helds: u32,
        releases: u32,
    }

    impl Drafter for Counter {
        fn taps(&self) -> &[u32] {
            &self.taps
        }

        fn facts(&self) -> Facts<'_> {
            self.facts
        }

        fn open(&mut self, _s: &mut Stream) -> BackendResult<()> {
            self.opens += 1;
            Ok(())
        }

        fn absorb(&mut self, items: &[Absorb<'_>]) -> BackendResult<()> {
            self.absorbs += items.len() as u32;
            Ok(())
        }

        fn hold(&mut self, items: &[Hold<'_>]) -> BackendResult<()> {
            self.holds += items.len() as u32;
            Ok(())
        }

        fn held(&mut self, streams: &[&Stream], out: &mut [&mut [u32]]) -> BackendResult<()> {
            self.helds += 1;
            assert_eq!(streams.len(), out.len());
            for o in out.iter_mut() {
                o.fill(7);
            }
            Ok(())
        }

        fn release(&mut self, _s: &mut Stream) {
            self.releases += 1;
        }
    }

    #[test]
    fn facts_default_to_the_zig_defaults() {
        let f = Facts::default();
        assert_eq!(f.depth, 0);
        assert_eq!(f.step_ms, 0.0);
        assert!(f.prior.is_empty());
        assert!(f.plain_guard);
        assert!(!f.batched);
        assert_eq!(f.stream_bytes, 0);
    }

    #[test]
    fn a_drafter_exposes_taps_facts_and_the_round_calls() {
        use crate::stream::Spec;
        static PRIOR: [f64; 2] = [0.7, 0.5];
        let mut d = Counter {
            taps: [44, 47],
            facts: Facts { depth: 3, step_ms: 1.25, prior: &PRIOR, plain_guard: true, batched: true, stream_bytes: 4096 },
            opens: 0,
            absorbs: 0,
            holds: 0,
            helds: 0,
            releases: 0,
        };
        assert_eq!(d.taps(), &[44, 47]);
        let f = d.facts();
        assert_eq!(f.depth, 3);
        assert_eq!(f.prior, &PRIOR);
        assert!(f.batched);
        let mut s = Stream::init(Spec { id: "a", prompt: &[1, 2], max_new: 4, ..Default::default() });
        d.open(&mut s).unwrap();
        let feat = Features::new(0, 1, 4, crate::backend::Space::Host, crate::backend::Dtype::U32);
        d.absorb(&[Absorb { stream: &s, features: feat, start: 0, follow: &[2] }]).unwrap();
        d.hold(&[Hold { stream: &s, pending: 2, position: 3, depth: 2 }]).unwrap();
        let mut out = [0u32; 2];
        let mut outs = [&mut out[..]];
        d.held(&[&s], &mut outs).unwrap();
        assert_eq!(out, [7, 7]);
        d.release(&mut s);
        assert_eq!((d.opens, d.absorbs, d.holds, d.helds, d.releases), (1, 1, 1, 1, 1));
    }
}
