//! Recall: drafts copied from a record of what a server read and wrote (not the prompt cache's learned states).
use std::sync::atomic::{AtomicBool, Ordering};

use crate::fill;
use self::recall_record as record;
pub use self::recall_record::Record;

/// Match lengths that open each band: a band's copies land at their own learned rate.
pub const BANDS: [u32; 3] = [16, 32, 64];
/// The longest wait between probes of a band whose copies lose.
const PROBE_MOST: u32 = 1024;

/// The record and what its copies landed, shared by every stream; `mutex` guards both.
pub struct Shared {
    pub mutex: AtomicBool,
    pub record: Record,
    pub rates: Rates,
}

impl Shared {
    pub fn new(record: Record) -> Shared {
        Shared { mutex: AtomicBool::new(false), record, rates: Rates::default() }
    }

    pub fn lock(&self) {
        while self
            .mutex
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            std::thread::yield_now();
        }
    }

    pub fn unlock(&self) {
        self.mutex.store(false, Ordering::Release);
    }
}

/// Held while the record and rates are read or written; unlocks on drop.
pub struct LockGuard(*const Shared);

impl LockGuard {
    pub fn new(shared: *const Shared) -> LockGuard {
        unsafe {
            (*shared).lock();
        }
        LockGuard(shared)
    }
}

impl Drop for LockGuard {
    fn drop(&mut self) {
        unsafe {
            (*self.0).unlock();
        }
    }
}

/// Every stream's Recall copies by band: what landed, so a cold or noisy record stops proposing by itself.
#[derive(Clone, Debug, PartialEq)]
pub struct Rates {
    pub landed: [f64; BANDS.len()], // priors: 0.6, 0.8 and 0.9 a copied id, worth half a miss each
    pub missed: [f64; BANDS.len()],
    pub probe_every: u32, // unpriced lookups between probes
    pub since: u32,
    pub proposals: u64,
    pub proposed: u64,
    pub accepted: u64,
}

impl Default for Rates {
    fn default() -> Self {
        Self {
            landed: [0.75, 2.0, 4.5],
            missed: [0.5, 0.5, 0.5],
            probe_every: 32,
            since: 0,
            proposals: 0,
            proposed: 0,
            accepted: 0,
        }
    }
}

impl Rates {
    pub fn band(len: u32) -> usize {
        let mut b: usize = 0;
        while b + 1 < BANDS.len() && len >= BANDS[b + 1] {
            b += 1;
        }
        b
    }

    /// A band's chance that a copied id lands when the ids before it did.
    pub fn rate(&self, b: usize) -> f64 {
        self.landed[b] / (self.landed[b] + self.missed[b])
    }

    /// A copy of `proposed` ids landed `accepted`; a probe that landed half or more ends the backoff, else doubles it.
    pub fn observe(&mut self, b: usize, proposed: u64, accepted: u64, probing: bool) {
        self.landed[b] = 0.95 * self.landed[b] + accepted as f64;
        self.missed[b] = 0.95 * self.missed[b] + f64::from(u8::from(accepted < proposed));
        self.proposals += 1;
        self.proposed += proposed;
        self.accepted += accepted;
        if probing {
            self.probe_every = if 2 * accepted >= proposed {
                32
            } else {
                PROBE_MOST.min(2 * self.probe_every)
            };
        }
    }

    /// Whether some band's copy of `n` ids is expected to land more than `head` tokens a round.
    pub fn pays(&self, n: usize, head: f64) -> bool {
        for b in 0..BANDS.len() {
            if expected(self.rate(b), n) > head {
                return true;
            }
        }
        false
    }

    /// Whether this ask, priced out, is the next probe.
    fn probe(&mut self) -> bool {
        self.since += 1;
        if self.since < self.probe_every {
            return false;
        }
        self.since = 0;
        true
    }
}

/// Tokens a round with a copy of `n` ids is expected to land at `q` an id, its own token included.
pub fn expected(q: f64, n: usize) -> f64 {
    let mut total: f64 = 1.0;
    let mut reach: f64 = 1.0;
    for _ in 0..n {
        reach *= q;
        total += reach;
    }
    total
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    pub min_match: u32, // matched ids a Recall copy or graft needs
    pub quiet: u64,     // rounds a stream leaves Recall after a copy that landed nothing
}

impl Default for Params {
    fn default() -> Self {
        Self { min_match: BANDS[0], quiet: 4 }
    }
}

/// A stream's reads of the record: copies priced against its own rounds, and candidates for its grafts.
pub struct Reader {
    pub shared: *mut Shared,
    pub params: Params,
    pub out: Vec<u32>,
    pub head: f64, // tokens the stream's own rounds landed lately: the bar a copy's expected tokens must pass
    pub band: usize, // the last copy's band
    pub probing: bool, // the last copy was a probe
    pub quiet_until: u64,
    pub memo: Option<u64>, // the last ask's context and width, hashed: the same ask again in its round gets the same answer
    pub lookups: u64,
    pub proposals: u64,
    pub proposed: u64,
    pub accepted: u64,
}

impl Default for Reader {
    fn default() -> Self {
        Self {
            shared: std::ptr::null_mut(),
            params: Params::default(),
            out: Vec::new(),
            head: 2.0,
            band: 0,
            probing: false,
            quiet_until: 0,
            memo: None,
            lookups: 0,
            proposals: 0,
            proposed: 0,
            accepted: 0,
        }
    }
}

impl Reader {
    pub fn new(shared: &mut Shared) -> Reader {
        Reader { shared: shared as *mut Shared, ..Default::default() }
    }

    pub fn deinit(&mut self) {
        self.out = Vec::new();
    }

    /// The record's continuation of `ctx` (owned until the next call), or empty when it is not expected to pay.
    pub fn propose<'a>(&'a mut self, ctx: &[u32], most: usize, round: u64) -> &'a [u32] {
        if ctx.is_empty() || most < 2 || round < self.quiet_until {
            return &[];
        }
        let key = Reader::memo_key(ctx, most);
        if let Some(m) = self.memo {
            if m == key {
                return &self.out;
            }
        }
        self.out.clear();
        self.out.resize(most, 0);
        self.memo = Some(key);
        let _g = LockGuard::new(self.shared);
        let shared = self.shared;
        let record = unsafe { &(*shared).record };
        let rates = unsafe { &mut (*shared).rates };
        let mut probing = false; // the price comes first: the record is walked only when a copy can pay, or for a probe
        if !rates.pays(most, self.head) {
            probing = rates.probe();
            if !probing {
                self.out.clear();
                return &[];
            }
        }
        self.lookups += 1;
        let m = record.longest(ctx);
        if m.len < self.params.min_match {
            self.out.clear();
            return &[];
        }
        let got_len = record.copy(m.at, &mut self.out[..most]).len();
        if got_len < 2 {
            self.out.clear();
            return &[];
        }
        let b = Rates::band(m.len);
        if !probing && expected(rates.rate(b), got_len) <= self.head {
            probing = rates.probe();
            if !probing {
                self.out.clear();
                return &[];
            }
        }
        self.out.truncate(got_len);
        self.band = b;
        self.probing = probing;
        self.proposals += 1;
        self.proposed += got_len as u64;
        &self.out
    }

    /// What a lookup reads of `ctx` (its last max_match ids) and the width asked, hashed.
    fn memo_key(ctx: &[u32], most: usize) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        most.hash(&mut h);
        let from = ctx.len().saturating_sub(record::MAX_MATCH as usize);
        ctx[from..].hash(&mut h);
        h.finish()
    }

    /// The last copy landed `accepted` of its `proposed` ids; none landed keeps the stream off a few rounds.
    pub fn observe(&mut self, proposed: i64, accepted: i64, round: u64) {
        self.memo = None;
        if proposed <= 0 {
            return;
        }
        let p: u64 = proposed as u64;
        let a: u64 = accepted.clamp(0, proposed) as u64;
        self.accepted += a;
        if a == 0 {
            self.quiet_until = round + 1 + self.params.quiet;
        }
        let _g = LockGuard::new(self.shared);
        let rates = unsafe { &mut (*self.shared).rates };
        rates.observe(self.band, p, a, self.probing);
    }

    /// A round of the stream's own drafts (a head, a tree or none) landed `tokens`.
    pub fn note_head(&mut self, tokens: usize) {
        self.memo = None;
        self.head += 0.25 * (tokens as f64 - self.head);
    }

    /// Up to `most` distinct continuations of `ctx` as graft proposals of `span` ids, weighed by match up to `longest`.
    pub fn candidates(
        &mut self,
        ctx: &[u32],
        span: usize,
        most: usize,
        longest: u32,
    ) -> Vec<fill::Proposal> {
        if span == 0 || most == 0 {
            return Vec::new();
        }
        let mut found = [record::Found { at: 0, len: 0 }; 8];
        let mut scratch = vec![0u32; span];
        let _g = LockGuard::new(self.shared);
        let shared = self.shared;
        let record = unsafe { &(*shared).record };
        self.lookups += 1;
        let room = most.min(found.len());
        let n = record.continuations(
            ctx,
            self.params.min_match,
            span,
            &mut scratch,
            &mut found[..room],
        );
        let mut out = Vec::with_capacity(n);
        for f in &found[..n] {
            let mut tokens = vec![0u32; span];
            let len = record.copy(f.at, &mut tokens).len();
            tokens.truncate(len);
            out.push(fill::Proposal {
                tokens,
                weight: f.len.min(longest) as f64,
                recalled: true,
            });
        }
        out
    }

    /// The stream's counters as the reply's telemetry: `{"recall": {...}}`.
    pub fn telemetry<'a>(&self, buf: &'a mut [u8]) -> &'a [u8] {
        let text = format!(
            "{{\"recall\": {{\"lookups\": {}, \"proposals\": {}, \"proposed\": {}, \"accepted\": {}}}}}",
            self.lookups, self.proposals, self.proposed, self.accepted
        );
        if text.len() > buf.len() {
            return &buf[..0];
        }
        buf[..text.len()].copy_from_slice(text.as_bytes());
        &buf[..text.len()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids<const N: usize>(from: u32) -> [u32; N] {
        let mut out = [0u32; N];
        for (i, t) in out.iter_mut().enumerate() {
            *t = from + i as u32;
        }
        out
    }

    struct Fixture {
        shared: Shared,
    }

    impl Fixture {
        fn init() -> Fixture {
            Fixture { shared: Shared::new(Record::init(14)) }
        }

        fn deinit(&mut self) {
            self.shared.record = Record::init(0);
        }
    }

    #[test]
    fn bands_and_a_copys_expected_tokens_at_a_per_id_rate() {
        assert_eq!(Rates::band(16), 0);
        assert_eq!(Rates::band(31), 0);
        assert_eq!(Rates::band(32), 1);
        assert_eq!(Rates::band(64), 2);
        assert!((expected(0.5, 2) - 1.75).abs() < 1e-12);
        assert_eq!(expected(0.0, 15), 1.0);
    }

    #[test]
    fn a_long_enough_match_is_proposed_a_short_one_is_not_and_a_copy_that_lands_nothing_quiets_the_stream() {
        let mut f = Fixture::init();
        let seg = ids::<100>(100);
        f.shared.record.add(&seg);
        let mut r = Reader::new(&mut f.shared);
        assert_eq!(r.propose(&seg[..70], 6, 0), &seg[70..76]);
        assert_eq!(r.lookups, 1);
        let _ = r.propose(&seg[..70], 6, 0); // the same context again in its round: no second lookup
        assert_eq!(r.lookups, 1);
        r.observe(6, 0, 0); // the 64-id band still pays after one miss: only the quiet rounds hold it back
        for round in 1..5u64 {
            assert_eq!(r.propose(&seg[..71], 6, round).len(), 0);
        }
        assert_eq!(r.propose(&seg[..71], 6, 5), &seg[71..77]);
        assert_eq!(r.propose(&seg[4..18], 6, 6).len(), 0); // 14 matched ids: under min_match
        r.deinit();
        f.deinit();
    }

    #[test]
    fn a_band_whose_copies_miss_stops_proposing_probes_ever_more_rarely_and_a_landed_probe_ends_the_backoff() {
        let mut f = Fixture::init();
        let seg = ids::<200>(1000);
        f.shared.record.add(&seg);
        let mut r = Reader::new(&mut f.shared);
        f.shared.rates.landed[0] = 0.1; // the 16-31 band's copies have landed next to nothing
        f.shared.rates.missed[0] = 10.0;
        let mut round: u64 = 0;
        let mut offered: usize = 0;
        let mut probes_seen: usize = 0;
        for i in 0..64usize {
            // a priced-out band still offers its probes: one every probe_every lookups
            round += 10;
            let got = r.propose(&seg[i..i + 20], 8, round);
            if !got.is_empty() {
                offered += 1;
                let n = got.len();
                probes_seen += usize::from(r.probing);
                r.observe(n as i64, 0, round);
            }
        }
        assert!(offered >= 1 && offered == probes_seen && offered <= 2);
        assert!(f.shared.rates.probe_every > 32);
        f.shared.rates.observe(0, 8, 8, true);
        assert_eq!(f.shared.rates.probe_every, 32);
        r.deinit();
        f.deinit();
    }

    #[test]
    fn the_streams_own_rounds_set_the_bar_a_copy_must_beat() {
        let mut f = Fixture::init();
        let seg = ids::<60>(500);
        f.shared.record.add(&seg);
        let mut r = Reader::new(&mut f.shared);
        for _ in 0..40 {
            r.note_head(6); // a head that lands six tokens a round
        }
        assert_eq!(r.propose(&seg[..20], 4, 0).len(), 0); // 0.6 an id over four ids: under six
        r.memo = None;
        for _ in 0..40 {
            r.note_head(1);
        }
        assert_eq!(r.propose(&seg[..20], 4, 0).len(), 4);
        r.deinit();
        f.deinit();
    }

    #[test]
    fn graft_candidates_are_distinct_continuations_weighted_up_to_the_cap() {
        let mut f = Fixture::init();
        let ctx = ids::<20>(300);
        let mut a = ctx.to_vec();
        a.extend_from_slice(&[7, 8, 9]);
        f.shared.record.add(&a);
        f.shared.record.add(&a);
        let mut b = ctx.to_vec();
        b.extend_from_slice(&[4, 5]);
        f.shared.record.add(&b);
        let mut r = Reader::new(&mut f.shared);
        let got = r.candidates(&ctx, 3, 8, 16);
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].tokens, [4, 5]);
        assert_eq!(got[1].tokens, [7, 8, 9]);
        assert!(got[0].recalled && got[0].weight == 16.0);
        r.deinit();
        f.deinit();
    }

    #[test]
    fn two_contexts_of_one_length_and_last_id_are_each_asked_of_the_record_in_one_round() {
        let mut f = Fixture::init();
        let a = ids::<40>(100);
        let mut b = ids::<40>(600);
        b[19] = a[19]; // the same last id at the same length
        f.shared.record.add(&a);
        f.shared.record.add(&b);
        let mut r = Reader::new(&mut f.shared);
        assert_eq!(r.propose(&a[..20], 6, 0), &a[20..26]);
        assert_eq!(r.propose(&b[..20], 6, 0), &b[20..26]);
        assert_eq!(r.lookups, 2);
        r.deinit();
        f.deinit();
    }

    #[test]
    fn an_ask_no_band_can_pay_for_leaves_the_record_unwalked_until_its_probe() {
        let mut f = Fixture::init();
        let seg = ids::<200>(2000);
        f.shared.record.add(&seg);
        let mut r = Reader::new(&mut f.shared);
        for _ in 0..40 {
            r.note_head(16); // a head no copy of 8 ids can beat
        }
        for i in 0..31usize {
            assert_eq!(r.propose(&seg[i..i + 20], 8, 100 + i as u64).len(), 0);
        }
        assert_eq!(r.lookups, 0);
        assert_eq!(r.propose(&seg[31..51], 8, 200).len(), 8); // the 32nd: a probe walks
        assert!(r.lookups == 1 && r.probing);
        r.deinit();
        f.deinit();
    }
}

// Domain submodules.
pub mod keepalive;
pub mod learned_dirs;
pub mod learned_disk;
pub mod learned_plan;
pub mod recall_record;
pub mod recall_store;
pub mod recorder;
pub mod trail;
