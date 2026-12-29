//! Draft depth by expected tokens a millisecond (Python family_depth.py DraftDepth and FamilyRounds._head_depth).
//! Port of `ref/lanes/depth.zig`.

use std::ffi::c_void;

use crate::allocate as alloc;
use crate::table::Table;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Constants {
    pub depth_rate: f64,       // weight of the newest round in a depth's acceptance
    pub depth_probe_every: u64, // rounds between probes one depth deeper
    pub cost_rate: f64,        // weight of the newest round in a depth's measured time
    pub plain_margin: f64,     // a drafted depth must beat plain rounds' tokens a ms by this much
    pub plain_wait_most: u64,  // plain rounds between probes at most
    pub draft_slack: i64,      // drafts a stream offers past what its last shared round granted it
}

impl Default for Constants {
    fn default() -> Self {
        Self {
            depth_rate: 0.15,
            depth_probe_every: 8,
            cost_rate: 0.2,
            plain_margin: 1.05,
            plain_wait_most: 128,
            draft_slack: 2,
        }
    }
}

/// A stream's acceptance by depth and probe counters (Python `_depth_state[stream]`).
#[derive(Debug, Default)]
pub struct State {
    pub p: Vec<f64>,
    pub rounds: u64,
    pub plain: Option<u64>,
    pub wait: Option<u64>,
    pub ms: Option<Table>, // plain_guard: the stream's own round times
}

impl State {
    pub fn deinit(&mut self) {
        self.p = Vec::new();
        self.ms = None;
    }
}

/// What the rule reads of a stream when it decides.
#[derive(Clone, Copy, Debug)]
pub struct Who {
    pub state: *mut Option<State>,
    pub draft_room: i64,
    pub finished: bool,
    pub forced: bool,
    pub granted: Option<u32>,
    pub stream: Option<*mut c_void>,
    pub sampled: bool, // keyed draws: host work a row that a greedy round does not have
}

impl Default for Who {
    fn default() -> Self {
        Self {
            state: std::ptr::null_mut(),
            draft_room: 0,
            finished: false,
            forced: false,
            granted: None,
            stream: None,
            sampled: false,
        }
    }
}

/// Whether a copied continuation is ahead of a stream (the round loop proposes; Python `_copy_proposal`).
#[derive(Clone, Copy)]
pub struct Probe {
    pub ptr: *mut c_void,
    pub copy: fn(*mut c_void, *const Who) -> bool,
}

/// A shared round's time past its forward: `ms` without its head steps, `head` the steps' modeled time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Overhead {
    pub streams: u32,
    pub ms: f64,
    pub head: f64,
}

impl Default for Overhead {
    fn default() -> Self {
        Self { streams: 0, ms: 0.0, head: 0.0 }
    }
}

pub struct Rule {
    pub k: Constants,
    pub prior: Vec<f64>,
    pub most_drafts: u32,
    pub family_costs: Table,
    pub shared_costs: Table,
    pub mtp_step_ms: f64,
    pub plain_guard: bool,
    pub node_probabilities: bool,
    pub batch_rows: u32,
    pub batched_heads: bool, // one batch drafts every stream of a shared round (its steps: the deepest stream's)
    pub round_ms: Table,     // a round's wall time by drafts, every stream's: what sampled streams price by
    pub overhead: Vec<Overhead>, // a shared round's ms past its forward, by streams (insertion order)
    pub greedy_ms: Table,    // round_ms from greedy rounds alone: what greedy streams price by
    pub greedy_overhead: Vec<Overhead>, // overhead from rounds without a sampled stream
}

impl Rule {
    pub fn deinit(&mut self) {
        self.round_ms = Table::new();
        self.overhead = Vec::new();
        self.greedy_ms = Table::new();
        self.greedy_overhead = Vec::new();
    }

    fn ensure_state(&self, who: Who) -> *mut State {
        unsafe {
            let slot = &mut *who.state;
            if slot.is_none() {
                let n = self.prior.len().min(std::cmp::max(1, self.most_drafts) as usize);
                *slot = Some(State { p: self.prior[..n].to_vec(), ..Default::default() });
            }
            slot.as_mut().unwrap() as *mut State
        }
    }

    pub fn rates<'b>(&self, who: Who) -> &'b mut [f64] {
        let st = self.ensure_state(who);
        unsafe { &mut (&mut (*st).p)[..] }
    }

    /// Draft j was tried when drafts 1 .. j - 1 were kept; its estimate moves toward whether it was kept.
    pub fn observe_depth(&mut self, who: Who, proposed: i64, accepted: i64) {
        let st = self.ensure_state(who);
        let p = unsafe { &mut (*st).p };
        let n = proposed.max(0).min(p.len() as i64);
        let mut j: i64 = 0;
        while j < n {
            if accepted < j {
                break;
            }
            let hit: f64 = if accepted > j { 1.0 } else { 0.0 };
            let at = j as usize;
            p[at] += self.k.depth_rate * (hit - p[at]);
            j += 1;
        }
    }

    /// Round times by depth: the stream's own under `plain_guard`, else greedy rounds' for a greedy stream.
    fn costs(&mut self, who: Option<Who>) -> *mut Table {
        let w = match who {
            Some(w) => w,
            None => return &mut self.round_ms as *mut Table,
        };
        if !self.plain_guard {
            return if w.sampled {
                &mut self.round_ms as *mut Table
            } else {
                &mut self.greedy_ms as *mut Table
            };
        }
        let _ = self.rates(w);
        let st = unsafe { &mut *w.state };
        let st = st.as_mut().unwrap();
        if st.ms.is_none() {
            st.ms = Some(Table::new());
        }
        st.ms.as_mut().unwrap() as *mut Table
    }

    /// A stream's first round carries the prefill-to-decode switch: its time stays out of the costs.
    pub fn observe_cost(&mut self, drafts: i64, ms: f64, initializing: bool, who: Option<Who>) {
        if drafts < 0 || (drafts == 0 && !self.plain_guard) || initializing {
            return;
        }
        let rate = self.k.cost_rate;
        let table = self.costs(who);
        Self::blend(unsafe { &mut *table }, rate, drafts, ms);
        if table == std::ptr::addr_of_mut!(self.greedy_ms) {
            // a greedy round counts for every stream too
            Self::blend(&mut self.round_ms, rate, drafts, ms);
        }
    }

    fn blend(table: &mut Table, rate: f64, drafts: i64, ms: f64) {
        let before = table.get(drafts);
        table.put(
            drafts,
            match before {
                Some(b) => b + rate * (ms - b),
                None => ms,
            },
        );
    }

    /// Measured round time when there is one, else the load-time forward cost plus head steps.
    pub fn round_cost(&mut self, drafts: i64, who: Option<Who>) -> Option<f64> {
        let table = unsafe { &*self.costs(who) };
        if let Some(v) = table.get(drafts) {
            return Some(v);
        }
        let forward = self.family_costs.get(drafts + 1)?;
        let mut modeled = forward + self.mtp_step_ms * drafts as f64;
        if self.plain_guard {
            // untimed: its model plus the least time a row of a timed round took beyond its model
            let mut least: Option<f64> = None;
            for (d, slot) in table.slots.iter().enumerate() {
                let ms = match slot {
                    Some(ms) => *ms,
                    None => continue,
                };
                let fc = match self.family_costs.get(d as i64 + 1) {
                    Some(v) => v,
                    None => continue,
                };
                let beyond = (ms - fc - self.mtp_step_ms * d as f64) / (d as f64 + 1.0);
                least = Some(match least {
                    Some(l) => {
                        if beyond < l {
                            beyond
                        } else {
                            l
                        }
                    }
                    None => beyond,
                });
            }
            let floor = least.unwrap_or(0.0);
            modeled += (drafts + 1) as f64 * if floor > 0.0 { floor } else { 0.0 };
        }
        Some(modeled)
    }

    /// The most expected tokens a ms, probing one depth farther every `depth_probe_every` rounds.
    pub fn depth(&mut self, who: Who) -> i64 {
        let most = (self.most_drafts as i64).min(std::cmp::max(1, who.draft_room - 1));
        if most <= 0 {
            return 0;
        }
        let st_ptr = self.ensure_state(who);
        if self.family_costs.empty() {
            let p0 = unsafe { (&(*st_ptr).p)[0] };
            let want: i64 = if p0 < 0.8 {
                1
            } else if p0 < 0.9 {
                2
            } else {
                3
            };
            return std::cmp::max(1, most.min(want));
        }
        let mut best: i64 = 1;
        let mut best_rate: f64 = -1.0;
        if self.plain_guard {
            if let Some(plain) = self.round_cost(0, Some(who)) {
                if plain != 0.0 {
                    // a draft must beat plain by plain_margin: estimates near the line are noise
                    best = 0;
                    best_rate = self.k.plain_margin / plain;
                }
            }
        }
        let mut expected: f64 = 1.0;
        let mut run: f64 = 1.0;
        let mut d: i64 = 1;
        while d <= most {
            let cost = match self.round_cost(d, Some(who)) {
                Some(c) => c,
                None => break,
            };
            let at = (d - 1) as usize;
            let prob = unsafe {
                let p = &(*st_ptr).p;
                if at < p.len() {
                    p[at]
                } else {
                    p[p.len() - 1]
                }
            };
            run *= prob;
            expected += run;
            if expected / cost > best_rate {
                best = d;
                best_rate = expected / cost;
            }
            d += 1;
        }
        let st = unsafe { &mut *st_ptr };
        st.rounds += 1;
        if best == 0 {
            return self.probe_plain(st) as i64;
        }
        st.plain = Some(0);
        st.wait = Some(self.k.depth_probe_every);
        if best < most && st.rounds % self.k.depth_probe_every == 0 {
            best += 1;
        }
        best
    }

    /// One draft after `wait` plain rounds in a row; each probe doubles the wait until drafting wins again.
    fn probe_plain(&self, st: &mut State) -> bool {
        st.plain = Some(st.plain.unwrap_or(0) + 1);
        let wait = st.wait.unwrap_or(self.k.depth_probe_every);
        if st.plain.unwrap() < wait {
            return false;
        }
        st.plain = Some(0);
        st.wait = Some(std::cmp::min(2 * wait, self.k.plain_wait_most));
        true
    }

    /// Python `_head_depth`: the next round's head drafts for a stream (0 when forced, 1 with a copy ahead).
    pub fn head_depth(&mut self, who: &Who, budget: Option<i64>, probe: Probe) -> i64 {
        let d: i64 = if who.finished {
            0
        } else if let Some(b) = budget {
            b
        } else if self.node_probabilities {
            (self.most_drafts as i64).min(std::cmp::max(1, who.draft_room - 1))
        } else {
            self.depth(*who)
        };
        if who.forced {
            return 0;
        }
        if d != 0 && (probe.copy)(probe.ptr, who as *const Who) {
            return 1;
        }
        d
    }

    /// Head drafts for the streams of a shared round, sized by allocation over their chain chances.
    pub fn budgets(&mut self, whos: &[Who], probe: Probe, sampled: bool, out: &mut [i64]) {
        if self.node_probabilities {
            for (w, o) in whos.iter().zip(out.iter_mut()) {
                let inner = self.head_depth(w, None, probe);
                let granted: i64 = match w.granted {
                    Some(g) => g as i64,
                    None => self.most_drafts as i64,
                };
                *o = self.head_depth(w, Some(inner.min(granted + self.k.draft_slack)), probe);
            }
            return;
        }
        let mut most: Vec<i64> = Vec::with_capacity(whos.len());
        let mut probs: Vec<Vec<f64>> = Vec::with_capacity(whos.len());
        for w in whos {
            let m = (self.most_drafts as i64).min(std::cmp::max(1, w.draft_room - 1));
            most.push(m);
            let rates = self.rates(*w);
            probs.push(alloc::chain_probabilities(rates, m as usize));
        }
        let ones = vec![1u32; whos.len()];
        // drafts priced by their head steps: an overhead that held them would favour the depths it was measured at
        let head = alloc::HeadCost { step_ms: self.mtp_step_ms, batched: self.batched_heads };
        let max_rows = std::cmp::max(whos.len() as u64, self.batch_rows as u64);
        let fixed = self.fixed_ms(whos.len(), sampled);
        let mut counts = alloc::allocate_drafts(&ones, &probs, &self.shared_costs, fixed, max_rows, head);
        if self.plain_guard {
            // no draft where none pays; a probe after a growing run of plain rounds
            for (w, c) in whos.iter().zip(counts.iter_mut()) {
                let st = unsafe { (*w.state).as_mut().unwrap() };
                st.rounds += 1;
                if *c != 0 {
                    st.plain = Some(0);
                    st.wait = Some(self.k.depth_probe_every);
                } else {
                    *c = self.probe_plain(st) as u32;
                }
            }
            for (((w, m), c), o) in
                whos.iter().zip(most.iter()).zip(counts.iter()).zip(out.iter_mut())
            {
                *o = self.head_depth(w, Some((*m).min(*c as i64)), probe);
            }
            return;
        }
        for (((w, m), c), o) in whos.iter().zip(most.iter()).zip(counts.iter()).zip(out.iter_mut()) {
            *o = self.head_depth(w, Some((*m).min(std::cmp::max(1, *c as i64))), probe);
        }
    }

    /// A shared round's ms beyond its forward at this many streams (the nearest measured count, first seen on ties).
    pub fn overhead_ms(&self, streams: usize, sampled: bool) -> f64 {
        let o = match self.nearest(streams, sampled) {
            Some(o) => o,
            None => return 8.0,
        };
        o.ms + o.head
    }

    /// overheadMs without the head steps the measured rounds drafted.
    pub fn fixed_ms(&self, streams: usize, sampled: bool) -> f64 {
        match self.nearest(streams, sampled) {
            Some(o) => o.ms,
            None => 8.0,
        }
    }

    fn nearest(&self, streams: usize, sampled: bool) -> Option<Overhead> {
        let list = if sampled { &self.overhead } else { &self.greedy_overhead };
        if list.is_empty() {
            return None;
        }
        let mut best = list[0];
        for &o in &list[1..] {
            if distance(o.streams, streams) < distance(best.streams, streams) {
                best = o;
            }
        }
        Some(best)
    }

    /// The modeled time of a shared round's head steps for the depths it drafted.
    pub fn head_ms(&self, depths: &[i64]) -> f64 {
        let mut steps: i64 = 0;
        for &d in depths {
            steps = if self.batched_heads {
                std::cmp::max(steps, d)
            } else {
                steps + d
            };
        }
        self.mtp_step_ms * steps as f64
    }

    /// `sampled`: the round drew keyed samples, so it counts for sampled streams' overhead alone; `head_ms` its drafts.
    pub fn observe_overhead(
        &mut self,
        streams: u32,
        rows: u64,
        ms: f64,
        sampled: bool,
        head_ms: f64,
    ) {
        let forward = match self.shared_costs.get(rows as i64) {
            Some(v) => v,
            None => return,
        };
        let extra = if ms - forward > 0.0 { ms - forward } else { 0.0 };
        let fixed = if extra - head_ms > 0.0 { extra - head_ms } else { 0.0 };
        Self::add_overhead(&mut self.overhead, streams, fixed, extra - fixed);
        if !sampled {
            Self::add_overhead(&mut self.greedy_overhead, streams, fixed, extra - fixed);
        }
    }

    fn add_overhead(list: &mut Vec<Overhead>, streams: u32, fixed: f64, head: f64) {
        for o in list.iter_mut() {
            if o.streams == streams {
                o.ms = o.ms + 0.2 * (fixed - o.ms);
                o.head = o.head + 0.2 * (head - o.head);
                return;
            }
        }
        list.push(Overhead { streams, ms: fixed, head });
    }
}

fn distance(a: u32, b: usize) -> usize {
    let x: usize = a as usize;
    if x > b {
        x - b
    } else {
        b - x
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_rule(
        prior: &[f64],
        most_drafts: u32,
        family_costs: &Table,
        shared_costs: &Table,
        mtp_step_ms: f64,
        plain_guard: bool,
        batch_rows: u32,
    ) -> Rule {
        Rule {
            k: Constants::default(),
            prior: prior.to_vec(),
            most_drafts,
            family_costs: family_costs.clone(),
            shared_costs: shared_costs.clone(),
            mtp_step_ms,
            plain_guard,
            node_probabilities: false,
            batch_rows,
            batched_heads: false,
            round_ms: Table::new(),
            overhead: Vec::new(),
            greedy_ms: Table::new(),
            greedy_overhead: Vec::new(),
        }
    }

    fn no_copy(_: *mut c_void, _: *const Who) -> bool {
        false
    }

    #[test]
    fn a_depth_acceptance_estimate_moves_by_the_configured_weight_of_the_newest_round() {
        let empty = Table::new();
        let mut rule = empty_rule(&[0.5, 0.5], 2, &empty, &empty, 0.5, true, 8);
        rule.k.depth_rate = 0.08;
        let mut st: Option<State> = None;
        let who = Who {
            state: &mut st as *mut Option<State>,
            draft_room: 100,
            finished: false,
            forced: false,
            ..Default::default()
        };
        rule.observe_depth(who, 2, 1); // the first draft landed, the second did not
        let p = &st.as_ref().unwrap().p;
        assert!((p[0] - 0.54).abs() <= 1e-12);
        assert!((p[1] - 0.46).abs() <= 1e-12);
        rule.deinit();
    }

    #[test]
    fn depth_picks_the_most_tokens_a_ms_and_probes_deeper() {
        let mut fc = Table::new();
        for w in 1..5 {
            fc.put(w, 5.0 + w as f64);
        }
        let shared = Table::new();
        let mut rule = empty_rule(&[0.9, 0.9, 0.9], 3, &fc, &shared, 0.5, false, 8);
        let mut st: Option<State> = None;
        let who = Who {
            state: &mut st as *mut Option<State>,
            draft_room: 100,
            finished: false,
            forced: false,
            ..Default::default()
        };
        assert_eq!(rule.depth(who), 3);
        rule.deinit();
    }

    #[test]
    fn a_shared_rounds_drafts_come_out_the_same_whichever_depths_its_overhead_was_measured_at() {
        let mut shared = Table::new();
        for w in 1..17 {
            shared.put(w, 10.0 + 2.0 * w as f64);
        }
        let empty = Table::new();
        let mut unused: u8 = 0;
        let probe = Probe { ptr: &mut unused as *mut u8 as *mut c_void, copy: no_copy };
        let mut got = [[0i64; 2]; 2];
        for (measured, out) in [[1i64, 1], [3, 3]].into_iter().zip(got.iter_mut()) {
            let mut rule = empty_rule(&[0.9, 0.8, 0.7, 0.6], 4, &empty, &shared, 3.0, false, 16);
            // two streams' round: their pending rows and the drafts verified, 3 ms of its own, then each drafted step
            let rows: u64 = (2 + measured[0] + measured[1]) as u64;
            let head = rule.head_ms(&measured);
            rule.observe_overhead(2, rows, shared.get(rows as i64).unwrap() + 3.0 + head, false, head);
            let mut states: [Option<State>; 2] = [None, None];
            let [s0, s1] = &mut states;
            let whos = [
                Who {
                    state: s0 as *mut Option<State>,
                    draft_room: 100,
                    finished: false,
                    forced: false,
                    ..Default::default()
                },
                Who {
                    state: s1 as *mut Option<State>,
                    draft_room: 100,
                    finished: false,
                    forced: false,
                    ..Default::default()
                },
            ];
            rule.budgets(&whos, probe, false, out);
            rule.deinit();
            for st in states.iter_mut().flatten() {
                st.deinit();
            }
        }
        assert_eq!(got[0], got[1]);
    }
}
