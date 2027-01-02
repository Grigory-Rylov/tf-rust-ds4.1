//! A round's windows (Python `_plan_window`, `_copy_proposal`, `_allocate`): forced, copied or drafted rows.
//! Port of `ref/lanes/windows.zig`.

use std::ffi::c_void;

use crate::accept;
use crate::allocate as alloc;
use crate::backend as be;
use crate::backend::BackendResult;
use crate::depth;
use crate::engine::Engine;
use crate::events::{f, Value};
use crate::fill;
use crate::shape;
use crate::stream::Stream;
use crate::trail;

pub const LONGEST_GRAFT: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Forced,
    Copy,
    Head,
    Fill,
    Grammar,
    None,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Forced => "forced",
            Kind::Copy => "copy",
            Kind::Head => "head",
            Kind::Fill => "fill",
            Kind::Grammar => "grammar",
            Kind::None => "none",
        }
    }
}

/// One stream's window as planned, then as allocated (Python's plan lists).
#[derive(Clone)]
pub struct Plan {
    pub stream: *mut Stream,
    pub position: u64, // the stream's cache length when the round started
    pub kind: Kind,
    pub held: u32,             // head drafts the backend holds
    pub tokens: Vec<u32>,      // drafts known on the host (forced, copied, tree)
    pub forced: Vec<u32>,
    pub parents: Option<Vec<i32>>, // a tree's drafts' parents
    pub branch_from: u32,      // the first row of suffix-match branches (0: none)
    pub tried: bool,           // the planner read the head's chain back to graft branches
    pub lanes: Option<shape::Shape>, // the held drafts' tree shape (each lane's depth and rank)
    pub masks: Vec<u32>,       // structured output: the rows' allowed-token bits (constrain)
    pub grammar_from: u32,     // the first row the grammar drafted itself (0: none)
    pub recalled: bool,        // the copy came from Recall's record
    pub graft_recalled: Vec<bool>, // each row from branch_from: a Recall candidate grafted it
}

impl Plan {
    pub fn count(&self) -> usize {
        self.held as usize + self.tokens.len()
    }

    /// Whether window row `r` (a graft) is Recall's.
    pub fn recall_row(&self, r: usize) -> bool {
        if self.branch_from == 0 || r < self.branch_from as usize {
            return false;
        }
        let i = r - self.branch_from as usize;
        i < self.graft_recalled.len() && self.graft_recalled[i]
    }
}

/// A copied continuation and its source: the stream's own context, or Recall's record.
#[derive(Clone, Default)]
pub struct Copy {
    pub tokens: Vec<u32>,
    pub recalled: bool,
}

/// Forced tokens first, then a copied continuation, then the head's drafts (Python `_plan_window`).
pub fn plan(
    e: &mut Engine,
    s: &mut Stream,
    copied: Option<&Copy>,
) -> BackendResult<Plan> {
    let mut p = Plan {
        stream: s as *mut Stream,
        position: s.cache_len,
        kind: Kind::None,
        held: 0,
        tokens: Vec::new(),
        forced: Vec::new(),
        parents: None,
        branch_from: 0,
        tried: false,
        lanes: None,
        masks: Vec::new(),
        grammar_from: 0,
        recalled: false,
        graft_recalled: Vec::new(),
    };
    let queued = s.next.take();
    if !s.force.is_empty() {
        let width: usize = if s.drafts {
            e.cfg.base_width.min(e.cfg.batch_rows) as usize
        } else {
            1
        };
        let take = (width - 1).min(s.force.len());
        let forced: Vec<u32> = s.force.drain(0..take).collect();
        p.kind = Kind::Forced;
        p.forced = forced.clone();
        p.tokens = forced;
    } else {
        let mut copy = Copy::default();
        if let Some(c) = copied {
            copy = c.clone();
        } else if s.drafts {
            copy = copy_proposal(e, s);
        }
        if !copy.tokens.is_empty() {
            p.kind = Kind::Copy;
            p.recalled = copy.recalled;
            p.tokens = copy.tokens;
        } else if s.drafts && queued.is_some() {
            let q = queued.unwrap();
            if let Some(t) = q.tokens {
                p.tokens = t;
                if let Some(parents) = q.parents {
                    if !accept::is_chain(&parents) {
                        p.parents = Some(parents);
                    }
                }
            } else {
                p.held = q.count;
                if let Some(l) = s.lanes.as_ref() {
                    // a held tree is a lone stream's (shared rounds verify chains); a chain's lanes are observed too
                    if let Some(parents) = q.parents {
                        if e.alone {
                            p.parents = Some(parents);
                        } else {
                            p.held = 0;
                        }
                    }
                    if p.held > 0 {
                        p.lanes = Some(l.clone());
                    }
                }
            }
            if p.count() > 0 {
                p.kind = Kind::Head;
            }
        }
    }
    if e.cfg.fill_lanes > 0
        && s.drafts
        && p.kind != Kind::Forced
        && (p.parents.is_none() || p.lanes.is_some())
    {
        fill_lanes(e, s, &mut p)?;
    }
    trail::event(
        e,
        &[
            f("ev", trail::str("plan")),
            f("stream", trail::str(&s.id)),
            f("kind", trail::str(p.kind.name())),
            f("n", trail::int(p.count())),
            f("tree", Value::Bool(p.parents.is_some())),
        ],
    );
    Ok(p)
}

/// Suffix-match branches grafted onto the planned drafts, up to cfg.fill_lanes rows.
fn fill_lanes(e: &mut Engine, s: &mut Stream, p: &mut Plan) -> BackendResult<()> {
    let first = p.count();
    let room = (e.cfg.fill_lanes as usize)
        .saturating_sub(1 + first)
        .min(s.graft_room.unwrap_or(u32::MAX) as usize);
    if room == 0 {
        return Ok(());
    }
    let found = candidates(e, s, room, s.rounds % 8 == 0);
    if found.is_empty() {
        return Ok(());
    }
    // the trunk's lanes: the drafts in order for a chain, a tree's rank-0 path from the pending row
    let mut trunk_lanes = [0usize; shape::MAX_DEPTH * shape::RANKS * 4];
    let levels = if let Some(l) = p.lanes.as_ref() {
        shape::chain_lanes(l, &mut trunk_lanes)
    } else {
        first
    };
    if p.lanes.is_none() {
        for k in 0..first {
            trunk_lanes[k] = k;
        }
    }
    let trunk = match head_trunk(e, s, p, levels)? {
        Some(t) => t,
        None => return Ok(()),
    };
    p.tried = p.held > 0;
    let b = fill::graft(&trunk, &found, room);
    if b.tokens.is_empty() {
        return Ok(());
    }
    let mut parents = vec![0i32; first + b.tokens.len()];
    if let Some(held) = p.parents.as_ref() {
        parents[..first].copy_from_slice(held);
    } else {
        for k in 0..first {
            parents[k] = k as i32 - 1;
        }
    }
    // a graft's parent: the pending row, a trunk level (that level's lane), or one of its own rows (after the drafts)
    for (q, &g) in parents[first..].iter_mut().zip(b.parents.iter()) {
        *q = if g < 0 {
            -1
        } else if (g as usize) < levels {
            trunk_lanes[g as usize] as i32
        } else {
            (first + (g as usize) - levels) as i32
        };
    }
    if p.held > 0 {
        p.tokens = b.tokens;
    } else {
        p.tokens.extend_from_slice(&b.tokens);
    }
    p.parents = Some(parents);
    p.branch_from = (1 + first) as u32;
    p.graft_recalled = b.recalled;
    if p.kind == Kind::None {
        p.kind = Kind::Fill;
    }
    Ok(())
}

/// Graft candidates: the context's while its rows land, then Recall's while its do (both on a probe round); own first.
pub fn candidates(
    e: &Engine,
    s: &Stream,
    room: usize,
    probe_round: bool,
) -> Vec<fill::Proposal> {
    let live = s.graft_hit >= e.cfg.fill_floor || probe_round;
    let own: Vec<fill::Proposal> = if !live {
        Vec::new()
    } else {
        fill::suffix_candidates(
            &s.context,
            LONGEST_GRAFT,
            e.cfg.fill_match as usize,
            room,
            8,
        )
    };
    let Some(rp) = s.recall else {
        return own;
    };
    if s.recall_hit < e.cfg.fill_floor && !probe_round {
        return own;
    }
    let recalled = unsafe { &mut *rp }.candidates(
        &s.context,
        room,
        8usize.saturating_sub(own.len()).max(2),
        LONGEST_GRAFT as u32,
    );
    fill::merge(own, &recalled)
}

/// The planned drafts' trunk of `levels` lanes: host drafts as they are, held ones with the head's ranks (null: unread).
fn head_trunk(
    e: &mut Engine,
    s: &mut Stream,
    p: &Plan,
    levels: usize,
) -> BackendResult<Option<fill::Trunk>> {
    if p.held == 0 {
        return Ok(Some(fill::Trunk { tokens: p.tokens.clone(), others: Vec::new() }));
    }
    let mut alts = vec![be::Alternative::default(); levels];
    let got = e.backend.alternatives(s, &mut alts)?;
    if got < levels {
        return Ok(None);
    }
    let mut chain = Vec::with_capacity(levels);
    let mut others = Vec::with_capacity(levels);
    for x in &alts[..levels] {
        chain.push(x.tokens[0]);
        others.push([x.tokens[1], x.tokens[2], x.tokens[3]]);
    }
    Ok(Some(fill::Trunk { tokens: chain, others }))
}

/// A copy from the context backed by `enter_match` ids (Python `_copy_proposal`), else Recall's when it should pay.
/// Without copy_proposals (TF_DS_NO_COPIES=1 on a drafted DeepSeek stream) the suffix-lookup copies are skipped.
pub fn copy_proposal(e: &Engine, s: &mut Stream) -> Copy {
    if e.cfg.max_copy == 0 || !s.force.is_empty() {
        return Copy::default();
    }
    let width: u32 = if e.alone {
        s.copy_width.unwrap_or(e.cfg.first_copy)
    } else {
        e.cfg.first_copy
    };
    let most = (width as i64).min(s.draft_room() - 1);
    if let Some(p) = s.proposer.as_mut() {
        if copy_allowed(e.cfg.copy_proposals, e.cfg.max_copy, s.force.len())
            && (!e.alone || e.cfg.lone_copies)
        {
            let copied = p.propose(&s.context, most).to_vec();
            if copied.len() >= 2 && p.last_match() >= e.cfg.enter_match {
                return Copy { tokens: copied, recalled: false };
            }
        }
    }
    let Some(rp) = s.recall else {
        return Copy::default();
    };
    if most < 2 {
        return Copy::default();
    }
    let got = unsafe { &mut *rp }
        .propose(&s.context, most as usize, s.rounds)
        .to_vec();
    if got.len() >= 2 {
        Copy { tokens: got, recalled: true }
    } else {
        Copy::default()
    }
}

pub fn copy_ahead(ptr: *mut c_void, w: *const depth::Who) -> bool {
    unsafe {
        let e = &mut *(ptr as *mut Engine);
        let Some(sp) = (*w).stream else {
            return false;
        };
        let s = &mut *(sp as *mut Stream);
        let copied = copy_proposal(e, s);
        !copied.tokens.is_empty()
    }
}

pub fn probe(e: *mut Engine) -> depth::Probe {
    depth::Probe {
        ptr: e as *mut c_void,
        copy: copy_ahead,
    }
}

pub fn who(s: &mut Stream) -> depth::Who {
    depth::Who {
        state: &mut s.depth as *mut Option<depth::State>,
        draft_room: s.draft_room(),
        finished: s.finished,
        forced: !s.force.is_empty(),
        granted: s.granted,
        stream: Some(s as *mut Stream as *mut c_void),
        sampled: s.sampling.is_some(),
    }
}

/// Whether any of a round's streams draws keyed samples (its rows carry their host work).
pub fn any_sampled(plans: &[Plan]) -> bool {
    for p in plans {
        if unsafe { &*p.stream }.sampling.is_some() {
            return true;
        }
    }
    false
}

/// Trim draft prefixes by landing probability to the shared width with the most expected tokens a ms.
pub fn allocate(e: &mut Engine, plans: &mut [Plan]) -> BackendResult<()> {
    let n = plans.len();
    let mut fixed = vec![0u32; n];
    let mut probs: Vec<Vec<f64>> = Vec::with_capacity(n);
    for i in 0..n {
        let count = plans[i].count();
        if plans[i].kind == Kind::Forced || count == 0 {
            fixed[i] = 1 + if plans[i].kind == Kind::Forced { count as u32 } else { 0 };
            probs.push(Vec::new());
        } else if plans[i].kind == Kind::Copy {
            fixed[i] = 1;
            probs.push(alloc::chain_probabilities(&[e.cfg.copy_rate], count));
        } else {
            fixed[i] = 1;
            let sp = plans[i].stream;
            probs.push(node_chances(e, unsafe { &mut *sp }, count)?);
        }
    }
    let overhead = solo_head_overhead(
        e.cfg.solo_head_overhead_ms,
        e.rule.overhead_ms(n, any_sampled(plans)),
        e.alone,
        n,
        if n > 0 { plans[0].kind } else { Kind::None },
    );
    let mut counts = alloc::allocate(
        &fixed,
        &probs,
        &e.cfg.shared_costs,
        overhead,
        n.max(e.cfg.batch_rows as usize) as u64,
    );
    // A shared round's floor: every stream keeps at least `draft_floor` drafts (basalt's
    // batch_confident_shares: at least 2, at most 4), capped by the drafts it holds.
    let caps: Vec<usize> = probs.iter().map(|p| p.len()).collect();
    alloc::apply_floor(&mut counts, &caps, e.cfg.draft_floor);
    for i in 0..n {
        let c = counts[i];
        let p = &mut plans[i];
        if p.kind == Kind::Head {
            unsafe { &mut *p.stream }.granted = Some(c);
        }
        let chances_len = probs[i].len();
        if chances_len == 0 || c as usize == chances_len {
            continue;
        }
        if c == 0 {
            p.kind = Kind::None;
            p.held = 0;
            p.tokens.clear();
            p.parents = None;
        } else if let Some(parents) = p.parents.take() {
            let tree = accept::sanitize_tree(&p.tokens, &parents, c as usize);
            p.tokens = tree.tokens;
            p.parents = Some(tree.parents);
        } else if p.held > 0 {
            p.held = c;
        } else {
            p.tokens.truncate(c as usize);
        }
    }
    let rows: Vec<Value> = plans
        .iter()
        .map(|p| {
            Value::List(vec![
                trail::str(p.kind.name()),
                trail::int(p.count()),
            ])
        })
        .collect();
    trail::event(
        e,
        &[
            f("ev", trail::str("alloc")),
            f("plans", Value::List(rows)),
        ],
    );
    Ok(())
}

/// The head's chance for each held draft, else chain chances from the stream's per-depth acceptance.
pub fn node_chances(e: &mut Engine, s: &mut Stream, n: usize) -> BackendResult<Vec<f64>> {
    if e.cfg.node_probabilities {
        let mut out = vec![0.0f64; n];
        if e.backend.probabilities(s, &mut out)? {
            return Ok(out);
        }
    }
    let rates = e.rule.rates(who(s));
    Ok(alloc::chain_probabilities(rates, n))
}

/// Structured output: the rows an accepted path can use, each row's bits, and the grammar's drafts after a lone chain.
pub fn constrain(e: &mut Engine, p: &mut Plan) -> BackendResult<()> {
    let sp = p.stream;
    let s = unsafe { &mut *sp };
    let Some(gp) = s.grammar else {
        return Ok(());
    };
    if p.held > 0 {
        // the held drafts (a chain or a tree, in window order) come back as host tokens, grafts after them
        let held_count = p.held as usize;
        let mut held = vec![0u32; held_count];
        e.backend.held(s, &mut held)?;
        held.extend_from_slice(&p.tokens);
        p.tokens = held;
        p.held = 0;
    }
    let mut rows = vec![0u32; 1 + p.tokens.len()];
    rows[0] = s.pending.expect("pending");
    rows[1..].copy_from_slice(&p.tokens);
    let grows = s.drafts && p.kind != Kind::Forced && e.alone;
    let room = if grows {
        rows.len().max(e.cfg.family_width as usize)
    } else {
        rows.len()
    };
    let row_parents = accept::row_parents(rows.len(), p.parents.as_deref());
    let w = unsafe { &mut *gp }.window(&rows, &row_parents, p.kind == Kind::Forced, room)?;
    p.masks = w.masks;
    if w.rows.len() == rows.len() && w.extra.is_empty() {
        return Ok(());
    }
    if w.rows.len() < rows.len() {
        p.lanes = None; // the tree shape no longer matches the rows
    }
    let mut kept: Vec<u32> = Vec::with_capacity(w.rows.len() - 1 + w.extra.len());
    for &r in &w.rows[1..] {
        kept.push(rows[r as usize]);
    }
    kept.extend_from_slice(&w.extra);
    p.tokens = kept;
    if !w.extra.is_empty() {
        p.grammar_from = w.rows.len() as u32;
    }
    if p.parents.is_some() {
        let mut parents: Vec<i32> = Vec::with_capacity(p.tokens.len());
        for &r in &w.parents[1..] {
            parents.push(r - 1);
        }
        // the grammar's own drafts extend the chain past its last kept row
        let mut parent = w.rows.len() as i32 - 2;
        for _ in 0..w.extra.len() {
            parents.push(parent);
            parent += 1;
        }
        p.parents = if accept::is_chain(&parents) {
            None
        } else {
            Some(parents)
        };
    }
    if p.branch_from > 0 {
        let mut below: u32 = 0;
        for &r in &w.rows {
            if r < p.branch_from {
                below += 1;
            }
        }
        if !p.graft_recalled.is_empty() {
            // the kept rows are in window order: the grafts' sources follow them
            let mut flags: Vec<bool> = Vec::with_capacity(w.rows.len() - below as usize);
            for &r in &w.rows[below as usize..] {
                flags.push(p.recall_row(r as usize));
            }
            p.graft_recalled = flags;
        }
        p.branch_from = below;
    }
    if p.kind != Kind::Forced && w.rows.len() == 1 {
        p.kind = if !w.extra.is_empty() {
            Kind::Grammar
        } else {
            Kind::None
        };
    }
    Ok(())
}

/// The window's parents (when a tree) and keyed positions, computed from the plan's rows.
pub fn parts(p: &Plan) -> Result<(Option<Vec<i32>>, Vec<u64>), accept::AcceptError> {
    let rows = 1 + p.count();
    let full = accept::row_parents(rows, p.parents.as_deref());
    let ds = accept::depths(&full)?;
    let positions = ds.iter().map(|&d| p.position + 1 + d as u64).collect();
    let parents = if p.parents.is_some() {
        Some(full)
    } else {
        None
    };
    Ok((parents, positions))
}

/// The window's rows, parents and keyed positions, ready for the backend.
pub fn build<'a>(
    _e: &Engine,
    p: &'a Plan,
    early: bool,
    parents: &'a Option<Vec<i32>>,
    positions: &'a [u64],
) -> be::Window<'a> {
    let s = unsafe { &*p.stream };
    be::Window {
        stream: s,
        pending: s.pending.expect("pending"),
        held: p.held,
        tokens: &p.tokens,
        parents: parents.as_deref(),
        positions,
        early,
        masks: &p.masks,
    }
}

pub fn row_parents(_e: &Engine, w: be::Window<'_>) -> Vec<i32> {
    match w.parents {
        Some(p) => p.to_vec(),
        None => accept::row_parents(w.rows(), None),
    }
}

/// The rows' tokens: the pending one, then the drafts (held drafts as the backend read them back).
pub fn tokens(_e: &Engine, w: be::Window<'_>, o: &be::Verified<'_>) -> Vec<u32> {
    let mut out = vec![0u32; w.rows()];
    out[0] = w.pending;
    let held = w.held as usize;
    out[1..1 + held].copy_from_slice(&o.drafts[..held]);
    out[1 + held..].copy_from_slice(w.tokens);
    out
}

// Only an opted-in, truly solo head window uses the fixed overhead.
fn solo_head_overhead(
    fixed: Option<f64>,
    observed: f64,
    alone: bool,
    streams: usize,
    kind: Kind,
) -> f64 {
    if alone && streams == 1 && kind == Kind::Head {
        fixed.unwrap_or(observed)
    } else {
        observed
    }
}

// A backend may opt out of suffix-lookup copies; the other gates are unchanged.
fn copy_allowed(enabled: bool, max_copy: u32, forced: usize) -> bool {
    enabled && max_copy != 0 && forced == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_cost_excludes_shared_copied_forced_and_unconfigured_windows() {
        assert_eq!(solo_head_overhead(Some(3.5), 8.0, true, 1, Kind::Head), 3.5);
        assert_eq!(solo_head_overhead(None, 8.0, true, 1, Kind::Head), 8.0);
        assert_eq!(solo_head_overhead(Some(3.5), 8.0, false, 1, Kind::Head), 8.0);
        assert_eq!(solo_head_overhead(Some(3.5), 8.0, true, 2, Kind::Head), 8.0);
        for kind in [Kind::Copy, Kind::Forced, Kind::Fill, Kind::None] {
            assert_eq!(solo_head_overhead(Some(3.5), 8.0, true, 1, kind), 8.0);
        }
    }

    #[test]
    fn copy_opt_out_only_closes_the_copy_gate() {
        assert!(copy_allowed(true, 5, 0));
        assert!(!copy_allowed(false, 5, 0));
        assert!(!copy_allowed(true, 0, 0));
        assert!(!copy_allowed(true, 5, 2));
    }
}
