//! The lane round loop (Python FamilyRounds and SharedRounds): every decision and cost update in Python's order.
//! Port of `ref/lanes/engine.zig`.

use std::sync::Arc;

use crate::accept;
use self::backend::{
    Backend, BackendResult, Clock, DraftRequest, Feed, Mark, Verified, Window,
};
use self::config::Config;
use self::depth::{Rule, Who};
use crate::events::{f, Log, Value};
use crate::fill;
use crate::logprob::Row as LogRow;
use crate::plan_lanes::{self, Costs, Grafts};
use self::shape::{Odds, Shape};
use self::stream::{Held, Mode, Reason, Stream};
use self::table::Table;
use crate::trail;
use self::windows::{self as win, Copy, Kind, Plan};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unread {
    pub event: usize,
    pub handle: u64,
}

pub struct Outcome {
    pub got: Vec<u32>,
    pub path: Vec<u32>,
    pub cut: Option<usize>,
    pub follow: Vec<u32>,
}

pub struct StepResult {
    pub rows: u32,
    pub keep: u32,
    pub got: Vec<u32>,
}

pub struct Engine {
    pub cfg: Arc<Config>,
    pub backend: Box<dyn Backend>,
    pub clock: Box<dyn Clock>,
    pub log: Option<Log>,
    pub rule: Rule,
    /// admitted streams in admission order (Python `_live`)
    pub live: Vec<*mut Stream>,
    pub drafted: u64,
    pub accepted: u64,
    pub shared_rounds: u64,
    /// this step has one live stream: its copies may take their ramp
    pub alone: bool,
    pub steps: u64,
    /// queued draws the log reads at the step's end
    pub unread: Vec<Unread>,
}

impl Engine {
    pub fn init(cfg: &Config, backend: Box<dyn Backend>, clock: Box<dyn Clock>) -> Engine {
        let rule = Rule {
            k: cfg.k,
            prior: cfg.depth_prior.clone(),
            most_drafts: cfg.most_drafts,
            family_costs: cfg.family_costs.clone(),
            shared_costs: cfg.shared_costs.clone(),
            mtp_step_ms: cfg.mtp_step_ms,
            plain_guard: cfg.plain_guard,
            node_probabilities: cfg.node_probabilities,
            batch_rows: cfg.batch_rows,
            batched_heads: cfg.draft_streams,
            round_ms: Table::new(),
            overhead: Vec::new(),
            greedy_ms: Table::new(),
            greedy_overhead: Vec::new(),
        };
        Engine {
            cfg: Arc::new((*cfg).clone()),
            backend,
            clock,
            log: None,
            rule,
            live: Vec::new(),
            drafted: 0,
            accepted: 0,
            shared_rounds: 0,
            alone: true,
            steps: 0,
            unread: Vec::new(),
        }
    }

    pub fn deinit(&mut self) {
        self.live.clear();
        self.unread.clear();
        self.rule.deinit();
    }

    /// Streams holding or about to hold a row (paused ones included).
    pub fn active_count(&self) -> usize {
        let mut n: usize = 0;
        for &sp in &self.live {
            let s = unsafe { &*sp };
            n += usize::from(!s.finished);
        }
        n
    }

    pub fn add_stream(&mut self, s: &mut Stream) -> BackendResult<()> {
        crate::open::add(self, s)
    }

    pub fn opened(&mut self, s: &mut Stream) -> BackendResult<()> {
        crate::open::opened(self, s)
    }

    pub fn fills(&self) -> bool {
        crate::open::fills(self)
    }

    pub fn fill_stream(&mut self, s: &mut Stream, first: bool) -> BackendResult<bool> {
        crate::open::fill_stream(self, s, first)
    }

    /// Take over a stream another driver decoded so far: its cache settled, `pending` and `cache_len` set, no drafts held.
    pub fn adopt(&mut self, s: &mut Stream) -> BackendResult<()> {
        self.live.push(s as *mut Stream);
        Ok(())
    }

    /// Give a live stream to another driver between rounds, its round state dropped (adopt takes it back).
    pub fn detach(&mut self, s: &mut Stream) -> bool {
        if s.inflight.is_some() || s.finished {
            return false;
        }
        let sp = s as *mut Stream;
        for (i, &x) in self.live.iter().enumerate() {
            if x != sp {
                continue;
            }
            self.live.remove(i);
            s.drop_round_state();
            return true;
        }
        false
    }

    /// Release a cancelled stream between rounds: no pending draws or drafts.
    pub fn discard(&mut self, s: &mut Stream) {
        s.finished = true;
        s.reason = Reason::Cancelled;
        let sp = s as *mut Stream;
        if let Some(i) = self.live.iter().position(|&x| x == sp) {
            self.live.remove(i);
        }
        self.release(s);
    }

    /// One round for every live stream (Python `_family_step`).
    pub fn step(&mut self) -> BackendResult<()> {
        trail::event(
            self,
            &[
                f("ev", trail::str("step")),
                f("index", trail::int(self.steps)),
            ],
        );
        self.steps += 1;
        let mut live: Vec<*mut Stream> = Vec::new();
        for &sp in &self.live {
            let s = unsafe { &*sp };
            if !s.finished && !s.paused {
                live.push(sp);
            }
        }
        if live.len() > 1 && self.cfg.family_streams {
            // a shared round is synchronous: a stream that ran a step ahead lands its queued token first
            for &sp in &live {
                let s = unsafe { &mut *sp };
                if s.inflight.is_some() {
                    self.land_inflight(s)?;
                }
            }
            live.retain(|&sp| !unsafe { &*sp }.finished);
        }
        self.alone = live.len() == 1;
        if live.len() > 1 && self.cfg.family_streams {
            let chosen = self.take_turns(&live)?;
            self.shared_rounds += 1;
            for &sp in &chosen {
                unsafe { &mut *sp }.served = Some(self.shared_rounds);
            }
            self.round_streams(&chosen)?;
        } else {
            for &sp in &live {
                let s = unsafe { &mut *sp };
                // logprobs and grammars take verify windows: rows' logits are read, or bits made, before a forward
                let windowed = (self.cfg.family_mtp && s.drafts)
                    || !self.cfg.pipelined
                    || s.logprobs.is_some()
                    || s.grammar.is_some();
                let r = if windowed {
                    self.family_round(s, None)?
                } else {
                    self.pipelined_round(s)?
                };
                s.min_rows = if s.min_rows == 0 {
                    r.rows
                } else {
                    s.min_rows.min(r.rows)
                };
            }
        }
        trail::resolve(self)?;
        let mut kept: usize = 0;
        let n = self.live.len();
        for i in 0..n {
            let sp = self.live[i];
            let s = unsafe { &mut *sp };
            if s.finished {
                trail::finish(self, s);
                self.release(s);
                continue;
            }
            self.live[kept] = sp;
            kept += 1;
        }
        self.live.truncate(kept);
        trail::state(self);
        Ok(())
    }

    /// Least recently served streams within the stream and row limits, never cutting pending or forced rows.
    fn take_turns(&mut self, live: &[*mut Stream]) -> BackendResult<Vec<*mut Stream>> {
        let mut order: Vec<usize> = (0..live.len()).collect();
        let served = |i: usize| -> i64 {
            let s = unsafe { &*live[i] };
            match s.served {
                Some(v) => v.try_into().unwrap_or(i64::MAX),
                None => -1,
            }
        };
        order.sort_by(|&x, &y| served(x).cmp(&served(y)).then(x.cmp(&y)));
        let mut chosen: Vec<usize> = Vec::new();
        let mut rows: u64 = 0;
        for &i in &order {
            let s = unsafe { &*live[i] };
            let need: u64 = if s.drafts {
                (self.cfg.base_width
                    .min(self.cfg.batch_rows)
                    .min(1 + s.force.len() as u32)) as u64
            } else {
                1
            };
            if chosen.len() == self.cfg.batch_streams as usize
                || (!chosen.is_empty() && rows + need > self.cfg.batch_rows as u64)
            {
                break;
            }
            chosen.push(i);
            rows += need;
        }
        chosen.sort_unstable();
        let out: Vec<*mut Stream> = chosen.iter().map(|&i| live[i]).collect();
        let ids: Vec<Value> = chosen
            .iter()
            .map(|&i| trail::str(&unsafe { &*live[i] }.id))
            .collect();
        trail::event(
            self,
            &[
                f("ev", trail::str("turns")),
                f("streams", trail::list(ids)),
            ],
        );
        Ok(out)
    }

    /// One stream's round: verify pending and drafted tokens together, keep drafts to the first mismatch.
    fn family_round(
        &mut self,
        s: &mut Stream,
        copied: Option<Copy>,
    ) -> BackendResult<StepResult> {
        self.clock.start();
        let priced = s.priced.take();
        let mut plan = win::plan(self, s, copied.as_ref())?;
        if plan.kind == Kind::Head && self.cfg.node_probabilities {
            win::allocate(self, std::slice::from_mut(&mut plan))?;
        }
        win::constrain(self, &mut plan)?;
        let early = self.cfg.family_mtp
            && s.drafts
            && plan.kind != Kind::Forced
            && self.cfg.speculate_early
            && plan.parents.is_none()
            && s.grammar.is_none();
        let (parents, positions) = win::parts(&plan)?;
        let window = win::build(self, &plan, early, &parents, &positions);
        let rows = window.rows();
        let mut sampled = vec![0u32; rows];
        let mut drafts = vec![0u32; rows - 1];
        let mut logrows = if s.logprobs.is_some() {
            vec![LogRow::default(); rows]
        } else {
            Vec::new()
        };
        let mut out = [Verified {
            sampled: &mut sampled,
            drafts: &mut drafts,
            rows: &mut logrows,
        }];
        self.backend
            .verify(std::slice::from_ref(&window), &mut out)?;
        let tokens = win::tokens(self, window, &out[0]);
        let row_parents = win::row_parents(self, window);
        let o = self.conclude(
            s,
            &plan,
            &out[0].sampled[..],
            &out[0].rows[..],
            &tokens,
            &row_parents,
            window.positions,
        )?;
        if o.path.len() < rows || plan.parents.is_some() {
            let paths: [&[u32]; 1] = [o.path.as_slice()];
            self.backend
                .keep(std::slice::from_ref(&window), &paths)?;
        }
        let held_levels = s.held_levels;
        if self.cfg.family_mtp && s.drafts {
            if early && o.cut.is_none() {
                let w = win::who(s);
                let probe = win::probe(self);
                let d = self.rule.head_depth(&w, None, probe) as u32;
                let position = s.cache_len + 1;
                self.ask_drafts(vec![DraftRequest {
                    stream: s,
                    follow: &o.follow,
                    first: None,
                    rows: Some(&o.path),
                    start: plan.position,
                    position,
                    depth: d,
                    early: true,
                    lanes: None,
                    ranks: false,
                }])?;
            } else {
                if early {
                    self.backend.unspeculate(s)?;
                }
                self.draft_late(s, plan.position, &o.follow, &o.path, None)?;
            }
            if plan.kind == Kind::Head || (plan.kind == Kind::None && self.cfg.plain_guard) {
                let ms = self.clock.elapsed_ms(Mark::Cost);
                let first = s.rounds == 1; // a stream's first round carries the prefill-to-decode switch
                trail::event(
                    self,
                    &[
                        f("ev", trail::str("cost")),
                        f("stream", trail::str(&s.id)),
                        f("drafts", trail::int(rows - 1)),
                        f("init", trail::boolean(first)),
                        f("ms", crate::events::bits(ms)),
                    ],
                );
                let w = win::who(s);
                self.rule
                    .observe_cost((rows - 1) as i64, ms, first, Some(w));
            }
        }
        if s.graft_room.is_some() && s.rounds > 1 {
            // the stream's round time beyond its window and head levels, for the lane planner
            if let Some(w) = self.cfg.lane_costs.get(rows as i64) {
                let over = self.clock.elapsed_ms(Mark::Cost)
                    - w
                    - self.cfg.mtp_step_ms * held_levels as f64;
                let slot = if plan.lanes.is_some() && plan.parents.is_some() {
                    &mut s.tree_over
                } else {
                    &mut s.round_over
                };
                *slot = Some(match *slot {
                    Some(x) => x + 0.25 * (over - x),
                    None => over,
                });
            }
            // the pick that shaped this round, priced from its own measured rounds next time
            if let Some(p) = priced {
                s.measured[p.choice].add(self.clock.elapsed_ms(Mark::Cost) - p.ms);
            }
        }
        if plan.kind == Kind::Head {
            let ms = self.clock.elapsed_ms(Mark::Overhead);
            trail::event(
                self,
                &[
                    f("ev", trail::str("overhead")),
                    f("streams", trail::int(1)),
                    f("rows", trail::int(rows)),
                    f("ms", crate::events::bits(ms)),
                ],
            );
            self.rule
                .observe_overhead(1, rows as u64, ms, s.sampling.is_some(), 0.0);
        }
        Ok(StepResult {
            rows: rows as u32,
            keep: o.path.len() as u32,
            got: o.got,
        })
    }

    /// The stream windows of a shared round in one forward, then each verified, committed and drafted on its own.
    fn round_streams(&mut self, entries: &[*mut Stream]) -> BackendResult<()> {
        self.clock.start();
        let mut plans: Vec<Plan> = Vec::with_capacity(entries.len());
        for &sp in entries {
            let s = unsafe { &mut *sp };
            plans.push(win::plan(self, s, None)?);
        }
        win::allocate(self, &mut plans)?;
        for p in plans.iter_mut() {
            win::constrain(self, p)?;
        }
        let mut parts: Vec<(Option<Vec<i32>>, Vec<u64>)> = Vec::with_capacity(plans.len());
        for p in &plans {
            parts.push(win::parts(p)?);
        }
        let windows: Vec<Window<'_>> = plans
            .iter()
            .enumerate()
            .map(|(i, p)| win::build(self, p, false, &parts[i].0, &parts[i].1))
            .collect();
        let row_counts: Vec<usize> = windows.iter().map(|w| w.rows()).collect();
        let mut sampled: Vec<Vec<u32>> =
            row_counts.iter().map(|&r| vec![0u32; r]).collect();
        let mut drafts: Vec<Vec<u32>> = row_counts
            .iter()
            .map(|&r| vec![0u32; r - 1])
            .collect();
        let mut logrows: Vec<Vec<LogRow>> = plans
            .iter()
            .zip(row_counts.iter())
            .map(|(p, &r)| {
                if unsafe { &*p.stream }.logprobs.is_some() {
                    vec![LogRow::default(); r]
                } else {
                    Vec::new()
                }
            })
            .collect();
        let mut out: Vec<Verified<'_>> = sampled
            .iter_mut()
            .zip(drafts.iter_mut())
            .zip(logrows.iter_mut())
            .map(|((s, d), r)| Verified {
                sampled: s.as_mut_slice(),
                drafts: d.as_mut_slice(),
                rows: r.as_mut_slice(),
            })
            .collect();
        self.backend.verify(&windows, &mut out)?;
        let total: u64 = row_counts.iter().map(|&r| r as u64).sum();
        let mut outcomes: Vec<Option<Outcome>> = (0..plans.len()).map(|_| None).collect();
        for i in 0..plans.len() {
            let p = &plans[i];
            let w = &windows[i];
            let tokens = win::tokens(self, *w, &out[i]);
            let rp = win::row_parents(self, *w);
            let s = unsafe { &mut *p.stream };
            let sampled_slice: &[u32] = &out[i].sampled[..];
            let rows_lp: &[LogRow] = &out[i].rows[..];
            let oc = self.conclude(
                s,
                p,
                sampled_slice,
                rows_lp,
                &tokens,
                &rp,
                w.positions,
            )?;
            let rows_u32 = w.rows() as u32;
            s.min_rows = if s.min_rows == 0 {
                rows_u32
            } else {
                s.min_rows.min(rows_u32)
            };
            outcomes[i] = Some(oc);
        }
        let mut heads: Vec<usize> = Vec::new();
        for (i, p) in plans.iter().enumerate() {
            if self.cfg.family_mtp && unsafe { &*p.stream }.drafts {
                heads.push(i);
            }
        }
        let mut plan_streams: Vec<*mut Stream> = plans.iter().map(|p| p.stream).collect();
        let whos: Vec<Who> = heads
            .iter()
            .map(|&i| win::who(unsafe { &mut *plan_streams[i] }))
            .collect();
        let mut budgets: Vec<i64> = vec![0; heads.len()];
        let sampled_any = win::any_sampled(&plans);
        let probe = win::probe(self);
        self.rule.budgets(&whos, probe, sampled_any, &mut budgets);
        let ids: Vec<Value> = heads
            .iter()
            .map(|&i| trail::str(&unsafe { &*plans[i].stream }.id))
            .collect();
        trail::event(
            self,
            &[
                f("ev", trail::str("budgets")),
                f("streams", trail::list(ids)),
                f("depths", trail::i64s(&budgets)),
            ],
        );
        if !heads.is_empty() && self.cfg.draft_streams {
            // every stream's head in one batch (the backend drafts a depth for all of them at once)
            let mut requests: Vec<DraftRequest<'_>> = Vec::with_capacity(heads.len());
            for (j, &i) in heads.iter().enumerate() {
                let p = &plans[i];
                let s = unsafe { &*p.stream };
                let oc = outcomes[i].as_ref().unwrap();
                let position = s.cache_len + 1;
                requests.push(DraftRequest {
                    stream: s,
                    follow: &oc.follow,
                    first: None,
                    rows: Some(&oc.path),
                    start: p.position,
                    position,
                    depth: budgets[j] as u32,
                    early: false,
                    lanes: None,
                    ranks: false,
                });
            }
            self.ask_drafts(requests)?;
        } else {
            for (j, &i) in heads.iter().enumerate() {
                let p = &plans[i];
                let s = unsafe { &mut *p.stream };
                let oc = outcomes[i].as_ref().unwrap();
                self.draft_late(s, p.position, &oc.follow, &oc.path, Some(budgets[j]))?;
            }
        }
        let paths: Vec<&[u32]> = outcomes
            .iter()
            .map(|o| o.as_ref().unwrap().path.as_slice())
            .collect();
        self.backend.keep(&windows, &paths)?;
        let ms = self.clock.elapsed_ms(Mark::Overhead);
        trail::event(
            self,
            &[
                f("ev", trail::str("overhead")),
                f("streams", trail::int(plans.len())),
                f("rows", trail::int(total)),
                f("ms", crate::events::bits(ms)),
            ],
        );
        let head_ms = self.rule.head_ms(&budgets);
        self.rule
            .observe_overhead(plans.len() as u32, total, ms, sampled_any, head_ms);
        Ok(())
    }

    /// Commit the target-sampled path (after the thinking budget's cut), each token with its path row's logprob row.
    #[allow(clippy::too_many_arguments)]
    fn conclude(
        &mut self,
        s: &mut Stream,
        p: &Plan,
        sampled: &[u32],
        rows_lp: &[LogRow],
        tokens: &[u32],
        parents: &[i32],
        positions: &[u64],
    ) -> BackendResult<Outcome> {
        let rows = tokens.len();
        let mut path: Vec<u32>;
        let mut committed: Vec<u32> = Vec::new();
        if p.kind == Kind::Forced {
            path = (0..rows as u32).collect();
            committed.extend_from_slice(&p.forced);
            committed.push(s.pop_force().unwrap_or(sampled[rows - 1]));
        } else {
            path = accept::accept_path(tokens, parents, sampled);
            for &r in &path[1..] {
                committed.push(tokens[r as usize]);
            }
            committed.push(sampled[*path.last().unwrap() as usize]);
            if rows > 1 {
                let kept = path.len() - 1;
                self.drafted += (rows - 1) as u64;
                self.accepted += kept as u64;
                s.drafted += (rows - 1) as u64;
                s.accepted += kept as u64;
                // the proposal's own rows: the grammar's drafts after them are neither the proposer's nor the head's
                let own_end = if p.grammar_from > 0 {
                    p.grammar_from as usize
                } else {
                    rows
                };
                let mut own_kept: usize = 0;
                for &r in &path[1..] {
                    if (r as usize) < own_end {
                        own_kept += 1;
                    }
                }
                let own: usize = own_end - 1;
                if p.kind == Kind::Copy {
                    if p.recalled {
                        if let Some(rp) = s.recall {
                            unsafe { &mut *rp }.observe(own as i64, own_kept as i64, s.rounds);
                        }
                    } else if let Some(pr) = s.proposer.as_mut() {
                        pr.observe(own as i64, own_kept as i64);
                    }
                    if self.alone {
                        let width = s.copy_width.unwrap_or(self.cfg.first_copy);
                        s.copy_width = Some(if own_kept == own {
                            self.cfg.max_copy.min(2 * width + 1)
                        } else {
                            self.cfg.first_copy
                        });
                    }
                } else if p.kind == Kind::Head {
                    if let Some(l) = p.lanes.as_ref() {
                        if s.odds.is_some() {
                            s.observe_lanes(l, &path);
                        }
                    }
                    let ds = accept::depths(parents)?;
                    let chain: &[u32] = if p.branch_from > 0 {
                        &ds[0..p.branch_from as usize]
                    } else {
                        &ds[0..own_end]
                    };
                    let mut chain_kept: usize = 0;
                    for &r in &path[1..] {
                        if (p.branch_from == 0 || r < p.branch_from) && (r as usize) < own_end {
                            chain_kept += 1;
                        }
                    }
                    let deepest = chain.iter().copied().max().unwrap_or(0);
                    let w = win::who(s);
                    self.rule
                        .observe_depth(w, deepest as i64, chain_kept as i64);
                    s.note_depths(deepest as usize, chain_kept);
                }
                let mut kept_branch: u64 = 0; // the context's graft rows kept, then Recall's
                let mut kept_recall: u64 = 0;
                let mut recall_rows: u64 = 0;
                if p.branch_from > 0 {
                    let branch_from = p.branch_from as usize;
                    s.branch_rows += (rows - branch_from) as u64;
                    for r in branch_from..rows {
                        recall_rows += u64::from(p.recall_row(r));
                    }
                    for &r in &path[1..] {
                        if r >= p.branch_from {
                            if p.recall_row(r as usize) {
                                kept_recall += 1;
                            } else {
                                kept_branch += 1;
                            }
                        }
                    }
                    s.branch_accepted += kept_branch + kept_recall;
                }
                if p.tried {
                    // grafting nothing is the context's miss; rows Recall grafted count for Recall alone
                    let grafted: u64 = if p.branch_from > 0 {
                        (rows - p.branch_from as usize) as u64
                    } else {
                        0
                    };
                    if grafted == 0 || grafted > recall_rows {
                        let tried: f64 =
                            grafted.saturating_sub(recall_rows).max(1) as f64;
                        s.graft_hit =
                            0.75 * s.graft_hit + 0.25 * (kept_branch as f64) / tried;
                    }
                    if recall_rows > 0 {
                        let share = kept_recall as f64 / recall_rows as f64;
                        s.recall_hit = 0.75 * s.recall_hit + 0.25 * share;
                    }
                }
            }
            if let Some(rp) = s.recall {
                if p.kind != Kind::Copy {
                    unsafe { &mut *rp }.note_head(path.len()); // its own rounds: the bar a copy must beat
                }
            }
        }
        let budget_cut = s.think_cut(&committed);
        let loop_cut = stream::loop_cut(s, &committed);
        let loop_wins = match loop_cut {
            Some(c) => budget_cut.is_none() || c < budget_cut.unwrap(),
            None => false,
        };
        let mut cut: Option<usize> = None;
        if loop_wins {
            let c = loop_cut.unwrap();
            cut = Some(c);
            path.truncate(c + 1);
            committed.truncate(c + 1);
        } else if let Some(c) = budget_cut {
            cut = Some(c);
            path.truncate(c + 1);
            committed.truncate(c);
            committed.push(s.start_close());
        }
        s.rounds += 1;
        let mut committed_rows: Vec<LogRow> = Vec::new();
        if !rows_lp.is_empty() {
            committed_rows.reserve(committed.len());
            for (i, &t) in committed.iter().enumerate() {
                let row = path[i] as usize;
                committed_rows.push(rows_lp[row].for_token(t));
            }
        }
        let landed = s.commit(&committed, &committed_rows)?;
        let got: Vec<u32> = committed[..landed].to_vec();
        if s.finished && got.len() < path.len() {
            path.truncate(got.len() + 1);
        }
        let keep = path.len();
        s.cache_len += keep as u64;
        s.pending = Some(committed[keep - 1]);
        let chain = accept::is_chain(parents);
        trail::event(
            self,
            &[
                f("ev", trail::str("round")),
                f("stream", trail::str(&s.id)),
                f("kind", trail::str(p.kind.name())),
                f("window", trail::u32s(tokens)),
                f(
                    "parents",
                    if chain {
                        Value::Null
                    } else {
                        trail::i32s(parents)
                    },
                ),
                f("positions", trail::u64s(positions)),
                f("sampled", trail::u32s(sampled)),
                f("forced", trail::u32s(&p.forced)),
                f("path", trail::u32s(&path)),
                f("got", trail::u32s(&got)),
                f(
                    "cut",
                    match cut {
                        Some(c) => trail::int(c),
                        None => Value::Null,
                    },
                ),
            ],
        );
        Ok(Outcome {
            got,
            path,
            cut,
            follow: committed[..keep].to_vec(),
        })
    }

    /// Read the kept rows with their following tokens and ask the head for the next round's drafts.
    fn draft_late(
        &mut self,
        s: &mut Stream,
        start: u64,
        follow: &[u32],
        path: &[u32],
        budget: Option<i64>,
    ) -> BackendResult<()> {
        let w = win::who(s);
        let probe = win::probe(self);
        let d = self.rule.head_depth(&w, budget, probe) as u32;
        let position = s.cache_len + 1;
        self.ask_drafts(vec![DraftRequest {
            stream: s,
            follow,
            first: None,
            rows: Some(path),
            start,
            position,
            depth: d,
            early: false,
            lanes: None,
            ranks: false,
        }])?;
        Ok(())
    }

    fn ask_drafts(&mut self, requests: Vec<DraftRequest<'_>>) -> BackendResult<()> {
        for r in &requests {
            trail::event(
                self,
                &[
                    f("ev", trail::str("draft")),
                    f("stream", trail::str(&r.stream.id)),
                    f("depth", trail::int(r.depth)),
                    f("position", trail::int(r.position)),
                    f("follow", trail::u32s(r.follow)),
                    f(
                        "rows",
                        match r.rows {
                            Some(x) => trail::u32s(x),
                            None => Value::Null,
                        },
                    ),
                ],
            );
        }
        // a lone stream's lanes: the head tree or chain + grafts with the most expected tokens a round time
        let mut lone: Option<Shape> = None;
        let mut one: Option<DraftRequest<'_>> = None;
        let mut lone_state: Option<(Odds, usize, Option<crate::stream::Priced>, u32, u32)> = None;
        let mut stream_ptrs: Vec<*mut Stream> = Vec::new();
        let mut asked_meta: Vec<(u32, bool)> = Vec::new();
        {
            let lone_branch = self.cfg.head_trees
                && self.cfg.head_lanes > 0
                && self.alone
                && requests.len() == 1
                && requests[0].depth > 0;
            if lone_branch {
                let s_ref = requests[0].stream;
                let odds = s_ref
                    .odds
                    .unwrap_or_else(|| Odds::init(shape::START_ODDS, shape::START_WEIGHT));
                let cap: usize = 1.max(
                    (shape::MAX_DEPTH as i64)
                        .min(self.cfg.head_depth as i64)
                        .min(s_ref.draft_room() - 1),
                ) as usize;
                let grafts = self.graft_prospect(s_ref)?;
                let costs = Costs {
                    window: &self.cfg.lane_costs,
                    head_ms: self.cfg.mtp_step_ms,
                    over_ms: s_ref.round_over.unwrap_or(0.0),
                    tree_over_ms: s_ref.tree_over,
                    measured: if self.cfg.own_prices {
                        Some(&s_ref.measured)
                    } else {
                        None
                    },
                };
                // every eighth round one size wider than the best, so the odds of deeper lanes stay measured
                let p = plan_lanes::pick(
                    odds,
                    costs,
                    self.cfg.head_lanes,
                    cap,
                    grafts,
                    s_ref.rounds % 8 == 4,
                );
                let priced = plan_lanes::table_price(costs, &p)
                    .map(|ms| crate::stream::Priced { choice: p.choice, ms });
                let held_levels = match &p.tree {
                    Some(t) => t.levels(),
                    None => p.depth,
                };
                let choice = p.choice;
                let graft_room = p.grafts;
                let mut req = requests[0];
                if let Some(t) = p.tree {
                    let shape = t;
                    if shape.is_chain() {
                        req.depth = shape.parents.len() as u32;
                        lone = Some(shape);
                    } else {
                        lone = Some(shape);
                        req.lanes = lone.as_ref();
                    }
                } else {
                    req.depth = p.depth;
                    req.ranks = true;
                }
                lone_state = Some((odds, choice, priced, held_levels, graft_room));
                one = Some(req);
            }
            let asked: &[DraftRequest<'_>] = match &one {
                Some(r) => std::slice::from_ref(r),
                None => &requests,
            };
            for r in asked {
                stream_ptrs.push(r.stream as *const Stream as *mut Stream);
                asked_meta.push((r.depth, r.lanes.is_some()));
            }
            self.backend.draft(asked)?;
        }
        drop(requests);
        if let Some((odds, choice, priced, held_levels, graft_room)) = lone_state {
            let s = unsafe { &mut *stream_ptrs[0] };
            s.odds = Some(odds);
            s.picks[choice] += 1;
            s.graft_room = Some(graft_room);
            if let Some(pr) = priced {
                s.priced = Some(pr);
            }
            s.held_levels = held_levels;
        } else if stream_ptrs.len() == 1 {
            unsafe { &mut *stream_ptrs[0] }.held_levels = asked_meta[0].0;
        }
        for (i, &sp) in stream_ptrs.iter().enumerate() {
            let s = unsafe { &mut *sp };
            s.drop_held();
            s.next = Some(Held {
                count: asked_meta[i].0,
                tokens: None,
                parents: None,
            });
            if let Some(l) = lone.take() {
                if asked_meta[i].1 {
                    s.next = Some(Held {
                        count: l.parents.len() as u32,
                        tokens: None,
                        parents: Some(l.parents.clone()),
                    });
                }
                s.lanes = Some(l);
            } else if let Some(held) = self.backend.tree(s)? {
                s.next = Some(held);
            }
        }
        Ok(())
    }

    /// The rows the context's matches and Recall's would graft this round, and the share it keeps (null: none).
    fn graft_prospect(&mut self, s: &Stream) -> BackendResult<Option<Grafts>> {
        if self.cfg.fill_lanes == 0 {
            return Ok(None);
        }
        let probe_round = s.rounds % 8 == 0;
        let room = (self.cfg.fill_lanes as usize).saturating_sub(1);
        let found = win::candidates(self, s, room, probe_round);
        if found.is_empty() {
            return Ok(None);
        }
        let b = fill::graft(&fill::Trunk::default(), &found, room);
        // each source's recent share of grafted rows kept; every eighth round at least the floor, so grafts get retried
        let own_hit = if probe_round {
            s.graft_hit.max(self.cfg.fill_floor)
        } else {
            s.graft_hit
        };
        let recall_hit = if probe_round {
            s.recall_hit.max(self.cfg.fill_floor)
        } else {
            s.recall_hit
        };
        let mut recalled: f64 = 0.0;
        for &x in &b.recalled {
            recalled += f64::from(u8::from(x));
        }
        let rows: f64 = b.tokens.len() as f64;
        let hit = if recalled == 0.0 {
            own_hit
        } else {
            (own_hit * (rows - recalled) + recall_hit * recalled) / rows
        };
        Ok(Some(Grafts {
            rows: b.tokens.len() as u32,
            hit,
        }))
    }

    /// One token, the next forward queued first; a copied continuation ahead switches to verify windows.
    fn pipelined_round(&mut self, s: &mut Stream) -> BackendResult<StepResult> {
        let before = s.mode;
        let mode = s.mode.unwrap_or(Mode::Pipe);
        let mut result = StepResult {
            rows: 1,
            keep: 1,
            got: Vec::new(),
        };
        if mode == Mode::Verify || mode == Mode::Exit {
            let verifying = mode == Mode::Verify && self.cfg.family_width >= 2;
            let proposal: Copy = if verifying {
                win::copy_proposal(self, s)
            } else {
                Copy::default()
            };
            if !proposal.tokens.is_empty() {
                result = self.family_round(s, Some(proposal))?;
                if result.keep == 1 || !s.force.is_empty() {
                    s.mode = Some(Mode::Exit);
                }
            } else {
                // nothing to copy: back to steps queued ahead (this one lands next round)
                s.mode = Some(Mode::Pipe);
                let pending = s.pending.expect("pending");
                self.queue_next(s, Feed::Value(pending))?;
            }
            trail::pipe(self, s, before, &result.got);
            return Ok(result);
        }
        let mut current = Feed::Handle(s.inflight.expect("inflight"));
        s.inflight = None;
        if let Some(t) = self.forced_next(s) {
            current = Feed::Value(t);
        }
        let token: u32;
        if mode == Mode::Drain {
            token = self.read_feed(current)?; // the last queued step: no new one
            s.mode = Some(Mode::Verify);
        } else {
            self.queue_next(s, current)?; // the GPU starts the next step first
            token = self.read_feed(current)?;
        }
        s.rounds += 1;
        let landed = s.commit(&[token], &[])?;
        s.pending = Some(token);
        if let Some(rp) = s.recall {
            unsafe { &mut *rp }.note_head(1); // a step lands one token: the bar a copy must beat
        }
        let piping = self.cfg.family_width >= 2
            && (s.mode.unwrap_or(Mode::Pipe)) == Mode::Pipe
            && !s.finished
            && s.drafts;
        if piping && !win::copy_proposal(self, s).tokens.is_empty() {
            s.mode = Some(Mode::Drain); // a copy window is ahead: land the queued step
        }
        let emitted = s.emitted();
        result.got = emitted[emitted.len() - landed..].to_vec();
        trail::pipe(self, s, before, &result.got);
        Ok(result)
    }

    /// Land the queued token without queuing another (a shared round is synchronous).
    fn land_inflight(&mut self, s: &mut Stream) -> BackendResult<()> {
        let mut current = Feed::Handle(s.inflight.expect("inflight"));
        s.inflight = None;
        if let Some(t) = self.forced_next(s) {
            current = Feed::Value(t);
        }
        let token = self.read_feed(current)?;
        s.rounds += 1;
        let landed = s.commit(&[token], &[])?;
        s.pending = Some(token);
        s.mode = Some(Mode::Verify);
        let emitted = s.emitted();
        let got = emitted[emitted.len() - landed..].to_vec();
        trail::event(
            self,
            &[
                f("ev", trail::str("land")),
                f("stream", trail::str(&s.id)),
                f("got", trail::u32s(&got)),
            ],
        );
        Ok(())
    }

    /// The first token's draw: among the grammar's allowed tokens when the stream has one that constrains it.
    pub fn draw_first(&mut self, s: &mut Stream, position: u64) -> BackendResult<u64> {
        let Some(gp) = s.grammar else {
            return self.backend.first(s, position);
        };
        let mask = unsafe { &mut *gp }.next()?;
        let Some(mask) = mask else {
            return self.backend.first(s, position);
        };
        self.backend.first_masked(s, position, &mask)
    }

    /// Feed a token and queue the draw of the next at the new cache length.
    pub fn queue_next(&mut self, s: &mut Stream, feed: Feed) -> BackendResult<()> {
        s.cache_len += 1;
        let h = self.backend.queue(s, feed, s.cache_len)?;
        s.inflight = Some(h);
        if self.log.is_some() {
            let i = self.log.as_mut().unwrap().add(&[
                f("ev", trail::str("queue")),
                f("stream", trail::str(&s.id)),
                f("position", trail::int(s.cache_len)),
                f("token", Value::Null),
            ]);
            self.unread.push(Unread { event: i, handle: h });
        }
        Ok(())
    }

    /// The thinking budget's or a forced fix's token at the next position instead of the draw.
    pub fn forced_next(&mut self, s: &mut Stream) -> Option<u32> {
        if let Some(t) = s.pop_force() {
            return Some(t);
        }
        if s.cuts_next() {
            return Some(s.start_close());
        }
        None
    }

    pub fn read_feed(&mut self, feed: Feed) -> BackendResult<u32> {
        match feed {
            Feed::Handle(h) => self.backend.read(h),
            Feed::Value(v) => Ok(v),
        }
    }

    pub fn release(&mut self, s: &mut Stream) {
        s.drop_round_state();
        self.backend.release(s);
    }
}


#[cfg(test)]
mod smoke_tests {
    use super::*;
    use crate::config::{Config, Cost, Model};
    use crate::fake::{Fake, FixedClock};
    use crate::stream::Spec;

    fn model() -> Config {
        let mut costs = Vec::new();
        for w in 1..=16u32 {
            costs.push(Cost { width: w, ms: 5.0 + 0.8 * w as f64 });
        }
        Config::init(
            Model {
                exact_width: 16,
                gpu_tokens: true,
                mtp: true,
                speculate: true,
                speculate_early: false,
                drafts: 4,
                window_costs: costs,
                mtp_step_ms: 0.5,
                hidden_rows: true,
                batch_rows: 32,
                max_streams: 8,
                draft_streams: true,
                ..Default::default()
            },
            16,
            15,
        )
        .unwrap()
    }

    fn run(prompts: &[&[u32]], drafts: bool) -> Vec<Vec<u32>> {
        let cfg = model();
        let mut e = Engine::init(&cfg, Box::new(Fake::new()), Box::new(FixedClock::default()));
        let mut streams: Vec<Stream> = prompts
            .iter()
            .map(|p| Stream::init(Spec { id: "s", prompt: p, max_new: 40, eos: &[96], drafts, ..Default::default() }))
            .collect();
        for s in streams.iter_mut() {
            e.add_stream(s).unwrap();
        }
        let mut steps = 0;
        while e.active_count() > 0 && steps < 500 {
            e.step().unwrap();
            steps += 1;
        }
        assert_eq!(e.active_count(), 0);
        let out = streams.iter().map(|s| s.emitted().to_vec()).collect();
        e.deinit();
        out
    }

    #[test]
    fn smoke_drafted_equals_plain_and_shared() {
        let p1 = [3u32, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5];
        let p2 = [2u32, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9];
        let drafted = run(&[&p1], true);
        let plain = run(&[&p1], false);
        assert_eq!(drafted[0], plain[0]);
        let together = run(&[&p1, &p2], true);
        let a = run(&[&p1], true);
        let b = run(&[&p2], true);
        assert_eq!(together[0], a[0]);
        assert_eq!(together[1], b[0]);
        assert!(drafted[0].len() > 0);
    }
}

// Domain submodules.
pub mod allocate;
pub mod backend;
pub mod cache_modes;
pub mod config;
pub mod cost_cache;
pub mod cost_rule;
pub mod depth;
pub mod gpu_full;
pub mod gpu_rule;
pub mod open;
pub mod shape;
pub mod stream;
pub mod table;
pub mod windows;
pub mod wyhash;
