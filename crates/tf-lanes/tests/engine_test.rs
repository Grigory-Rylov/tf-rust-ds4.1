//! Integration tests ported from `ref/lanes/engine_test.zig`: the round loop on the fake target.
//! drafted == one-token rounds, shared rounds == solo, greedy and sampled.

use std::ffi::c_void;

use tf_lanes::config::{Config, Cost, Model};
use tf_lanes::engine::Engine;
use tf_lanes::fake::{self, Fake, FixedClock, VOCAB};
use tf_lanes::grammar::{Constraint, GrammarError, Rules, VTable};
use tf_lanes::proposer::{Params, SuffixLookup};
use tf_lanes::sampling::Sampling;
use tf_lanes::stream::{Reason, Spec, Stream};

static P1: [u32; 11] = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5];
static P2: [u32; 13] = [2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9];
static EOS: [u32; 1] = [96];
static CLOSE: [u32; 3] = [90, 91, 92];
static PATTERN: [u32; 3] = [11, 12, 13];
static NOVELTY_PATTERN: [u32; 13] =
    [50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62];

/// A test grammar: `length` tokens, the i-th of class i % 3 (any but 96 when `free`), then 96; it starts after `after`.
#[derive(Clone, Copy, Debug)]
struct Classes {
    length: u32,
    after: Option<u32>,
    free: bool,
    spell: bool,
    at: u32,
    done: bool,
}

impl Default for Classes {
    fn default() -> Self {
        Classes { length: 12, after: None, free: false, spell: false, at: 0, done: false }
    }
}

impl Classes {
    fn rules(&mut self) -> Rules {
        Rules { ptr: self as *mut Classes as *mut c_void, vtable: &CLASSES_VTABLE }
    }

    fn allows(&self, t: u32) -> bool {
        if self.done {
            return false;
        }
        if self.at == self.length {
            return t == 96;
        }
        if self.spell {
            return t == Classes::want(self.at);
        }
        t != 96 && (self.free || t % 3 == self.at % 3)
    }

    fn want(i: u32) -> u32 {
        (5 + 7 * i) % 89
    }
}

fn cast<'a>(ptr: *mut c_void) -> &'a mut Classes {
    unsafe { &mut *(ptr as *mut Classes) }
}

fn accept_fn(ptr: *mut c_void, t: u32) -> Result<bool, GrammarError> {
    let c = cast(ptr);
    if !c.allows(t) {
        return Ok(false);
    }
    if c.at == c.length {
        c.done = true;
    } else {
        c.at += 1;
    }
    Ok(true)
}

fn rollback_fn(ptr: *mut c_void, n: usize) -> Result<(), GrammarError> {
    let c = cast(ptr);
    for _ in 0..n {
        if c.done {
            c.done = false;
        } else {
            c.at = c.at.saturating_sub(1);
        }
    }
    Ok(())
}

fn terminated_fn(ptr: *mut c_void) -> bool {
    cast(ptr).done
}

fn fill_fn(ptr: *mut c_void, words: &mut [u32]) -> Result<(), GrammarError> {
    let c = cast(ptr);
    words.fill(0);
    for t in 0..VOCAB {
        if c.allows(t) {
            words[(t / 32) as usize] |= 1u32 << (t % 32);
        }
    }
    Ok(())
}

fn drafts_fn(ptr: *mut c_void, out: &mut [u32]) -> Result<usize, GrammarError> {
    let c = cast(ptr);
    if !c.spell || c.done {
        return Ok(0);
    }
    let mut n = 0usize;
    while n < out.len() && c.at + (n as u32) < c.length {
        out[n] = Classes::want(c.at + n as u32);
        n += 1;
    }
    Ok(n)
}

fn free_fn(_: *mut c_void) {}

static CLASSES_VTABLE: VTable = VTable {
    accept: accept_fn,
    rollback: rollback_fn,
    terminated: terminated_fn,
    fill: fill_fn,
    drafts: drafts_fn,
    free: free_fn,
};

fn model() -> Config {
    let mut costs = Vec::with_capacity(16);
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

#[derive(Clone, Copy)]
struct Case {
    prompt: &'static [u32],
    max_new: u32,
    sampling: Option<Sampling>,
    drafts: bool,
    think_budget: u32,
    logprobs: Option<u8>,
    classes: Option<Classes>,
    eos: &'static [u32],
}

impl Default for Case {
    fn default() -> Self {
        Case {
            prompt: &[],
            max_new: 40,
            sampling: None,
            drafts: true,
            think_budget: 0,
            logprobs: None,
            classes: None,
            eos: &EOS,
        }
    }
}

/// Every case's emitted tokens, the cases admitted together and stepped until done.
fn run(cases: &[Case]) -> Vec<Vec<u32>> {
    let cfg = model();
    let mut streams: Vec<Stream> = Vec::with_capacity(cases.len());
    let mut classes_keep: Vec<Box<Classes>> = Vec::with_capacity(cases.len());
    let mut constraints_keep: Vec<Box<Constraint>> = Vec::with_capacity(cases.len());
    for c in cases {
        let grammar_ptr = if let Some(given) = c.classes {
            let mut g = Box::new(given);
            let rules = g.rules();
            let after = g.after;
            let mut k = Box::new(Constraint::init(rules, ((VOCAB + 31) / 32) as usize, after));
            let kp: *mut Constraint = &mut *k;
            classes_keep.push(g);
            constraints_keep.push(k);
            Some(kp)
        } else {
            None
        };
        let proposer = SuffixLookup::init(Params { min_match: 4, ..Default::default() }).unwrap();
        streams.push(Stream::init(Spec {
            id: "s",
            prompt: c.prompt,
            max_new: c.max_new,
            eos: c.eos,
            sampling: c.sampling,
            drafts: c.drafts,
            proposer: Some(Box::new(proposer)),
            think_budget: c.think_budget,
            think_close: &CLOSE,
            think_end: 91,
            logprobs: c.logprobs,
            grammar: grammar_ptr,
            ..Spec::default()
        }));
    }
    {
        let mut engine =
            Engine::init(&cfg, Box::new(Fake::new()), Box::new(FixedClock::default()));
        for s in &mut streams {
            engine.add_stream(s).unwrap();
        }
        while engine.active_count() > 0 {
            engine.step().unwrap();
        }
    }
    for (c, s) in cases.iter().zip(streams.iter()) {
        if let Some(k) = c.logprobs {
            expect_rows(c, s, k);
        }
    }
    streams.iter().map(|s| s.emitted().to_vec()).collect()
}

/// Each emitted token's row is the fake target's after the prompt and the tokens before it (forced: by `for_token`).
fn expect_rows(c: &Case, s: &Stream, k: u8) {
    assert_eq!(s.emitted().len(), s.rows.len());
    let mut history: Vec<u32> = c.prompt.to_vec();
    for (&t, got) in s.emitted().iter().zip(s.rows.iter()) {
        let pick = fake::next(&history, c.sampling, history.len() as u64);
        let want = fake::row_at(&history, pick, k).for_token(t);
        assert_eq!(want.token, got.token);
        assert_eq!(want.logprob.to_bits(), got.logprob.to_bits());
        assert_eq!(&want.ids[..k as usize], &got.ids[..got.count as usize]);
        history.push(t);
    }
}

/// Every emitted token from the grammar's start on is one the test grammar allows, and it ends at its stop token.
fn expect_in_grammar(emitted: &[u32], classes: Classes) {
    let mut g = classes;
    let mut active = g.after.is_none();
    for &t in emitted {
        if !active {
            active = Some(t) == g.after;
            continue;
        }
        assert!(g.allows(t));
        accept_fn(&mut g as *mut Classes as *mut c_void, t).unwrap();
    }
    assert!(g.done);
}

#[test]
fn drafted_rounds_commit_the_one_token_decode_greedy_and_sampled() {
    let samplings = [
        None,
        Some(Sampling { seed: 5, temperature: 0.7, top_k: 0, top_p: 0.95, min_p: 0.0 }),
    ];
    for s in samplings {
        let drafted = run(&[Case { prompt: &P1, sampling: s, ..Default::default() }]);
        let plain = run(&[Case {
            prompt: &P1,
            sampling: s,
            drafts: false,
            ..Default::default()
        }]);
        assert_eq!(plain[0], drafted[0]);
        // and the fake target's own decode
        let mut history: Vec<u32> = P1.to_vec();
        for &t in &drafted[0] {
            let want = fake::next(&history, s, history.len() as u64);
            assert_eq!(want, t);
            history.push(t);
        }
    }
}

#[test]
fn shared_rounds_commit_what_each_stream_commits_alone() {
    let sampled = Sampling { seed: 9, temperature: 1.0, top_k: 0, top_p: 0.9, min_p: 0.0 };
    let together = run(&[
        Case { prompt: &P1, ..Default::default() },
        Case {
            prompt: &P2,
            sampling: Some(sampled),
            max_new: 30,
            ..Default::default()
        },
    ]);
    let one = run(&[Case { prompt: &P1, ..Default::default() }]);
    let two = run(&[Case {
        prompt: &P2,
        sampling: Some(sampled),
        max_new: 30,
        ..Default::default()
    }]);
    assert_eq!(one[0], together[0]);
    assert_eq!(two[0], together[1]);
}

#[test]
fn the_thinking_budgets_forced_close_is_the_same_drafted_plain_and_shared() {
    let drafted = run(&[Case { prompt: &P2, think_budget: 9, ..Default::default() }]);
    let plain = run(&[Case {
        prompt: &P2,
        think_budget: 9,
        drafts: false,
        ..Default::default()
    }]);
    let shared = run(&[
        Case { prompt: &P2, think_budget: 9, ..Default::default() },
        Case { prompt: &P1, drafts: false, ..Default::default() },
    ]);
    assert_eq!(plain[0], drafted[0]);
    assert_eq!(plain[0], shared[0]);
    assert_eq!(drafted[0][8], 90);
}

#[test]
fn logprob_rows_follow_the_committed_tokens_drafted_plain_shared_sampled_and_through_a_forced_close() {
    let sampled = Sampling { seed: 5, temperature: 0.7, top_k: 0, top_p: 0.95, min_p: 0.0 };
    let cases: Vec<Vec<Case>> = vec![
        vec![Case { prompt: &P1, logprobs: Some(3), ..Default::default() }],
        vec![Case {
            prompt: &P1,
            logprobs: Some(3),
            drafts: false,
            ..Default::default()
        }],
        vec![Case {
            prompt: &P1,
            logprobs: Some(0),
            sampling: Some(sampled),
            ..Default::default()
        }],
        vec![
            Case { prompt: &P1, logprobs: Some(20), ..Default::default() },
            Case {
                prompt: &P2,
                sampling: Some(sampled),
                max_new: 30,
                logprobs: Some(2),
                ..Default::default()
            },
        ],
        vec![Case {
            prompt: &P2,
            think_budget: 9,
            logprobs: Some(4),
            ..Default::default()
        }],
    ];
    for with in &cases {
        let without: Vec<Case> = with
            .iter()
            .map(|c| Case {
                prompt: c.prompt,
                max_new: c.max_new,
                sampling: c.sampling,
                drafts: c.drafts,
                think_budget: c.think_budget,
                logprobs: None,
                classes: None,
                eos: c.eos,
            })
            .collect();
        let a = run(with); // checks every row
        let b = run(&without);
        assert_eq!(a, b);
    }
}

#[derive(Clone, Copy)]
struct GuardCase {
    prompt: &'static [u32],
    max_new: u32,
    drafts: bool,
    think_budget: u32,
    loop_guard: bool,
    loop_windows: u32,
    think_open: Option<bool>,
    cycle_after: usize,
    pattern: &'static [u32],
    answer_cycles: bool,
}

impl Default for GuardCase {
    fn default() -> Self {
        GuardCase {
            prompt: &[],
            max_new: 400,
            drafts: true,
            think_budget: 0,
            loop_guard: true,
            loop_windows: 0,
            think_open: None,
            cycle_after: 70,
            pattern: &PATTERN,
            answer_cycles: false,
        }
    }
}

struct GuardOut {
    emitted: Vec<u32>,
    reason: Reason,
    period: Option<u32>,
    novelty: Option<f64>,
    finished: bool,
}

fn run_guard(cases: &[GuardCase], step_limit: usize) -> Vec<GuardOut> {
    let cfg = model();
    let c = &cases[0];
    let mut fake = Fake::new();
    fake.cycle_after = Some(c.cycle_after);
    fake.probe_prompt = c.prompt.len();
    fake.pattern = c.pattern.to_vec();
    fake.answer_cycles = c.answer_cycles;
    let mut streams: Vec<Stream> = Vec::with_capacity(cases.len());
    for item in cases {
        let proposer = SuffixLookup::init(Params { min_match: 4, ..Default::default() }).unwrap();
        streams.push(Stream::init(Spec {
            id: "guard",
            prompt: item.prompt,
            max_new: item.max_new,
            eos: &EOS,
            drafts: item.drafts,
            proposer: Some(Box::new(proposer)),
            think_budget: item.think_budget,
            think_close: &CLOSE,
            think_end: 91,
            think_open: item.think_open,
            loop_guard: item.loop_guard,
            loop_windows: item.loop_windows,
            ..Spec::default()
        }));
    }
    {
        let mut engine =
            Engine::init(&cfg, Box::new(fake), Box::new(FixedClock::default()));
        for s in &mut streams {
            engine.add_stream(s).unwrap();
        }
        let mut steps = 0usize;
        while engine.active_count() > 0 && steps < step_limit {
            engine.step().unwrap();
            steps += 1;
        }
    }
    streams
        .iter()
        .map(|s| GuardOut {
            emitted: s.emitted().to_vec(),
            reason: s.reason,
            period: s.loop_period,
            novelty: s.loop_novelty,
            finished: s.finished,
        })
        .collect()
}

#[test]
fn the_loop_guard_matches_drafted_and_plain_reports_its_period_and_answers_after_close() {
    let plain = run_guard(
        &[GuardCase { prompt: &P2, drafts: false, ..Default::default() }],
        5000,
    );
    let drafted = run_guard(&[GuardCase { prompt: &P2, ..Default::default() }], 5000);
    assert_eq!(plain[0].emitted, drafted[0].emitted);
    assert_eq!(drafted[0].period, Some(3));
    assert!(plain[0].finished && plain[0].reason == Reason::Stop);
    assert_eq!(&plain[0].emitted[329..], &[90u32, 91, 92, 40, 41, 42, 96]);

    let off = run_guard(
        &[GuardCase {
            prompt: &P2,
            loop_guard: false,
            think_open: Some(true),
            ..Default::default()
        }],
        5000,
    );
    assert!(off[0].finished && off[0].reason == Reason::Length && off[0].emitted.len() == 400);
}

#[test]
fn the_novelty_guard_matches_drafted_and_plain_reports_its_share_and_answers_after_close() {
    let plain = run_guard(
        &[GuardCase {
            prompt: &P2,
            drafts: false,
            max_new: 4000,
            loop_windows: 2,
            pattern: &NOVELTY_PATTERN,
            ..Default::default()
        }],
        10000,
    );
    let drafted = run_guard(
        &[GuardCase {
            prompt: &P2,
            max_new: 4000,
            loop_windows: 2,
            pattern: &NOVELTY_PATTERN,
            ..Default::default()
        }],
        10000,
    );
    assert_eq!(plain[0].emitted, drafted[0].emitted);
    assert!(plain[0].period.is_none() && plain[0].novelty == Some(0.0));
    assert_eq!(drafted[0].novelty, Some(0.0));
    assert!(plain[0].finished && plain[0].reason == Reason::Stop);
    // the loop's second dry window ends at reply token 3 * 1024 - 1
    assert_eq!(&plain[0].emitted[3 * 1024..], &[90u32, 91, 92, 40, 41, 42, 96]);
}

#[test]
fn a_cycle_in_the_answer_does_not_refire_or_reclose() {
    let plain = run_guard(
        &[GuardCase {
            prompt: &P2,
            drafts: false,
            max_new: 800,
            answer_cycles: true,
            ..Default::default()
        }],
        5000,
    );
    let drafted = run_guard(
        &[GuardCase {
            prompt: &P2,
            max_new: 800,
            answer_cycles: true,
            ..Default::default()
        }],
        5000,
    );
    assert_eq!(plain[0].emitted, drafted[0].emitted);
    assert_eq!(plain[0].period, Some(3));
    assert!(plain[0].finished && plain[0].reason == Reason::Length);
    let close_count = plain[0].emitted.iter().filter(|&&t| t == 90).count();
    assert_eq!(close_count, 1);
}

#[test]
fn a_prompt_pass_a_chunk_a_round_between_other_streams_rounds_gives_the_whole_passs_tokens() {
    let cases = [
        Case {
            prompt: &[1u32, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4],
            ..Default::default()
        },
        Case {
            prompt: &[9u32, 10, 11, 12, 13, 14, 15, 9, 10, 11],
            max_new: 30,
            sampling: Some(Sampling {
                seed: 7,
                temperature: 0.8,
                top_k: 0,
                top_p: 0.9,
                min_p: 0.0,
            }),
            ..Default::default()
        },
    ];
    let whole = run(&cases);

    let cfg = model();
    let mut fake = Box::new(Fake::new().stepped());
    fake.prefill_chunks = 4;
    let fake_ptr: *const Fake = &*fake as *const Fake;
    let mut streams: Vec<Stream> = Vec::new();
    for c in &cases {
        let proposer = SuffixLookup::init(Params { min_match: 4, ..Default::default() }).unwrap();
        streams.push(Stream::init(Spec {
            id: "s",
            prompt: c.prompt,
            max_new: c.max_new,
            eos: c.eos,
            sampling: c.sampling,
            drafts: c.drafts,
            proposer: Some(Box::new(proposer)),
            think_budget: c.think_budget,
            think_close: &CLOSE,
            think_end: 91,
            ..Spec::default()
        }));
    }
    let mut engine = Engine::init(&cfg, fake, Box::new(FixedClock::default()));
    assert!(engine.fills());
    loop {
        let first = unsafe { (*fake_ptr).prefill_count == 0 };
        if engine.fill_stream(&mut streams[0], first).unwrap() {
            break;
        }
    }
    let mut first = true;
    while !engine.fill_stream(&mut streams[1], first).unwrap() {
        first = false;
        engine.step().unwrap(); // the first stream decodes between the second's chunks
    }
    assert_eq!(unsafe { (*fake_ptr).prefill_count }, 8);
    while engine.active_count() > 0 {
        engine.step().unwrap();
    }
    for (s, w) in streams.iter().zip(whole.iter()) {
        assert_eq!(s.emitted(), w.as_slice());
    }
}

#[test]
fn structured_output_drafted_rounds_commit_the_one_token_decode_every_token_inside_the_grammar() {
    let samplings = [
        None,
        Some(Sampling { seed: 5, temperature: 0.7, top_k: 0, top_p: 0.95, min_p: 0.0 }),
    ];
    for s in samplings {
        let drafted = run(&[Case {
            prompt: &P1,
            sampling: s,
            classes: Some(Classes::default()),
            ..Default::default()
        }]);
        let plain = run(&[Case {
            prompt: &P1,
            sampling: s,
            drafts: false,
            classes: Some(Classes::default()),
            ..Default::default()
        }]);
        assert_eq!(plain[0], drafted[0]);
        expect_in_grammar(&drafted[0], Classes::default());
    }
}

#[test]
fn structured_output_shared_rounds_with_grammar_and_plain_streams_commit_what_each_commits_alone() {
    let sampled = Sampling { seed: 9, temperature: 1.0, top_k: 0, top_p: 0.9, min_p: 0.0 };
    let cases = [
        Case {
            prompt: &P1,
            classes: Some(Classes { length: 20, ..Default::default() }),
            ..Default::default()
        },
        Case {
            prompt: &P2,
            sampling: Some(sampled),
            max_new: 30,
            ..Default::default()
        },
        Case {
            prompt: &P2,
            sampling: Some(sampled),
            classes: Some(Classes { length: 7, ..Default::default() }),
            ..Default::default()
        },
    ];
    let together = run(&cases);
    for (c, got) in cases.iter().zip(together.iter()) {
        let alone = run(&[*c]);
        assert_eq!(alone[0], *got);
        if let Some(g) = c.classes {
            expect_in_grammar(got, g);
        }
    }
}

#[test]
fn structured_output_with_thinking_the_grammar_starts_after_the_think_end_through_a_forced_close() {
    let c = Case {
        prompt: &P2,
        think_budget: 9,
        classes: Some(Classes { after: Some(91), ..Default::default() }),
        ..Default::default()
    };
    let drafted = run(&[c]);
    let plain = run(&[Case { drafts: false, ..c }]);
    assert_eq!(plain[0], drafted[0]);
    assert_eq!(&drafted[0][8..10], &[90u32, 91]); // the close ends at the think end
    expect_in_grammar(&drafted[0], Classes { after: Some(91), ..Default::default() });
}

#[test]
fn structured_output_the_grammars_stop_token_ends_a_reply_that_ignores_eos() {
    let out = run(&[Case {
        prompt: &P1,
        eos: &[],
        max_new: 200,
        classes: Some(Classes { length: 5, ..Default::default() }),
        ..Default::default()
    }]);
    assert_eq!(out[0].len(), 6);
    expect_in_grammar(&out[0], Classes { length: 5, ..Default::default() });
}

#[test]
fn structured_output_held_head_drafts_come_back_as_host_tokens_so_a_grammar_stream_drafts_every_round() {
    let samplings = [
        None,
        Some(Sampling { seed: 3, temperature: 0.9, top_k: 0, top_p: 0.9, min_p: 0.0 }),
    ];
    for sampling in samplings {
        let cfg = model();
        let mut classes = Box::new(Classes { length: 60, free: true, ..Default::default() });
        let rules = classes.rules();
        let mut constraint = Box::new(Constraint::init(rules, ((VOCAB + 31) / 32) as usize, None));
        let grammar_ptr: *mut Constraint = &mut *constraint;
        let proposer = SuffixLookup::init(Params { min_match: 1000, ..Default::default() }).unwrap();
        let mut s = Stream::init(Spec {
            id: "s",
            prompt: &P1,
            max_new: 80,
            eos: &EOS,
            sampling,
            proposer: Some(Box::new(proposer)),
            think_close: &CLOSE,
            think_end: 91,
            grammar: Some(grammar_ptr),
            ..Spec::default()
        });
        let mut engine =
            Engine::init(&cfg, Box::new(Fake::new()), Box::new(FixedClock::default()));
        engine.add_stream(&mut s).unwrap();
        while engine.active_count() > 0 {
            engine.step().unwrap();
        }
        expect_in_grammar(s.emitted(), Classes { length: 60, free: true, ..Default::default() });
        // the fake head misses one draft in five: a grammar that takes them all keeps well over a token a round
        assert!(s.drafted >= 2 * s.rounds && 2 * s.emitted().len() as u64 > 3 * s.rounds);
    }
}

#[test]
fn structured_output_where_the_grammar_spells_its_own_text_its_drafts_fill_the_window_and_drafted_equals_plain() {
    let samplings = [
        None,
        Some(Sampling { seed: 11, temperature: 0.8, top_k: 0, top_p: 0.9, min_p: 0.0 }),
    ];
    for sampling in samplings {
        let c = Case {
            prompt: &P1,
            sampling,
            max_new: 80,
            classes: Some(Classes { length: 50, spell: true, ..Default::default() }),
            ..Default::default()
        };
        let plain = run(&[Case { drafts: false, ..c }]);

        let cfg = model();
        let mut classes = Box::new(Classes { length: 50, spell: true, ..Default::default() });
        let rules = classes.rules();
        let mut constraint = Box::new(Constraint::init(rules, ((VOCAB + 31) / 32) as usize, None));
        let grammar_ptr: *mut Constraint = &mut *constraint;
        let proposer = SuffixLookup::init(Params { min_match: 4, ..Default::default() }).unwrap();
        let mut s = Stream::init(Spec {
            id: "s",
            prompt: c.prompt,
            max_new: c.max_new,
            eos: c.eos,
            sampling: c.sampling,
            proposer: Some(Box::new(proposer)),
            think_close: &CLOSE,
            think_end: 91,
            grammar: Some(grammar_ptr),
            ..Spec::default()
        });
        let mut engine =
            Engine::init(&cfg, Box::new(Fake::new()), Box::new(FixedClock::default()));
        engine.add_stream(&mut s).unwrap();
        while engine.active_count() > 0 {
            engine.step().unwrap();
        }
        assert_eq!(plain[0], s.emitted());
        expect_in_grammar(s.emitted(), c.classes.unwrap());
        // the head's guesses are wrong here; the grammar's own drafts land every round, a window's worth at a time
        assert!(s.emitted().len() as u64 > 4 * s.rounds);
    }
}

#[test]
fn the_heads_chains_by_depth_add_up_to_its_drafts_and_kept_drafts_each_depth_keeping_no_more_than_it_reached() {
    let samplings = [
        None,
        Some(Sampling { seed: 4, temperature: 0.8, top_k: 0, top_p: 0.9, min_p: 0.0 }),
    ];
    for sampling in samplings {
        let cfg = model();
        let proposer = SuffixLookup::init(Params { min_match: 1000, ..Default::default() }).unwrap();
        let mut s = Stream::init(Spec {
            id: "s",
            prompt: &P1,
            max_new: 80,
            eos: &EOS,
            sampling,
            proposer: Some(Box::new(proposer)),
            ..Spec::default()
        });
        let mut engine =
            Engine::init(&cfg, Box::new(Fake::new()), Box::new(FixedClock::default()));
        engine.add_stream(&mut s).unwrap();
        while engine.active_count() > 0 {
            engine.step().unwrap();
        }
        let mut drafted: u64 = 0;
        let mut kept: u64 = 0;
        for (j, d) in s.depths.iter().enumerate() {
            drafted += d.drafted as u64;
            kept += d.kept as u64;
            assert!(d.kept <= d.reached && d.reached <= d.drafted);
            if j > 0 {
                assert!(d.drafted <= s.depths[j - 1].drafted && d.reached <= s.depths[j - 1].kept);
            }
        }
        assert_eq!(s.drafted, drafted);
        assert_eq!(s.accepted, kept);
        // every chain reaches its first draft; the fake head misses one draft in five, so some chain stops short
        assert_eq!(s.depths[0].drafted, s.depths[0].reached);
        assert!(s.depths[1].drafted > 0 && kept < drafted);
    }
}

#[test]
fn a_family_that_keeps_copies_to_shared_rounds_proposes_none_for_a_lone_stream() {
    for lone_copies in [true, false] {
        let cfg = Config::init(
            Model {
                exact_width: 16,
                mtp: true,
                speculate: true,
                drafts: 4,
                lone_copies,
                ..Default::default()
            },
            16,
            15,
        )
        .unwrap();
        let mut engine = Engine::init(
            &cfg,
            Box::new(Fake::new()),
            Box::new(FixedClock::default()),
        );
        let proposer = SuffixLookup::init(Params { min_match: 4, ..Default::default() }).unwrap();
        // the last 8 tokens repeat
        let prompt = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6, 7, 8];
        let mut s = Stream::init(Spec {
            id: "s",
            prompt: &prompt,
            max_new: 16,
            eos: &EOS,
            proposer: Some(Box::new(proposer)),
            ..Spec::default()
        });
        engine.alone = false;
        assert!(tf_lanes::windows::copy_proposal(&engine, &mut s).tokens.len() >= 2);
        engine.alone = true;
        assert_eq!(
            lone_copies,
            tf_lanes::windows::copy_proposal(&engine, &mut s).tokens.len() >= 2
        );
    }
}
