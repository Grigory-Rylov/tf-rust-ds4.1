//! Host reference of tf_sample_full, the Metal engine's draw for rows tf_gpu_sample would cut to 1,024 candidates.
use crate::gpu_rule as rule;
use crate::sampling::Sampling;

/// Tokens this far (in logits / T) below the row's max never win the race: its noise spans under 19.5.
pub const NEVER: f32 = 24.0;

const BELOW_ONE: f32 = f32::from_bits(0x3F7F_FFFF);

/// A place in the (value desc, id asc) order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mark {
    pub key: u32,
    pub id: u32,
}

/// Past every token.
pub const END: Mark = Mark { key: 0, id: 0xFFFF_FFFF };

/// Before every token.
const START: Mark = Mark { key: 0xFFFF_FFFF, id: 0xFFFF_FFFF };

/// A row's kept tokens: those at or above `lo`, at or before `top` (top_k) and at or before `cut` (top_p).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plan {
    pub inv_t: f32,
    pub m: f32,
    pub lo: f32,
    pub top: Mark,
    pub cut: Mark,
}

/// Whether the Metal engine draws with tf_sample_full: top_k off, or above the candidates tf_gpu_sample keeps.
pub fn full_vocabulary(s: Sampling) -> bool {
    s.top_k == 0 || s.top_k > rule::CANDIDATES as u32
}

/// One row's draw as the Metal engine draws it: argmax, tf_gpu_sample for top_k 1 to 1,024, else tf_sample_full.
pub fn draw(logits: &[f32], s: Option<Sampling>, position: u32, ids: Option<&[u32]>) -> u32 {
    if let Some(st) = s {
        if full_vocabulary(st) {
            return sample(logits, st, position, ids);
        }
    }
    rule::sample(logits, s, position, ids)
}

/// tf_sample_full's draw of one row: the plan, then the race at `position`.
pub fn sample(logits: &[f32], s: Sampling, position: u32, ids: Option<&[u32]>) -> u32 {
    race(logits, plan(logits, s), s.seed, position, ids)
}

/// tf_uniform kept below 1: its top value rounds to 1.0, a score of +inf that would win from anywhere in the vocabulary.
pub fn race_uniform(seed: u64, position: u32, id: u32) -> f32 {
    rule::uniform24(seed, position, id).min(BELOW_ONE)
}

fn at_or_before(k: u32, i: u32, m: Mark) -> bool {
    k > m.key || (k == m.key && i <= m.id)
}

fn after(k: u32, i: u32, m: Mark) -> bool {
    k < m.key || (k == m.key && i > m.id)
}

fn beats(s: f32, k: u32, i: u32, bs: f32, bk: u32, bi: u32) -> bool {
    s > bs || (s == bs && (k > bk || (k == bk && i < bi)))
}

fn mark_of(c: rule::Cand) -> Mark {
    Mark { key: rule::key(c.v), id: c.i }
}

/// The kept set for `logits` under `s`, found as tf_sample_full finds it.
pub fn plan(logits: &[f32], s: Sampling) -> Plan {
    let r = rule::rule(s);
    let inv_t = r.inv_t;
    let mut order: Vec<rule::Cand> = Vec::with_capacity(logits.len());
    let mut m = f32::NEG_INFINITY;
    for (i, &l) in logits.iter().enumerate() {
        let v = l * inv_t;
        m = m.max(v);
        order.push(rule::Cand { v, i: i as u32 });
    }
    rule::sort_cands(&mut order);
    let min_log = r.min_log;
    let mut p = Plan { inv_t, m, lo: (m + min_log).max(m - NEVER), top: END, cut: END };
    if s.top_k != 0 && (s.top_k as usize) < logits.len() {
        p.top = mark_of(order[s.top_k as usize - 1]);
    }
    let top_p = r.top_p;
    if top_p > 0.0 && top_p < 1.0 {
        p.cut = nucleus(logits, p, &order, top_p);
    }
    p
}

/// The nucleus's last token: tf_gpu_sample's sequential sum over its 1,024 candidates, extended when it falls short.
fn nucleus(logits: &[f32], p: Plan, order: &[rule::Cand], top_p: f32) -> Mark {
    let norm = mass(logits, p, 1.0, f32::NEG_INFINITY, START, p.top, END, false);
    let n = order.len().min(rule::CANDIDATES);
    let mut cum = 0.0f32;
    for c in &order[..n] {
        cum += (c.v - p.m).exp() / norm;
        if cum >= top_p {
            return mark_of(*c);
        }
    }
    extend(logits, p, norm, top_p, cum, mark_of(order[n - 1]))
}

/// The first place past `b` whose prefix reaches top_p, found by bits of key then id; `end` when none can win.
fn extend(logits: &[f32], p: Plan, norm: f32, top_p: f32, cum: f32, b: Mark) -> Mark {
    if !(cum + mass(logits, p, norm, p.lo, b, p.top, END, false) >= top_p) {
        return END;
    }
    let mut key: u32 = 0;
    for bit in (0..32).rev() {
        let cand = key | (1u32 << bit);
        if cum + mass(logits, p, norm, p.lo, b, p.top, Mark { key: cand, id: 0xFFFF_FFFF }, false) >= top_p {
            key = cand;
        }
    }
    let mut id: u32 = 0;
    let bits = 32 - ((logits.len() - 1) as u32).leading_zeros();
    for bit in (0..bits).rev() {
        let cand = id | (1u32 << bit);
        if cand >= logits.len() as u32 {
            continue;
        }
        if cum + mass(logits, p, norm, p.lo, b, p.top, Mark { key, id: cand }, true) < top_p {
            id = cand;
        }
    }
    Mark { key, id }
}

/// The kernel's mass(): exp(v - m) / norm over tokens at or above `lo`, after `b`, inside `top` and `cut`, in its order.
fn mass(logits: &[f32], p: Plan, norm: f32, lo: f32, b: Mark, top: Mark, cut: Mark, strict: bool) -> f32 {
    let mut lanes = [0.0f32; 1024];
    for (i, &l) in logits.iter().enumerate() {
        let v = l * p.inv_t;
        if !(v >= lo) {
            continue;
        }
        let k = rule::key(v);
        let id = i as u32;
        let inside = if strict {
            k > cut.key || (k == cut.key && id < cut.id)
        } else {
            at_or_before(k, id, cut)
        };
        if after(k, id, b) && at_or_before(k, id, top) && inside {
            lanes[i % 1024] += (v - p.m).exp() / norm;
        }
    }
    rule::lanes_sum(&lanes)
}

/// The race over a plan's kept tokens (value - log(-log(u))), ties to the earlier token in the order.
pub fn race(logits: &[f32], p: Plan, seed: u64, position: u32, ids: Option<&[u32]>) -> u32 {
    let mut bs = f32::NEG_INFINITY;
    let mut bk: u32 = 0;
    let mut bi: u32 = 0xFFFF_FFFF;
    for (i, &l) in logits.iter().enumerate() {
        let v = l * p.inv_t;
        if !(v >= p.lo) {
            continue;
        }
        let k = rule::key(v);
        let id = i as u32;
        if !at_or_before(k, id, p.top) || !at_or_before(k, id, p.cut) {
            continue;
        }
        let rid = match ids {
            Some(map) => map[i],
            None => id,
        };
        let score = v - (-race_uniform(seed, position, rid).ln()).ln();
        if beats(score, k, id, bs, bk, bi) {
            bs = score;
            bk = k;
            bi = id;
        }
    }
    let pick = (bi as usize).min(logits.len() - 1);
    match ids {
        Some(map) => map[pick],
        None => pick as u32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Draws at or past `from` in `n` positions, by the engine's rule or by tf_gpu_sample's alone.
    fn tail_draws(logits: &[f32], s: Sampling, from: u32, n: u32, engine: bool) -> u32 {
        let mut count: u32 = 0;
        for pos in 0..n {
            let id = if engine {
                draw(logits, Some(s), pos, None)
            } else {
                rule::sample(logits, Some(s), pos, None)
            };
            count += u32::from(id >= from);
        }
        count
    }

    /// A token's rank in the (value desc, id asc) order of `logits` / T.
    fn rank(logits: &[f32], inv_t: f32, id: u32) -> usize {
        let v = logits[id as usize] * inv_t;
        let mut n: usize = 0;
        for (i, &l) in logits.iter().enumerate() {
            n += usize::from(l * inv_t > v || (l * inv_t == v && i < id as usize));
        }
        n
    }

    /// The nucleus's length in float64: the shortest prefix of the order whose probability reaches top_p.
    fn nucleus64(logits: &[f32], inv_t: f32, top_p: f64) -> usize {
        let mut order: Vec<rule::Cand> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| rule::Cand { v: l * inv_t, i: i as u32 })
            .collect();
        let mut m = f32::NEG_INFINITY;
        for c in &order {
            m = m.max(c.v);
        }
        rule::sort_cands(&mut order);
        let mut z: f64 = 0.0;
        for c in &order {
            z += ((c.v - m) as f64).exp();
        }
        let mut cum: f64 = 0.0;
        for (c, n) in order.iter().zip(1..) {
            cum += ((c.v - m) as f64).exp() / z;
            if cum >= top_p {
                return n;
            }
        }
        order.len()
    }

    /// A row of `n` logits in [-3, 0] from a fixed generator, with ties every `levels` steps when `levels` is not 0.
    fn spread(logits: &mut [f32], levels: u32) {
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        for l in logits.iter_mut() {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = (x >> 40) as f32;
            let r = u / 16777216.0;
            *l = if levels == 0 {
                -3.0 * r
            } else {
                -3.0 * (r * levels as f32).floor() / levels as f32
            };
        }
    }

    #[test]
    fn metal_engine_draws_top_k_off_and_above_1024_with_tf_sample_full_the_rest_as_before() {
        assert!(full_vocabulary(Sampling { seed: 1, top_k: 0, ..Sampling::new(1) }));
        assert!(full_vocabulary(Sampling { seed: 1, top_k: 1025, ..Sampling::new(1) }));
        assert!(!full_vocabulary(Sampling { seed: 1, top_k: 1, ..Sampling::new(1) }));
        assert!(!full_vocabulary(Sampling { seed: 1, top_k: 1024, ..Sampling::new(1) }));
        let mut logits = [0.0f32; 2048];
        spread(&mut logits, 0);
        let s = Sampling { seed: 2, temperature: 0.8, top_k: 40, top_p: 0.9, min_p: 0.0 };
        for pos in 0..50u32 {
            assert_eq!(
                rule::sample(&logits, Some(s), pos, None),
                draw(&logits, Some(s), pos, None)
            );
        }
        assert_eq!(rule::argmax(&logits), draw(&logits, None, 0, None));
    }

    #[test]
    fn with_top_k_off_and_top_p_1_the_whole_vocabulary_is_drawn_not_tf_gpu_samples_1024() {
        let logits = [0.0f32; 2048];
        let s = Sampling { seed: 3, temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0 };
        assert_eq!(0, tail_draws(&logits, s, 1024, 400, false));
        let tail = tail_draws(&logits, s, 1024, 400, true);
        assert!(tail >= 150 && tail <= 250);
    }

    #[test]
    fn a_nucleus_past_1024_tokens_ends_where_its_mass_reaches_top_p() {
        let logits = [0.0f32; 4096];
        let s = Sampling { seed: 5, temperature: 1.0, top_k: 0, top_p: 0.5, min_p: 0.0 };
        let p = plan(&logits, s);
        assert_eq!(2047u32, p.cut.id);
        let mut past: u32 = 0;
        for pos in 0..400u32 {
            let id = race(&logits, p, s.seed, pos, None);
            assert!(id <= 2047);
            past += u32::from(id >= 1024);
        }
        assert!(past >= 150 && past <= 250);
        assert_eq!(0, tail_draws(&logits, s, 1024, 100, false));
        let mut row = [0.0f32; 4096];
        for levels in [0u32, 7] {
            spread(&mut row, levels);
            let q = plan(&row, Sampling { seed: 5, temperature: 1.0, top_k: 0, top_p: 0.9, min_p: 0.0 });
            let want = nucleus64(&row, 1.0, 0.9);
            let got = rank(&row, 1.0, q.cut.id) + 1;
            assert!(want > 1024 && got + 2 >= want && got <= want + 2);
        }
    }

    #[test]
    fn top_k_above_1024_keeps_its_top_k_tokens_and_cuts_its_nucleus_over_them() {
        let logits = [0.0f32; 4096];
        let mut s = Sampling { seed: 9, temperature: 1.0, top_k: 3000, top_p: 1.0, min_p: 0.0 };
        let p = plan(&logits, s);
        assert_eq!(2999u32, p.top.id);
        let mut past: u32 = 0;
        for pos in 0..300u32 {
            let id = race(&logits, p, s.seed, pos, None);
            assert!(id < 3000);
            past += u32::from(id >= 1024);
        }
        assert!(past >= 150);
        s.top_p = 0.5;
        let q = plan(&logits, s);
        assert!(q.cut.id >= 1498 && q.cut.id <= 1500);
    }

    #[test]
    fn min_p_keeps_every_token_within_ln_min_p_of_the_max_past_1024_too() {
        let mut logits = [-10.0f32; 4096];
        logits[..2000].fill(0.0);
        let s = Sampling { seed: 11, temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.01 };
        let mut past: u32 = 0;
        for pos in 0..300u32 {
            let id = draw(&logits, Some(s), pos, None);
            assert!(id < 2000);
            past += u32::from(id >= 1024);
        }
        assert!(past >= 100);
    }

    #[test]
    fn where_tf_gpu_samples_1024_hold_the_kept_tokens_both_rules_draw_the_same_token() {
        let mut logits = [0.0f32; 4096];
        for (i, l) in logits.iter_mut().enumerate() {
            *l = -0.05 * i as f32;
        }
        for s in [
            Sampling { seed: 13, temperature: 0.7, top_k: 0, top_p: 0.9, min_p: 0.0 },
            Sampling { seed: 14, temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.05 },
        ] {
            for pos in 0..200u32 {
                assert_eq!(
                    rule::sample(&logits, Some(s), pos, None),
                    sample(&logits, s, pos, None)
                );
            }
        }
        for (i, l) in logits.iter_mut().enumerate() {
            *l = -0.001 * i as f32;
        }
        let s = Sampling { seed: 15, temperature: 1.0, top_k: 0, top_p: 0.95, min_p: 0.0 };
        let p = plan(&logits, s);
        assert!(p.cut.id > 1024);
        for pos in 0..200u32 {
            let id = race(&logits, p, s.seed, pos, None);
            if id < 1024 {
                assert_eq!(id, rule::sample(&logits, Some(s), pos, None));
            }
        }
    }

    #[test]
    fn a_uniform_that_rounds_to_1_does_not_win_the_race_from_the_tail() {
        assert_eq!(1.0f32, rule::uniform24(7, 66903620, 1500));
        assert!(race_uniform(7, 66903620, 1500) < 1.0);
        let mut logits = [-40.0f32; 2048];
        logits[..1024].fill(0.0);
        logits[1500] = -20.0;
        let p = plan(&logits, Sampling { seed: 7, temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0 });
        assert!(race(&logits, p, 7, 66903620, None) < 1024);
    }
}
