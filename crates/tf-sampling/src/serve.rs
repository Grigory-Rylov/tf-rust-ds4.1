//! Port of `zig/src/families/deepseek_v41/serve/sampling.zig`.
//!
//! DeepSeek-V4.1's host token choice: rank 0 picks each row keyed by (seed, position, id),
//! so drafted == serial.

use crate::lanes::{c_exp, c_log, pairwise_sum, uniform, Sampling};

/// Candidates read beyond top_k, so tied values resolve by id on the host.
pub const MARGIN: u32 = 8;
/// Candidates a nucleus row asks for (`TF_DSV41_NUCLEUS`'s default; 0 turns the nucleus path off).
pub const NUCLEUS_COUNT: u32 = 512;
/// A cumulative sum this close to top_p is decided on the whole row.
const GUARD: f64 = 1e-9;

fn greedy(s: Option<&Sampling>) -> bool {
    match s {
        None => true,
        Some(x) => x.temperature <= 0.0,
    }
}

/// Top-p sampling without top-k, decided from candidates and the ranks' statistics.
pub fn is_nucleus(s: Option<&Sampling>) -> bool {
    match s {
        None => false,
        Some(x) => x.temperature > 0.0 && x.top_k == 0 && x.top_p > 0.0 && x.top_p < 1.0,
    }
}

/// Candidates a row of this sampling needs gathered; `nucleus` 0: no nucleus path.
pub fn candidate_count(s: Option<&Sampling>, vocab: u32, nucleus: u32) -> u32 {
    let k: u32 = if greedy(s) {
        1 + MARGIN
    } else {
        let x = s.unwrap();
        if x.top_k > 0 {
            x.top_k.saturating_add(MARGIN)
        } else if is_nucleus(s) && nucleus > 0 {
            nucleus
        } else {
            vocab
        }
    };
    std::cmp::min(k, vocab)
}

/// One row's candidates, any order: fp32 logits and their vocabulary ids.
pub struct Row<'a> {
    pub values: &'a [f32],
    pub ids: &'a [u32],
    /// Nucleus rows: each rank's (max logit, sum exp(v/T - max/T)) as f64, rank order;
    /// empty: whole row or a top_k cut.
    pub stats: &'a [[f64; 2]],
    /// The merged candidates kept (`candidate_count`); 0: all of them.
    pub count: usize,
}

/// A gathered candidate buffer: fp32 [world, rows, 2k], each rank's top k values then its ids as int32 bits.
pub struct Candidates<'a> {
    pub data: &'a [f32],
    pub world: u32,
    pub rows: u32,
    pub k: u32,
}

impl Candidates<'_> {
    /// Row `r`'s candidates from every rank, rank order (unsorted).
    pub fn row(&self, r: u32, values: &mut [f32], ids: &mut [u32]) -> usize {
        let mut n = 0usize;
        for w in 0..self.world {
            let base = ((w * self.rows + r) * 2 * self.k) as usize;
            for j in 0..self.k as usize {
                values[n] = self.data[base + j];
                ids[n] = self.data[base + self.k as usize + j].to_bits();
                n += 1;
            }
        }
        n
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pick {
    Token(u32),
    /// The candidates cannot decide this nucleus row: gather its whole vocabulary and pick again without stats.
    FullRow,
}

/// The sort key: larger value first (-0.0 as +0.0), then the lower id.
#[inline]
pub fn key(v: f32, id: u32) -> u64 {
    let bits = (v + 0.0).to_bits();
    let mono: u32 = if bits & 0x8000_0000 == 0 {
        bits | 0x8000_0000
    } else {
        !bits
    };
    ((mono as u64) << 32) | (0xFFFF_FFFFu64 - id as u64)
}

#[inline]
pub fn value_of(k: u64) -> f32 {
    let mono: u32 = (k >> 32) as u32;
    let bits = if mono & 0x8000_0000 != 0 { mono & 0x7FFF_FFFF } else { !mono };
    f32::from_bits(bits)
}

#[inline]
pub fn id_of(k: u64) -> u32 {
    0xFFFF_FFFFu32 - (k as u32)
}

/// A thread's sampling scratch for rows up to `capacity` candidates (the vocabulary, for full rows).
pub struct Picker {
    keys: Vec<u64>,
    scaled: Vec<f64>,
    work: Vec<f64>,
}

impl Picker {
    pub fn new(capacity: usize) -> Self {
        Self {
            keys: vec![0u64; capacity],
            scaled: vec![0.0f64; capacity],
            work: vec![0.0f64; capacity],
        }
    }

    fn merge<'a>(buf: &'a mut [u64], r: &Row) -> &'a [u64] {
        let n = r.values.len();
        let keys = &mut buf[..n];
        for ((k, &v), &id) in keys.iter_mut().zip(r.values).zip(r.ids) {
            *k = key(v, id);
        }
        keys.sort_unstable_by(|a, b| b.cmp(a));
        if r.count > 0 && r.count < n {
            &keys[..r.count]
        } else {
            keys
        }
    }

    /// The token row `r` samples at absolute `position`.
    pub fn pick(&mut self, r: Row, position: u64, s: Option<&Sampling>) -> Pick {
        debug_assert!(r.values.len() == r.ids.len());
        debug_assert!(!r.values.is_empty() && r.values.len() <= self.keys.len());
        if greedy(s) {
            let mut best = key(r.values[0], r.ids[0]);
            for (&v, &id) in r.values[1..].iter().zip(&r.ids[1..]) {
                best = std::cmp::max(best, key(v, id));
            }
            return Pick::Token(id_of(best));
        }
        let x = s.unwrap();
        let Picker { keys: key_buf, scaled, work } = self;
        let keys = Picker::merge(key_buf, &r);
        if !r.stats.is_empty() && is_nucleus(Some(x)) {
            match keep_count(keys, scaled, x, r.stats) {
                None => return Pick::FullRow,
                Some(n) => return Pick::Token(keyed(&keys[..n], x, position)),
            }
        }
        Pick::Token(choose_row(keys, scaled, work, x, position))
    }

    /// Every row of a window: `positions[i]` is row i's absolute position; `out[i]` its pick.
    pub fn pick_rows(&mut self, rows: &[Row], positions: &[u64], s: Option<&Sampling>, out: &mut [Pick]) {
        for ((r, &pos), o) in rows.iter().zip(positions).zip(out.iter_mut()) {
            *o = self.pick(Row { values: r.values, ids: r.ids, stats: r.stats, count: r.count }, pos, s);
        }
    }
}

/// The keyed choice on one merged row.
fn choose_row(keys: &[u64], scaled: &mut [f64], work: &mut [f64], s: &Sampling, position: u64) -> u32 {
    let width = keys.len();
    let k = std::cmp::max(
        1,
        std::cmp::min(if s.top_k != 0 { s.top_k as usize } else { width }, width),
    );
    let t = f64::max(s.temperature, 1e-6);
    let scaled = &mut scaled[..k];
    for (x, &kk) in scaled.iter_mut().zip(&keys[..k]) {
        *x = value_of(kk) as f64 / t;
    }
    let mut keep = k;
    if s.top_p > 0.0 && s.top_p < 1.0 {
        let probs = &mut work[..k];
        for (q, &x) in probs.iter_mut().zip(scaled.iter()) {
            *q = c_exp(x - scaled[0]);
        }
        let total = pairwise_sum(probs);
        let mut cum = 0.0f64;
        let mut below = 0usize;
        for &q in probs.iter() {
            cum += q / total;
            if cum < s.top_p {
                below += 1;
            }
        }
        keep = below + 1;
    }
    let floor = scaled[0] + s.min_log();
    let mut best = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    let limit = std::cmp::min(keep, k);
    for j in 0..limit {
        let x = scaled[j];
        let kk = keys[j];
        if s.min_p > 0.0 && x < floor {
            continue;
        }
        let score = x - c_log(-c_log(uniform(s.seed, position, id_of(kk) as u64)));
        if j == 0 || score > best_score {
            best = j;
            best_score = score;
        }
    }
    id_of(keys[best])
}

/// Tokens the nucleus row may sample, or None when its candidates cannot decide it.
fn keep_count(
    keys: &[u64],
    scaled_buf: &mut [f64],
    s: &Sampling,
    stats: &[[f64; 2]],
) -> Option<usize> {
    let n = keys.len();
    let t = f64::max(s.temperature, 1e-6);
    let mut m = f64::NEG_INFINITY;
    for st in stats {
        m = f64::max(m, st[0]);
    }
    let mut z = 0.0f64;
    // a rank whose every logit is -inf (a grammar masked its whole slice) adds nothing; its own sum is NaN
    for st in stats {
        if st[0] != f64::NEG_INFINITY {
            z += st[1] * c_exp(st[0] / t - m / t);
        }
    }
    let top: f64 = value_of(keys[0]) as f64;
    if n < 2 || !top.is_finite() || !z.is_finite() || z <= 0.0 {
        return None;
    }
    if top != m {
        return None;
    }
    let scaled = &mut scaled_buf[..n];
    for (x, &kk) in scaled.iter_mut().zip(keys) {
        *x = value_of(kk) as f64 / t;
    }
    let mut cum = 0.0f64;
    let mut below = 0usize;
    for &x in scaled.iter() {
        cum += c_exp(x - scaled[0]) / z;
        if (cum - s.top_p).abs() <= GUARD {
            return None;
        }
        if cum < s.top_p {
            below += 1;
        }
    }
    let mut keep = below + 1;
    if keep >= n || !(value_of(keys[keep - 1]) > value_of(keys[n - 1])) {
        return None;
    }
    if s.min_p > 0.0 {
        let floor = scaled[0] + c_log(s.min_p);
        let mut ok = 0usize;
        for &x in scaled.iter() {
            if x >= floor {
                ok += 1;
            }
        }
        keep = std::cmp::min(keep, ok);
    }
    Some(std::cmp::max(1, keep))
}

/// The nucleus keyed draw over a kept prefix.
fn keyed(keys: &[u64], s: &Sampling, position: u64) -> u32 {
    let t = f64::max(s.temperature, 1e-6);
    let mut best = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    for (j, &kk) in keys.iter().enumerate() {
        let score = value_of(kk) as f64 / t
            - c_log(-c_log(uniform(s.seed, position, id_of(kk) as u64)));
        if j == 0 || score > best_score {
            best = j;
            best_score = score;
        }
    }
    id_of(keys[best])
}

/// Drafts kept from chain window `[pending, d1, ...]`: d_i stays while it equals chosen[i - 1]; emits accepted + 1.
pub fn accept(window: &[u32], chosen: &[u32]) -> usize {
    let drafts = &window[std::cmp::min(1, window.len())..];
    let n = std::cmp::min(drafts.len(), chosen.len());
    for i in 0..n {
        if drafts[i] != chosen[i] {
            return i;
        }
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_ties_go_to_the_lower_id_and_keys_order_minus_zero_with_plus_zero() {
        let mut p = Picker::new(8);
        let values = [1.0f32, 3.0, 3.0, -0.0];
        let ids = [9u32, 7, 5, 1];
        let got = p.pick(Row { values: &values, ids: &ids, stats: &[], count: 0 }, 0, None);
        assert_eq!(got, Pick::Token(5));
        assert!(key(-0.0, 4) > key(0.0, 6) && key(0.0, 4) == key(-0.0, 4));
        assert_eq!(accept(&[10, 11, 12, 13], &[11, 12, 99, 0]), 2);
    }
}
