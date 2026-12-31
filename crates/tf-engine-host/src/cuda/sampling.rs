//! The served target sampler of a decode or verify row: exact_sampling.choose_rows for top_k > 0 and
//! cuda.sampling.nucleus_rows for top_k off. Mirrors `families/dsv41/sampling.zig`.

use std::cmp::Ordering;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

extern "C" {
    fn exp(x: f64) -> f64;
    fn log(x: f64) -> f64;
}

fn c_exp(x: f64) -> f64 {
    unsafe { exp(x) }
}

fn c_log(x: f64) -> f64 {
    unsafe { log(x) }
}

/// exact_sampling.Sampling (the served lane's defaults: temperature 1.0, top_k 20, top_p 0.95, min_p 0).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    pub seed: u64,
    pub temperature: f64,
    pub top_k: usize,
    pub top_p: f64,
    pub min_p: f64,
}

impl Sampling {
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
        }
    }
}

/// exact_sampling.MARGIN: candidates beyond top_k read from the GPU.
pub const MARGIN: usize = 8;
/// The candidates a row takes on the stack (top_k + MARGIN); more come from the allocator.
pub const MAX_CANDIDATES: usize = 64;
/// cuda.sampling.MASS: a token's share of the row's mass in fixed point (shares sum exactly).
pub const MASS_ONE: f64 = 1099511627776.0; // 2^40
/// cuda.sampling.NUCLEUS: the candidates a top_k-off row orders first (the unset default).
pub const NUCLEUS_CANDIDATES: usize = 1024;

/// TF_DSV41_NUCLEUS (default 512, 0 disables the nucleus): the candidates a nucleus row orders first.
static NUCLEUS: AtomicUsize = AtomicUsize::new(NUCLEUS_CANDIDATES);

/// Sets the nucleus candidate count (TF_DSV41_NUCLEUS).
pub fn set_nucleus_count(n: u32) {
    NUCLEUS.store(n as usize, AtomicOrdering::Relaxed);
}

/// The nucleus candidate count in force.
pub fn nucleus_count() -> u32 {
    NUCLEUS.load(AtomicOrdering::Relaxed) as u32
}

/// The candidates a nucleus row keeps before falling back to the whole row: `nucleus` 0 keeps the whole row.
pub fn nucleus_cap(row_len: usize, nucleus: u32) -> usize {
    if nucleus == 0 {
        row_len
    } else {
        (nucleus as usize).min(row_len)
    }
}

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplingError {
    #[error("EmptyRow")]
    EmptyRow,
}

fn mix(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58476D1CE4E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D049BB133111EB);
    x ^ (x >> 31)
}

/// exact_sampling.uniform: a (0, 1) double from a splitmix64 hash of (seed, position, token id).
pub fn uniform(seed: u64, position: u64, id: u64) -> f64 {
    let mut x = mix(seed.wrapping_add(0x9E3779B97F4A7C15));
    x = mix(x ^ position.wrapping_mul(0xD1B54A32D192ED03));
    x = mix(x ^ id);
    let scale = 1.0 / ((1u64 << 53) as f64);
    (x >> 11) as f64 * scale + 0.5 * scale
}

/// numpy's sum of a contiguous float64 row (np.add.reduce): its 8,192-element buffers in order.
pub fn pairwise_sum(a: &[f64]) -> f64 {
    let mut res = 0.0f64;
    let mut i = 0usize;
    while i < a.len() {
        res += pairwise(&a[i..a.len().min(i + 8192)]);
        i += 8192;
    }
    res
}

/// umath's pairwise_sum: 8 accumulators up to its 128-element block, longer runs split in two.
fn pairwise(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0f64;
        for &v in a {
            res += v;
        }
        return res;
    }
    if n > 128 {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise(&a[..n2]) + pairwise(&a[n2..]);
    }
    let mut r = [0.0f64; 8];
    r.copy_from_slice(&a[..8]);
    let mut i = 8usize;
    let whole = n - n % 8;
    while i < whole {
        for j in 0..8 {
            r[j] += a[i + j];
        }
        i += 8;
    }
    let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    while i < n {
        res += a[i];
        i += 1;
    }
    res
}

/// a before b in np.lexsort((ids, -values))'s order: the larger value, then the lower id.
fn before(va: f32, ia: i64, vb: f32, ib: i64) -> bool {
    va > vb || (va == vb && ia < ib)
}

/// The row's first `count` (value, id) in that order: torch.topk's set (of equal values the lower ids).
pub fn top_candidates(row: &[f32], count: usize, values: &mut [f32], ids: &mut [i64]) -> usize {
    let k = count.min(row.len());
    let mut n = 0usize;
    for (i, &v) in row.iter().enumerate() {
        let id = i as i64;
        if n == k && !before(v, id, values[k - 1], ids[k - 1]) {
            continue;
        }
        let mut j = if n < k { n } else { k - 1 };
        while j > 0 && before(v, id, values[j - 1], ids[j - 1]) {
            values[j] = values[j - 1];
            ids[j] = ids[j - 1];
            j -= 1;
        }
        values[j] = v;
        ids[j] = id;
        if n < k {
            n += 1;
        }
    }
    n
}

/// The first index of the largest value (np.argmax / torch.argmax on a row without NaN).
pub fn argmax(row: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best
}

/// sample_rows for one row of fp32 logits at absolute position `position`: the token.
pub fn sample_row(row: &[f32], position: u64, s: Sampling) -> Result<i64, SamplingError> {
    if row.is_empty() {
        return Err(SamplingError::EmptyRow);
    }
    if s.temperature <= 0.0 {
        return Ok(argmax(row) as i64);
    }
    if s.top_k == 0 {
        return nucleus_row(row, position, s);
    }
    let count = row.len().min(s.top_k.saturating_add(MARGIN));
    if count > MAX_CANDIDATES {
        return Ok(wide_row(row, position, s, count));
    }
    let mut values = [0.0f32; MAX_CANDIDATES];
    let mut ids = [0i64; MAX_CANDIDATES];
    let width = top_candidates(row, count, &mut values, &mut ids);
    Ok(choose_row(&values[..width], &ids[..width], position, s))
}

/// choose_rows on one row's candidates (already in lexsort's order): the token.
fn choose_row(values: &[f32], ids: &[i64], position: u64, s: Sampling) -> i64 {
    let k = 1usize.max(s.top_k.min(values.len()));
    let t = s.temperature.max(1e-6);
    let mut scaled = vec![0.0f64; k];
    let mut score = vec![0.0f64; k];
    for j in 0..k {
        scaled[j] = values[j] as f64 / t;
        let u = uniform(s.seed, position, ids[j] as u64);
        score[j] = scaled[j] - c_log(-c_log(u));
    }
    if 0.0 < s.top_p && s.top_p < 1.0 {
        let mut mx = scaled[0];
        for &v in &scaled[1..k] {
            if v > mx {
                mx = v;
            }
        }
        let mut probs = vec![0.0f64; k];
        for j in 0..k {
            probs[j] = c_exp(scaled[j] - mx);
        }
        let sum = pairwise_sum(&probs);
        for p in &mut probs {
            *p /= sum;
        }
        let mut acc = 0.0f64;
        let mut below = 0usize;
        for &p in &probs {
            acc += p;
            if acc < s.top_p {
                below += 1;
            }
        }
        let keep = below + 1;
        for j in keep..k {
            score[j] = f64::NEG_INFINITY;
        }
    }
    if s.min_p > 0.0 {
        let floor = scaled[0] + c_log(s.min_p);
        for j in 0..k {
            if scaled[j] < floor {
                score[j] = f64::NEG_INFINITY;
            }
        }
    }
    let mut best = 0usize;
    for j in 0..k {
        if score[j] > score[best] {
            best = j;
        }
    }
    ids[best]
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Logit {
    v: f32,
    id: i64,
}

fn logit_before(a: Logit, b: Logit) -> bool {
    before(a.v, a.id, b.v, b.id)
}

fn offer_logit(h: &mut [Logit], n: usize, x: Logit) -> usize {
    let later = |a: Logit, b: Logit| logit_before(b, a);
    if n < h.len() {
        h[n] = x;
        let mut i = n;
        while i > 0 {
            let p = (i - 1) / 2;
            if !later(h[i], h[p]) {
                break;
            }
            h.swap(i, p);
            i = p;
        }
        return n + 1;
    }
    if h.is_empty() || !logit_before(x, h[0]) {
        return n;
    }
    h[0] = x;
    let mut i = 0usize;
    loop {
        let l = 2 * i + 1;
        if l >= h.len() {
            break;
        }
        let c = if l + 1 < h.len() && later(h[l + 1], h[l]) {
            l + 1
        } else {
            l
        };
        if !later(h[c], h[i]) {
            break;
        }
        h.swap(i, c);
        i = c;
    }
    n
}

/// sampleRow for a top_k whose candidates pass max_candidates: torch.topk's set, then choose_rows.
fn wide_row(row: &[f32], position: u64, s: Sampling, count: usize) -> i64 {
    let len = count.min(row.len());
    let mut set = vec![Logit { v: 0.0, id: 0 }; len];
    let mut n = 0usize;
    if set.len() == row.len() {
        for (i, &v) in row.iter().enumerate() {
            set[i] = Logit { v, id: i as i64 };
        }
        n = row.len();
    } else {
        for (i, &v) in row.iter().enumerate() {
            n = offer_logit(&mut set, n, Logit { v, id: i as i64 });
        }
    }
    set[..n].sort_by(|a, b| {
        if logit_before(*a, *b) {
            Ordering::Less
        } else if logit_before(*b, *a) {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    });
    let mut values = Vec::with_capacity(n);
    let mut ids = Vec::with_capacity(n);
    for c in &set[..n] {
        values.push(c.v);
        ids.push(c.id);
    }
    choose_row(&values, &ids, position, s)
}

/// A token's scaled logit, id and share of the row's mass.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Share {
    v: f64,
    id: i64,
    m: u64,
}

fn share_before(a: Share, b: Share) -> bool {
    a.v > b.v || (a.v == b.v && a.id < b.id)
}

fn offer_share(h: &mut [Share], n: usize, x: Share) -> usize {
    let later = |a: Share, b: Share| share_before(b, a);
    if n < h.len() {
        h[n] = x;
        let mut i = n;
        while i > 0 {
            let p = (i - 1) / 2;
            if !later(h[i], h[p]) {
                break;
            }
            h.swap(i, p);
            i = p;
        }
        return n + 1;
    }
    if h.is_empty() || !share_before(x, h[0]) {
        return n;
    }
    h[0] = x;
    let mut i = 0usize;
    loop {
        let l = 2 * i + 1;
        if l >= h.len() {
            break;
        }
        let c = if l + 1 < h.len() && later(h[l + 1], h[l]) {
            l + 1
        } else {
            l
        };
        if !later(h[c], h[i]) {
            break;
        }
        h.swap(i, c);
        i = c;
    }
    n
}

/// A scaled logit's share of the mass: floor(exp(scaled - top) * 2^40); none more than 28 under the top.
fn share(scaled: f64, top: f64) -> u64 {
    let d = scaled - top;
    if !(d >= -28.0) {
        return 0;
    }
    let x = (c_exp(d) * MASS_ONE).floor();
    if x >= 1.0 {
        x as u64
    } else {
        0
    }
}

/// ceil(p * n) for the double p's exact value, 0 < p < 1.
pub fn ceil_times(p: f64, n: u64) -> u64 {
    let bits = p.to_bits();
    let e = (bits >> 52) & 0x7ff;
    let frac = bits & ((1u64 << 52) - 1);
    let mant = if e == 0 { frac } else { frac | (1u64 << 52) };
    let shift = if e == 0 { 1074 } else { 1075 - e };
    let prod = mant as u128 * n as u128;
    if shift >= 128 {
        return u64::from(prod != 0);
    }
    let rem = prod & ((1u128 << shift) - 1);
    ((prod >> shift) + u128::from(rem != 0)) as u64
}

/// The nucleus's length in `order`: the tokens before the first whose running share reaches `need`, and that one.
fn cut_at(order: &[Share], need: u64) -> Option<usize> {
    let mut acc = 0u64;
    for (j, c) in order.iter().enumerate() {
        acc = acc.wrapping_add(c.m);
        if acc >= need {
            return Some(j + 1);
        }
    }
    None
}

/// cuda.sampling.nucleus_rows for one row on one rank (top_k off): the token.
fn nucleus_row(row: &[f32], position: u64, s: Sampling) -> Result<i64, SamplingError> {
    let t = s.temperature.max(1e-6);
    let mut top = f64::NEG_INFINITY;
    for &x in row {
        let v = x as f64 / t;
        if v > top {
            top = v;
        }
    }
    let floor = if s.min_p > 0.0 {
        top.min(top + c_log(s.min_p))
    } else {
        f64::NEG_INFINITY
    };
    if !(0.0 < s.top_p && s.top_p < 1.0) {
        let mut best: Option<Share> = None;
        let mut best_score = 0.0f64;
        for (i, &x) in row.iter().enumerate() {
            let c = Share {
                v: x as f64 / t,
                id: i as i64,
                m: 0,
            };
            if !(c.v >= floor) {
                continue;
            }
            let score = c.v - c_log(-c_log(uniform(s.seed, position, i as u64)));
            if best.is_none()
                || score > best_score
                || (score == best_score && share_before(c, best.unwrap()))
            {
                best = Some(c);
                best_score = score;
            }
        }
        return best.ok_or(SamplingError::EmptyRow).map(|c| c.id);
    }
    let mut total = 0u64;
    for &x in row {
        total = total.wrapping_add(share(x as f64 / t, top));
    }
    let need = ceil_times(s.top_p, total);
    let mut first = vec![Share { v: 0.0, id: 0, m: 0 }; nucleus_cap(row.len(), nucleus_count())];
    let mut n = 0usize;
    for (i, &x) in row.iter().enumerate() {
        n = offer_share(
            &mut first,
            n,
            Share {
                v: x as f64 / t,
                id: i as i64,
                m: 0,
            },
        );
    }
    first[..n].sort_by(|a, b| {
        if share_before(*a, *b) {
            Ordering::Less
        } else if share_before(*b, *a) {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    });
    for c in &mut first[..n] {
        c.m = share(c.v, top);
    }
    let mut order: &[Share] = &first[..n];
    let mut keep = cut_at(order, need);
    let mut whole: Vec<Share> = Vec::new();
    let covered = n == row.len() || (keep.is_some() && first[keep.unwrap() - 1].v > first[n - 1].v);
    if !covered {
        for (i, &x) in row.iter().enumerate() {
            let c = Share {
                v: x as f64 / t,
                id: i as i64,
                m: share(x as f64 / t, top),
            };
            if c.m > 0 {
                whole.push(c);
            }
        }
        whole.sort_by(|a, b| {
            if share_before(*a, *b) {
                Ordering::Less
            } else if share_before(*b, *a) {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        });
        order = &whole;
        keep = cut_at(order, need);
    }
    let mut kept = keep.ok_or(SamplingError::EmptyRow)?;
    if s.min_p > 0.0 {
        let mut at = 0usize;
        for c in &order[..kept] {
            if c.v >= floor {
                at += 1;
            }
        }
        kept = 1.max(at);
    }
    let mut best = 0usize;
    let mut best_score = 0.0f64;
    for (j, c) in order[..kept].iter().enumerate() {
        let score = c.v - c_log(-c_log(uniform(s.seed, position, c.id as u64)));
        if j == 0 || score > best_score {
            best = j;
            best_score = score;
        }
    }
    Ok(order[best].id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nucleus_cap_is_the_env_count_or_the_whole_row() {
        assert_eq!(nucleus_cap(129280, 64), 64);
        assert_eq!(nucleus_cap(129280, 512), 512);
        assert_eq!(nucleus_cap(10, 64), 10);
        assert_eq!(nucleus_cap(129280, 0), 129280);
    }

    #[test]
    fn splitmix64_draws_as_exact_sampling_uniform_makes_them() {
        assert_eq!(uniform(101, 2229, 2581).to_bits(), 0x3fe8cd8867d6a69c);
        assert_eq!(uniform(404, 59, 129279).to_bits(), 0x3fd08f785f86da1b);
        assert_eq!(uniform(0, 0, 0).to_bits(), 0x3fc9ff45ea7ce2be);
    }

    #[test]
    fn numpy_pairwise_sum() {
        let a = [
            1e16, 1.0, -1e16, 1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 0.5, 0.25,
        ];
        let mut want = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
        for &v in &a[8..] {
            want += v;
        }
        assert_eq!(pairwise_sum(&a), want);
    }

    #[test]
    fn top_candidates_by_value_then_id() {
        let row = [1.0f32, 5.0, 3.0, 5.0, 2.0, 5.0, 0.0];
        let mut v = [0.0f32; 4];
        let mut ids = [0i64; 4];
        assert_eq!(top_candidates(&row, 4, &mut v, &mut ids), 4);
        assert_eq!(&ids, &[1, 3, 5, 2]);
        assert_eq!(&v, &[5.0, 5.0, 5.0, 3.0]);
    }

    #[test]
    fn ceil_top_p_times_total_is_exact() {
        assert_eq!(ceil_times(0.95, 100), 95);
        assert_eq!(ceil_times(0.5, 3), 2);
        assert_eq!(ceil_times(0.25, 8), 2);
        assert_eq!(ceil_times(1e-9, 1), 1);
    }

    #[test]
    fn temperature_zero_takes_the_first_argmax() {
        let row = [1.0f32, 5.0, 3.0, 5.0];
        let mut s = Sampling::new(7);
        s.temperature = 0.0;
        assert_eq!(sample_row(&row, 0, s), Ok(1));
        assert_eq!(sample_row(&[], 0, s), Err(SamplingError::EmptyRow));
        assert_eq!(argmax(&row), 1);
    }
}

#[cfg(test)]
mod golden_tests {
    use super::*;
    use crate::sampling_cases::{CASES, CEILS, SHAPES, SUMS};

    fn case_row(sh: &crate::sampling_cases::Shape) -> Vec<f32> {
        let scale = f64::from_bits((1023u64 - sh.shift as u64) << 52);
        let drop = 64 - sh.bits;
        let mut out = Vec::with_capacity(sh.vocab);
        for i in 0..sh.vocab {
            let q = mix(sh.gen.wrapping_add((i as u64).wrapping_mul(0x9E3779B97F4A7C15))) >> drop;
            out.push((q as f64 * scale - sh.offset) as f32);
        }
        for &p in sh.peaks {
            out[p] = (out[p] as f64 + sh.bump) as f32;
        }
        out
    }

    #[test]
    fn wide_top_k_and_top_k_off_draw_as_the_python_line() {
        let rows: Vec<Vec<f32>> = SHAPES.iter().map(case_row).collect();
        for c in CASES {
            let s = Sampling {
                seed: c.seed,
                temperature: c.temperature,
                top_k: c.top_k,
                top_p: c.top_p,
                min_p: c.min_p,
            };
            let got = sample_row(&rows[c.shape], c.position, s).unwrap();
            assert_eq!(got, c.want, "shape {} position {} {:?}", c.shape, c.position, s);
        }
    }

    #[test]
    fn numpy_sum_past_its_128_element_block_and_8192_buffer() {
        for want in SUMS {
            let a: Vec<f64> = (0..want.n)
                .map(|i| (mix(99u64.wrapping_add((i as u64).wrapping_mul(0x9E3779B97F4A7C15))) >> 11) as f64 * f64::from_bits((1023u64 - 53) << 52))
                .collect();
            assert_eq!(pairwise_sum(&a).to_bits(), want.bits, "n {}", want.n);
        }
    }

    #[test]
    fn ceil_times_matches_the_goldens() {
        for c in CEILS {
            assert_eq!(ceil_times(c.p, c.n), c.want, "p {} n {}", c.p, c.n);
        }
    }
}
