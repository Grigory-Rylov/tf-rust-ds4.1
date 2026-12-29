//! Port of `zig/src/core/lanes/sampling.zig` and `sampling_selection.zig`.
//!
//! The keyed host sampler (Python `exact_sampling.py`) bit for bit: libm's exp and log,
//! numpy's sum order.

use sha2::{Digest, Sha256};

#[link(name = "m")]
extern "C" {
    #[link_name = "exp"]
    fn libm_exp(x: f64) -> f64;
    #[link_name = "log"]
    fn libm_log(x: f64) -> f64;
}

#[inline]
pub(crate) fn c_exp(x: f64) -> f64 {
    unsafe { libm_exp(x) }
}

#[inline]
pub(crate) fn c_log(x: f64) -> f64 {
    unsafe { libm_log(x) }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    pub seed: u64,
    pub temperature: f64,
    pub top_k: u32,
    pub top_p: f64,
    pub min_p: f64,
}

impl Sampling {
    pub fn new(seed: u64) -> Self {
        Self { seed, temperature: 1.0, top_k: 20, top_p: 0.95, min_p: 0.0 }
    }

    /// `ln(min_p)`, -inf when off.
    pub fn min_log(&self) -> f64 {
        if self.min_p > 0.0 {
            c_log(self.min_p)
        } else {
            f64::NEG_INFINITY
        }
    }
}

/// OpenAI's presence and frequency penalties: a reply's token loses presence + frequency * its count, greedy too.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Penalties {
    pub presence: f32,
    pub frequency: f32,
    pub repetition: f32,
}

impl Default for Penalties {
    fn default() -> Self {
        Self { presence: 0.0, frequency: 0.0, repetition: 1.0 }
    }
}

impl Penalties {
    pub fn repetition_active(&self) -> bool {
        self.repetition != 1.0
    }

    pub fn active(&self) -> bool {
        self.presence != 0.0 || self.frequency != 0.0
    }

    /// What a token held `count` times (at least once) loses from its logit.
    pub fn of(&self, count: u32) -> f32 {
        self.presence + self.frequency * (count as f32)
    }
}

/// A reproducible seed from the prompt: sha256 of the ids joined by commas and "|salt", first 8 bytes, 63 bits.
pub fn seed_for(tokens: &[u32], salt: i64) -> u64 {
    let mut h = Sha256::new();
    let mut buf = itoa_buf();
    for (i, &t) in tokens.iter().enumerate() {
        if i > 0 {
            h.update(b",");
        }
        h.update(format_u64(&mut buf, t as u64));
    }
    h.update(b"|");
    h.update(format_i64(&mut buf, salt));
    let digest = h.finalize();
    u64::from_le_bytes(digest[0..8].try_into().unwrap()) & ((1u64 << 63) - 1)
}

fn itoa_buf() -> [u8; 32] {
    [0u8; 32]
}

fn format_u64(buf: &mut [u8; 32], mut v: u64) -> &[u8] {
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    &buf[i..]
}

fn format_i64(buf: &mut [u8; 32], v: i64) -> &[u8] {
    if v >= 0 {
        format_u64(buf, v as u64)
    } else {
        let mut tmp = [0u8; 32];
        let digits = format_u64(&mut tmp, v.unsigned_abs());
        let n = digits.len();
        buf[0] = b'-';
        buf[1..1 + n].copy_from_slice(digits);
        &buf[..1 + n]
    }
}

pub fn mix(v: u64) -> u64 {
    let mut x = v;
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58476D1CE4E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D049BB133111EB);
    x ^ (x >> 31)
}

/// splitmix64 of (seed, position, id): the bits every keyed sampler starts from.
pub fn key_bits(seed: u64, position: u64, id: u64) -> u64 {
    mix(key_base(seed, position) ^ id)
}

/// keyBits before the id, shared by every candidate of one draw.
pub fn key_base(seed: u64, position: u64) -> u64 {
    mix(mix(seed.wrapping_add(0x9E3779B97F4A7C15)) ^ position.wrapping_mul(0xD1B54A32D192ED03))
}

/// Uniform (0, 1] double from the key's top 53 bits (Python `uniform`).
pub fn uniform(seed: u64, position: u64, id: u64) -> f64 {
    uniform_of(key_bits(seed, position, id))
}

const P53: f64 = 1.0 / 9007199254740992.0;
const P54: f64 = 1.0 / 18014398509481984.0;

#[inline]
pub(crate) fn uniform_of(x: u64) -> f64 {
    ((x >> 11) as f64) * P53 + P54
}

/// numpy's float64 pairwise sum (`np.add.reduce` on a contiguous row).
pub fn pairwise_sum(a: &[f64]) -> f64 {
    if a.len() < 8 {
        let mut res = -0.0f64;
        for &v in a {
            res += v;
        }
        return res;
    }
    if a.len() <= 128 {
        let mut r: [f64; 8] = a[0..8].try_into().unwrap();
        let mut i = 8usize;
        while i < a.len() - (a.len() % 8) {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < a.len() {
            res += a[i];
            i += 1;
        }
        return res;
    }
    let mut n2 = a.len() / 2;
    n2 -= n2 % 8;
    pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    pub value: f64,
    pub id: u64,
}

pub fn by_value_then_id(a: Candidate, b: Candidate) -> bool {
    a.value > b.value || (a.value == b.value && a.id < b.id)
}

/// Null leaves every nonfinite row to the existing full sort, including its NaN behavior.
pub fn greedy(values: &[f64], ids: &[u64]) -> Option<u64> {
    debug_assert!(!values.is_empty() && values.len() == ids.len());
    let mut best = 0usize;
    for i in 0..values.len() {
        let value = values[i];
        let id = ids[i];
        if !value.is_finite() {
            return None;
        }
        let a = Candidate { value, id };
        let b = Candidate { value: values[best], id: ids[best] };
        if by_value_then_id(a, b) {
            best = i;
        }
    }
    Some(ids[best])
}

fn order_before(values: &[f64], ids: &[u64], a: usize, b: usize) -> bool {
    if values[a] != values[b] {
        return values[a] > values[b];
    }
    if ids[a] != ids[b] {
        return ids[a] < ids[b];
    }
    a < b
}

/// Keep the top `k` candidates by value desc, id asc, input index asc; null on any nonfinite value.
pub fn top_k(values: &[f64], ids: &[u64], k: usize) -> Option<Vec<Candidate>> {
    debug_assert!(values.len() == ids.len() && k > 0 && k <= values.len());
    if values.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let mut indices: Vec<usize> = (0..values.len()).collect();
    if k < indices.len() {
        indices.select_nth_unstable_by(k - 1, |&a, &b| {
            if order_before(values, ids, a, b) {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Greater
            }
        });
        indices.truncate(k);
    }
    indices.sort_unstable_by(|&a, &b| {
        if order_before(values, ids, a, b) {
            std::cmp::Ordering::Less
        } else {
            std::cmp::Ordering::Greater
        }
    });
    Some(indices.into_iter().map(|i| Candidate { value: values[i], id: ids[i] }).collect())
}

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplingError {
    #[error("MismatchedSamplingInputs")]
    MismatchedSamplingInputs,
    #[error("NoAllowedToken")]
    NoAllowedToken,
}

/// The id drawn among candidates `ids` with float64 logits `values` (Python `choose`, and `choose_rows` row by row).
pub fn choose(
    values: &[f64],
    ids: &[u64],
    position: u64,
    s: Sampling,
) -> Result<u64, SamplingError> {
    if values.len() != ids.len() {
        return Err(SamplingError::MismatchedSamplingInputs);
    }
    let width = ids.len();
    if width == 0 {
        return Err(SamplingError::NoAllowedToken);
    }
    if s.temperature <= 0.0 {
        if let Some(id) = greedy(values, ids) {
            return Ok(id);
        }
    } else if s.top_k > 0 && (s.top_k as usize) <= width / 2 {
        if let Some(selected) = top_k(values, ids, s.top_k as usize) {
            return choose_ordered(&selected, position, s);
        }
    } else if let Some(id) = race(values, ids, position, s) {
        return Ok(id);
    }
    let mut order: Vec<Candidate> =
        values.iter().zip(ids).map(|(&value, &id)| Candidate { value, id }).collect();
    order.sort_by(|&a, &b| {
        if by_value_then_id(a, b) {
            std::cmp::Ordering::Less
        } else if by_value_then_id(b, a) {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    });
    choose_ordered(&order, position, s)
}

/// `choose` over candidates already in its order (by value, then the lower id at a tie).
pub fn choose_ordered(
    order: &[Candidate],
    position: u64,
    s: Sampling,
) -> Result<u64, SamplingError> {
    let width = order.len();
    if width == 0 {
        return Err(SamplingError::NoAllowedToken);
    }
    if s.temperature <= 0.0 {
        return Ok(order[0].id);
    }
    let k = std::cmp::max(
        1,
        std::cmp::min(
            if s.top_k != 0 { s.top_k as usize } else { width },
            width,
        ),
    );
    let t = f64::max(s.temperature, 1e-6);
    let mut scaled = Vec::with_capacity(k);
    for o in &order[..k] {
        scaled.push(o.value / t);
    }
    let keep = kept(&scaled, s);
    let mut best = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    for j in 0..keep {
        let gumbel = -c_log(-c_log(uniform(s.seed, position, order[j].id)));
        let score = scaled[j] + gumbel;
        if j == 0 || score > best_score {
            best = j;
            best_score = score;
        }
    }
    Ok(order[best].id)
}

/// How many of the sorted, scaled candidates the sampler keeps: top_p's cumulative cut, then min_p's floor.
pub fn kept(scaled: &[f64], s: Sampling) -> usize {
    let mut keep = scaled.len();
    if s.top_p > 0.0 && s.top_p < 1.0 {
        let mut probs = Vec::with_capacity(scaled.len());
        for &x in scaled {
            probs.push(c_exp(x - scaled[0]));
        }
        let total = pairwise_sum(&probs);
        let mut cum = 0.0f64;
        let mut below = 0usize;
        for p in probs.iter_mut() {
            *p /= total;
            cum += *p;
            if cum < s.top_p {
                below += 1;
            }
        }
        keep = std::cmp::min(keep, below + 1);
    }
    if s.min_p > 0.0 {
        let floor = scaled[0] + s.min_log();
        let mut n = 0usize;
        for &x in &scaled[..keep] {
            if x >= floor {
                n += 1;
            }
        }
        keep = n;
    }
    keep
}

#[derive(Clone, Copy)]
struct Lead {
    value: f64,
    id: u64,
    score: f64,
}

/// `choose_ordered`'s winner over the sorted row in one pass when no rank cut applies; null leaves it to the sort.
fn race(values: &[f64], ids: &[u64], position: u64, s: Sampling) -> Option<u64> {
    if !(s.temperature > 0.0)
        || (s.top_k != 0 && (s.top_k as usize) < ids.len())
        || (s.top_p > 0.0 && s.top_p < 1.0)
    {
        return None;
    }
    let t = f64::max(s.temperature, 1e-6);
    let mut floor = f64::NEG_INFINITY;
    if s.min_p > 0.0 {
        let mut top = f64::NEG_INFINITY;
        for &v in values {
            top = f64::max(top, v);
        }
        floor = top / t + s.min_log();
    }
    let base = key_base(s.seed, position);
    let bounds = skip_bounds();
    let mut lead: Option<Lead> = None;
    for (&v, &id) in values.iter().zip(ids) {
        let x = v / t;
        if !x.is_finite() {
            return None;
        }
        if !(x >= floor) {
            continue;
        }
        let u = uniform_of(mix(base ^ id));
        if let Some(b) = lead {
            if beneath(&bounds, b.score - x, u, x, b.score) {
                continue;
            }
            let score = x + -c_log(-c_log(u));
            if score < b.score {
                continue;
            }
            let first = by_value_then_id(
                Candidate { value: v, id },
                Candidate { value: b.value, id: b.id },
            );
            if score == b.score && !first {
                continue;
            }
            lead = Some(Lead { value: v, id, score });
        } else {
            lead = Some(Lead { value: v, id, score: x + -c_log(-c_log(u)) });
        }
    }
    if let Some(b) = lead {
        return Some(b.id);
    }
    greedy(values, ids)
}

/// Score gaps d: a uniform below skipBounds()'s entry has Gumbel noise under d - 0.5, so it cannot close the gap.
pub const SKIP_GAPS: [f64; 7] = [40.0, 32.0, 16.0, 8.0, 4.0, 2.0, 1.0];

pub fn skip_bounds() -> [f64; SKIP_GAPS.len()] {
    let mut bounds = [0.0f64; SKIP_GAPS.len()];
    for (b, &d) in bounds.iter_mut().zip(SKIP_GAPS.iter()) {
        *b = c_exp(-c_exp(-(d - 0.5)));
    }
    bounds
}

/// Whether a candidate `d` under the lead's score provably scores below it, before taking its logs.
fn beneath(bounds: &[f64; SKIP_GAPS.len()], d: f64, u: f64, x: f64, lead: f64) -> bool {
    if !(x.abs() <= 1e6 && lead.abs() <= 1e6) {
        return false;
    }
    for (&g, &b) in SKIP_GAPS.iter().zip(bounds.iter()) {
        if d >= g {
            return u < b;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn penalties_off_by_default_presence_once_and_frequency_a_count() {
        assert!(!Penalties::default().active());
        let p = Penalties { presence: 1.5, frequency: 0.25, repetition: 1.0 };
        assert!(p.active());
        assert_eq!(p.of(1), 1.75);
        assert_eq!(p.of(4), 2.5);
    }

    #[test]
    fn seeds_keep_63_bits_and_uniforms_fall_in_0_1() {
        assert!(seed_for(&[1, 2, 3], 0) < (1u64 << 63));
        let u = uniform(7, 11, 13);
        assert!(u > 0.0 && u <= 1.0);
    }

    #[test]
    fn temperature_0_draws_greedily_an_exact_tie_going_to_the_lower_id() {
        let values = [1.5f64, 3.0, -2.0, 3.0];
        let ids = [10u64, 35, 50, 93];
        for position in 0..64u64 {
            let s = Sampling { seed: 7, temperature: 0.0, top_k: 20, top_p: 0.95, min_p: 0.0 };
            assert_eq!(choose(&values, &ids, position, s), Ok(35));
        }
    }
}
