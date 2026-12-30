//! Host reference of the Mac GPU sampler tf_gpu_sample; it can pick differently where scores tie within a few ulps.
use crate::sampling::{key_bits, Sampling};
use std::cmp::Ordering;

pub const CANDIDATES: usize = 1024;

/// The candidates' near window every GPU sampler reads.
pub const NEAR: f32 = 20.0;

/// A sampled request's rule as every GPU sampler reads it: the seed, 1 / T, top_p, the near window, ln(min_p), top_k.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rule {
    pub seed: u64,
    pub inv_t: f32,
    pub top_p: f32,
    pub near: f32,
    pub min_log: f32,
    pub top_k: u32,
}

impl Rule {
    /// The Metal kernels' cfg row: 1 / T, top_p, the near window, ln(min_p).
    pub fn cfg(&self) -> [f32; 4] {
        [self.inv_t, self.top_p, self.near, self.min_log]
    }

    /// The seed as the Metal kernels take it: low half, then high half.
    pub fn seed_halves(&self) -> [u32; 2] {
        [self.seed as u32, (self.seed >> 32) as u32]
    }
}

/// `s`'s rule (1 / T floors the temperature at 1e-6; `min_log` is ln(min_p), or -inf for none).
pub fn rule(s: Sampling) -> Rule {
    Rule {
        seed: s.seed,
        inv_t: (1.0f64 / s.temperature.max(1e-6)) as f32,
        top_p: s.top_p as f32,
        near: NEAR,
        min_log: s.min_log() as f32,
        top_k: s.top_k,
    }
}

/// The kernel's order-preserving key of a float (larger value, larger key).
pub fn key(v: f32) -> u32 {
    let b = v.to_bits();
    if b & 0x8000_0000 != 0 {
        !b
    } else {
        b | 0x8000_0000
    }
}

/// The kernel's 24-bit uniform in (0, 1): (top 24 key bits + 0.5) / 2^24 in float32.
pub fn uniform24(seed: u64, position: u32, id: u32) -> f32 {
    let x = key_bits(seed, position as u64, id as u64);
    let top = (x >> 40) as u32;
    ((top as f32) + 0.5) * (1.0 / 16777216.0)
}

/// Greedy rows: the first index of the largest value (MLX argmax).
pub fn argmax(values: &[f32]) -> u32 {
    let mut best: usize = 0;
    for (i, &v) in values.iter().enumerate() {
        if v > values[best] {
            best = i;
        }
    }
    best as u32
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cand {
    pub v: f32,
    pub i: u32,
}

/// The kernel's candidate order: value descending, then id ascending.
pub fn better(a: Cand, b: Cand) -> bool {
    let ka = key(a.v);
    let kb = key(b.v);
    ka > kb || (ka == kb && a.i < b.i)
}

/// Sort candidates into the kernel's (value desc, id asc) order.
pub(crate) fn sort_cands(all: &mut [Cand]) {
    all.sort_unstable_by(|a, b| {
        if better(*a, *b) {
            Ordering::Less
        } else if better(*b, *a) {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    });
}

/// One row's draw under the kernel's rule; `ids` maps columns to token ids (a draft head's subset vocabulary).
pub fn sample(logits: &[f32], s: Option<Sampling>, position: u32, ids: Option<&[u32]>) -> u32 {
    let st = match s {
        None => {
            let at = argmax(logits);
            return match ids {
                Some(m) => m[at as usize],
                None => at,
            };
        }
        Some(st) => st,
    };
    let r = rule(st);
    let inv_t = r.inv_t;
    let top_p = r.top_p;
    let min_log = r.min_log;
    let kc = r.top_k;
    let cap: usize = if kc == 0 || kc as usize > CANDIDATES { CANDIDATES } else { kc as usize };
    let mut all: Vec<Cand> = logits
        .iter()
        .enumerate()
        .map(|(i, &l)| Cand { v: l * inv_t, i: i as u32 })
        .collect();
    let mut m = f32::NEG_INFINITY;
    for c in &all {
        m = m.max(c.v);
    }
    let z = thread_sum(&all, m);
    sort_cands(&mut all);
    let n: usize = all.len().min(CANDIDATES).min(cap);
    let mut norm = z;
    if kc != 0 {
        norm = 0.0;
        for c in &all[..n] {
            norm += (c.v - m).exp();
        }
    }
    let mut keep: usize = n;
    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f32;
        for (j, c) in all[..n].iter().enumerate() {
            cum += (c.v - m).exp() / norm;
            if cum >= top_p {
                keep = j + 1;
                break;
            }
        }
    }
    if min_log > f32::NEG_INFINITY {
        let floor = m + min_log;
        let mut j: usize = 0;
        while j < keep && all[j].v >= floor {
            j += 1;
        }
        keep = j;
    }
    let mut best: usize = 0;
    let mut best_score = f32::NEG_INFINITY;
    for (t, c) in all[..keep].iter().enumerate() {
        let id = match ids {
            Some(map) => map[c.i as usize],
            None => c.i,
        };
        let score = c.v - (-uniform24(st.seed, position, id).ln()).ln();
        if t == 0 || score > best_score {
            best = t;
            best_score = score;
        }
    }
    let pick = all[best].i;
    match ids {
        Some(map) => map[pick as usize],
        None => pick,
    }
}

/// The row's normalizer in the kernel's order: 1024 strided thread sums, a 32-lane butterfly, simdgroups in order.
fn thread_sum(all: &[Cand], m: f32) -> f32 {
    let mut lanes = [0.0f32; 1024];
    for (i, c) in all.iter().enumerate() {
        lanes[i % 1024] += (c.v - m).exp();
    }
    lanes_sum(&lanes)
}

/// 1024 threads' partial sums reduced as the kernels reduce them: a 32-lane butterfly, then simdgroups in order.
pub fn lanes_sum(lanes: &[f32; 1024]) -> f32 {
    let mut z = 0.0f32;
    for g in 0..32 {
        let mut simd = [0.0f32; 32];
        simd.copy_from_slice(&lanes[g * 32..g * 32 + 32]);
        let mut offset: usize = 16;
        while offset > 0 {
            let mut next = [0.0f32; 32];
            for l in 0..32 {
                next[l] = simd[l] + simd[l ^ offset];
            }
            simd = next;
            offset /= 2;
        }
        z += simd[0];
    }
    z
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rule_once_its_values_and_the_metal_cfg_row_and_seed_halves_it_packs() {
        let s = Sampling { seed: 1 << 63 | 5, temperature: 0.5, top_k: 7, top_p: 0.9, min_p: 0.05 };
        let r = rule(s);
        assert_eq!(2.0f32, r.inv_t);
        assert_eq!(0.9f32, r.top_p);
        assert_eq!((0.05f64).ln() as f32, r.min_log);
        assert_eq!(7u32, r.top_k);
        assert_eq!([2.0f32, 0.9, 20.0, r.min_log], r.cfg());
        assert_eq!([5u32, 1u32 << 31], r.seed_halves());
        assert_eq!(1e6f32, rule(Sampling { seed: 0, temperature: 0.0, ..Sampling::new(0) }).inv_t);
    }

    #[test]
    fn key_order_and_uniform_range() {
        assert!(key(1.0) > key(0.5));
        assert!(key(-0.5) > key(-1.0));
        assert!(key(0.0) > key(-0.0));
        let u = uniform24(1, 2, 3);
        assert!(u > 0.0 && u < 1.0);
    }
}
