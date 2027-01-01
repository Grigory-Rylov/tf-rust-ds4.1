//! Engram's host side: the n-gram row ids of each position (DeepSeek's engram.py rule, as the served
//! Engram.hashes computes it with numpy) and the FP8 row decode. Rows themselves are read by the I/O module.
//! Mirrors `engram.zig`.

use tf_config::Config;

use crate::engram_io::{EngramIoError, Table};

pub const MAX_LAYERS: usize = 2;
pub const MAX_NGRAM: usize = 4;
pub const MAX_HEADS: usize = 8;
pub const MAX_COLS: usize = (MAX_NGRAM - 1) * MAX_HEADS;
pub const MAX_DECODE_THREADS: usize = 16;


fn mul_mod(a: u64, b: u64, m: u64) -> u64 {
    ((a as u128 * b as u128) % m as u128) as u64
}

fn pow_mod(base: u64, e: u64, m: u64) -> u64 {
    let mut r: u64 = 1;
    let mut b = base % m;
    let mut k = e;
    while k > 0 {
        if k & 1 == 1 {
            r = mul_mod(r, b, m);
        }
        b = mul_mod(b, b, m);
        k >>= 1;
    }
    r
}

/// Miller-Rabin with the bases `ops._is_prime` uses (deterministic far past the bucket sizes).
pub fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    const BASES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    for &p in &BASES {
        if n % p == 0 {
            return n == p;
        }
    }
    let mut d = n - 1;
    let mut r: u32 = 0;
    while d % 2 == 0 {
        d /= 2;
        r += 1;
    }
    'outer: for &a in &BASES {
        let mut x = pow_mod(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        for _ in 0..r.saturating_sub(1) {
            x = mul_mod(x, x, n);
            if x == n - 1 {
                continue 'outer;
            }
        }
        return false;
    }
    true
}

/// Clamped `(layers, ngram, heads)` that fit the fixed-size tables.
fn bounds(c: &Config) -> (usize, usize, usize) {
    let layers = c.engram_layers.len().min(MAX_LAYERS);
    let ngram = (c.engram_max_ngram as usize).min(MAX_NGRAM);
    let heads = (c.engram_heads as usize).min(MAX_HEADS);
    let heads = if ngram > 1 {
        heads.min(MAX_COLS / (ngram - 1))
    } else {
        0
    };
    (layers, ngram, heads)
}

/// The bucket primes `[layer][(ngram - 1) * heads]` (`ops.engram_primes`): for every layer and order,
/// `heads` primes drawn upward from `engram_vocab`, none reused across the whole table.
pub fn primes(c: &Config, out: &mut [[i64; MAX_COLS]; MAX_LAYERS]) {
    let (layers, ngram, heads) = bounds(c);
    let mut used = [0u64; MAX_LAYERS * MAX_COLS];
    let mut n_used = 0usize;
    for l in 0..layers {
        for o in 0..ngram.saturating_sub(1) {
            let mut cur: u64 = c.engram_vocab.saturating_sub(1);
            for h in 0..heads {
                cur += 1;
                while !is_prime(cur) || used[..n_used].contains(&cur) {
                    cur += 1;
                }
                used[n_used] = cur;
                n_used += 1;
                out[l][o * heads + h] = cur as i64;
            }
        }
    }
}

/// Row ids of positions `[start, start + n)` of a sequence, as the served engine reads Engram tables.
pub struct Hasher {
    layers: usize,
    ngram: usize,
    heads: usize,
    pub primes: [[i64; MAX_COLS]; MAX_LAYERS],
    pub offsets: [[i64; MAX_COLS]; MAX_LAYERS],
    pub mult: [[i64; MAX_NGRAM]; MAX_LAYERS],
    /// Token id -> compressed id (the tokenizer-normalized classes engram.py builds).
    pub map: Vec<i32>,
    pub pad: i64,
}

impl Hasher {
    /// The Engram layers the hasher covers (clamped to [`MAX_LAYERS`]).
    pub fn layers(&self) -> usize {
        self.layers
    }

    /// `mult`: engram_multipliers (numpy's seeded generator: given, not recomputed); `map`: the compressed token map.
    pub fn init(c: &Config, map: &[i32], mult: [[i64; MAX_NGRAM]; MAX_LAYERS]) -> Hasher {
        let (layers, ngram, heads) = bounds(c);
        let pad = map
            .get(c.engram_pad as usize)
            .copied()
            .unwrap_or(0) as i64;
        let mut h = Hasher {
            layers,
            ngram,
            heads,
            primes: [[0; MAX_COLS]; MAX_LAYERS],
            offsets: [[0; MAX_COLS]; MAX_LAYERS],
            mult,
            map: map.to_vec(),
            pad,
        };
        primes(c, &mut h.primes);
        for l in 0..h.layers {
            let mut acc: i64 = 0;
            for k in 0..h.cols() {
                h.offsets[l][k] = acc;
                acc += h.primes[l][k];
            }
        }
        h
    }

    pub fn cols(&self) -> usize {
        if self.ngram <= 1 {
            0
        } else {
            (self.ngram - 1) * self.heads
        }
    }

    fn comp(&self, id: i32) -> i64 {
        if id < 0 {
            -1
        } else {
            self.map[id as usize] as i64
        }
    }

    /// `ids`: the whole sequence so far (negative at image positions, which no n-gram reaches across);
    /// `out`: `[n][layers][cols]` row ids, each offset into its layer's table.
    pub fn hashes(&self, ids: &[i32], start: usize, n: usize, out: &mut [i64]) {
        let nc = self.cols();
        for r in 0..n {
            let pos = start + r;
            let mut toks = [0i64; MAX_NGRAM];
            let mut blocked = false;
            for shift in 0..self.ngram {
                // numpy: src = comp[clip(pos - shift - lo, 0)], blocked |= pos < shift or src < 0 (cumulative)
                let src: i64 = if pos >= shift {
                    self.comp(ids[pos - shift])
                } else {
                    self.comp(ids[0])
                };
                blocked = blocked || pos < shift || src < 0;
                toks[shift] = if blocked { self.pad } else { src };
            }
            for l in 0..self.layers {
                let mut rolling: i64 = toks[0].wrapping_mul(self.mult[l][0]);
                for i in 1..self.ngram {
                    rolling ^= toks[i].wrapping_mul(self.mult[l][i]);
                    for k in 0..self.heads {
                        let c = (i - 1) * self.heads + k;
                        out[(r * self.layers + l) * nc + c] =
                            rolling.rem_euclid(self.primes[l][c]) + self.offsets[l][c];
                    }
                }
            }
        }
    }
}

/// 2^e as fp32 (subnormal below 2^-126, infinity from 2^128).
pub fn pow2(e: i32) -> f32 {
    if e >= 128 {
        return f32::INFINITY;
    }
    if e >= -126 {
        return f32::from_bits(((e + 127) as u32) << 23);
    }
    if e >= -149 {
        return f32::from_bits(1u32 << (e + 149) as u32);
    }
    0.0
}

/// An FP8 E4M3 (fn: no infinities, 0x7f / 0xff are NaN) byte as fp32.
pub fn e4m3(b: u8) -> f32 {
    let sign: f32 = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp: u32 = ((b >> 3) & 0xf) as u32;
    let man: u32 = (b & 7) as u32;
    if exp == 15 && man == 7 {
        return f32::NAN;
    }
    let mag: f32 = if exp == 0 {
        man as f32 * (1.0 / 512.0)
    } else {
        (1.0 + man as f32 / 8.0) * pow2(exp as i32 - 7)
    };
    sign * mag
}

/// fp32 -> bf16, round to nearest even; NaN becomes c10's canonical `0x7fc0`.
pub fn bf16(x: f32) -> u16 {
    let u: u32 = x.to_bits();
    if x.is_nan() {
        return 0x7fc0;
    }
    let round = 0x7fff + ((u >> 16) & 1);
    (u.wrapping_add(round) >> 16) as u16
}

const fn e4m3_const(b: u8) -> f32 {
    let sign: f32 = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp: u32 = ((b >> 3) & 0xf) as u32;
    let man: u32 = (b & 7) as u32;
    if exp == 15 && man == 7 {
        return f32::NAN;
    }
    let mag: f32 = if exp == 0 {
        man as f32 * (1.0 / 512.0)
    } else {
        let e = exp as i32 - 7;
        let p = if e >= 128 {
            f32::INFINITY
        } else if e >= -126 {
            f32::from_bits(((e + 127) as u32) << 23)
        } else if e >= -149 {
            f32::from_bits(1u32 << (e + 149) as u32)
        } else {
            0.0
        };
        (1.0 + man as f32 / 8.0) * p
    };
    sign * mag
}

const fn build_e4m3_table() -> [f32; 256] {
    let mut t = [0.0f32; 256];
    let mut b = 0usize;
    while b < 256 {
        t[b] = e4m3_const(b as u8);
        b += 1;
    }
    t
}

/// e4m3 of every byte.
pub const E4M3_TABLE: [f32; 256] = build_e4m3_table();

/// The e4m3 lookup table as a slice.
pub fn e4m3_table() -> &'static [f32; 256] {
    &E4M3_TABLE
}

/// One row's FP8 E4M3 values times their E8M0 scale (one a 32) rounded to bf16, as `Engram._decode`
/// does on the GPU: the value exactly in fp32, times 2^(scale - 127), then round to nearest even.
pub fn decode_row(w: &[u8], s: &[u8], out: &mut [u16]) {
    let mut i: usize = 0;
    while i < w.len() {
        let p = pow2(s[i / 32] as i32 - 127);
        let end = w.len().min(i + 32);
        for j in i..end {
            out[j] = bf16(E4M3_TABLE[w[j] as usize] * p);
        }
        i += 32;
    }
}

/// `ids` sorted ascending and deduplicated, each checked against the rows table `t` holds; the unique ids are
/// written to `out` (which must hold `ids.len()` ids) and their count returned. Mirrors `engram_rows_linux.zig`'s
/// `unique`: a repeated n-gram is read and decoded once.
pub fn dedup_ids(t: &Table, ids: &[i64], out: &mut [i64]) -> Result<usize, EngramIoError> {
    let n = ids.len();
    if out.len() < n {
        return Err(EngramIoError::BadSize);
    }
    for (i, &id) in ids.iter().enumerate() {
        if !t.row_valid(id) {
            return Err(EngramIoError::RowOutOfRange);
        }
        out[i] = id;
    }
    out[..n].sort_unstable();
    let mut u = 0usize;
    for i in 0..n {
        if u == 0 || out[i] != out[u - 1] {
            out[u] = out[i];
            u += 1;
        }
    }
    Ok(u)
}

/// Expands the decoded unique rows `uniq_rows` (one per id in `uniq_ids`, sorted ascending as [`dedup_ids`] leaves
/// them) to the `ids.len()` rows in `ids` order into `out` (`[ids.len(), row_w]`): a repeated id copies its unique
/// row, so the result equals decoding every position's row separately.
pub fn expand_rows(
    ids: &[i64],
    uniq_ids: &[i64],
    uniq_rows: &[u16],
    out: &mut [u16],
    row_w: usize,
) -> Result<(), EngramIoError> {
    let m = ids.len();
    if uniq_ids.len() * row_w > uniq_rows.len() || m * row_w > out.len() {
        return Err(EngramIoError::BadSize);
    }
    for (f, &id) in ids.iter().enumerate() {
        let u = uniq_ids
            .binary_search(&id)
            .map_err(|_| EngramIoError::BadSize)?;
        out[f * row_w..(f + 1) * row_w].copy_from_slice(&uniq_rows[u * row_w..(u + 1) * row_w]);
    }
    Ok(())
}

/// `decode_row` over `m` rows (row_w values and row_s scales each, rows back to back), on `threads`
/// threads when the rows are many (a prompt chunk's: 2,048 rows x 12 columns), else on this one.
pub fn decode_rows(
    w: &[u8],
    s: &[u8],
    out: &mut [u16],
    m: usize,
    row_w: usize,
    row_s: usize,
    threads: usize,
) {
    fn part(w: &[u8], s: &[u8], out: &mut [u16], lo: usize, hi: usize, rw: usize, rs: usize) {
        for i in lo..hi {
            decode_row(
                &w[i * rw..(i + 1) * rw],
                &s[i * rs..(i + 1) * rs],
                &mut out[i * rw..(i + 1) * rw],
            );
        }
    }
    let n = if m.saturating_mul(row_w) < 1 << 20 {
        1
    } else {
        threads.min(MAX_DECODE_THREADS)
    };
    if n <= 1 || m == 0 {
        part(w, s, out, 0, m, row_w, row_s);
        return;
    }
    let per = (m + n - 1) / n;
    let wp = w.as_ptr() as usize;
    let sp = s.as_ptr() as usize;
    let op = out.as_mut_ptr() as usize;
    // SAFETY: every call writes a disjoint row range [lo, hi) of `out` and only reads `w`/`s`,
    // all of which outlive the scope; ranges are disjoint by construction.
    let run = move |lo: usize, hi: usize| {
        if lo >= hi {
            return;
        }
        let pw = unsafe { std::slice::from_raw_parts(wp as *const u8, m * row_w) };
        let ps = unsafe { std::slice::from_raw_parts(sp as *const u8, m * row_s) };
        let po = unsafe {
            std::slice::from_raw_parts_mut((op as *mut u16).add(lo * row_w), (hi - lo) * row_w)
        };
        for i in lo..hi {
            let j = i - lo;
            decode_row(
                &pw[i * row_w..(i + 1) * row_w],
                &ps[i * row_s..(i + 1) * row_s],
                &mut po[j * row_w..(j + 1) * row_w],
            );
        }
    };
    std::thread::scope(|sc| {
        let mut handles = Vec::new();
        let mut inline: Vec<(usize, usize)> = Vec::new();
        for k in 1..n {
            let lo = m.min(k * per);
            let hi = m.min(lo + per);
            if lo >= hi {
                continue;
            }
            match std::thread::Builder::new().spawn_scoped(sc, move || run(lo, hi)) {
                Ok(h) => handles.push(h),
                Err(_) => inline.push((lo, hi)),
            }
        }
        run(0, m.min(per));
        for (lo, hi) in inline {
            run(lo, hi);
        }
        for h in handles {
            let _ = h.join();
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy_config() -> Config {
        let mut c = Config::default();
        c.engram_layers = vec![0, 1];
        c.engram_max_ngram = 4;
        c.engram_heads = 1;
        c.engram_vocab = 10;
        c.engram_pad = 0;
        c
    }

    #[test]
    fn the_table_decode_is_the_per_value_decode_for_every_byte_and_scale() {
        let scales = [0u8, 1, 100, 127, 130, 200, 254, 255];
        let mut w = [0u8; 64];
        let mut out = [0u16; 64];
        for q in 0..4usize {
            for (i, b) in w.iter_mut().enumerate() {
                *b = ((q * 64 + i) & 0xff) as u8;
            }
            for &sc in &scales {
                let s = [sc, sc.wrapping_add(3)];
                decode_row(&w, &s, &mut out);
                for (i, &b) in w.iter().enumerate() {
                    let e = s[i / 32] as i32 - 127;
                    assert_eq!(out[i], bf16(e4m3(b) * pow2(e)), "byte {b:#x} scale {sc}");
                }
            }
        }
        let mut big_w = [0u8; 40 * 512];
        let mut big_s = [0u8; 40 * 16];
        for (i, x) in big_w.iter_mut().enumerate() {
            *x = ((i * 37) & 0xff) as u8;
        }
        for (i, x) in big_s.iter_mut().enumerate() {
            *x = (100 + (i % 50)) as u8;
        }
        let mut a = [0u16; 40 * 512];
        let mut b2 = [0u16; 40 * 512];
        for r in 0..40 {
            decode_row(
                &big_w[r * 512..(r + 1) * 512],
                &big_s[r * 16..(r + 1) * 16],
                &mut a[r * 512..(r + 1) * 512],
            );
        }
        decode_rows(&big_w, &big_s, &mut b2, 40, 512, 16, 4);
        assert_eq!(a, b2);
    }

    #[test]
    fn decode_rows_splits_across_threads_above_the_threshold() {
        let (m, row_w, row_s) = (2100usize, 512usize, 16usize);
        assert!(m * row_w >= 1 << 20);
        let mut w = vec![0u8; m * row_w];
        let mut s = vec![0u8; m * row_s];
        for (i, x) in w.iter_mut().enumerate() {
            *x = ((i * 29 + 7) & 0xff) as u8;
        }
        for (i, x) in s.iter_mut().enumerate() {
            *x = (90 + (i % 70)) as u8;
        }
        let mut one = vec![0u16; m * row_w];
        let mut many = vec![0u16; m * row_w];
        decode_rows(&w, &s, &mut one, m, row_w, row_s, 1);
        decode_rows(&w, &s, &mut many, m, row_w, row_s, 4);
        assert_eq!(one, many);
    }

    fn toy_table(lo: u64, hi: u64, rows: u64, packed: bool) -> Table {
        Table {
            fd_w: -1,
            base_w: 0,
            row_w: TEST_ROW_W,
            fd_s: -1,
            base_s: 0,
            row_s: TEST_ROW_S,
            rows,
            fd_wd: -1,
            fd_sd: -1,
            packed,
            lo,
            hi,
        }
    }

    const TEST_ROW_W: usize = 64;
    const TEST_ROW_S: usize = 2;

    /// A synthetic FP8 row and its scales for global id `id`.
    fn synthetic_record(id: u64) -> ([u8; TEST_ROW_W], [u8; TEST_ROW_S]) {
        let mut w = [0u8; TEST_ROW_W];
        for (j, x) in w.iter_mut().enumerate() {
            *x = ((id * 37 + j as u64 * 13) & 0xff) as u8;
        }
        let mut s = [0u8; TEST_ROW_S];
        for (k, x) in s.iter_mut().enumerate() {
            *x = (100 + (id as usize + k * 7) % 50) as u8;
        }
        (w, s)
    }

    fn synthetic_row_bf16(id: u64) -> Vec<u16> {
        let (w, s) = synthetic_record(id);
        let mut out = vec![0u16; TEST_ROW_W];
        decode_row(&w, &s, &mut out);
        out
    }

    #[test]
    fn dedup_ids_sorts_and_dedups_and_checks_the_shard_range() {
        let t = toy_table(1000, 1512, 2000, true);
        let ids = [1200i64, 1000, 1200, 1511, 1000, 1001, 1511, 1200];
        let mut out = [0i64; 8];
        let u = dedup_ids(&t, &ids, &mut out).unwrap();
        assert_eq!(u, 4);
        assert_eq!(&out[..u], &[1000, 1001, 1200, 1511]);
        // an unpacked table's rows are [0, rows)
        let t2 = toy_table(0, 100, 100, false);
        let mut out2 = [0i64; 3];
        assert_eq!(dedup_ids(&t2, &[99, 0, 99], &mut out2).unwrap(), 2);
        assert_eq!(&out2[..2], &[0, 99]);
        // outside the shard (the Zig reader's EngramRowOutsideShard): below lo, at hi, negative, past hi
        for bad in [-1i64, 999, 1512, 1513] {
            assert_eq!(
                dedup_ids(&t, &[1000, bad], &mut out),
                Err(EngramIoError::RowOutOfRange),
                "id {bad}"
            );
        }
        assert_eq!(
            dedup_ids(&t2, &[100], &mut out2),
            Err(EngramIoError::RowOutOfRange)
        );
        // a chunk of repeated n-grams: 8192 positions from 128 ids -> 128 unique
        let ids: Vec<i64> = (0..8192).map(|f| 1000 + (f % 128) as i64).collect();
        let mut big = vec![0i64; ids.len()];
        let u = dedup_ids(&t, &ids, &mut big).unwrap();
        assert_eq!(u, 128);
        assert!(big[..u].iter().copied().eq(1000..1128));
        // empty input is a no-op
        assert_eq!(dedup_ids(&t, &[], &mut []).unwrap(), 0);
        // too small an output is refused
        assert_eq!(
            dedup_ids(&t, &[1000, 1001], &mut out[..1]),
            Err(EngramIoError::BadSize)
        );
    }

    #[test]
    fn dedup_and_expand_match_decoding_every_position_and_duplicates_share_a_row() {
        let t = toy_table(1000, 1512, 2000, true);
        let row_w = TEST_ROW_W;
        // structured repeats: 8192 positions from ~300 ids, and a chunk with no duplicate
        let dup_ids: Vec<i64> = (0..8192)
            .map(|f| 1000 + ((f * 7 + f / 5) % 300) as i64)
            .collect();
        let no_dup_ids: Vec<i64> = vec![1005, 1000, 1511, 1200, 1499, 1001];
        for (ids, has_dups) in [(&dup_ids, true), (&no_dup_ids, false)] {
            let m = ids.len();
            // the non-dedup path: every position's row decoded on its own
            let mut want = vec![0u16; m * row_w];
            for (f, &id) in ids.iter().enumerate() {
                let (w, s) = synthetic_record(id as u64);
                decode_row(&w, &s, &mut want[f * row_w..(f + 1) * row_w]);
            }
            let mut uniq_ids = vec![0i64; m];
            let u = dedup_ids(&t, ids, &mut uniq_ids).unwrap();
            if has_dups {
                assert!(u < m, "{u} unique of {m}");
            } else {
                assert_eq!(u, m);
            }
            let mut uniq_rows = vec![0u16; u * row_w];
            for (k, &id) in uniq_ids[..u].iter().enumerate() {
                let (w, s) = synthetic_record(id as u64);
                decode_row(&w, &s, &mut uniq_rows[k * row_w..(k + 1) * row_w]);
            }
            let mut got = vec![0u16; m * row_w];
            expand_rows(ids, &uniq_ids[..u], &uniq_rows, &mut got, row_w).unwrap();
            assert_eq!(got, want);
            if !has_dups {
                // no duplicates: the expansion restores each position's own row (identity)
                for (f, &id) in ids.iter().enumerate() {
                    assert_eq!(
                        &got[f * row_w..(f + 1) * row_w],
                        synthetic_row_bf16(id as u64).as_slice()
                    );
                }
            }
        }
        // duplicates map to the same decoded row, in flat order
        let ids = [1200i64, 1000, 1200, 1200, 1001];
        let mut uniq_ids = [0i64; 5];
        let u = dedup_ids(&t, &ids, &mut uniq_ids).unwrap();
        assert_eq!(u, 3);
        let mut uniq_rows = vec![0u16; u * row_w];
        for (k, &id) in uniq_ids[..u].iter().enumerate() {
            let (w, s) = synthetic_record(id as u64);
            decode_row(&w, &s, &mut uniq_rows[k * row_w..(k + 1) * row_w]);
        }
        let mut got = vec![0u16; ids.len() * row_w];
        expand_rows(&ids, &uniq_ids[..u], &uniq_rows, &mut got, row_w).unwrap();
        assert_eq!(got[0..row_w], got[2 * row_w..3 * row_w]);
        assert_eq!(got[2 * row_w..3 * row_w], got[3 * row_w..4 * row_w]);
        assert_ne!(got[0..row_w], got[row_w..2 * row_w]);
        for (f, &id) in ids.iter().enumerate() {
            assert_eq!(
                &got[f * row_w..(f + 1) * row_w],
                synthetic_row_bf16(id as u64).as_slice()
            );
        }
        // a short output is refused
        let mut short = vec![0u16; row_w];
        assert_eq!(
            expand_rows(&ids, &uniq_ids[..u], &uniq_rows, &mut short, row_w),
            Err(EngramIoError::BadSize)
        );
        // empty is a no-op
        expand_rows(&[], &[], &[], &mut [], row_w).unwrap();
    }

    #[test]
    fn primes_are_drawn_upward_from_the_vocabulary_size_and_never_repeat() {
        assert!(is_prime(2) && is_prime(16000057) && !is_prime(16000000) && !is_prime(1));
        let c = Config::default();
        let mut p = [[0i64; MAX_COLS]; MAX_LAYERS];
        primes(&c, &mut p);
        assert!(p[0][0] >= 16000000 && is_prime(p[0][0] as u64));
        assert!(p[0][1] > p[0][0] && p[0][8] > p[0][7]);
        assert!(p[1][0] > p[0][7]);
    }

    #[test]
    fn a_hash_row_by_hand_bigram_to_4_gram_over_a_two_layer_toy_table() {
        let c = toy_config();
        let map = [7i32, 1, 2, 3, 4, 5];
        let h = Hasher::init(
            &c,
            &map,
            [[3, 5, 7, 9], [11, 13, 15, 17]],
        );
        // primes from 10 up, unique across the table: 11, 13, 17 (layer 0), 19, 23, 29 (layer 1)
        assert_eq!(h.primes[0][0], 11);
        assert_eq!(h.primes[1][2], 29);
        let mut out = [0i64; 2 * 2 * 3];
        h.hashes(&[1, 2, 3], 1, 2, &mut out);
        // position 1: toks [2, 1, pad 7, pad 7] (shift 2 runs past the start), layer 0: 2*3 ^ 1*5 = 3 -> % 11 = 3
        assert_eq!(out[0], 3);
        // layer 0, 3-gram: 3 ^ 7*7 = 50 -> % 13 = 11, + offset 11
        assert_eq!(out[1], 11 + 11);
        // position 2 with an image id in front: [3, -1 -> pad...] then every later shift is padded
        let mut dead = [0i64; 2 * 3];
        h.hashes(&[1, -1, 3], 2, 1, &mut dead);
        assert_eq!(dead[0], (3i64 * 3 ^ 7 * 5).rem_euclid(11));
    }

    #[test]
    fn fp8_rows_decode_as_the_gpu_does_exact_values_power_of_two_scales_bf16_rounding() {
        assert_eq!(e4m3(0x7e), 448.0);
        assert_eq!(e4m3(0x81), -1.0 / 512.0);
        assert!(e4m3(0x7f).is_nan());
        let mut out = [0u16; 32];
        let w = [0x38u8; 32]; // 1.0
        decode_row(&w, &[127 + 3], &mut out);
        assert_eq!(out[0], 0x4100); // 8.0
        assert_eq!(bf16(1.0), 0x3f80);
        assert_eq!(bf16(f32::from_bits(0x3f808000)), 0x3f80); // a tie rounds to even
        assert_eq!(bf16(f32::from_bits(0x3f818000)), 0x3f82);
        // the table matches the per-value function for every byte
        for b in 0..=255u8 {
            let got = E4M3_TABLE[b as usize];
            let want = e4m3(b);
            assert_eq!(got.is_nan(), want.is_nan(), "byte {b:#x}");
            if !want.is_nan() {
                assert_eq!(got.to_bits(), want.to_bits(), "byte {b:#x}");
            }
        }
    }

    #[test]
    fn oversized_config_is_clamped_to_the_fixed_tables() {
        let mut c = toy_config();
        c.engram_layers = vec![0, 1, 2];
        c.engram_max_ngram = 5;
        c.engram_heads = 8;
        c.engram_vocab = 10;
        c.engram_pad = 0;
        let map = [7i32, 1, 2, 3, 4, 5];
        let h = Hasher::init(&c, &map, [[3, 5, 7, 9], [11, 13, 15, 17]]);
        assert_eq!(h.layers, MAX_LAYERS);
        assert_eq!(h.ngram, MAX_NGRAM);
        assert_eq!(h.heads, MAX_HEADS);
        assert_eq!(h.cols(), MAX_COLS);
        let n = 2;
        let mut out = vec![0i64; n * h.layers * h.cols()];
        h.hashes(&[1, 2, 3], 0, n, &mut out);
        // every row id lands in its bucket's [offset, offset + prime) range
        for r in 0..n {
            for l in 0..h.layers {
                for k in 0..h.cols() {
                    let v = out[(r * h.layers + l) * h.cols() + k];
                    assert!(v >= h.offsets[l][k]);
                    assert!(v < h.offsets[l][k] + h.primes[l][k]);
                }
            }
        }
        // the clamped buckets all hold distinct primes
        let mut seen = std::collections::HashSet::new();
        for l in 0..h.layers {
            for k in 0..h.cols() {
                assert!(is_prime(h.primes[l][k] as u64));
                assert!(seen.insert(h.primes[l][k]));
            }
        }
    }
}
