//! Engram's host side: table layout, n-gram hashes of a window's tokens, a rank's heads,
//! and the synthetic index rows. Mirrors `engram_host.zig`.

use crate::hash::{
    self, hash_values, Layer, TokenMap, COMPRESSED_VOCAB, HEADS, LAYERS, ORDER, PAD_ID,
};
use crate::{EngramError, Result};

pub const DEAD_ID: i64 = -1;
pub const MAX_LAYERS: usize = 4;
pub const MAX_NGRAM: usize = 8;
pub const MAX_COLS: usize = 64;

/// Where a window's table rows come from (local NVMe shards or a remote service);
/// every source gives the same bytes.
pub trait RowSource {
    /// Starts fetching Engram layer index `li`'s rows `idx` (this rank's heads' global rows).
    fn issue(&self, li: usize, idx: &[i64]) -> Result<()>;

    /// Layer index `li`'s rows `idx` as bf16 bits `[idx.len(), dim]` (waits for in-flight reads).
    fn rows(&self, li: usize, idx: &[i64], dim: usize, out: &mut [u16]) -> Result<()>;

    /// Optional best-effort active-inference NVMe keepalive touch.
    fn keepalive(&self, _now_ns: u64) {}
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Host {
    pub layer_ids: Vec<u32>,
    pub max_ngram: u32,
    pub heads: u32,
    /// token id -> compressed id
    pub token_map: Vec<u32>,
    pub pad_id: i64,
    pub map_bytes: Option<Vec<u8>>,
    pub mult: [[i64; MAX_NGRAM]; MAX_LAYERS],
    pub primes: [[i64; MAX_COLS]; MAX_LAYERS],
    pub offsets: [[i64; MAX_COLS]; MAX_LAYERS],
}

impl Host {
    pub fn cols(&self) -> u32 {
        (self.max_ngram - 1) * self.heads
    }

    /// Prime bucket sizes: for each layer and order the next unused primes above `vocab_size - 1`
    /// (reference order).
    pub fn layout(&mut self, vocab_size: u64) {
        let mut seen = [0i64; MAX_LAYERS * MAX_COLS];
        let mut nseen = 0usize;
        for li in 0..self.layer_ids.len() {
            let mut col = 0usize;
            for _ in 0..self.max_ngram - 1 {
                let mut cur: i64 = vocab_size as i64 - 1;
                for _ in 0..self.heads {
                    cur += 1;
                    while !is_prime(cur as u64) || seen[..nseen].contains(&cur) {
                        cur += 1;
                    }
                    seen[nseen] = cur;
                    nseen += 1;
                    self.primes[li][col] = cur;
                    col += 1;
                }
            }
            let mut acc: i64 = 0;
            for c in 0..col {
                self.offsets[li][c] = acc;
                acc += self.primes[li][c];
            }
        }
    }

    /// Table rows `[t][layers][cols]` of `ids` after `lookback` (oldest first; short: sequence start);
    /// past map: dead.
    pub fn hash(&self, ids: &[u32], lookback: &[u32], out: &mut [i64]) {
        let nb = lookback.len();
        let l = self.layer_ids.len();
        let c = self.cols() as usize;
        assert_eq!(out.len(), ids.len() * l * c);
        for t in 0..ids.len() {
            for li in 0..l {
                let mut blocked = false;
                let mut tokens = [0u32; MAX_NGRAM];
                for shift in 0..self.max_ngram as usize {
                    let j = (t + nb) as i64 - shift as i64;
                    let before = j < 0;
                    let v: i64 = if before {
                        self.pad_id
                    } else if (j as usize) < nb {
                        self.src(lookback[j as usize])
                    } else {
                        self.src(ids[j as usize - nb])
                    };
                    blocked = blocked || before || v == DEAD_ID;
                    tokens[shift] = if blocked { self.pad_id as u32 } else { v as u32 };
                }
                let mut row = [0u32; MAX_COLS];
                let mut mult = [0u64; MAX_NGRAM];
                let mut primes = [0u32; MAX_COLS];
                let mut offsets = [0u32; MAX_COLS];
                for i in 0..self.max_ngram as usize {
                    mult[i] = self.mult[li][i] as u64;
                }
                for i in 0..c {
                    primes[i] = self.primes[li][i] as u32;
                    offsets[i] = self.offsets[li][i] as u32;
                }
                hash_values(
                    &tokens[..self.max_ngram as usize],
                    &mult[..self.max_ngram as usize],
                    &primes[..c],
                    &offsets[..c],
                    self.heads as usize,
                    &mut row[..c],
                );
                let base = (t * l + li) * c;
                for col in 0..c {
                    out[base + col] = row[col] as i64;
                }
            }
        }
    }

    fn src(&self, id: u32) -> i64 {
        if let Some(bytes) = &self.map_bytes {
            if id as usize >= bytes.len() / 4 {
                return DEAD_ID;
            }
            let at = id as usize * 4;
            return u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as i64;
        }
        if id as usize >= self.token_map.len() {
            DEAD_ID
        } else {
            self.token_map[id as usize] as i64
        }
    }

    /// `(first head, heads)` rank `rank` of `world` owns: complete heads, TP-major (head_shard).
    pub fn head_shard(&self, rank: u32, world: u32) -> (u32, u32) {
        let n = self.cols();
        let part = (n + world - 1) / world;
        let h0 = (rank * part).min(n);
        (h0, (h0 + part).min(n) - h0)
    }

    /// This rank's heads' global rows of Engram layer `layer` for a window's `ids` after `lookback`:
    /// idx `[n][heads]`.
    pub fn shard_index(
        &self,
        ids: &[u32],
        lookback: &[u32],
        layer: u32,
        rank: u32,
        world: u32,
    ) -> Result<Vec<i64>> {
        if world == 0 || rank >= world {
            return Err(EngramError::BadEngramHost);
        }
        let li = self
            .layer_ids
            .iter()
            .position(|&l| l == layer)
            .ok_or(EngramError::NotEngram)?;
        let l = self.layer_ids.len();
        let c = self.cols() as usize;
        let (h0, nh) = self.head_shard(rank, world);
        let mut hashes = vec![0i64; ids.len() * l * c];
        self.hash(ids, lookback, &mut hashes);
        let mut idx = vec![0i64; ids.len() * nh as usize];
        for t in 0..ids.len() {
            let src = (t * l + li) * c + h0 as usize;
            idx[t * nh as usize..(t + 1) * nh as usize]
                .copy_from_slice(&hashes[src..src + nh as usize]);
        }
        Ok(idx)
    }

    /// `shard_index` of every Engram layer from one hash pass: layer index `li`'s rows into
    /// `out[li]` (`[ids.len()][heads]`).
    pub fn shard_index_all(
        &self,
        ids: &[u32],
        lookback: &[u32],
        rank: u32,
        world: u32,
        hashes: &mut [i64],
        out: &mut [Vec<i64>],
    ) -> Result<()> {
        if world == 0 || rank >= world {
            return Err(EngramError::BadEngramHost);
        }
        let l = self.layer_ids.len();
        let c = self.cols() as usize;
        let (_h0, nh) = self.head_shard(rank, world);
        if out.len() != l || hashes.len() != ids.len() * l * c {
            return Err(EngramError::BadEngramHost);
        }
        for o in out.iter() {
            if o.len() != ids.len() * nh as usize {
                return Err(EngramError::BadEngramHost);
            }
        }
        self.hash(ids, lookback, hashes);
        let (h0, nh) = self.head_shard(rank, world);
        for (li, o) in out.iter_mut().enumerate() {
            for t in 0..ids.len() {
                let src = (t * l + li) * c + h0 as usize;
                o[t * nh as usize..(t + 1) * nh as usize]
                    .copy_from_slice(&hashes[src..src + nh as usize]);
            }
        }
        Ok(())
    }

    /// Engram layer `layer`'s window rows, this rank's heads, bf16 `[ids.len(), heads x dim]`:
    /// from `source` or index rows.
    #[allow(clippy::too_many_arguments)]
    pub fn window_rows(
        &self,
        source: Option<&dyn RowSource>,
        ids: &[u32],
        lookback: &[u32],
        layer: u32,
        rank: u32,
        world: u32,
        dim: usize,
        out: &mut [u16],
    ) -> Result<()> {
        let idx = self.shard_index(ids, lookback, layer, rank, world)?;
        let Some(s) = source else {
            index_rows(&idx, dim, out);
            return Ok(());
        };
        let li = self
            .layer_ids
            .iter()
            .position(|&l| l == layer)
            .ok_or(EngramError::NotEngram)?;
        s.rows(li, &idx, dim, out)
    }

    /// Starts reading a coming window's rows on one Engram layer; a wrong guess costs a read.
    pub fn prefetch_layer(
        &self,
        source: Option<&dyn RowSource>,
        ids: &[u32],
        lookback: &[u32],
        layer: u32,
        rank: u32,
        world: u32,
    ) {
        let Some(s) = source else { return };
        let Some(li) = self.layer_ids.iter().position(|&l| l == layer) else {
            return;
        };
        let Ok(idx) = self.shard_index(ids, lookback, layer, rank, world) else {
            return;
        };
        let _ = s.issue(li, &idx);
    }

    /// Starts reading a coming window's rows on every Engram layer; errors only logged/ignored.
    pub fn prefetch(
        &self,
        source: Option<&dyn RowSource>,
        ids: &[u32],
        lookback: &[u32],
        rank: u32,
        world: u32,
    ) {
        let Some(s) = source else { return };
        for (li, &layer) in self.layer_ids.iter().enumerate() {
            let Ok(idx) = self.shard_index(ids, lookback, layer, rank, world) else {
                return;
            };
            let _ = s.issue(li, &idx);
        }
    }

    pub fn from_token_map(map: &TokenMap<'_>) -> Host {
        let mut h = Host {
            layer_ids: LAYERS.iter().map(|m| m.layer_id).collect(),
            max_ngram: ORDER as u32,
            heads: HEADS as u32,
            token_map: Vec::new(),
            pad_id: PAD_ID as i64,
            map_bytes: Some(map.bytes.to_vec()),
            mult: [[0; MAX_NGRAM]; MAX_LAYERS],
            primes: [[0; MAX_COLS]; MAX_LAYERS],
            offsets: [[0; MAX_COLS]; MAX_LAYERS],
        };
        for (i, meta) in LAYERS.iter().enumerate() {
            for j in 0..ORDER {
                h.mult[i][j] = meta.multipliers[j] as i64;
            }
            for j in 0..hash::COLUMNS {
                h.primes[i][j] = meta.primes[j] as i64;
                h.offsets[i][j] = meta.offsets[j] as i64;
            }
        }
        h
    }

    /// Loads the released canonical token map; `heads`/`pad_token`/`vocab_size` must match.
    pub fn load(bytes: &[u8], heads: u32, pad_token: u32, vocab_size: u64) -> Result<Host> {
        if heads != HEADS as u32 || pad_token != PAD_ID || vocab_size != 16_000_000 {
            return Err(EngramError::BadEngramHost);
        }
        let map = TokenMap::parse(bytes)?;
        Ok(Self::from_token_map(&map))
    }

    /// Legacy fixture adapter only. Production load requires the pinned canonical map above.
    pub fn load_legacy_fixture(
        bytes: &[u8],
        heads: u32,
        pad_token: u32,
        vocab_size: u64,
    ) -> Result<Host> {
        if bytes.len() < 24 || &bytes[0..8] != b"DSV41EH1" {
            return Err(EngramError::BadEngramHost);
        }
        let l = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let m = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
        let v = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
        if l == 0
            || l as usize > MAX_LAYERS
            || m < 2
            || m as usize > MAX_NGRAM
            || heads == 0
            || heads > MAX_COLS as u32 / (m - 1)
            || pad_token >= v
            || vocab_size < 2
            || vocab_size > 16_000_000
        {
            return Err(EngramError::BadEngramHost);
        }
        let expected = 24
            + 4 * l as usize
            + 8 * l as usize * m as usize
            + 4 * v as usize;
        if bytes.len() != expected {
            return Err(EngramError::BadEngramHost);
        }
        let mut at = 24usize;
        let mut layer_ids = Vec::with_capacity(l as usize);
        for i in 0..l as usize {
            layer_ids.push(u32::from_le_bytes(
                bytes[at + 4 * i..at + 4 * i + 4].try_into().unwrap(),
            ));
        }
        at += 4 * l as usize;
        let mut h = Host {
            layer_ids,
            max_ngram: m,
            heads,
            token_map: Vec::new(),
            pad_id: 0,
            map_bytes: None,
            mult: [[0; MAX_NGRAM]; MAX_LAYERS],
            primes: [[0; MAX_COLS]; MAX_LAYERS],
            offsets: [[0; MAX_COLS]; MAX_LAYERS],
        };
        for li in 0..l as usize {
            for s in 0..m as usize {
                let value = i64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
                if value <= 0 {
                    return Err(EngramError::BadEngramHost);
                }
                h.mult[li][s] = value;
                at += 8;
            }
        }
        if bytes.len() - at < 4 * v as usize {
            return Err(EngramError::BadEngramHost);
        }
        h.map_bytes = Some(bytes[at..].to_vec());
        for id in 0..v as usize {
            let at = at + 4 * id;
            if u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) >= COMPRESSED_VOCAB {
                return Err(EngramError::BadEngramHost);
            }
        }
        h.pad_id = h.src(pad_token);
        h.layout(vocab_size);
        Ok(h)
    }
}

/// The committed ids before `start` (last `keep_n`): the tail, then kept leading rows of
/// `pending`; None: unreachable.
pub fn lookback_at<'a>(
    tail: &[u32],
    pos: u64,
    pending: Option<&[u32]>,
    start: u64,
    keep_n: usize,
    buf: &'a mut [u32],
) -> Option<&'a [u32]> {
    if start < pos {
        return None;
    }
    let k = (start - pos) as usize;
    let extra: &[u32] = match pending {
        Some(p) if k <= p.len() => &p[..k],
        Some(_) => return None,
        None if k == 0 => &[],
        None => return None,
    };
    if tail.len() + extra.len() > buf.len() {
        return None;
    }
    buf[..tail.len()].copy_from_slice(tail);
    buf[tail.len()..tail.len() + extra.len()].copy_from_slice(extra);
    let m = tail.len() + extra.len();
    let n = m.min(keep_n);
    Some(&buf[m - n..m])
}

/// A slot's Engram tail after keeping `ids`: the last `keep_n` of tail + ids, into `tail`;
/// returns its new length.
pub fn tail_after(tail: &mut [u32], len: usize, keep_n: usize, ids: &[u32]) -> usize {
    let mut all = [0u32; 2 * MAX_NGRAM + 64];
    let old = &tail[..len];
    let take = &ids[ids.len().saturating_sub(keep_n)..];
    all[..old.len()].copy_from_slice(old);
    all[old.len()..old.len() + take.len()].copy_from_slice(take);
    let m = old.len() + take.len();
    let k = m.min(keep_n);
    tail[..k].copy_from_slice(&all[m - k..m]);
    k
}

/// Small primes, then Miller-Rabin with bases 2, 7, 61 (exact below 4.7e9).
pub fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    for p in [2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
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
    for a in [2u64, 7, 61] {
        let mut x = pow_mod(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        let mut ok = false;
        let mut i: u32 = 1;
        while i < r {
            x = ((x as u128 * x as u128) % n as u128) as u64;
            if x == n - 1 {
                ok = true;
                break;
            }
            i += 1;
        }
        if !ok {
            return false;
        }
    }
    true
}

fn pow_mod(b0: u64, e0: u64, m: u64) -> u64 {
    let mut b = b0 as u128 % m as u128;
    let mut e = e0;
    let mut r: u128 = 1;
    while e > 0 {
        if e & 1 == 1 {
            r = r * b % m as u128;
        }
        b = b * b % m as u128;
        e >>= 1;
    }
    r as u64
}

/// Synthetic rows: row i, value j = (((i * 2654435761 + j * 40503) % 511) - 255) / 1024,
/// exact in bf16, into `out`.
pub fn index_rows(rows: &[i64], dim: usize, out: &mut [u16]) {
    for (r, &i) in rows.iter().enumerate() {
        for j in 0..dim {
            let v = i
                .wrapping_mul(2654435761)
                .wrapping_add((j as i64).wrapping_mul(40503))
                .rem_euclid(511)
                - 255;
            let f = v as f32 / 1024.0;
            out[r * dim + j] = (f.to_bits() >> 16) as u16;
        }
    }
}

/// Re-export for callers that keep layer metadata alongside the host.
pub fn layers() -> &'static [Layer] {
    &LAYERS
}
