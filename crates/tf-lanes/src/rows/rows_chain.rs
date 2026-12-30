//! Row blocks' and states' names: SHA-256 over the identity, the tokens through them, decoded spans and chunk starts.
//!
//! Port of `ref/rows_chain.zig`.

/// A state's or block's full name.
pub type Name = [u8; 32];

/// A name's first 16 bytes: its file's stem, and the store's key for it (the trailer carries the whole name).
pub type Stem = [u8; 16];

pub fn stem(n: Name) -> Stem {
    let mut out = [0u8; 16];
    out.copy_from_slice(&n[..16]);
    out
}

/// What every name of one store hashes first: its identity, block size, lookahead and whether it plans chunks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Keying {
    pub identity: u64,
    pub block: u32,
    pub lookahead: u32,
    pub planned: bool,
}

impl Keying {
    fn seed(self) -> Name {
        let mut h = Sha256::new();
        h.update(b"tensorfold rows 1");
        words(
            &mut h,
            &[
                self.identity as u32,
                (self.identity >> 32) as u32,
                self.block,
                self.lookahead,
                u32::from(self.planned),
            ],
        );
        h.finalize()
    }
}

fn words(h: &mut Sha256, w: &[u32]) {
    for &x in w {
        h.update(&x.to_le_bytes());
    }
}

fn u32_bytes(v: &[u32]) -> &[u8] {
    // SAFETY: u32 has no padding and the slice is contiguous; the returned slice borrows `v`.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

/// The spans and starts of [lo, hi), each clipped to it, after their counts.
fn edges(
    h: &mut Sha256,
    spans: &[[u32; 2]],
    starts: &[u32],
    lo: u32,
    hi: u32,
    planned: bool,
) {
    let mut n: u32 = 0;
    for s in spans {
        n += u32::from(s[0] < hi && s[1] > lo);
    }
    words(h, &[n]);
    for s in spans {
        if s[0] < hi && s[1] > lo {
            words(h, &[std::cmp::max(s[0], lo), std::cmp::min(s[1], hi)]);
        }
    }
    if !planned {
        return;
    }
    n = 0;
    for &s in starts {
        n += u32::from(s >= lo && s < hi);
    }
    words(h, &[n]);
    for &s in starts {
        if s >= lo && s < hi {
            words(h, &[s]);
        }
    }
}

/// The first chunk start at or past `at` (a planned state's position is one, so a block's last chunk ends by it).
fn next_start(starts: &[u32], at: u32, end: u32) -> u32 {
    let mut best = end;
    for &s in starts {
        if s >= at && s < best {
            best = s;
        }
    }
    best
}

/// Names of blocks [0, n) of group `window` for a state at `at` (`tokens` holds at + lookahead), into `out`.
pub fn blocks(
    k: Keying,
    tokens: &[u32],
    spans: &[[u32; 2]],
    starts: &[u32],
    at: u32,
    window: u32,
    n: u32,
    out: &mut [Name],
) {
    let mut d = k.seed();
    for (i, slot) in out.iter_mut().enumerate().take(n as usize) {
        let i = i as u32;
        let lo = i * k.block;
        let hi = lo + k.block;
        let mut h = Sha256::new();
        h.update(&d);
        h.update(u32_bytes(&tokens[lo as usize..hi as usize]));
        edges(&mut h, spans, starts, lo, hi, k.planned);
        d = h.finalize();
        let mut b = Sha256::new();
        b.update(&d);
        words(&mut b, &[window, k.lookahead]);
        let la = k.lookahead as usize;
        b.update(u32_bytes(
            &tokens[hi as usize..hi as usize + la],
        ));
        if k.planned {
            words(&mut b, &[next_start(starts, hi, at)]);
        }
        *slot = b.finalize();
    }
}

/// A state's name: its position, every token it read, its decoded spans and (planned) its chunk starts below it.
pub fn state(
    k: Keying,
    tokens: &[u32],
    spans: &[[u32; 2]],
    starts: &[u32],
    at: u32,
) -> Name {
    let mut h = Sha256::new();
    h.update(&k.seed());
    words(&mut h, &[at, tokens.len() as u32]);
    h.update(u32_bytes(tokens));
    edges(&mut h, spans, starts, 0, at, k.planned);
    h.finalize()
}

/// A name's stem in hex (a Name or a Stem): its file's name before the extension.
pub fn hex(n: &[u8]) -> [u8; 32] {
    debug_assert!(n.len() >= 16);
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 32];
    for (i, &b) in n[..16].iter().enumerate() {
        out[i * 2] = DIGITS[(b >> 4) as usize];
        out[i * 2 + 1] = DIGITS[(b & 0x0f) as usize];
    }
    out
}

/// `hex` as a string for file paths.
pub fn hex_str(n: &[u8]) -> String {
    String::from_utf8(hex(n).to_vec()).expect("hex digits are ASCII")
}

/// Minimal SHA-256 (FIPS 180-4), matching Zig's `std.crypto.hash.sha2.Sha256`.
struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    len: usize,
    total: u64,
}

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

impl Sha256 {
    fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0; 64],
            len: 0,
            total: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total = self.total.wrapping_add(data.len() as u64);
        if self.len > 0 {
            let need = 64 - self.len;
            if data.len() < need {
                self.buf[self.len..self.len + data.len()].copy_from_slice(data);
                self.len += data.len();
                return;
            }
            self.buf[self.len..64].copy_from_slice(&data[..need]);
            let block = self.buf;
            self.compress(&block);
            self.len = 0;
            data = &data[need..];
        }
        while data.len() >= 64 {
            let block: [u8; 64] = data[..64].try_into().expect("64-byte block");
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total.wrapping_mul(8);
        self.update(&[0x80]);
        while self.len != 56 {
            self.update(&[0]);
        }
        self.update(&bit_len.to_be_bytes());
        let mut out = [0u8; 32];
        for (i, word) in self.h.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(
                block[i * 4..i * 4 + 4]
                    .try_into()
                    .expect("4-byte word"),
            );
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        self.h[0] = self.h[0].wrapping_add(a);
        self.h[1] = self.h[1].wrapping_add(b);
        self.h[2] = self.h[2].wrapping_add(c);
        self.h[3] = self.h[3].wrapping_add(d);
        self.h[4] = self.h[4].wrapping_add(e);
        self.h[5] = self.h[5].wrapping_add(f);
        self.h[6] = self.h[6].wrapping_add(g);
        self.h[7] = self.h[7].wrapping_add(h);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_blocks_name_follows_every_token_through_it_and_its_lookahead_never_a_later_one() {
        let k = Keying {
            identity: 9,
            block: 4,
            lookahead: 1,
            planned: false,
        };
        let t1 = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let mut t2 = t1;
        t2[9] = 99; // past block 1's lookahead (token 8)
        let mut a = [[0u8; 32]; 2];
        let mut b = [[0u8; 32]; 2];
        blocks(k, &t1, &[], &[], 9, 0, 2, &mut a);
        blocks(k, &t2, &[], &[], 9, 0, 2, &mut b);
        assert_eq!(a, b);
        t2[8] = 77; // block 1's lookahead token
        blocks(k, &t2, &[], &[], 9, 0, 2, &mut b);
        assert_eq!(a[0], b[0]);
        assert_ne!(a[1], b[1]);
        t2 = t1;
        t2[0] = 0; // block 0's tokens change every later block
        blocks(k, &t2, &[], &[], 9, 0, 2, &mut b);
        assert_ne!(a[0], b[0]);
        assert_ne!(a[1], b[1]);
    }

    #[test]
    fn decoded_spans_a_planned_chunks_end_the_group_and_the_identity_all_move_a_name() {
        let k = Keying {
            identity: 9,
            block: 4,
            lookahead: 0,
            planned: true,
        };
        let t = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let mut base = [[0u8; 32]; 2];
        let mut x = [[0u8; 32]; 2];
        blocks(k, &t, &[], &[6, 12], 12, 0, 2, &mut base);
        blocks(k, &t, &[[5, 7]], &[6, 12], 12, 0, 2, &mut x); // a decoded span in block 1 only
        assert_eq!(base[0], x[0]);
        assert_ne!(base[1], x[1]);
        blocks(k, &t, &[], &[6, 10, 12], 12, 0, 2, &mut x); // block 1's last chunk ends at 10, not 12
        assert_eq!(base[0], x[0]);
        assert_ne!(base[1], x[1]);
        blocks(k, &t, &[], &[3, 6, 12], 12, 0, 2, &mut x); // a start inside block 0 moves both
        assert_ne!(base[0], x[0]);
        assert_ne!(base[1], x[1]);
        blocks(k, &t, &[], &[6, 12], 12, 7, 2, &mut x);
        assert_ne!(base[0], x[0]);
        blocks(
            Keying {
                identity: 8,
                block: 4,
                lookahead: 0,
                planned: true,
            },
            &t,
            &[],
            &[6, 12],
            12,
            0,
            2,
            &mut x,
        );
        assert_ne!(base[0], x[0]);
    }

    #[test]
    fn an_unplanned_familys_names_ignore_chunk_starts() {
        let k = Keying {
            identity: 9,
            block: 4,
            lookahead: 0,
            planned: false,
        };
        let t = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let mut a = [[0u8; 32]; 2];
        let mut b = [[0u8; 32]; 2];
        blocks(k, &t, &[], &[3], 8, 0, 2, &mut a);
        blocks(k, &t, &[], &[2, 5], 8, 0, 2, &mut b);
        assert_eq!(a, b);
        assert_eq!(
            state(k, &t, &[], &[3], 8),
            state(k, &t, &[], &[2, 5], 8)
        );
    }
}
