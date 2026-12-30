//! Lane backend pure parts: pool placement, grammar masks, draws, round-cost parsing, survivals and wire framing.
//! Mirrors the pure parts of `families/dsv41/lanes.zig`.

use crate::sampling::{argmax, sample_row, Sampling};

pub const WINDOW_ROWS: usize = 6;
pub const IMAGE_PIECE: usize = 32 << 10;
pub const GROWTH_ROWS: usize = 16 * 2048;
pub const PASS_ROWS: usize = 128;
pub const PASS_FROM_DEFAULT: usize = 8192;
pub const CHUNK_ROWS: usize = 4096;

/// The primitives rank 0 sends rank 1 (each frame: kind u8, step u64, its fields little-endian).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    FillBegin = 1,
    FillChunk = 2,
    Verify = 3,
    Pass = 4,
    SnapSave = 5,
    SnapRestore = 6,
    SnapDrop = 7,
    FillImages = 8,
    Done = 9,
    FillSwitch = 10,
}

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum LanesError {
    #[error("BadRoundMs")]
    BadRoundMs,
    #[error("BadNumber")]
    BadNumber,
    #[error("ShortFrame")]
    ShortFrame,
    #[error("RowWidth")]
    RowWidth,
    #[error("NoAllowedToken")]
    NoAllowedToken,
    #[error("EmptyRow")]
    EmptyRow,
}

/// A frame being written.
#[derive(Clone, Debug, Default)]
pub struct Wire {
    pub buf: Vec<u8>,
}

impl Wire {
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    pub fn begin(&mut self, kind: Kind, step: u64) {
        self.buf.clear();
        self.int_u8(kind as u8);
        self.int_u64(step);
    }

    pub fn int_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    pub fn int_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn int_i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn int_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn int_i64(&mut self, v: i64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn int_f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn int_f64(&mut self, v: f64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn ids(&mut self, v: &[i32]) {
        self.int_u32(v.len() as u32);
        for &x in v {
            self.int_i32(x);
        }
    }
}

/// A frame being read.
pub struct Reader<'a> {
    b: &'a [u8],
    pub at: usize,
}

impl<'a> Reader<'a> {
    pub fn new(b: &'a [u8]) -> Self {
        Self { b, at: 0 }
    }

    fn take<const N: usize>(&mut self) -> Result<[u8; N], LanesError> {
        if self.at + N > self.b.len() {
            return Err(LanesError::ShortFrame);
        }
        let mut out = [0u8; N];
        out.copy_from_slice(&self.b[self.at..self.at + N]);
        self.at += N;
        Ok(out)
    }

    pub fn int_u8(&mut self) -> Result<u8, LanesError> {
        Ok(self.take::<1>()?[0])
    }

    pub fn int_u32(&mut self) -> Result<u32, LanesError> {
        Ok(u32::from_le_bytes(self.take()?))
    }

    pub fn int_i32(&mut self) -> Result<i32, LanesError> {
        Ok(i32::from_le_bytes(self.take()?))
    }

    pub fn int_u64(&mut self) -> Result<u64, LanesError> {
        Ok(u64::from_le_bytes(self.take()?))
    }

    pub fn int_i64(&mut self) -> Result<i64, LanesError> {
        Ok(i64::from_le_bytes(self.take()?))
    }

    pub fn int_f32(&mut self) -> Result<f32, LanesError> {
        Ok(f32::from_le_bytes(self.take()?))
    }

    pub fn int_f64(&mut self) -> Result<f64, LanesError> {
        Ok(f64::from_le_bytes(self.take()?))
    }

    /// The frame's bytes after those read.
    pub fn rest(&mut self) -> &'a [u8] {
        let b = &self.b[self.at..];
        self.at = self.b.len();
        b
    }

    /// A list of ids written by `Wire::ids`.
    pub fn ids(&mut self) -> Result<Vec<i32>, LanesError> {
        let n = self.int_u32()? as usize;
        if n > (self.b.len() - self.at) / 4 {
            return Err(LanesError::ShortFrame);
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.int_i32()?);
        }
        Ok(out)
    }
}

fn align_forward(v: usize, align: usize) -> usize {
    v.div_ceil(align) * align
}

/// The first fit of `size` clear of `used` in [0, cap), chunk-aligned.
pub fn place(used: &[[usize; 2]], size: usize, cap: usize) -> Option<usize> {
    let mut base = 0usize;
    while base + size <= cap {
        let mut clash: Option<usize> = None;
        for u in used {
            if base < u[1] && u[0] < base + size {
                clash = Some(clash.map_or(u[1], |c| c.max(u[1])));
            }
        }
        let past = match clash {
            Some(p) => p,
            None => return Some(base),
        };
        base = align_forward(past, CHUNK_ROWS);
    }
    None
}

/// The first fit of `size` clear of `live` and of kept extents plus growth_rows, else of their extents, else rows.
pub fn place_soft(
    live: &[[usize; 2]],
    kept: &[[usize; 3]],
    size: usize,
    cap: usize,
) -> Option<usize> {
    let mut used: Vec<[usize; 2]> = Vec::with_capacity(live.len() + kept.len());
    used.extend_from_slice(live);
    for k in kept {
        used.push([k[0], k[2].max(k[0] + k[1]) + GROWTH_ROWS]);
    }
    if let Some(b) = place(&used, size, cap) {
        return Some(b);
    }
    used.truncate(live.len());
    for k in kept {
        used.push([k[0], k[2].max(k[0] + k[1])]);
    }
    if let Some(b) = place(&used, size, cap) {
        return Some(b);
    }
    used.truncate(live.len());
    for k in kept {
        used.push([k[0], k[0] + k[1]]);
    }
    place(&used, size, cap)
}

/// Whether, with an extent of `size` at `b` taken besides `used`, another extent of `size` still fits.
pub fn room_after(used: &[[usize; 2]], b: usize, size: usize, cap: usize) -> bool {
    let mut all = used.to_vec();
    all.push([b, b + size]);
    place(&all, size, cap).is_some()
}

/// A row's mask width in words: one bit a token.
pub fn mask_words(vocab: usize) -> usize {
    (vocab + 31) / 32
}

/// Whether `token` is allowed by a row's bits.
pub fn mask_allows(bits: &[u32], token: usize) -> bool {
    let word = token / 32;
    word < bits.len() && (bits[word] >> (token % 32)) & 1 == 1
}

/// The token a row's logits draw at absolute position `position`: greedy without sampling, else the served sampler.
pub fn draw(row: &[f32], position: u64, s: Option<&Sampling>) -> Result<u32, LanesError> {
    if row.is_empty() {
        return Err(LanesError::EmptyRow);
    }
    let Some(sm) = s else {
        return Ok(argmax(row) as u32);
    };
    if sm.temperature <= 0.0 {
        return Ok(argmax(row) as u32);
    }
    sample_row(row, position, *sm)
        .map(|t| t as u32)
        .map_err(|_| LanesError::EmptyRow)
}

/// A row's draw among a grammar's allowed tokens: the row with every other token at -inf, written into `buf`.
pub fn draw_masked(
    buf: &mut [f32],
    row: &[f32],
    position: u64,
    s: Option<&Sampling>,
    mask: &[u32],
) -> Result<u32, LanesError> {
    if buf.len() != row.len() {
        return Err(LanesError::RowWidth);
    }
    let mut allowed = false;
    for (id, (x, &v)) in buf.iter_mut().zip(row).enumerate() {
        let on = mask_allows(mask, id);
        *x = if on { v } else { f32::NEG_INFINITY };
        allowed = allowed || on;
    }
    if !allowed {
        return Err(LanesError::NoAllowedToken);
    }
    draw(buf, position, s)
}

/// A round-cost table "30.0,35.2,..." (TF_DS_ROUND_MS's form): ms by rows from 1.
pub fn parse_ms(text: &str) -> Result<Vec<f64>, LanesError> {
    let mut out = Vec::new();
    for x in text.split(',') {
        let v = x
            .trim_matches(' ')
            .parse::<f64>()
            .map_err(|_| LanesError::BadNumber)?;
        out.push(v);
    }
    if out.is_empty() {
        return Err(LanesError::BadRoundMs);
    }
    Ok(out)
}

extern "C" {
    fn exp(x: f64) -> f64;
}

/// Prefix survivals: out[j] = the product of sigmoid(conf[i]) for i <= j, in float64 (libm's exp).
pub fn survivals(conf: &[f32], out: &mut [f64]) {
    assert_eq!(out.len(), conf.len());
    let mut surv = 1.0f64;
    for (o, &cf) in out.iter_mut().zip(conf) {
        surv *= 1.0 / (1.0 + unsafe { exp(-(cf as f64)) });
        *o = surv;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placement_keeps_growth_room_while_it_fits() {
        let c = 4096usize;
        let kept = [[0, 48 * c, 50 * c]];
        assert_eq!(
            place_soft(&[], &kept, 4 * c, 128 * c),
            Some(50 * c + GROWTH_ROWS)
        );
        assert_eq!(
            place_soft(&[], &kept, 4 * c, 50 * c + GROWTH_ROWS),
            Some(50 * c)
        );
        let kept = [[0, 4 * c, 5 * c]];
        assert_eq!(place_soft(&[], &kept, 4 * c, 16 * c), Some(5 * c));
        let live = [[9 * c, 16 * c]];
        assert_eq!(place_soft(&live, &kept, 5 * c, 16 * c), Some(4 * c));
        assert_eq!(place_soft(&live, &kept, 6 * c, 16 * c), None);
    }

    #[test]
    fn room_after_sees_the_next_fit() {
        let c = 4096usize;
        let used = [[0, 4 * c], [4 * c, 8 * c], [8 * c, 12 * c]];
        let b = place(&used, 4 * c, 16 * c).unwrap();
        assert_eq!(b, 12 * c);
        assert!(!room_after(&used, b, 4 * c, 16 * c));
        let b2 = place(&used[..2], 4 * c, 16 * c).unwrap();
        assert!(room_after(&used[..2], b2, 4 * c, 16 * c));
    }

    #[test]
    fn masks_and_draws_follow_the_bits() {
        assert_eq!(mask_words(0), 0);
        assert_eq!(mask_words(1), 1);
        assert_eq!(mask_words(32), 1);
        assert_eq!(mask_words(33), 2);
        let bits = [0b1010u32];
        assert!(mask_allows(&bits, 1));
        assert!(!mask_allows(&bits, 0));
        assert!(!mask_allows(&bits, 32));
        let row = [1.0f32, 9.0, 3.0];
        let mut buf = [0.0f32; 3];
        assert_eq!(draw_masked(&mut buf, &row, 0, None, &[0b010]), Ok(1));
        assert_eq!(buf, [f32::NEG_INFINITY, 9.0, f32::NEG_INFINITY]);
        assert_eq!(
            draw_masked(&mut buf, &row, 0, None, &[0]),
            Err(LanesError::NoAllowedToken)
        );
        let s = Sampling::new(1);
        assert_eq!(draw(&row, 5, Some(&s)), Ok(1));
    }

    #[test]
    fn parse_ms_and_survivals() {
        assert_eq!(parse_ms("30.0, 35.2").unwrap(), vec![30.0, 35.2]);
        assert_eq!(parse_ms("30.0,"), Err(LanesError::BadNumber));
        assert_eq!(parse_ms(""), Err(LanesError::BadNumber));
        let mut out = [0.0f64; 2];
        survivals(&[0.0, 0.0], &mut out);
        assert_eq!(out, [0.5, 0.25]);
    }

    #[test]
    fn wire_round_trips_kind_step_and_ids() {
        let mut w = Wire::new();
        w.begin(Kind::FillChunk, 0x1122334455667788);
        w.ids(&[1, -2, 3]);
        let bytes = w.buf.clone();
        let mut r = Reader::new(&bytes);
        assert_eq!(r.int_u8().unwrap(), Kind::FillChunk as u8);
        assert_eq!(r.int_u64().unwrap(), 0x1122334455667788);
        assert_eq!(r.ids().unwrap(), vec![1, -2, 3]);
        assert_eq!(r.rest(), &[]);
        let mut short = Reader::new(&bytes[..4]);
        assert_eq!(short.int_u64(), Err(LanesError::ShortFrame));

        let mut bad = Wire::new();
        bad.int_u32(u32::MAX);
        let mut r = Reader::new(&bad.buf);
        assert_eq!(r.ids(), Err(LanesError::ShortFrame));

        assert_eq!(draw(&[], 0, None), Err(LanesError::EmptyRow));
        let mut short_buf = [0.0f32; 2];
        assert_eq!(
            draw_masked(&mut short_buf, &[1.0, 2.0, 3.0], 0, None, &[1]),
            Err(LanesError::RowWidth)
        );
    }
}
