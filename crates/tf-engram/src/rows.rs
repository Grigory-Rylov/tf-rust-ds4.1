//! Engram packed-shard header, quantization and backend-neutral table view.
//! Mirrors the pure parts of `engram_rows.zig` (the OS I/O reader is a separate milestone).

use crate::{EngramError, Result};

pub const MAGIC: u64 = 0x31344E4531565344; // "DSV41EN1"; file `<dir>/engram-l<layer>-r<rank>of<world>.bin`
pub const HEADER_BYTES: u64 = 4096; // 6 little-endian u64: magic, layer, lo, hi, total rows, row bytes
pub const SECTOR: u64 = 512;
pub const ROW_BYTES: u64 = 264; // 256 e4m3 values and 8 UE8M0 scales (one a 32)
pub const VALUES: usize = 256;
pub const MERGE_GAP: u64 = 4096; // holes up to this merged into one extent
pub const PAGE: u64 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub layer: u64,
    pub lo: u64,
    pub hi: u64,
    pub total: u64,
    pub row_bytes: u64,
}

impl Header {
    /// The header's six words, checked against the file's size.
    pub fn parse(b: &[u8; 48], size: u64) -> Result<Header> {
        let mut w = [0u64; 6];
        for (i, x) in w.iter_mut().enumerate() {
            *x = u64::from_le_bytes(b[8 * i..8 * i + 8].try_into().unwrap());
        }
        if w[0] != MAGIC {
            return Err(EngramError::NotEngramShard);
        }
        let h = Header {
            layer: w[1],
            lo: w[2],
            hi: w[3],
            total: w[4],
            row_bytes: w[5],
        };
        if h.row_bytes != ROW_BYTES || h.hi < h.lo || h.hi > h.total {
            return Err(EngramError::BadEngramShard);
        }
        let payload = (h.hi - h.lo)
            .checked_mul(h.row_bytes)
            .ok_or(EngramError::BadEngramShard)?;
        let expected = HEADER_BYTES
            .checked_add(payload)
            .ok_or(EngramError::BadEngramShard)?;
        if size != expected {
            return Err(EngramError::BadEngramShard);
        }
        Ok(h)
    }
}

/// torch's float8_e4m3fn -> float32 (c10 fp8e4m3fn_to_fp32_value, bit for bit).
pub fn e4m3(b: u8) -> f32 {
    let w: u32 = (b as u32) << 24;
    let sign = w & 0x8000_0000;
    let nonsign = w & 0x7FFF_FFFF;
    let mut shift: u32 = nonsign.leading_zeros();
    if shift > 4 {
        shift -= 4;
    } else {
        shift = 0;
    }
    let inf_nan = (((nonsign.wrapping_add(0x0100_0000) as i32) >> 8) & 0x7F80_0000) as u32;
    let zero = ((nonsign.wrapping_sub(1) as i32) >> 31) as u32;
    let r = sign
        | ((((nonsign << shift) >> 4).wrapping_add((0x78u32.wrapping_sub(shift)) << 23) | inf_nan)
            & !zero);
    f32::from_bits(r)
}

/// float32 -> bfloat16 as torch's CPU vector path: round to nearest even, NaN -> 0xFFFF.
pub fn bf16(x: f32) -> u16 {
    if x.is_nan() {
        return 0xFFFF;
    }
    let u = x.to_bits();
    ((u.wrapping_add(0x7FFF).wrapping_add((u >> 16) & 1)) >> 16) as u16
}

/// UE8M0, including its minimum exponent and reserved NaN, as the #826 reference equations.
pub fn scale(code: u8) -> f32 {
    if code == 255 {
        return f32::NAN;
    }
    if code == 0 {
        return f32::from_bits(0x0040_0000); // 2^-127 (subnormal)
    }
    f32::from_bits((code as u32) << 23)
}

/// The table `[scale << 8 | byte]` -> bf16 bits of `e4m3(byte) * 2^(scale - 127)`
/// (scale 0: 2^-127, 255: NaN).
pub fn fill_table(t: &mut [u16; 65536]) {
    for s in 0..256usize {
        let mul = scale(s as u8);
        for b in 0..256usize {
            t[(s << 8) | b] = bf16(e4m3(b as u8) * mul);
        }
    }
}

/// One backend-neutral separate table view. Resident Metal and packed CUDA shards share this geometry.
#[derive(Clone, Copy, Debug)]
pub struct Table<'a> {
    pub weights: &'a [u8],
    pub scales: &'a [u8],
    pub rows: usize,
    pub weight_stride: usize,
    pub scale_stride: usize,
    pub scale_block: usize,
}

impl<'a> Table<'a> {
    pub const fn new(weights: &'a [u8], scales: &'a [u8], rows: usize) -> Self {
        Self {
            weights,
            scales,
            rows,
            weight_stride: 256,
            scale_stride: 8,
            scale_block: 32,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.rows == 0
            || self.weight_stride < 256
            || self.scale_stride < 8
            || self.scale_block != 32
        {
            return Err(EngramError::InvalidEngramTable);
        }
        let w = (self.rows - 1)
            .checked_mul(self.weight_stride)
            .ok_or(EngramError::InvalidEngramTable)?;
        let s = (self.rows - 1)
            .checked_mul(self.scale_stride)
            .ok_or(EngramError::InvalidEngramTable)?;
        if w > self.weights.len()
            || 256 > self.weights.len() - w
            || s > self.scales.len()
            || 8 > self.scales.len() - s
        {
            return Err(EngramError::InvalidEngramTable);
        }
        Ok(())
    }

    pub fn row(&self, id: usize, out: &mut [u16; 256]) -> Result<()> {
        self.validate()?;
        if id >= self.rows {
            return Err(EngramError::EngramRowOutsideShard);
        }
        for (j, v) in out.iter_mut().enumerate() {
            *v = bf16(
                e4m3(self.weights[id * self.weight_stride + j])
                    * scale(self.scales[id * self.scale_stride + j / 32]),
            );
        }
        Ok(())
    }
}
