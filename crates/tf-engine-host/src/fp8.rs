//! Block-FP8 checkpoints (128 x 128 e4m3 blocks, fp32 scale_inv) repacked for the lane matmul.
//! Mirrors the pure parts of `cuda/fp8.zig`.

use crate::qmmf::{self, Mode, Weight};

pub const BLOCK: usize = 128;
pub const GROUP: usize = qmmf::GROUP;

/// Rows padded to whole 128-row blocks, as the kernel's 64-column tiles read them.
pub fn padded(n: usize) -> usize {
    (n + BLOCK - 1) / BLOCK * BLOCK
}

/// The k of byte `byte` of `lane` in a k32 step (`fragment_index`'s kin).
fn kin(lane: usize, byte: usize) -> usize {
    let p = 16 * (byte / 4) + 4 * (lane % 4) + byte % 4;
    16 * (p / 16) + 2 * ((p % 16) / 4) + p % 2 + 8 * ((p % 4) / 2)
}

/// e4m3 codes [n, k] in the kernel's order [npad/64][k/64][8][32][2][8], rows past n zero.
pub fn pack_codes(out: &mut [u8], codes: &[u8], n: usize, k: usize) {
    let npad = padded(n);
    assert_eq!(out.len(), npad * k);
    assert_eq!(codes.len(), n * k);
    assert_eq!(k % GROUP, 0);
    let mut i = 0usize;
    for t in 0..npad / 64 {
        for g in 0..k / GROUP {
            for a in 0..8 {
                for lane in 0..32 {
                    for h in 0..2 {
                        for b in 0..8 {
                            let row = t * 64 + a * 8 + lane / 4;
                            let col = g * GROUP + h * 32 + kin(lane, b);
                            out[i] = if row < n { codes[row * k + col] } else { 0 };
                            i += 1;
                        }
                    }
                }
            }
        }
    }
}

/// Block scales [ceil(n/128), k/128] as the kernel's tiles [npad/64][k/64][64] of fp32, rows past n one.
pub fn pack_scales(out: &mut [f32], scale_inv: &[f32], n: usize, k: usize) {
    let npad = padded(n);
    let kg = k / GROUP;
    assert_eq!(out.len(), npad * kg);
    assert_eq!(scale_inv.len(), ((n + BLOCK - 1) / BLOCK) * (k / BLOCK));
    for t in 0..npad / 64 {
        for g in 0..kg {
            for c in 0..64 {
                let row = t * 64 + c;
                out[(t * kg + g) * 64 + c] = if row < n {
                    scale_inv[(row / BLOCK) * (k / BLOCK) + g * GROUP / BLOCK]
                } else {
                    1.0
                };
            }
        }
    }
}

/// The lane matmul's view of a packed block-FP8 projection.
pub fn weight(codes: u64, scales: u64, n: usize, k: usize) -> Weight {
    Weight::new(Mode::Fp8g, codes, scales, 1.0, n as u32, k as u32, padded(n) as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_code_repack_is_a_permutation_that_puts_each_byte_where_fragment_index_says() {
        let n = 130usize;
        let k = 128usize;
        let codes: Vec<u8> = (0..n * k).map(|i| (i * 7 + 1) as u8).collect();
        let mut out = vec![0u8; padded(n) * k];
        pack_codes(&mut out, &codes, n, k);
        let idx = ((((0 * 2 + 1) * 8 + 3) * 32 + 9) * 2 + 1) * 8 + 5; // (t 0, g 1, a 3, lane 9, h 1, byte 5): row 26
        assert_eq!(out[idx], codes[26 * k + 64 + 32 + kin(9, 5)]);
        let zeros = out.iter().filter(|b| **b == 0).count();
        assert!(zeros >= (padded(n) - n) * k);
        let mut seen = [false; 32]; // kin covers a k32 step once over a lane quad's 4 x 8 bytes
        for lane in 0..4 {
            for b in 0..8 {
                assert!(!seen[kin(lane, b)]);
                seen[kin(lane, b)] = true;
            }
        }
    }

    #[test]
    fn scale_tiles_each_64_input_group_takes_its_128x128_blocks_scale_and_padded_rows_one() {
        let n = 130usize;
        let k = 256usize;
        let inv = [1.0f32, 2.0, 3.0, 4.0];
        let mut out = vec![0f32; 256 * 4];
        pack_scales(&mut out, &inv, n, k);
        assert_eq!(out[(0 * 4 + 3) * 64 + 5], 2.0); // row 5, group 3 -> block (0, 1)
        assert_eq!(out[(2 * 4 + 0) * 64 + 1], 3.0); // row 129 -> block (1, 0)
        assert_eq!(out[(2 * 4 + 1) * 64 + 2], 1.0); // row 130: padding
    }
}
