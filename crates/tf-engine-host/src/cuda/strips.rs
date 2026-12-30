//! Trellis int16 [kt, nt, w16] -> int32 words [nt/8, kt, 8, w16/2] (linear.py strips).
//! Mirrors `families/dsv41/weights.zig::strips`.

/// Trellis int16 `[kt, nt, w16]` as int32 words `[nt / 8, kt, 8, w16 / 2]`: each 128-column block's
/// tiles in k order. `tile` is one tile's bytes (`w16 * 2`).
pub fn strips(src: &[u8], out: &mut [u8], kt: usize, nt: usize, tile: usize) {
    assert_eq!(nt % 8, 0);
    let total = kt
        .checked_mul(nt)
        .and_then(|v| v.checked_mul(tile))
        .expect("strips size overflow");
    assert_eq!(src.len(), total);
    assert_eq!(out.len(), total);
    for j in 0..nt / 8 {
        for i in 0..kt {
            let from = (i * nt + j * 8) * tile;
            let to = (j * kt + i) * 8 * tile;
            out[to..to + 8 * tile].copy_from_slice(&src[from..from + 8 * tile]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_each_128_column_blocks_tiles_in_k_order() {
        // kt 2, nt 16 (two blocks of 8 tiles), one byte a tile
        let src: Vec<u8> = (0..32).collect();
        let mut out = vec![0u8; 32];
        strips(&src, &mut out, 2, 16, 1);
        // block 0: k row 0 tiles 0..7, k row 1 tiles 16..23; block 1: tiles 8..15, then 24..31
        let want: [u8; 32] = [
            0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 8, 9, 10, 11, 12, 13, 14, 15,
            24, 25, 26, 27, 28, 29, 30, 31,
        ];
        assert_eq!(out, want);
    }
}
