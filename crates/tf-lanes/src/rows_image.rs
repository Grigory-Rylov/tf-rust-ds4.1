//! A kept state's byte image as its family lays it out: rows by position, which blocks share, and its own parts.
//!
//! Port of `ref/rows_image.zig`.

use crate::rows_store::RowsError;

/// One part of a state's image at its position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Part {
    /// Its bytes in the image.
    pub bytes: u64,
    /// A row's bytes; 0: the state's own (recurrent and conv states, a family's words).
    pub row: u32,
    /// Tokens a row covers (pooled rows: the last, partial one stays the state's own).
    pub per: u32,
    /// Rows of the last `window` positions, position p at row p % window; 0: rows from position 0.
    pub window: u32,
}

impl Default for Part {
    fn default() -> Self {
        Self {
            bytes: 0,
            row: 0,
            per: 1,
            window: 0,
        }
    }
}

/// `len` bytes at `off` of an image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Range {
    pub off: u64,
    pub len: u64,
}

/// Where a group's whole blocks of `block` tokens lie for a state at `at`: blocks [first, end).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub first: u32,
    pub end: u32,
}

/// The whole blocks a state at `at` holds of the rows kept for `window` positions (0: from position 0).
pub fn whole_blocks(at: u32, block: u32, window: u32) -> Span {
    let lo = if window == 0 { 0 } else { at.saturating_sub(window) };
    let first = (lo + block - 1) / block;
    let end = at / block;
    if first < end {
        Span { first, end }
    } else {
        Span { first: 0, end: 0 }
    }
}

/// The distinct windows of an image's row parts, 0 (rows from position 0) first: each is a group of block files.
///
/// Returns how many entries of `out` hold the sorted windows (Zig returns a slice into `out`).
pub fn groups(parts: &[Part], out: &mut [u32; 8]) -> Result<usize, RowsError> {
    let mut n: usize = 0;
    for p in parts {
        if p.row == 0 {
            continue;
        }
        if p.window > 0 && p.per != 1 {
            return Err(RowsError::PooledRing);
        }
        if out[..n].contains(&p.window) {
            continue;
        }
        if n == out.len() {
            return Err(RowsError::TooManyGroups);
        }
        out[n] = p.window;
        n += 1;
    }
    out[..n].sort_unstable();
    Ok(n)
}

/// Bytes of one block of `block` tokens in group `window`: every row part of that group, back to back.
pub fn block_bytes(parts: &[Part], block: u32, window: u32) -> u64 {
    let mut n: u64 = 0;
    for p in parts {
        if p.row > 0 && p.window == window {
            n += (block / p.per) as u64 * p.row as u64;
        }
    }
    n
}

/// Positions [lo, hi) of a ring part at `off` as ranges of its rows (one, or two where they wrap).
fn ring(out: &mut Vec<Range>, off: u64, p: Part, lo: u32, hi: u32) {
    if hi <= lo {
        return;
    }
    let w = p.window;
    let s = lo % w;
    let n = hi - lo;
    let first = std::cmp::min(n, w - s);
    out.push(Range {
        off: off + s as u64 * p.row as u64,
        len: first as u64 * p.row as u64,
    });
    if n > first {
        out.push(Range {
            off,
            len: (n - first) as u64 * p.row as u64,
        });
    }
}

/// The image ranges of block `k` (tokens [k*block, (k+1)*block)) of group `window`, in part order.
pub fn block_ranges(
    parts: &[Part],
    block: u32,
    window: u32,
    k: u32,
    out: &mut Vec<Range>,
) -> Result<(), RowsError> {
    let mut off: u64 = 0;
    for &p in parts {
        let this = off;
        off += p.bytes;
        if p.row == 0 || p.window != window {
            continue;
        }
        if window > 0 {
            ring(out, this, p, k * block, (k + 1) * block);
            continue;
        }
        let rows = block / p.per;
        out.push(Range {
            off: this + k as u64 * rows as u64 * p.row as u64,
            len: rows as u64 * p.row as u64,
        });
    }
    Ok(())
}

/// The image ranges a state at `at` keeps in its own file: whole parts, then each row part's rows outside its blocks.
pub fn own_ranges(
    parts: &[Part],
    at: u32,
    block: u32,
    out: &mut Vec<Range>,
) -> Result<(), RowsError> {
    let mut off: u64 = 0;
    for &p in parts {
        let this = off;
        off += p.bytes;
        if p.row == 0 {
            if p.bytes > 0 {
                out.push(Range {
                    off: this,
                    len: p.bytes,
                });
            }
            continue;
        }
        let w = whole_blocks(at, block, p.window);
        if p.window > 0 {
            let lo = at.saturating_sub(p.window);
            if w.end == 0 {
                ring(out, this, p, lo, at);
            } else {
                ring(out, this, p, lo, w.first * block);
                ring(out, this, p, w.end * block, at);
            }
            continue;
        }
        let from = w.end as u64 * (block / p.per) as u64 * p.row as u64;
        if from < p.bytes {
            out.push(Range {
                off: this + from,
                len: p.bytes - from,
            });
        }
    }
    Ok(())
}

/// The bytes of `ranges`.
pub fn total(ranges: &[Range]) -> u64 {
    let mut n: u64 = 0;
    for r in ranges {
        n += r.len;
    }
    n
}

/// The image's bytes: every part's.
pub fn image_bytes(parts: &[Part]) -> u64 {
    let mut n: u64 = 0;
    for p in parts {
        n += p.bytes;
    }
    n
}

/// Whether `parts` describe a state at `at` that blocks of `block` tokens can split (rows whole, pools inside a block).
pub fn valid(parts: &[Part], at: u32, block: u32) -> bool {
    for p in parts {
        if p.row == 0 {
            continue;
        }
        if p.per == 0 || block % p.per != 0 || p.bytes % p.row as u64 != 0 {
            return false;
        }
        let rows = p.bytes / p.row as u64;
        if p.window > 0 && (p.per != 1 || rows != std::cmp::min(at, p.window) as u64) {
            return false;
        }
        if p.window == 0 && (rows < (at / p.per) as u64 || rows > (at / p.per) as u64 + 1) {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_blocks_rows_from_0_hold_every_finished_block_and_a_ring_holds_those_inside_its_window() {
        assert_eq!(whole_blocks(800, 256, 0), Span { first: 0, end: 3 });
        assert_eq!(whole_blocks(200, 256, 0), Span { first: 0, end: 0 });
        assert_eq!(whole_blocks(800, 256, 600), Span { first: 1, end: 3 });
        assert_eq!(whole_blocks(700, 256, 300), Span { first: 0, end: 0 });
    }

    #[test]
    fn a_blocks_ranges_and_a_states_own_ranges_cover_every_byte_of_the_image_once() {
        let at: u32 = 1000;
        let parts = [
            Part {
                bytes: 40,
                ..Default::default()
            },
            Part {
                bytes: at as u64 * 8,
                row: 8,
                ..Default::default()
            },
            Part {
                bytes: (at as u64 / 4 + 1) * 6,
                row: 6,
                per: 4,
                ..Default::default()
            },
            Part {
                bytes: 300 * 4,
                row: 4,
                window: 300,
                ..Default::default()
            },
            Part {
                bytes: 12,
                ..Default::default()
            },
        ];
        assert!(valid(&parts, at, 64));
        let mut seen = vec![0u8; image_bytes(&parts) as usize];
        let mut list: Vec<Range> = Vec::new();
        let mut gbuf = [0u32; 8];
        let ng = groups(&parts, &mut gbuf).unwrap();
        for &g in &gbuf[..ng] {
            let w = whole_blocks(at, 64, g);
            for k in w.first..w.end {
                list.clear();
                block_ranges(&parts, 64, g, k, &mut list).unwrap();
                assert_eq!(block_bytes(&parts, 64, g), total(&list));
                for r in &list {
                    for b in &mut seen[r.off as usize..(r.off + r.len) as usize] {
                        *b += 1;
                    }
                }
            }
        }
        list.clear();
        own_ranges(&parts, at, 64, &mut list).unwrap();
        for r in &list {
            for b in &mut seen[r.off as usize..(r.off + r.len) as usize] {
                *b += 1;
            }
        }
        for b in seen {
            assert_eq!(b, 1);
        }
    }

    #[test]
    fn a_rings_block_that_wraps_its_window_comes_back_as_two_ranges_in_position_order() {
        let parts = [Part {
            bytes: 100 * 2,
            row: 2,
            per: 1,
            window: 100,
        }];
        let mut list: Vec<Range> = Vec::new();
        block_ranges(&parts, 64, 100, 1, &mut list).unwrap();
        assert_eq!(
            list,
            vec![
                Range { off: 128, len: 72 },
                Range { off: 0, len: 56 }
            ]
        );
    }
}
