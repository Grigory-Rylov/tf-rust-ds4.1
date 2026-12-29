//! Row mode's per-row metadata: a mixed-slot window padded to a bucket, its per-row values as one int64 device table.
//! Mirrors `rowtab.zig`.

use std::fmt;

use crate::graphs::ROW_BUCKETS;

pub const BUCKETS: [u32; 16] = ROW_BUCKETS;
/// Rows a slot's window holds at most (`graphs.MAX_ROWS`).
pub const SEG_MAX: u32 = 16;
pub const NCOL: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Col {
    Ids = 0,
    Pos = 1,
    Rslot = 2,
    Wslot = 3,
    Prev = 4,
    Src = 5,
}

impl Col {
    pub const ALL: [Col; NCOL] = [
        Col::Ids,
        Col::Pos,
        Col::Rslot,
        Col::Wslot,
        Col::Prev,
        Col::Src,
    ];

    pub fn index(self) -> usize {
        self as usize
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seg {
    pub slot: u32,
    pub start: u64,
    pub rows: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowTabError {
    NoWindow,
    SlotTwice,
    SegmentRows,
    TooManyRows,
    PastLimit,
    SlotRange,
    IdCount,
}

impl fmt::Display for RowTabError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            RowTabError::NoWindow => "no window",
            RowTabError::SlotTwice => "slot appears twice",
            RowTabError::SegmentRows => "bad segment rows",
            RowTabError::TooManyRows => "too many rows",
            RowTabError::PastLimit => "segment past the limit",
            RowTabError::SlotRange => "slot out of range",
            RowTabError::IdCount => "id count mismatch",
        })
    }
}

impl std::error::Error for RowTabError {}

/// The smallest bucket of `cap` or fewer rows holding `n` (None: more than the largest).
pub fn bucket_rows(n: u32, cap: u32) -> Option<u32> {
    BUCKETS.iter().copied().find(|&b| b >= n && b <= cap)
}

/// Each window's rows `[a, b)` in the padded run, into `out` (len = mix.len).
pub fn bounds(mix: &[Seg], out: &mut [[u32; 2]]) {
    let mut a: u32 = 0;
    for (m, o) in mix.iter().zip(out.iter_mut()) {
        *o = [a, a + m.rows];
        a += m.rows;
    }
}

pub fn total_rows(mix: &[Seg]) -> u32 {
    mix.iter().map(|m| m.rows).sum()
}

/// Checks a mix: windows of 1..seg_max rows, no slot twice, within `limit` and the slots.
pub fn check(mix: &[Seg], slots: u32, limit: u64) -> Result<(), RowTabError> {
    if mix.is_empty() {
        return Err(RowTabError::NoWindow);
    }
    let mut seen: u64 = 0;
    for m in mix {
        if m.slot >= slots || m.slot >= 64 {
            return Err(RowTabError::SlotRange);
        }
        let bit = 1u64 << m.slot;
        if seen & bit != 0 {
            return Err(RowTabError::SlotTwice);
        }
        seen |= bit;
        if m.rows < 1 || m.rows > SEG_MAX {
            return Err(RowTabError::SegmentRows);
        }
        let end = m
            .start
            .checked_add(m.rows as u64)
            .ok_or(RowTabError::PastLimit)?;
        if end > limit {
            return Err(RowTabError::PastLimit);
        }
    }
    Ok(())
}

/// The last position any row of the mix holds (the context bucket's input).
pub fn last_pos(mix: &[Seg]) -> u64 {
    let mut last: u64 = 0;
    for m in mix {
        let end = m.start.saturating_add(m.rows as u64);
        last = last.max(end.saturating_sub(1));
    }
    last
}

fn col_mut(out: &mut [i64], rmax: u32, c: Col) -> &mut [i64] {
    let base = c.index() * rmax as usize;
    &mut out[base..base + rmax as usize]
}

/// The table int64 `[NCOL, rmax]` of `mix` padded to `R` rows, then rslot as int32 `[rmax]`; `slots` carry rows first.
pub fn plan(
    mix: &[Seg],
    ids: &[u32],
    r: u32,
    rmax: u32,
    slots: u32,
    out: &mut [i64],
    rslot32: &mut [i32],
) -> Result<(), RowTabError> {
    let n = total_rows(mix);
    if ids.len() != n as usize {
        return Err(RowTabError::IdCount);
    }
    if n < 1 || n > r || r > rmax {
        return Err(RowTabError::TooManyRows);
    }
    assert!(
        out.len() >= NCOL * rmax as usize && rslot32.len() >= rmax as usize,
        "rowtab output buffers too small"
    );

    for (i, &t) in ids.iter().enumerate() {
        col_mut(out, rmax, Col::Ids)[i] = t as i64;
    }
    let mut a: u32 = 0;
    for m in mix {
        if m.slot >= slots {
            return Err(RowTabError::SlotRange);
        }
        let s = m.slot as i64;
        for k in 0..m.rows {
            let row = a + k;
            let rowi = row as i64;
            col_mut(out, rmax, Col::Pos)[row as usize] = (m.start + k as u64) as i64;
            col_mut(out, rmax, Col::Rslot)[row as usize] = s;
            col_mut(out, rmax, Col::Wslot)[row as usize] = s;
            // The slot's carry for the window's first row (position start - 1), else the row before.
            col_mut(out, rmax, Col::Prev)[row as usize] = if k == 0 {
                s
            } else {
                slots as i64 + rowi - 1
            };
            col_mut(out, rmax, Col::Src)[row as usize] = rowi;
        }
        a += m.rows;
    }
    // Padding: the last real row, writing nothing.
    for row in n..r {
        let last = (n - 1) as usize;
        let ri = row as usize;
        col_mut(out, rmax, Col::Ids)[ri] = col_mut(out, rmax, Col::Ids)[last];
        col_mut(out, rmax, Col::Pos)[ri] = col_mut(out, rmax, Col::Pos)[last];
        col_mut(out, rmax, Col::Rslot)[ri] = col_mut(out, rmax, Col::Rslot)[last];
        col_mut(out, rmax, Col::Wslot)[ri] = -1;
        col_mut(out, rmax, Col::Prev)[ri] = col_mut(out, rmax, Col::Prev)[last];
        col_mut(out, rmax, Col::Src)[ri] = col_mut(out, rmax, Col::Src)[last];
    }
    for i in 0..r as usize {
        rslot32[i] = col_mut(out, rmax, Col::Rslot)[i] as i32;
    }
    Ok(())
}

/// Bytes of the device table: the int64 columns, then the int32 rslot copy.
pub fn table_bytes(rmax: u32) -> usize {
    8 * NCOL * rmax as usize + 4 * rmax as usize
}

/// Byte offset of column `c` (int64 `[rmax]`) in the table.
pub fn col_offset(c: Col, rmax: u32) -> usize {
    8 * c.index() * rmax as usize
}

/// Byte offset of the int32 rslot copy.
pub fn rslot32_offset(rmax: u32) -> usize {
    8 * NCOL * rmax as usize
}

/// Splits a mix into forwards of at most `cap` rows, segments whole and in order; `out` gets `[first, end)`; the count.
pub fn pack(mix: &[Seg], cap: u32, out: &mut [[usize; 2]]) -> Result<usize, RowTabError> {
    let mut k = 0usize;
    let mut i = 0usize;
    while i < mix.len() {
        let mut rows: u32 = 0;
        let mut j = i;
        while j < mix.len()
            && rows
                .checked_add(mix[j].rows)
                .is_some_and(|sum| sum <= cap)
        {
            rows += mix[j].rows;
            j += 1;
        }
        if j == i {
            return Err(RowTabError::SegmentRows); // one segment past the cap
        }
        if k == out.len() {
            return Err(RowTabError::TooManyRows);
        }
        out[k] = [i, j];
        k += 1;
        i = j;
    }
    Ok(k)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets_and_the_largest_bucket_a_cap_allows() {
        assert_eq!(bucket_rows(1, 64), Some(1));
        assert_eq!(bucket_rows(8, 64), Some(8));
        assert_eq!(bucket_rows(9, 64), Some(9));
        assert_eq!(bucket_rows(10, 64), Some(10));
        assert_eq!(bucket_rows(11, 64), Some(12));
        assert_eq!(bucket_rows(13, 64), Some(16));
        assert_eq!(bucket_rows(49, 64), Some(64));
        assert_eq!(bucket_rows(65, 64), None);
        assert_eq!(bucket_rows(17, 16), None);
    }

    #[test]
    fn plan_matches_the_python_reference_and_pads_with_the_last_real_row() {
        let mix = [
            Seg {
                slot: 2,
                start: 10,
                rows: 3,
            },
            Seg {
                slot: 0,
                start: 40,
                rows: 2,
            },
        ];
        let ids = [7u32, 8, 9, 100, 101];
        let rmax = 16u32;
        let mut t = vec![0i64; NCOL * rmax as usize];
        let mut r32 = vec![0i32; rmax as usize];
        plan(&mix, &ids, 8, rmax, 4, &mut t, &mut r32).unwrap();
        let c = |k: Col| &t[k.index() * rmax as usize..k.index() * rmax as usize + 8];
        assert_eq!(c(Col::Ids), &[7, 8, 9, 100, 101, 101, 101, 101]);
        assert_eq!(c(Col::Pos), &[10, 11, 12, 40, 41, 41, 41, 41]);
        assert_eq!(c(Col::Rslot), &[2, 2, 2, 0, 0, 0, 0, 0]);
        assert_eq!(c(Col::Wslot), &[2, 2, 2, 0, 0, -1, -1, -1]);
        assert_eq!(c(Col::Prev), &[2, 4, 5, 0, 7, 7, 7, 7]);
        assert_eq!(c(Col::Src), &[0, 1, 2, 3, 4, 4, 4, 4]);
        assert_eq!(&r32[..8], &[2, 2, 2, 0, 0, 0, 0, 0]);

        let mut b = [[0u32; 2]; 2];
        bounds(&mix, &mut b);
        assert_eq!(b[0], [0, 3]);
        assert_eq!(b[1], [3, 5]);
        assert_eq!(last_pos(&mix), 41);

        assert_eq!(
            plan(&mix, &ids, 4, rmax, 4, &mut t, &mut r32),
            Err(RowTabError::TooManyRows)
        );
        assert_eq!(
            plan(&mix, &ids[..4], 8, rmax, 4, &mut t, &mut r32),
            Err(RowTabError::IdCount)
        );
    }

    #[test]
    fn checks_slot_twice_window_rows_limit_and_slots() {
        let ok = [
            Seg {
                slot: 0,
                start: 0,
                rows: 1,
            },
            Seg {
                slot: 3,
                start: 5,
                rows: 16,
            },
        ];
        assert_eq!(check(&ok, 4, 4096), Ok(()));
        assert_eq!(
            check(
                &[
                    Seg {
                        slot: 1,
                        start: 0,
                        rows: 1
                    },
                    Seg {
                        slot: 1,
                        start: 5,
                        rows: 1
                    }
                ],
                4,
                4096
            ),
            Err(RowTabError::SlotTwice)
        );
        assert_eq!(
            check(
                &[Seg {
                    slot: 0,
                    start: 0,
                    rows: 17
                }],
                4,
                4096
            ),
            Err(RowTabError::SegmentRows)
        );
        assert_eq!(
            check(
                &[Seg {
                    slot: 0,
                    start: 4095,
                    rows: 2
                }],
                4,
                4096
            ),
            Err(RowTabError::PastLimit)
        );
        assert_eq!(
            check(
                &[Seg {
                    slot: 4,
                    start: 0,
                    rows: 1
                }],
                4,
                4096
            ),
            Err(RowTabError::SlotRange)
        );
        assert_eq!(check(&[], 4, 4096), Err(RowTabError::NoWindow));
    }

    #[test]
    fn mix_packs_into_forwards_under_the_row_cap_with_whole_segments() {
        let mix = [
            Seg {
                slot: 0,
                start: 0,
                rows: 9,
            },
            Seg {
                slot: 1,
                start: 0,
                rows: 7,
            },
            Seg {
                slot: 2,
                start: 0,
                rows: 4,
            },
            Seg {
                slot: 3,
                start: 0,
                rows: 16,
            },
        ];
        let mut out = [[0usize; 2]; 4];
        assert_eq!(pack(&mix, 16, &mut out), Ok(3));
        assert_eq!(out[0], [0, 2]);
        assert_eq!(out[1], [2, 3]);
        assert_eq!(out[2], [3, 4]);
        assert_eq!(pack(&mix, 64, &mut out), Ok(1));
        assert_eq!(pack(&mix, 8, &mut out), Err(RowTabError::SegmentRows));
    }

    #[test]
    fn device_table_layout_offsets() {
        assert_eq!(table_bytes(64), 8 * 6 * 64 + 4 * 64);
        assert_eq!(col_offset(Col::Pos, 64), 512);
        assert_eq!(rslot32_offset(64), 3072);
        assert_eq!(Col::ALL.len(), NCOL);
    }
}
