//! Prompt chunk geometry, image span overlaps, attention scale and tap row offsets.
//! Mirrors the pure helpers of `families/dsv41/prompt.zig`.

pub const GEMM_ROWS: usize = 2048;
pub const MAX_PASS_ROWS: usize = 8192;
pub const RING_EXTRA: usize = 16;
pub const RAW_ROWS: usize = 64;

/// An image span: absolute positions [at, at + len) and its first row in the image rows buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub at: usize,
    pub len: usize,
    pub row: usize,
}

/// The rows [r0, r1) of the chunk (relative to its start) a span covers, if any.
pub fn span_overlap(sp: Span, start: usize, n: usize) -> Option<(usize, usize)> {
    let lo = sp.at.max(start);
    let hi = (sp.at + sp.len).min(start + n);
    if lo < hi {
        Some((lo - start, hi - start))
    } else {
        None
    }
}

/// hd ** -0.5 as Triton passes the Python float: rounded to fp32.
pub fn scale(hd: usize) -> f32 {
    (hd as f64).powf(-0.5) as f32
}

/// The positions `begin` uploads for rows at `start`.
pub fn begin_positions(start: usize, n: usize) -> Vec<i64> {
    (0..n).map(|i| (start + i) as i64).collect()
}

/// One row copy (`ops.copyRows`): `rows` rows of `row_bytes`, `src_stride`/`dst_stride` apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowCopy {
    pub src: u64,
    pub src_stride: usize,
    pub dst: u64,
    pub dst_stride: usize,
    pub row_bytes: usize,
    pub rows: usize,
}

/// The copies `embedSpans` issues for the chunk's image spans: each covered span row into every stream.
pub fn embed_span_copies(
    spans: &[Span],
    start: usize,
    n: usize,
    hc: usize,
    hidden: usize,
    img_rows: u64,
    h_base: u64,
) -> Vec<RowCopy> {
    let row = hidden * 2;
    let mut out = Vec::new();
    for &sp in spans {
        let Some((o0, o1)) = span_overlap(sp, start, n) else {
            continue;
        };
        let src = img_rows + ((sp.row + (start + o0 - sp.at)) * row) as u64;
        let rows = o1 - o0;
        for s in 0..hc {
            out.push(RowCopy {
                src,
                src_stride: row,
                dst: h_base + ((o0 * hc + s) * row) as u64,
                dst_stride: hc * row,
                row_bytes: row,
                rows,
            });
        }
    }
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReplayCut {
    /// Encoder-only: no row at or past `replay`.
    None,
    /// The first row is already at or past `replay`: nothing to copy.
    Unchanged,
    /// Rows `[first, n)` copied down to the alternate buffers and re-uploaded at `pos0`.
    Cut(ReplayPlan),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayPlan {
    pub first: usize,
    pub n: usize,
    pub new_start: usize,
    pub h_copy: RowCopy,
    pub pre_copy: RowCopy,
    pub positions: Vec<i64>,
}

/// The replay cut at `replay`: which rows survive, the two copies down, and the positions to upload.
#[allow(clippy::too_many_arguments)]
pub fn replay_cut_plan(
    start: usize,
    n: usize,
    replay: usize,
    hc: usize,
    hidden: usize,
    h: u64,
    h_alt: u64,
    pre: u64,
    pre_f: u64,
    host_pos: &[i64],
) -> ReplayCut {
    let first = start.max(replay) - start;
    if first >= n {
        return ReplayCut::None;
    }
    if first == 0 {
        return ReplayCut::Unchanged;
    }
    assert!(host_pos.len() >= n);
    let row_h = hc * hidden * 2;
    let row_p = hc * 4;
    let rows = n - first;
    ReplayCut::Cut(ReplayPlan {
        first,
        n: rows,
        new_start: start + first,
        h_copy: RowCopy {
            src: h + (first * row_h) as u64,
            src_stride: row_h,
            dst: h_alt,
            dst_stride: row_h,
            row_bytes: row_h,
            rows,
        },
        pre_copy: RowCopy {
            src: pre + (first * row_p) as u64,
            src_stride: row_p,
            dst: pre_f,
            dst_stride: row_p,
            row_bytes: row_p,
            rows,
        },
        positions: host_pos[first..n].to_vec(),
    })
}

/// Tap j's rows (bf16 [n, D]) in the chunk's taps buffer.
pub fn tap_rows(taps: u64, cap: usize, hidden: usize, j: usize) -> u64 {
    taps + (j * cap * hidden * 2) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hd_pow_minus_half_as_the_served_build_passes_it() {
        assert_eq!(scale(512).to_bits(), 0x3d3504f3);
    }

    #[test]
    fn span_overlap_is_relative_to_the_chunk() {
        let sp = Span { at: 100, len: 10, row: 3 };
        assert_eq!(span_overlap(sp, 0, 100), None);
        assert_eq!(span_overlap(sp, 100, 10), Some((0, 10)));
        assert_eq!(span_overlap(sp, 95, 10), Some((5, 10)));
        assert_eq!(span_overlap(sp, 105, 20), Some((0, 5)));
        assert_eq!(span_overlap(sp, 110, 5), None);
        assert_eq!(span_overlap(sp, 90, 15), Some((10, 15)));
    }

    #[test]
    fn begin_positions_and_image_span_copies() {
        assert_eq!(begin_positions(5, 3), vec![5, 6, 7]);
        assert!(begin_positions(0, 0).is_empty());

        let spans = [
            Span { at: 100, len: 10, row: 3 },
            Span { at: 200, len: 2, row: 7 },
        ];
        let copies = embed_span_copies(&spans, 95, 10, 2, 4, 0x1000, 0x2000);
        assert_eq!(copies.len(), 2);
        assert_eq!(
            copies[0],
            RowCopy {
                src: 0x1000 + 3 * 8,
                src_stride: 8,
                dst: 0x2000 + 5 * 2 * 8,
                dst_stride: 16,
                row_bytes: 8,
                rows: 5,
            }
        );
        assert_eq!(copies[1].dst, copies[0].dst + 8);
        assert_eq!(copies[1].src, copies[0].src);
    }

    #[test]
    fn replay_cut_plans_the_down_copy_and_positions() {
        let pos: Vec<i64> = (0..10).map(|i| 95 + i).collect();
        match replay_cut_plan(95, 10, 100, 2, 4, 0x1000, 0x2000, 0x3000, 0x4000, &pos) {
            ReplayCut::Cut(p) => {
                assert_eq!(p.first, 5);
                assert_eq!(p.n, 5);
                assert_eq!(p.new_start, 100);
                assert_eq!(p.h_copy.src, 0x1000 + 5 * 16);
                assert_eq!(p.h_copy.dst, 0x2000);
                assert_eq!(p.h_copy.row_bytes, 16);
                assert_eq!(p.h_copy.rows, 5);
                assert_eq!(p.pre_copy.src, 0x3000 + 5 * 8);
                assert_eq!(p.pre_copy.dst, 0x4000);
                assert_eq!(p.pre_copy.row_bytes, 8);
                assert_eq!(p.positions, vec![100, 101, 102, 103, 104]);
            }
            other => panic!("unexpected {other:?}"),
        }
        let mut long = pos.clone();
        long.extend([200, 201, 202]);
        match replay_cut_plan(95, 10, 100, 2, 4, 0x1000, 0x2000, 0x3000, 0x4000, &long) {
            ReplayCut::Cut(p) => assert_eq!(p.positions, vec![100, 101, 102, 103, 104]),
            other => panic!("unexpected {other:?}"),
        }
        assert_eq!(
            replay_cut_plan(100, 10, 95, 2, 4, 0, 0, 0, 0, &pos),
            ReplayCut::Unchanged
        );
        assert_eq!(
            replay_cut_plan(0, 10, 10, 2, 4, 0, 0, 0, 0, &pos),
            ReplayCut::None
        );
    }

    #[test]
    fn tap_rows_step_by_capacity_hidden_and_bf16_bytes() {
        assert_eq!(tap_rows(0x1000, 16, 128, 0), 0x1000);
        assert_eq!(tap_rows(0x1000, 16, 128, 3), 0x1000 + 3 * 16 * 128 * 2);
    }
}
