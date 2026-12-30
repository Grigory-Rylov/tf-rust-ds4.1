//! The index tensors a round's rows feed to its kernels: window/compressed/raw positions and the [ids, pos, slots, base, end] inputs.
//! Mirrors `round.zig::setGlue`.

use crate::model_plan::Rows;

/// The 11 scalar glue rows plus the two-element `gi` row per round row.
pub const GLUE_N: usize = 13;

/// The glue tensors by row (`R` values each, `gi` has two).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Glue {
    pub wslot: Vec<i64>,
    pub wbase: Vec<i64>,
    pub cbase1: Vec<i64>,
    pub ctarget1: Vec<i64>,
    pub gpos1: Vec<i64>,
    pub vis1: Vec<i64>,
    pub cbase2: Vec<i64>,
    pub ctarget2: Vec<i64>,
    pub gpos2: Vec<i64>,
    pub vis2: Vec<i64>,
    pub rslot: Vec<i64>,
    pub gi: Vec<[i64; 2]>,
}

/// Builds the glue tensors for `rows`; `window` is the model window, `raw_rows` the positional store's rows.
pub fn glue(rows: &Rows, window: usize, ring_extra: usize, raw_rows: usize) -> Glue {
    let r = rows.ids.len();
    let rs = (window + ring_extra) as i64;
    let raw = raw_rows as i64;
    let mut g = Glue {
        wslot: Vec::with_capacity(r),
        wbase: Vec::with_capacity(r),
        cbase1: Vec::with_capacity(r),
        ctarget1: Vec::with_capacity(r),
        gpos1: Vec::with_capacity(r),
        vis1: Vec::with_capacity(r),
        cbase2: Vec::with_capacity(r),
        ctarget2: Vec::with_capacity(r),
        gpos2: Vec::with_capacity(r),
        vis2: Vec::with_capacity(r),
        rslot: Vec::with_capacity(r),
        gi: Vec::with_capacity(r),
    };
    for i in 0..r {
        let p = rows.pos[i];
        let slot = rows.slot_of(i);
        let base = rows.base_of(i);
        let end = rows.end_of(i);

        let wbase = slot * rs;
        g.wbase.push(wbase);
        g.wslot.push(wbase + p.rem_euclid(rs));

        g.cbase1.push(base);
        g.ctarget1.push(base + p);
        g.gpos1.push(p);
        g.vis1.push(p + 1);

        let cb2 = base.div_euclid(2);
        let groups = p.div_euclid(2);
        let scratch = end.div_euclid(2) - 1 - cb2;
        g.cbase2.push(cb2);
        g.ctarget2.push(cb2 + if (p + 1).rem_euclid(2) == 0 { groups } else { scratch });
        g.gpos2.push(groups * 2);
        g.vis2.push((p + 1).div_euclid(2));

        g.rslot.push(slot * raw + p.rem_euclid(raw));
        g.gi.push([
            slot * raw + (groups * 2).rem_euclid(raw),
            slot * raw + (groups * 2 + 1).rem_euclid(raw),
        ]);
    }
    g
}

impl Glue {
    /// The `[GLUE_N, max_rows]` buffer Zig uploads (`gi` occupies two consecutive rows of `max_rows` each).
    pub fn to_buffer(&self, max_rows: usize) -> Vec<i64> {
        let mut out = vec![0i64; GLUE_N * max_rows];
        for i in 0..self.wslot.len() {
            out[i] = self.wslot[i];
            out[max_rows + i] = self.wbase[i];
            out[2 * max_rows + i] = self.cbase1[i];
            out[3 * max_rows + i] = self.ctarget1[i];
            out[4 * max_rows + i] = self.gpos1[i];
            out[5 * max_rows + i] = self.vis1[i];
            out[6 * max_rows + i] = self.cbase2[i];
            out[7 * max_rows + i] = self.ctarget2[i];
            out[8 * max_rows + i] = self.gpos2[i];
            out[9 * max_rows + i] = self.vis2[i];
            out[10 * max_rows + i] = self.rslot[i];
            out[11 * max_rows + 2 * i] = self.gi[i][0];
            out[11 * max_rows + 2 * i + 1] = self.gi[i][1];
        }
        out
    }
}

/// The `[5, R]` input matrix `[ids, pos, slots, base, end]` in row-major order.
pub fn inputs(rows: &Rows) -> Vec<i64> {
    let r = rows.ids.len();
    let mut out = vec![0i64; 5 * r];
    for i in 0..r {
        out[i] = rows.ids[i];
        out[r + i] = rows.pos[i];
        out[2 * r + i] = rows.slot_of(i);
        out[3 * r + i] = rows.base_of(i);
        out[4 * r + i] = rows.end_of(i);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows() -> Rows {
        Rows {
            ids: vec![10, 20],
            pos: vec![4, 5],
            base: 0,
            end: 12,
            slots: Some(vec![1, 2]),
            bases: None,
            ends: None,
            windows: None,
        }
    }

    #[test]
    fn glue_rows_follow_the_round_formulas() {
        let g = glue(&rows(), 112, 16, 64);
        assert_eq!(g.wbase, vec![128, 256]);
        assert_eq!(g.wslot, vec![132, 261]);
        assert_eq!(g.cbase1, vec![0, 0]);
        assert_eq!(g.ctarget1, vec![4, 5]);
        assert_eq!(g.gpos1, vec![4, 5]);
        assert_eq!(g.vis1, vec![5, 6]);

        assert_eq!(g.cbase2, vec![0, 0]);
        assert_eq!(g.ctarget2, vec![5, 2]);
        assert_eq!(g.gpos2, vec![4, 4]);
        assert_eq!(g.vis2, vec![2, 3]);

        assert_eq!(g.rslot, vec![68, 133]);
        assert_eq!(g.gi, vec![[68, 69], [132, 133]]);
    }

    #[test]
    fn glue_buffer_pads_rows_and_interleaves_gi() {
        let g = glue(&rows(), 112, 16, 64);
        let buf = g.to_buffer(4);
        assert_eq!(buf.len(), GLUE_N * 4);
        assert_eq!(buf[0], 132);
        assert_eq!(buf[4 + 1], 256);
        assert_eq!(buf[11 * 4], 68);
        assert_eq!(buf[11 * 4 + 1], 69);
        assert_eq!(buf[11 * 4 + 2], 132);
        assert_eq!(buf[11 * 4 + 3], 133);
    }

    #[test]
    fn inputs_are_ids_pos_slots_base_end_by_row() {
        assert_eq!(
            inputs(&rows()),
            vec![10, 20, 4, 5, 1, 2, 0, 0, 12, 12]
        );
    }
}
