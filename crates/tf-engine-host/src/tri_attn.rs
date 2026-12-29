//! Sparse attention and packed FP4 rows: sparse_attn (the split keys and their merge, the merge with the inverse
//! RoPE and wo_a's input rotation, or one pass for prompt chunks), fp4_store and fp4_qd_p2, as Python launches them.
//! Mirrors `tri_attn.zig`.

use crate::aot_key::{self, float, int, ptr as p, Const};
use crate::tri::{self, Tri, TritonLaunch};

/// kernels.DECODE_ROWS: calls of up to this many rows split the keys.
pub const DECODE_ROWS: usize = 16;
/// kernels.ATTN_SPLITS: the key splits of a decode / verify window's rows.
pub const ATTN_SPLITS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TriAttnError {
    BasesNeedRing,
    Overflow,
}

impl std::fmt::Display for TriAttnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TriAttnError::BasesNeedRing => write!(f, "per-row bases need a ring"),
            TriAttnError::Overflow => write!(f, "launch parameter overflows its integer type"),
        }
    }
}

impl std::error::Error for TriAttnError {}

fn ci(name: &str, v: usize) -> Const {
    aot_key::ci(name, v as i64)
}

fn cb(name: &str, v: bool) -> Const {
    aot_key::ci(name, v as i64)
}

fn ci_checked(name: &str, v: usize) -> Result<Const, TriAttnError> {
    let v = i64::try_from(v).map_err(|_| TriAttnError::Overflow)?;
    Ok(aot_key::ci(name, v))
}

fn as_u32(x: usize) -> Result<u32, TriAttnError> {
    u32::try_from(x).map_err(|_| TriAttnError::Overflow)
}

fn as_i32(x: usize) -> Result<i32, TriAttnError> {
    i32::try_from(x).map_err(|_| TriAttnError::Overflow)
}

/// kernels._pow2: n is a power of two.
fn is_pow2(n: usize) -> bool {
    n > 0 && n & (n - 1) == 0
}

/// sparse_attn's compressed keys: none, bf16 rows [N, HD], or a packed FP4 pair (codes u8 [N, HD/2], scales u8 [N, HD/16]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Comp {
    None,
    Bf16(u64),
    Fp4 { codes: u64, scales: u64 },
}

/// sparse_attn's rot = (cos, sin, rope dim, wo_a's suh concatenated, its rotated rows' buffer, heads a slice).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rot {
    pub cos: u64,
    pub sin: u64,
    pub rd: usize,
    pub suh: u64,
    pub xh: u64,
    pub gh: usize,
}

/// A split call's partials: pm, pl fp32 [R * H * 8], po fp32 [R * H * 8 * HD].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Parts {
    pub pm: u64,
    pub pl: u64,
    pub po: u64,
}

/// sparse_attn's arguments, Python's keyword defaults as field defaults.
#[derive(Clone, Debug, PartialEq)]
pub struct Attn {
    /// q [rows, h, hd] bf16; out the same shape (Python: empty_like(q) when not given)
    pub q: u64,
    pub out: u64,
    pub rows: usize,
    pub h: usize,
    pub hd: usize,
    /// sink fp32 [h]
    pub sink: u64,
    /// the window keys bf16 [wsrc_rows, hd]: a ring (slot = position % ring size) or rows from position wlo[0] (int64 [1])
    pub wsrc: u64,
    pub wsrc_rows: usize,
    pub wlo: u64,
    pub ring: bool,
    pub comp: Comp,
    /// int64 [rows, n_idx] (-1 = none; n_idx 0: no idx); prompt chunks read rows of n_idx rounded up to 16, -1 past n_idx
    pub idx: u64,
    pub n_idx: usize,
    /// pos int64 [rows]
    pub pos: u64,
    /// Python's float as Triton passes it: rounded to fp32 (hd ** -0.5: 0x3d3504f3)
    pub scale: f32,
    pub window: usize,
    /// per-row ring / compressed row bases, int64 [rows] (concurrent rounds and batched drafts: rings only)
    pub wbase: Option<u64>,
    pub cbase: Option<u64>,
    /// a pool's ring size (0: none, wsrc's rows)
    pub ring_rows: usize,
    pub rot: Option<Rot>,
    /// unused by prompt chunks (rows > decode_rows): one split writes out directly
    pub parts: Parts,
    /// a small prompt chunk run as a large one (one split, out directly: the prompt chunks' variant)
    pub one_split: bool,
}

impl Default for Attn {
    fn default() -> Self {
        Self {
            q: 0,
            out: 0,
            rows: 0,
            h: 0,
            hd: 0,
            sink: 0,
            wsrc: 0,
            wsrc_rows: 0,
            wlo: 0,
            ring: false,
            comp: Comp::None,
            idx: 0,
            n_idx: 0,
            pos: 0,
            scale: 0.0,
            window: 0,
            wbase: None,
            cbase: None,
            ring_rows: 0,
            rot: None,
            parts: Parts::default(),
            one_split: false,
        }
    }
}

/// sparse_attn: q -> out (o [R, H, HD]); window keys from wsrc, compressed keys comp[idx[r, j]].
pub fn sparse_attn(t: &Tri, a: &Attn) -> Result<Vec<TritonLaunch>, TriAttnError> {
    const HB: usize = 16;
    const BN: usize = 32;
    let has = !matches!(a.comp, Comp::None) && a.n_idx > 0;
    let pack = has && matches!(a.comp, Comp::Fp4 { .. });
    let codes: u64 = if !has {
        a.wsrc
    } else {
        match a.comp {
            Comp::None => unreachable!(),
            Comp::Bf16(k) => k,
            Comp::Fp4 { codes, .. } => codes,
        }
    };
    let csc: u64 = if pack {
        match a.comp {
            Comp::Fp4 { scales, .. } => scales,
            _ => unreachable!(),
        }
    } else {
        a.wsrc
    };
    let ct: &str = if pack { "*u8" } else { "*bf16" };
    let mut n_idx: usize = if has { a.n_idx } else { 0 };
    let sp: usize = if a.rows <= tri::decode_rows() && !a.one_split {
        ATTN_SPLITS
    } else {
        1
    };
    let groups = a.h / HB;
    let final_ = sp == 1;
    let mut picks: usize = if has { tri::cdiv(n_idx, BN) as usize } else { 0 };
    if final_ && picks > 0 {
        // prompt chunks: the pick list padded with -1 to a multiple of 16 entries, the pick blocks to a power of two
        n_idx = (n_idx + 15) / 16 * 16;
        picks = tri::pow2(picks);
    }
    let nblk = a.window / BN + picks;
    let ring_size: usize = if a.ring {
        if a.ring_rows != 0 {
            a.ring_rows
        } else {
            a.wsrc_rows
        }
    } else {
        16
    };
    let pp: Parts = if final_ {
        Parts {
            pm: a.out,
            pl: a.out,
            po: a.out,
        }
    } else {
        a.parts
    };
    let pt: &str = if final_ { "*bf16" } else { "*fp32" };
    let based = a.wbase.is_some();
    if based && !a.ring {
        return Err(TriAttnError::BasesNeedRing);
    }
    let rbase = a.wbase.unwrap_or(a.pos);
    let cbase = if based {
        a.cbase.or(a.wbase).unwrap()
    } else {
        a.pos
    };
    // switch "attn_pf" (on in the served build): a split's window keys into L2 before its PDL wait
    let wpf = a.ring && !final_;

    let mut launches = Vec::with_capacity(2);
    launches.push(t.run(
        "_sparse_attn_part",
        [as_u32(a.rows)?, as_u32(groups)?, as_u32(sp)?],
        vec![
            p("Q", "*bf16", a.q),
            p("WSRC", "*bf16", a.wsrc),
            p("WLO", "*i64", a.wlo),
            p("COMP", ct, codes),
            p("CSC", ct, csc),
            p("IDX", "*i64", if has { a.idx } else { a.pos }),
            p("POS", "*i64", a.pos),
            p("PM", pt, pp.pm),
            p("PL", pt, pp.pl),
            p("PO", pt, pp.po),
            p("SINK", "*fp32", a.sink),
            p("OUT", "*bf16", a.out),
            float("scale", a.scale),
            p("RBASE", "*i64", rbase),
            p("CBASE", "*i64", cbase),
            int("ring_size", as_i32(ring_size)?),
            int("n_idx", as_i32(n_idx)?),
        ],
        vec![
            ci_checked("H", a.h)?,
            ci_checked("HD", a.hd)?,
            ci("HB", HB),
            ci_checked("WIN", a.window)?,
            ci("BN", BN),
            cb("RING", a.ring),
            cb("HAS_COMP", has),
            cb("PACKED", pack),
            ci_checked("SPLITS", sp)?,
            ci_checked("NBLK", nblk)?,
            cb("FINAL", final_),
            cb("HAS_BASE", based),
            t.pdl_const(),
            cb("WPF", wpf),
        ],
    ));
    if final_ {
        return Ok(launches);
    }

    let merged = vec![
        p("PM", "*fp32", pp.pm),
        p("PL", "*fp32", pp.pl),
        p("PO", "*fp32", pp.po),
        p("SINK", "*fp32", a.sink),
        p("OUT", "*bf16", a.out),
    ];
    if let Some(r) = a.rot {
        // switch "merge_reg" (on in the served build): the head's row kept in registers when HD is a power of two
        let merge = if is_pow2(a.hd) {
            "_sparse_attn_merge_rot2"
        } else {
            "_sparse_attn_merge_rot"
        };
        // TF_EXL3_L2_DISCARD unset in the served build (on): the merge drops the split outputs it read from L2
        let discard = a.hd % 32 == 0 && is_pow2(sp * (a.hd / 32));
        let mut args = merged;
        args.extend([
            p("COS", "*fp32", r.cos),
            p("SIN", "*fp32", r.sin),
            p("POS", "*i64", a.pos),
            p("SUH", "*fp16", r.suh),
            p("XH", "*fp16", r.xh),
            int("rows", as_i32(a.rows)?),
        ]);
        launches.push(t.run(
            merge,
            [as_u32(a.rows)?, as_u32(a.h)?, 1],
            args,
            vec![
                ci_checked("H", a.h)?,
                ci_checked("HD", a.hd)?,
                ci("HB", HB),
                ci_checked("SPLITS", sp)?,
                ci_checked("RD", r.rd)?,
                ci_checked("GH", r.gh)?,
                cb("DISCARD", discard),
                t.pdl_const(),
            ],
        ));
    } else {
        launches.push(t.run(
            "_sparse_attn_merge",
            [as_u32(a.rows)?, as_u32(groups)?, 1],
            merged,
            vec![
                ci_checked("H", a.h)?,
                ci_checked("HD", a.hd)?,
                ci("HB", HB),
                ci_checked("SPLITS", sp)?,
                t.pdl_const(),
            ],
        ));
    }
    Ok(launches)
}

/// fp4_store: model.store_rows(cache, rows, x, block, e4m3) of a packed cache (codes, scales); x [n, d] bf16, row stride xs.
pub fn fp4_store(
    t: &Tri,
    x: u64,
    xs: usize,
    codes: u64,
    scales: u64,
    rows: u64,
    n: usize,
    d: usize,
    block: usize,
    e4m3: bool,
) -> TritonLaunch {
    t.run(
        "_fp4_store",
        [tri::u(n), 1, 1],
        vec![
            p("X", "*bf16", x),
            int("xs", tri::as_i32(xs)),
            p("CODES", "*u8", codes),
            p("SCALES", "*u8", scales),
            p("ROWS", "*i64", rows),
        ],
        vec![
            ci("D", d),
            ci("BLOCK", block),
            cb("E4M3", e4m3),
            t.pdl_const(),
        ],
    )
}

/// fp4_qd_p2: ops.fp4_qd(x, 32, e4m3_scale=False) of bf16 x (numel elements, a multiple of 32) into out, x's shape.
pub fn fp4_qd_p2(t: &Tri, x: u64, out: u64, numel: usize) -> TritonLaunch {
    let nblk = numel / 32;
    let blks = 32;
    t.run(
        "_fp4qd_p2",
        [tri::cdiv(nblk, blks), 1, 1],
        vec![
            p("X", "*bf16", x),
            p("OUT", "*bf16", out),
            int("nblk", tri::as_i32(nblk)),
        ],
        vec![ci("BLKS", blks), t.pdl_const()],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aot_key::{ci as const_i, float as f, int as i, ptr};

    fn split_attn() -> Attn {
        Attn {
            q: 0x100,
            out: 0x200,
            rows: 8,
            h: 32,
            hd: 512,
            sink: 0x300,
            wsrc: 0x400,
            wsrc_rows: 576,
            wlo: 0x500,
            ring: true,
            pos: 0x600,
            scale: 0.044194173,
            window: 128,
            ring_rows: 144,
            parts: Parts {
                pm: 0x700,
                pl: 0x800,
                po: 0x900,
            },
            ..Default::default()
        }
    }

    #[test]
    fn split_without_rot_launches_part_and_merge() {
        let t = Tri::default();
        let out = sparse_attn(&t, &split_attn()).unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(
            out[0],
            TritonLaunch {
                name: "_sparse_attn_part".into(),
                grid: [8, 2, 8],
                args: vec![
                    ptr("Q", "*bf16", 0x100),
                    ptr("WSRC", "*bf16", 0x400),
                    ptr("WLO", "*i64", 0x500),
                    ptr("COMP", "*bf16", 0x400),
                    ptr("CSC", "*bf16", 0x400),
                    ptr("IDX", "*i64", 0x600),
                    ptr("POS", "*i64", 0x600),
                    ptr("PM", "*fp32", 0x700),
                    ptr("PL", "*fp32", 0x800),
                    ptr("PO", "*fp32", 0x900),
                    ptr("SINK", "*fp32", 0x300),
                    ptr("OUT", "*bf16", 0x200),
                    f("scale", 0.044194173),
                    ptr("RBASE", "*i64", 0x600),
                    ptr("CBASE", "*i64", 0x600),
                    i("ring_size", 144),
                    i("n_idx", 0),
                ],
                consts: vec![
                    const_i("H", 32),
                    const_i("HD", 512),
                    const_i("HB", 16),
                    const_i("WIN", 128),
                    const_i("BN", 32),
                    const_i("RING", 1),
                    const_i("HAS_COMP", 0),
                    const_i("PACKED", 0),
                    const_i("SPLITS", 8),
                    const_i("NBLK", 4),
                    const_i("FINAL", 0),
                    const_i("HAS_BASE", 0),
                    const_i("PDL", 1),
                    const_i("WPF", 1),
                ],
            }
        );
        assert_eq!(
            out[1],
            TritonLaunch {
                name: "_sparse_attn_merge".into(),
                grid: [8, 2, 1],
                args: vec![
                    ptr("PM", "*fp32", 0x700),
                    ptr("PL", "*fp32", 0x800),
                    ptr("PO", "*fp32", 0x900),
                    ptr("SINK", "*fp32", 0x300),
                    ptr("OUT", "*bf16", 0x200),
                ],
                consts: vec![
                    const_i("H", 32),
                    const_i("HD", 512),
                    const_i("HB", 16),
                    const_i("SPLITS", 8),
                    const_i("PDL", 1),
                ],
            }
        );
    }

    #[test]
    fn final_prompt_chunk_pads_picks_and_uses_out_as_partials() {
        let t = Tri::default();
        let a = Attn {
            q: 0x100,
            out: 0x200,
            rows: 17,
            h: 32,
            hd: 512,
            sink: 0x300,
            wsrc: 0x400,
            wsrc_rows: 17,
            wlo: 0x500,
            ring: false,
            comp: Comp::Fp4 {
                codes: 0x600,
                scales: 0x700,
            },
            idx: 0x800,
            n_idx: 70,
            pos: 0x900,
            scale: 0.044194173,
            window: 128,
            ..Default::default()
        };
        let out = sparse_attn(&t, &a).unwrap();
        assert_eq!(out.len(), 1);
        let l = &out[0];
        assert_eq!(l.name, "_sparse_attn_part");
        assert_eq!(l.grid, [17, 2, 1]);
        assert_eq!(
            l.args,
            vec![
                ptr("Q", "*bf16", 0x100),
                ptr("WSRC", "*bf16", 0x400),
                ptr("WLO", "*i64", 0x500),
                ptr("COMP", "*u8", 0x600),
                ptr("CSC", "*u8", 0x700),
                ptr("IDX", "*i64", 0x800),
                ptr("POS", "*i64", 0x900),
                ptr("PM", "*bf16", 0x200),
                ptr("PL", "*bf16", 0x200),
                ptr("PO", "*bf16", 0x200),
                ptr("SINK", "*fp32", 0x300),
                ptr("OUT", "*bf16", 0x200),
                f("scale", 0.044194173),
                ptr("RBASE", "*i64", 0x900),
                ptr("CBASE", "*i64", 0x900),
                i("ring_size", 16),
                i("n_idx", 80),
            ]
        );
        assert_eq!(
            l.consts,
            vec![
                const_i("H", 32),
                const_i("HD", 512),
                const_i("HB", 16),
                const_i("WIN", 128),
                const_i("BN", 32),
                const_i("RING", 0),
                const_i("HAS_COMP", 1),
                const_i("PACKED", 1),
                const_i("SPLITS", 1),
                const_i("NBLK", 8),
                const_i("FINAL", 1),
                const_i("HAS_BASE", 0),
                const_i("PDL", 1),
                const_i("WPF", 0),
            ]
        );
    }

    #[test]
    fn one_split_small_chunk_is_final() {
        let t = Tri::default();
        let mut a = split_attn();
        a.one_split = true;
        let out = sparse_attn(&t, &a).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].name, "_sparse_attn_part");
        assert_eq!(out[0].grid, [8, 2, 1]);
        assert_eq!(out[0].consts[8], const_i("SPLITS", 1));
        assert_eq!(out[0].consts[10], const_i("FINAL", 1));
        assert_eq!(out[0].consts[13], const_i("WPF", 0));
        assert_eq!(out[0].args[7], ptr("PM", "*bf16", 0x200));
    }

    #[test]
    fn rot_merge_picks_rot2_for_pow2_hd_and_sets_discard() {
        let t = Tri::default();
        let mut a = split_attn();
        a.rot = Some(Rot {
            cos: 0xa00,
            sin: 0xb00,
            rd: 64,
            suh: 0xc00,
            xh: 0xd00,
            gh: 4,
        });
        let out = sparse_attn(&t, &a).unwrap();
        assert_eq!(out.len(), 2);
        let m = &out[1];
        assert_eq!(m.name, "_sparse_attn_merge_rot2");
        assert_eq!(m.grid, [8, 32, 1]);
        assert_eq!(
            m.args,
            vec![
                ptr("PM", "*fp32", 0x700),
                ptr("PL", "*fp32", 0x800),
                ptr("PO", "*fp32", 0x900),
                ptr("SINK", "*fp32", 0x300),
                ptr("OUT", "*bf16", 0x200),
                ptr("COS", "*fp32", 0xa00),
                ptr("SIN", "*fp32", 0xb00),
                ptr("POS", "*i64", 0x600),
                ptr("SUH", "*fp16", 0xc00),
                ptr("XH", "*fp16", 0xd00),
                i("rows", 8),
            ]
        );
        assert_eq!(
            m.consts,
            vec![
                const_i("H", 32),
                const_i("HD", 512),
                const_i("HB", 16),
                const_i("SPLITS", 8),
                const_i("RD", 64),
                const_i("GH", 4),
                const_i("DISCARD", 1),
                const_i("PDL", 1),
            ]
        );
    }

    #[test]
    fn rot_merge_picks_rot_for_non_pow2_hd_and_clears_discard() {
        let t = Tri::default();
        let mut a = split_attn();
        a.hd = 384;
        a.rot = Some(Rot {
            cos: 0xa00,
            sin: 0xb00,
            rd: 64,
            suh: 0xc00,
            xh: 0xd00,
            gh: 4,
        });
        let out = sparse_attn(&t, &a).unwrap();
        let m = &out[1];
        assert_eq!(m.name, "_sparse_attn_merge_rot");
        assert_eq!(m.consts[1], const_i("HD", 384));
        assert_eq!(m.consts[6], const_i("DISCARD", 0));
    }

    #[test]
    fn bases_need_ring() {
        let t = Tri::default();
        let mut a = split_attn();
        a.ring = false;
        a.wbase = Some(0xe00);
        assert_eq!(sparse_attn(&t, &a), Err(TriAttnError::BasesNeedRing));
        // with a ring, bases fall back to wbase when cbase is absent
        a.ring = true;
        a.cbase = None;
        let out = sparse_attn(&t, &a).unwrap();
        assert_eq!(out[0].args[13], ptr("RBASE", "*i64", 0xe00));
        assert_eq!(out[0].args[14], ptr("CBASE", "*i64", 0xe00));
        assert_eq!(out[0].consts[11], const_i("HAS_BASE", 1));
        // explicit cbase is used when given
        a.cbase = Some(0xf00);
        let out = sparse_attn(&t, &a).unwrap();
        assert_eq!(out[0].args[14], ptr("CBASE", "*i64", 0xf00));
    }

    #[test]
    fn overflowing_rows_is_reported() {
        let t = Tri::default();
        let mut a = split_attn();
        a.rows = usize::MAX;
        assert_eq!(sparse_attn(&t, &a), Err(TriAttnError::Overflow));
    }

    #[test]
    fn fp4_store_launch() {
        let t = Tri::default();
        assert_eq!(
            fp4_store(&t, 0x100, 64, 0x200, 0x300, 0x400, 5, 64, 32, true),
            TritonLaunch {
                name: "_fp4_store".into(),
                grid: [5, 1, 1],
                args: vec![
                    ptr("X", "*bf16", 0x100),
                    i("xs", 64),
                    ptr("CODES", "*u8", 0x200),
                    ptr("SCALES", "*u8", 0x300),
                    ptr("ROWS", "*i64", 0x400),
                ],
                consts: vec![
                    const_i("D", 64),
                    const_i("BLOCK", 32),
                    const_i("E4M3", 1),
                    const_i("PDL", 1),
                ],
            }
        );
        let l = fp4_store(&Tri { pdl: false }, 0x100, 64, 0x200, 0x300, 0x400, 5, 64, 32, false);
        assert_eq!(l.consts[2], const_i("E4M3", 0));
        assert_eq!(l.consts[3], const_i("PDL", 0));
    }

    #[test]
    fn fp4_qd_p2_launch() {
        let t = Tri::default();
        assert_eq!(
            fp4_qd_p2(&t, 0x100, 0x200, 2048),
            TritonLaunch {
                name: "_fp4qd_p2".into(),
                grid: [2, 1, 1],
                args: vec![
                    ptr("X", "*bf16", 0x100),
                    ptr("OUT", "*bf16", 0x200),
                    i("nblk", 64),
                ],
                consts: vec![const_i("BLKS", 32), const_i("PDL", 1)],
            }
        );
        let l = fp4_qd_p2(&Tri { pdl: false }, 0x100, 0x200, 128);
        assert_eq!(l.grid, [1, 1, 1]);
        assert_eq!(l.args[2], i("nblk", 4));
        assert_eq!(l.consts[1], const_i("PDL", 0));
    }
}
