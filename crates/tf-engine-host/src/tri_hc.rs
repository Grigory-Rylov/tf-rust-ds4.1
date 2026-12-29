//! kernels.py's mHC steps of decode windows (hc_pre2, on the posted, deferred and split paths the served build takes)
//! and of prompt chunks (hc_mix_pf, hc_pre_pf), each launched as its Python wrapper launches it.
//! Mirrors `families/dsv41/tri_hc.zig`.

use crate::aot_key::{self, float, int, ptr as p, Arg, Const};
use crate::tri::{self, Tri, TritonLaunch};
use crate::tri_basic::HC_BLOCKS;

/// kernels.HC_PF_RB: hc_mix_pf's rows a program (TF_DS_HC_PF_RB is unset in the served build).
pub const HC_PF_RB: usize = 8;

/// kernels.HC_RB: _hc_mix_part's rows a program for windows of 1 to 8 rows.
pub const HC_RB: [usize; 8] = [1, 2, 3, 2, 3, 2, 4, 4];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TriHcError {
    PostedAliasesH,
    Overflow,
}

impl std::fmt::Display for TriHcError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TriHcError::PostedAliasesH => write!(f, "posted h_out aliases h"),
            TriHcError::Overflow => write!(f, "launch parameter overflows its integer type"),
        }
    }
}

impl std::error::Error for TriHcError {}

fn ci(name: &str, v: usize) -> Const {
    aot_key::ci(name, v as i64)
}

fn cb(name: &str, v: bool) -> Const {
    aot_key::ci(name, v as i64)
}

fn ci_checked(name: &str, v: usize) -> Result<Const, TriHcError> {
    let v = i64::try_from(v).map_err(|_| TriHcError::Overflow)?;
    Ok(aot_key::ci(name, v))
}

fn as_u32(x: usize) -> Result<u32, TriHcError> {
    u32::try_from(x).map_err(|_| TriHcError::Overflow)
}

fn as_i32(x: usize) -> Result<i32, TriHcError> {
    i32::try_from(x).map_err(|_| TriHcError::Overflow)
}

fn cdiv(a: usize, b: usize) -> Result<u32, TriHcError> {
    as_u32(a.div_ceil(b))
}

fn mul(a: usize, b: usize) -> Result<usize, TriHcError> {
    a.checked_mul(b).ok_or(TriHcError::Overflow)
}

/// _hc_rb: _hc_mix_part's rows a program (switch "hc_rb" on and TF_DS_HC_RB unset in the served build).
pub fn hc_rb(rows: usize) -> usize {
    if (1..=HC_RB.len()).contains(&rows) {
        return HC_RB[rows - 1];
    }
    if rows <= 12 {
        4
    } else {
        8
    }
}

/// hc_defer_on: whether hc_pre2 takes `sink` (switches "hc_defer" and "hc_split" on in the served build).
pub fn hc_defer_on(d: usize) -> bool {
    d % 1024 == 0
}

/// hc_dots_on: whether a posted hc_pre2 with `sink` takes its mixes off the main stream (switch "hc_dots" on, served).
pub fn hc_dots_on(d: usize) -> bool {
    hc_defer_on(d)
}

/// hc_rot_on: whether hc_pre2 takes `rot`; never in the served build (switch "hc_rot" off), so hc_pre2 takes none.
pub fn hc_rot_on(_d: usize) -> bool {
    false
}

/// hc_pf2_ok: whether hc_mix_pf takes streams of width d (a K block within one stream, of whole 128-column tiles).
pub fn hc_pf2_ok(d: usize) -> bool {
    let Some(d4) = d.checked_mul(4) else {
        return false;
    };
    let kb = d4 / HC_BLOCKS;
    d4 % HC_BLOCKS == 0 && HC_BLOCKS % 4 == 0 && kb > 0 && d % kb == 0 && kb % 128 == 0
}

/// The previous sublayer's post to fuse in (Python's gathered, h_out): partials [world, R, D] fp32, into h_out (not h).
/// `rs`: the gather's rank stride in elements, 0 for rows * d (prompt.gather's return: TF_DS_2D_YX's sums give cap * d).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Posted {
    pub gathered: u64,
    pub world: usize,
    pub h_out: u64,
    pub rs: usize,
}

/// hc_pre2's `sink` (only if hc_defer_on(d)): a side stream and the event forking it; the caller owns and joins them.
pub struct Sink;

/// sink.wait_stream(current stream): a Tri on the side stream after the work queued so far; no PDL (no _pdl() there).
/// Pure plan: the caller records/waits the fork event on its stream and launches the returned plan there.
pub fn sink_tri(_t: &Tri, _s: &Sink) -> Tri {
    Tri { pdl: false }
}

/// hc_pre2's and hc_pre_pf's planned launches in order, and the src tensor their finish reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HcPlan {
    pub launches: Vec<TritonLaunch>,
    pub src: u64,
}

/// t.run with `rows` appended as an i32 argument.
fn run_rows(
    t: &Tri,
    name: &str,
    grid: [u32; 3],
    args: Vec<Arg>,
    consts: Vec<Const>,
    rows: usize,
) -> Result<TritonLaunch, TriHcError> {
    let mut a = args;
    a.push(int("rows", as_i32(rows)?));
    Ok(t.run(name, grid, a, consts))
}

/// The arguments _hc_finish, _hc_finish_u and _hc_finish_s share: the streams x [R, 4, D] bf16 to collapse and norm.
fn finish_args(
    x: u64,
    part: u64,
    base: u64,
    scale: u64,
    pre_in: u64,
    norm_w: u64,
    out: u64,
    pre_out: u64,
    post: u64,
    comb: u64,
    eps: f32,
    hc_eps: f32,
) -> Vec<Arg> {
    vec![
        p("X", "*bf16", x),
        p("PART", "*fp32", part),
        p("BASE", "*fp32", base),
        p("SCALE", "*fp32", scale),
        p("PRE_IN", "*fp32", pre_in),
        p("NW", "*bf16", norm_w),
        p("OUT", "*bf16", out),
        p("PRE_OUT", "*fp32", pre_out),
        p("POST", "*fp32", post),
        p("COMB", "*fp32", comb),
        float("eps", eps),
        float("hc_eps", hc_eps),
    ]
}

/// _hc_mix_part: the mixes' partial dots of the streams x, or with `posted` of the post of x written to its h_out.
fn mix_part(
    t: &Tri,
    x: u64,
    posted: Option<Posted>,
    post: u64,
    comb: u64,
    fn_w: u64,
    part: u64,
    rows: usize,
    d: usize,
) -> Result<TritonLaunch, TriHcError> {
    let rb = hc_rb(rows);
    let grid = [cdiv(rows, rb)?, tri::u(HC_BLOCKS), 3];
    let wide = mul(4, d)?;
    let consts = vec![
        ci_checked("WIDE", wide)?,
        ci_checked("D", d)?,
        ci("NB", HC_BLOCKS),
        ci("SUB", 128),
        ci("MB", 8),
        ci_checked("RB", rb)?,
        t.pdl_const(),
    ];
    // with the post, XPF: switch "hc_xpf" on in the served build
    if let Some(ps) = posted {
        let mut cs = consts;
        cs.extend([
            ci_checked("WORLD", ps.world)?,
            ci("POSTED", 1),
            ci("XPF", 1),
        ]);
        return run_rows(
            t,
            "_hc_mix_part",
            grid,
            vec![
                p("X", "*bf16", x),
                p("XO", "*bf16", ps.h_out),
                p("G", "*fp32", ps.gathered),
                int("RS", as_i32(mul(rows, d)?)?),
                p("POST", "*fp32", post),
                p("COMB", "*fp32", comb),
                p("FN", "*fp32", fn_w),
                p("PART", "*fp32", part),
            ],
            cs,
            rows,
        );
    }
    let mut cs = consts;
    cs.extend([ci("WORLD", 1), ci("POSTED", 0), ci("XPF", 0)]);
    run_rows(
        t,
        "_hc_mix_part",
        grid,
        vec![
            p("X", "*bf16", x),
            p("XO", "*bf16", x),
            p("G", "*bf16", x),
            int("RS", 0),
            p("POST", "*fp32", post),
            p("COMB", "*fp32", comb),
            p("FN", "*fp32", fn_w),
            p("PART", "*fp32", part),
        ],
        cs,
        rows,
    )
}

/// _hc_finish_s (switch "hc_split" on, served): (r, 0) the Sinkhorn unless `deferred`, (r, 1) the collapse + RMSNorm.
#[allow(clippy::too_many_arguments)]
fn finish_split(
    t: &Tri,
    x: u64,
    part: u64,
    base: u64,
    scale: u64,
    pre_in: u64,
    norm_w: u64,
    out: u64,
    pre_out: u64,
    post: u64,
    comb: u64,
    eps: f32,
    hc_eps: f32,
    iters: usize,
    deferred: bool,
    rows: usize,
    d: usize,
) -> Result<TritonLaunch, TriHcError> {
    // no rotated rows (switch "hc_rot" off in the served build): S0..H3 all `out`, NROT 0, RSPLIT 1
    let o = out;
    let mut args = finish_args(x, part, base, scale, pre_in, norm_w, out, pre_out, post, comb, eps, hc_eps);
    args.extend([
        p("S0", "*bf16", o),
        p("H0", "*bf16", o),
        p("S1", "*bf16", o),
        p("H1", "*bf16", o),
        p("S2", "*bf16", o),
        p("H2", "*bf16", o),
        p("S3", "*bf16", o),
        p("H3", "*bf16", o),
    ]);
    Ok(t.run(
        "_hc_finish_s",
        [as_u32(rows)?, if deferred { 1 } else { 2 }, 1],
        args,
        vec![
            ci_checked("D", d)?,
            ci("NB", HC_BLOCKS),
            ci_checked("ITERS", iters)?,
            ci("BLOCK", 1024),
            ci("NROT", 0),
            ci("RSPLIT", 1),
            cb("SINK", !deferred),
            t.pdl_const(),
        ],
    ))
}

/// _hc_sinkhorn: the finish's Sinkhorn half (pre_out, post, comb from the mixes' partial sums), a program a row.
#[allow(clippy::too_many_arguments)]
fn sinkhorn(
    t: &Tri,
    part: u64,
    base: u64,
    scale: u64,
    pre_out: u64,
    post: u64,
    comb: u64,
    eps: f32,
    hc_eps: f32,
    iters: usize,
    rows: usize,
    d: usize,
) -> Result<TritonLaunch, TriHcError> {
    Ok(t.run(
        "_hc_sinkhorn",
        [as_u32(rows)?, 1, 1],
        vec![
            p("PART", "*fp32", part),
            p("BASE", "*fp32", base),
            p("SCALE", "*fp32", scale),
            p("PRE_OUT", "*fp32", pre_out),
            p("POST", "*fp32", post),
            p("COMB", "*fp32", comb),
            float("eps", eps),
            float("hc_eps", hc_eps),
        ],
        vec![
            ci_checked("D", d)?,
            ci("NB", HC_BLOCKS),
            ci_checked("ITERS", iters)?,
        ],
    ))
}

/// hc_pre2: hc_pre's outputs for a decode window (the same bits), the last post fused in if `posted`; returns the src.
#[allow(clippy::too_many_arguments)]
pub fn hc_pre2(
    t: &Tri,
    h: u64,
    fn_w: u64,
    scale: u64,
    base: u64,
    pre_in: u64,
    norm_w: u64,
    eps: f32,
    hc_eps: f32,
    iters: usize,
    out: u64,
    pre_out: u64,
    post: u64,
    comb: u64,
    part: u64,
    posted: Option<Posted>,
    sink: Option<&Sink>,
    rows: usize,
    d: usize,
) -> Result<HcPlan, TriHcError> {
    if let Some(ps) = posted {
        if ps.h_out == h {
            return Err(TriHcError::PostedAliasesH);
        }
    }
    if let (Some(ps), Some(sk)) = (posted, sink) {
        if hc_dots_on(d) {
            // hc_dots: the post alone and the finish here, the mixes of the stored streams and the Sinkhorn on the side one
            let wide = mul(4, d)?;
            let mut launches = Vec::with_capacity(4);
            launches.push(t.run(
                "_hc_post_only",
                [as_u32(rows)?, tri::u(HC_BLOCKS), 1],
                vec![
                    p("X", "*bf16", h),
                    p("XO", "*bf16", ps.h_out),
                    p("G", "*fp32", ps.gathered),
                    int("RS", as_i32(mul(rows, d)?)?),
                    p("POST", "*fp32", post),
                    p("COMB", "*fp32", comb),
                ],
                vec![
                    ci_checked("WIDE", wide)?,
                    ci_checked("D", d)?,
                    ci_checked("KB", wide / HC_BLOCKS)?,
                    ci_checked("WORLD", ps.world)?,
                    t.pdl_const(),
                ],
            ));
            launches.push(finish_split(
                t, ps.h_out, part, base, scale, pre_in, norm_w, out, pre_out, post, comb, eps, hc_eps,
                iters, true, rows, d,
            )?);
            let st = sink_tri(t, sk);
            launches.push(mix_part(&st, ps.h_out, None, post, comb, fn_w, part, rows, d)?);
            launches.push(sinkhorn(
                &st, part, base, scale, pre_out, post, comb, eps, hc_eps, iters, rows, d,
            )?);
            return Ok(HcPlan {
                launches,
                src: ps.h_out,
            });
        }
    }
    let mut launches = Vec::with_capacity(3);
    launches.push(mix_part(t, h, posted, post, comb, fn_w, part, rows, d)?);
    let src = posted.map_or(h, |ps| ps.h_out);
    if d % 1024 == 0 {
        // the split finish (switch "hc_split" on in the served build); with `sink` its Sinkhorn half on the side stream
        if let Some(sk) = sink {
            let st = sink_tri(t, sk);
            launches.push(sinkhorn(
                &st, part, base, scale, pre_out, post, comb, eps, hc_eps, iters, rows, d,
            )?);
        }
        launches.push(finish_split(
            t, src, part, base, scale, pre_in, norm_w, out, pre_out, post, comb, eps, hc_eps, iters,
            sink.is_some(), rows, d,
        )?);
    } else {
        launches.push(t.run(
            "_hc_finish_u",
            [as_u32(rows)?, 1, 1],
            finish_args(src, part, base, scale, pre_in, norm_w, out, pre_out, post, comb, eps, hc_eps),
            vec![
                ci_checked("D", d)?,
                ci("NB", HC_BLOCKS),
                ci_checked("ITERS", iters)?,
                ci("BLOCK", 1024),
                t.pdl_const(),
            ],
        ));
    }
    Ok(HcPlan { launches, src })
}

/// hc_mix_pf: a prompt chunk's mixes' partial dots of h, or of the post written to h_out if `posted`; returns the src.
#[allow(clippy::too_many_arguments)]
pub fn hc_mix_pf(
    t: &Tri,
    h: u64,
    fn_w: u64,
    part: u64,
    posted: Option<Posted>,
    post: u64,
    comb: u64,
    rows: usize,
    d: usize,
) -> Result<HcPlan, TriHcError> {
    let rb = HC_PF_RB.min(rows).max(1);
    let grid = [as_u32(mul(cdiv(rows, rb)? as usize, HC_BLOCKS)?)?, 1, 1];
    let wide = mul(4, d)?;
    let consts = vec![
        ci_checked("WIDE", wide)?,
        ci_checked("D", d)?,
        ci("NB", HC_BLOCKS),
        ci("SUB", 128),
        ci("MB", 8),
        ci_checked("RB", rb)?,
    ];
    if let Some(ps) = posted {
        if ps.h_out == h {
            return Err(TriHcError::PostedAliasesH);
        }
        let rs = if ps.rs != 0 { ps.rs } else { mul(rows, d)? };
        let mut cs = consts;
        cs.extend([ci_checked("WORLD", ps.world)?, ci("POSTED", 1)]);
        let launch = run_rows(
            t,
            "_hc_mix_pf",
            grid,
            vec![
                p("X", "*bf16", h),
                p("XO", "*bf16", ps.h_out),
                p("G", "*fp32", ps.gathered),
                int("RS", as_i32(rs)?),
                p("POST", "*fp32", post),
                p("COMB", "*fp32", comb),
                p("FN", "*fp32", fn_w),
                p("PART", "*fp32", part),
            ],
            cs,
            rows,
        )?;
        return Ok(HcPlan {
            launches: vec![launch],
            src: ps.h_out,
        });
    }
    // no post: h stands in for XO and G, part for POST and COMB (none of them read)
    let mut cs = consts;
    cs.extend([ci("WORLD", 1), ci("POSTED", 0)]);
    let launch = run_rows(
        t,
        "_hc_mix_pf",
        grid,
        vec![
            p("X", "*bf16", h),
            p("XO", "*bf16", h),
            p("G", "*bf16", h),
            int("RS", 0),
            p("POST", "*fp32", part),
            p("COMB", "*fp32", part),
            p("FN", "*fp32", fn_w),
            p("PART", "*fp32", part),
        ],
        cs,
        rows,
    )?;
    Ok(HcPlan {
        launches: vec![launch],
        src: h,
    })
}

/// hc_pre_pf: hc_pre's outputs for a prompt chunk (the same bits): hc_mix_pf, then hc_pre's finish of what it returns.
#[allow(clippy::too_many_arguments)]
pub fn hc_pre_pf(
    t: &Tri,
    h: u64,
    fn_w: u64,
    scale: u64,
    base: u64,
    pre_in: u64,
    norm_w: u64,
    eps: f32,
    hc_eps: f32,
    iters: usize,
    out: u64,
    pre_out: u64,
    post: u64,
    comb: u64,
    part: u64,
    posted: Option<Posted>,
    rows: usize,
    d: usize,
) -> Result<HcPlan, TriHcError> {
    let mut plan = hc_mix_pf(t, h, fn_w, part, posted, post, comb, rows, d)?;
    let src = plan.src;
    let finish = t.run(
        "_hc_finish",
        [as_u32(rows)?, 1, 1],
        finish_args(src, part, base, scale, pre_in, norm_w, out, pre_out, post, comb, eps, hc_eps),
        vec![
            ci_checked("D", d)?,
            ci("NB", HC_BLOCKS),
            ci_checked("ITERS", iters)?,
            ci("BLOCK", 1024),
        ],
    );
    plan.launches.push(finish);
    Ok(HcPlan {
        launches: plan.launches,
        src,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aot_key::{ci as const_i, float as f, int as i, ptr};

    fn expect(name: &str, grid: [u32; 3], args: Vec<Arg>, consts: Vec<Const>) -> TritonLaunch {
        TritonLaunch {
            name: name.to_string(),
            grid,
            args,
            consts,
        }
    }

    fn ps() -> Posted {
        Posted {
            gathered: 0x300,
            world: 2,
            h_out: 0x400,
            rs: 0,
        }
    }

    #[test]
    fn hc_rb_boundaries() {
        assert_eq!(hc_rb(0), 4);
        assert_eq!(hc_rb(1), 1);
        assert_eq!(hc_rb(2), 2);
        assert_eq!(hc_rb(3), 3);
        assert_eq!(hc_rb(4), 2);
        assert_eq!(hc_rb(5), 3);
        assert_eq!(hc_rb(6), 2);
        assert_eq!(hc_rb(7), 4);
        assert_eq!(hc_rb(8), 4);
        assert_eq!(hc_rb(9), 4);
        assert_eq!(hc_rb(12), 4);
        assert_eq!(hc_rb(13), 8);
        assert_eq!(hc_rb(16), 8);
    }

    #[test]
    fn switches() {
        assert!(hc_defer_on(0));
        assert!(hc_defer_on(1024));
        assert!(hc_defer_on(5120));
        assert!(!hc_defer_on(1023));
        assert!(!hc_defer_on(2560));
        assert_eq!(hc_dots_on(1024), hc_defer_on(1024));
        assert_eq!(hc_dots_on(2560), hc_defer_on(2560));
        assert!(!hc_rot_on(0));
        assert!(!hc_rot_on(5120));
    }

    #[test]
    fn pf2_ok() {
        assert!(hc_pf2_ok(5120));
        assert!(hc_pf2_ok(2560));
        assert!(!hc_pf2_ok(2048));
        assert!(!hc_pf2_ok(100));
        assert!(!hc_pf2_ok(0));
        assert!(!hc_pf2_ok(usize::MAX));
    }

    #[test]
    fn mix_part_posted_and_unposted() {
        let t = Tri::default();
        let posted = mix_part(&t, 0x100, Some(ps()), 0x500, 0x600, 0x700, 0x800, 16, 5120).unwrap();
        assert_eq!(
            posted,
            expect(
                "_hc_mix_part",
                [2, 40, 3],
                vec![
                    ptr("X", "*bf16", 0x100),
                    ptr("XO", "*bf16", 0x400),
                    ptr("G", "*fp32", 0x300),
                    i("RS", 16 * 5120),
                    ptr("POST", "*fp32", 0x500),
                    ptr("COMB", "*fp32", 0x600),
                    ptr("FN", "*fp32", 0x700),
                    ptr("PART", "*fp32", 0x800),
                    i("rows", 16),
                ],
                vec![
                    const_i("WIDE", 20480),
                    const_i("D", 5120),
                    const_i("NB", 40),
                    const_i("SUB", 128),
                    const_i("MB", 8),
                    const_i("RB", 8),
                    const_i("PDL", 1),
                    const_i("WORLD", 2),
                    const_i("POSTED", 1),
                    const_i("XPF", 1),
                ],
            )
        );
        let unposted = mix_part(&t, 0x100, None, 0x500, 0x600, 0x700, 0x800, 5, 5120).unwrap();
        assert_eq!(
            unposted,
            expect(
                "_hc_mix_part",
                [2, 40, 3],
                vec![
                    ptr("X", "*bf16", 0x100),
                    ptr("XO", "*bf16", 0x100),
                    ptr("G", "*bf16", 0x100),
                    i("RS", 0),
                    ptr("POST", "*fp32", 0x500),
                    ptr("COMB", "*fp32", 0x600),
                    ptr("FN", "*fp32", 0x700),
                    ptr("PART", "*fp32", 0x800),
                    i("rows", 5),
                ],
                vec![
                    const_i("WIDE", 20480),
                    const_i("D", 5120),
                    const_i("NB", 40),
                    const_i("SUB", 128),
                    const_i("MB", 8),
                    const_i("RB", 3),
                    const_i("PDL", 1),
                    const_i("WORLD", 1),
                    const_i("POSTED", 0),
                    const_i("XPF", 0),
                ],
            )
        );
    }

    #[test]
    fn finish_split_deferred_and_not() {
        let t = Tri::default();
        let common_args = |x: u64| {
            let mut a = vec![
                ptr("X", "*bf16", x),
                ptr("PART", "*fp32", 0x200),
                ptr("BASE", "*fp32", 0x300),
                ptr("SCALE", "*fp32", 0x400),
                ptr("PRE_IN", "*fp32", 0x500),
                ptr("NW", "*bf16", 0x600),
                ptr("OUT", "*bf16", 0x700),
                ptr("PRE_OUT", "*fp32", 0x800),
                ptr("POST", "*fp32", 0x900),
                ptr("COMB", "*fp32", 0xa00),
                f("eps", 1e-20),
                f("hc_eps", 1e-6),
            ];
            for name in [
                "S0", "H0", "S1", "H1", "S2", "H2", "S3", "H3",
            ] {
                a.push(ptr(name, "*bf16", 0x700));
            }
            a
        };
        assert_eq!(
            finish_split(
                &t, 0x100, 0x200, 0x300, 0x400, 0x500, 0x600, 0x700, 0x800, 0x900, 0xa00, 1e-20,
                1e-6, 20, true, 3, 5120,
            )
            .unwrap(),
            expect(
                "_hc_finish_s",
                [3, 1, 1],
                common_args(0x100),
                vec![
                    const_i("D", 5120),
                    const_i("NB", 40),
                    const_i("ITERS", 20),
                    const_i("BLOCK", 1024),
                    const_i("NROT", 0),
                    const_i("RSPLIT", 1),
                    const_i("SINK", 0),
                    const_i("PDL", 1),
                ],
            )
        );
        let off = Tri { pdl: false };
        assert_eq!(
            finish_split(
                &off, 0x100, 0x200, 0x300, 0x400, 0x500, 0x600, 0x700, 0x800, 0x900, 0xa00, 1e-20,
                1e-6, 20, false, 3, 5120,
            )
            .unwrap(),
            expect(
                "_hc_finish_s",
                [3, 2, 1],
                common_args(0x100),
                vec![
                    const_i("D", 5120),
                    const_i("NB", 40),
                    const_i("ITERS", 20),
                    const_i("BLOCK", 1024),
                    const_i("NROT", 0),
                    const_i("RSPLIT", 1),
                    const_i("SINK", 1),
                    const_i("PDL", 0),
                ],
            )
        );
    }

    #[test]
    fn sinkhorn_launch() {
        let t = Tri::default();
        assert_eq!(
            sinkhorn(
                &t, 0x200, 0x300, 0x400, 0x800, 0x900, 0xa00, 1e-20, 1e-6, 20, 3, 5120,
            )
            .unwrap(),
            expect(
                "_hc_sinkhorn",
                [3, 1, 1],
                vec![
                    ptr("PART", "*fp32", 0x200),
                    ptr("BASE", "*fp32", 0x300),
                    ptr("SCALE", "*fp32", 0x400),
                    ptr("PRE_OUT", "*fp32", 0x800),
                    ptr("POST", "*fp32", 0x900),
                    ptr("COMB", "*fp32", 0xa00),
                    f("eps", 1e-20),
                    f("hc_eps", 1e-6),
                ],
                vec![
                    const_i("D", 5120),
                    const_i("NB", 40),
                    const_i("ITERS", 20),
                ],
            )
        );
    }

    #[test]
    fn pre2_post_only_and_hc_dots() {
        let t = Tri::default();
        let side = Sink;
        let p = ps();
        let out = hc_pre2(
            &t, 0x100, 0x500, 0x600, 0x700, 0x800, 0x900, 1e-20, 1e-6, 20, 0xa00, 0xb00, 0xc00,
            0xd00, 0x200, Some(p), Some(&side), 16, 5120,
        )
        .unwrap();
        assert_eq!(out.src, p.h_out);
        let names: Vec<&str> = out.launches.iter().map(|l| l.name.as_str()).collect();
        assert_eq!(
            names,
            ["_hc_post_only", "_hc_finish_s", "_hc_mix_part", "_hc_sinkhorn"]
        );
        assert_eq!(
            out.launches[0],
            expect(
                "_hc_post_only",
                [16, 40, 1],
                vec![
                    ptr("X", "*bf16", 0x100),
                    ptr("XO", "*bf16", p.h_out),
                    ptr("G", "*fp32", p.gathered),
                    i("RS", 16 * 5120),
                    ptr("POST", "*fp32", 0xc00),
                    ptr("COMB", "*fp32", 0xd00),
                ],
                vec![
                    const_i("WIDE", 20480),
                    const_i("D", 5120),
                    const_i("KB", 512),
                    const_i("WORLD", 2),
                    const_i("PDL", 1),
                ],
            )
        );
        assert_eq!(out.launches[1].args[0], ptr("X", "*bf16", p.h_out));
        assert_eq!(out.launches[2].args[0], ptr("X", "*bf16", p.h_out));
        assert_eq!(out.launches[2].args[1], ptr("XO", "*bf16", p.h_out));
        assert_eq!(out.launches[2].args[2], ptr("G", "*bf16", p.h_out));
        assert_eq!(out.launches[3].args[0], ptr("PART", "*fp32", 0x200));
        // the side-stream mixes take no PDL; the main-stream launches do
        assert_eq!(out.launches[0].consts.last().unwrap(), &const_i("PDL", 1));
        assert_eq!(out.launches[1].consts.last().unwrap(), &const_i("PDL", 1));
        assert_eq!(out.launches[2].consts[6], const_i("PDL", 0));
        assert!(!out.launches[3].consts.iter().any(|c| c.name == "PDL"));
    }

    #[test]
    fn pre2_order_and_wiring() {
        let t = Tri::default();
        let side = Sink;
        let p = ps();
        let h = 0x100;
        let part = 0x200;

        // posted, no side: the posted mixes, then the finish of h_out
        let out = hc_pre2(
            &t, h, 0x500, 0x600, 0x700, 0x800, 0x900, 1e-20, 1e-6, 20, 0xa00, 0xb00, 0xc00,
            0xd00, part, Some(p), None, 5, 5120,
        )
        .unwrap();
        assert_eq!(out.src, p.h_out);
        assert_eq!(
            out.launches.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(),
            ["_hc_mix_part", "_hc_finish_s"]
        );
        assert_eq!(out.launches[0].args[0], ptr("X", "*bf16", h));
        assert_eq!(out.launches[0].args[1], ptr("XO", "*bf16", p.h_out));
        assert_eq!(out.launches[0].args[2], ptr("G", "*fp32", p.gathered));
        assert_eq!(out.launches[1].args[0], ptr("X", "*bf16", p.h_out));
        assert_eq!(out.launches[1].grid, [5, 2, 1]);

        // no post, a side stream: the mixes of h, the Sinkhorn on the side, then the finish of h
        let out = hc_pre2(
            &t, h, 0x500, 0x600, 0x700, 0x800, 0x900, 1e-20, 1e-6, 20, 0xa00, 0xb00, 0xc00,
            0xd00, part, None, Some(&side), 16, 5120,
        )
        .unwrap();
        assert_eq!(out.src, h);
        assert_eq!(
            out.launches.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(),
            ["_hc_mix_part", "_hc_sinkhorn", "_hc_finish_s"]
        );
        assert_eq!(out.launches[0].args[0], ptr("X", "*bf16", h));
        assert_eq!(out.launches[0].args[1], ptr("XO", "*bf16", h));
        assert_eq!(out.launches[0].args[2], ptr("G", "*bf16", h));
        assert_eq!(out.launches[1].args[0], ptr("PART", "*fp32", part));
        assert_eq!(out.launches[2].args[0], ptr("X", "*bf16", h));
        assert_eq!(out.launches[2].grid, [16, 1, 1]);

        // width off the 1024 grain: _hc_finish_u, the side stream unused
        let out = hc_pre2(
            &t, h, 0x500, 0x600, 0x700, 0x800, 0x900, 1e-20, 1e-6, 20, 0xa00, 0xb00, 0xc00,
            0xd00, part, None, Some(&side), 16, 2560,
        )
        .unwrap();
        assert_eq!(out.src, h);
        assert_eq!(
            out.launches.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(),
            ["_hc_mix_part", "_hc_finish_u"]
        );
        assert_eq!(
            out.launches[1],
            expect(
                "_hc_finish_u",
                [16, 1, 1],
                vec![
                    ptr("X", "*bf16", h),
                    ptr("PART", "*fp32", part),
                    ptr("BASE", "*fp32", 0x700),
                    ptr("SCALE", "*fp32", 0x600),
                    ptr("PRE_IN", "*fp32", 0x800),
                    ptr("NW", "*bf16", 0x900),
                    ptr("OUT", "*bf16", 0xa00),
                    ptr("PRE_OUT", "*fp32", 0xb00),
                    ptr("POST", "*fp32", 0xc00),
                    ptr("COMB", "*fp32", 0xd00),
                    f("eps", 1e-20),
                    f("hc_eps", 1e-6),
                ],
                vec![
                    const_i("D", 2560),
                    const_i("NB", 40),
                    const_i("ITERS", 20),
                    const_i("BLOCK", 1024),
                    const_i("PDL", 1),
                ],
            )
        );
    }

    #[test]
    fn posted_h_out_aliasing_h_is_an_error() {
        let t = Tri::default();
        let bad = Posted {
            gathered: 0x300,
            world: 2,
            h_out: 0x100,
            rs: 0,
        };
        assert_eq!(
            hc_pre2(
                &t, 0x100, 0x500, 0x600, 0x700, 0x800, 0x900, 1e-20, 1e-6, 20, 0xa00, 0xb00,
                0xc00, 0xd00, 0x200, Some(bad), None, 16, 5120,
            ),
            Err(TriHcError::PostedAliasesH)
        );
        assert_eq!(
            hc_mix_pf(&t, 0x100, 0x500, 0x200, Some(bad), 0xc00, 0xd00, 16, 5120),
            Err(TriHcError::PostedAliasesH)
        );
    }

    #[test]
    fn mix_pf_posted_and_unposted() {
        let t = Tri::default();
        let p = Posted {
            gathered: 0x300,
            world: 2,
            h_out: 0x400,
            rs: 0,
        };
        let out = hc_mix_pf(&t, 0x100, 0x700, 0x800, Some(p), 0x500, 0x600, 16, 5120).unwrap();
        assert_eq!(out.src, p.h_out);
        assert_eq!(out.launches.len(), 1);
        assert_eq!(
            out.launches[0],
            expect(
                "_hc_mix_pf",
                [80, 1, 1],
                vec![
                    ptr("X", "*bf16", 0x100),
                    ptr("XO", "*bf16", 0x400),
                    ptr("G", "*fp32", 0x300),
                    i("RS", 16 * 5120),
                    ptr("POST", "*fp32", 0x500),
                    ptr("COMB", "*fp32", 0x600),
                    ptr("FN", "*fp32", 0x700),
                    ptr("PART", "*fp32", 0x800),
                    i("rows", 16),
                ],
                vec![
                    const_i("WIDE", 20480),
                    const_i("D", 5120),
                    const_i("NB", 40),
                    const_i("SUB", 128),
                    const_i("MB", 8),
                    const_i("RB", 8),
                    const_i("WORLD", 2),
                    const_i("POSTED", 1),
                ],
            )
        );
        // explicit rank stride wins over rows * d; RB clamps to rows
        let p = Posted {
            rs: 1234,
            ..p
        };
        let out = hc_mix_pf(&t, 0x100, 0x700, 0x800, Some(p), 0x500, 0x600, 3, 5120).unwrap();
        assert_eq!(out.launches[0].grid, [40, 1, 1]);
        assert_eq!(out.launches[0].args[3], i("RS", 1234));
        assert_eq!(out.launches[0].consts[5], const_i("RB", 3));

        let out = hc_mix_pf(&t, 0x100, 0x700, 0x800, None, 0x500, 0x600, 5, 5120).unwrap();
        assert_eq!(out.src, 0x100);
        assert_eq!(
            out.launches[0],
            expect(
                "_hc_mix_pf",
                [40, 1, 1],
                vec![
                    ptr("X", "*bf16", 0x100),
                    ptr("XO", "*bf16", 0x100),
                    ptr("G", "*bf16", 0x100),
                    i("RS", 0),
                    ptr("POST", "*fp32", 0x800),
                    ptr("COMB", "*fp32", 0x800),
                    ptr("FN", "*fp32", 0x700),
                    ptr("PART", "*fp32", 0x800),
                    i("rows", 5),
                ],
                vec![
                    const_i("WIDE", 20480),
                    const_i("D", 5120),
                    const_i("NB", 40),
                    const_i("SUB", 128),
                    const_i("MB", 8),
                    const_i("RB", 5),
                    const_i("WORLD", 1),
                    const_i("POSTED", 0),
                ],
            )
        );
    }

    #[test]
    fn pre_pf_posted() {
        let t = Tri::default();
        let p = Posted {
            gathered: 0x300,
            world: 2,
            h_out: 0x400,
            rs: 0,
        };
        let out = hc_pre_pf(
            &t, 0x100, 0x500, 0x600, 0x700, 0x800, 0x900, 1e-20, 1e-6, 20, 0xa00, 0xb00, 0xc00,
            0xd00, 0x200, Some(p), 2048, 5120,
        )
        .unwrap();
        assert_eq!(out.src, p.h_out);
        assert_eq!(
            out.launches.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(),
            ["_hc_mix_pf", "_hc_finish"]
        );
        assert_eq!(out.launches[0].args[0], ptr("X", "*bf16", 0x100));
        assert_eq!(out.launches[0].args[1], ptr("XO", "*bf16", p.h_out));
        assert_eq!(out.launches[0].args[2], ptr("G", "*fp32", p.gathered));
        assert_eq!(
            out.launches[1],
            expect(
                "_hc_finish",
                [2048, 1, 1],
                vec![
                    ptr("X", "*bf16", p.h_out),
                    ptr("PART", "*fp32", 0x200),
                    ptr("BASE", "*fp32", 0x700),
                    ptr("SCALE", "*fp32", 0x600),
                    ptr("PRE_IN", "*fp32", 0x800),
                    ptr("NW", "*bf16", 0x900),
                    ptr("OUT", "*bf16", 0xa00),
                    ptr("PRE_OUT", "*fp32", 0xb00),
                    ptr("POST", "*fp32", 0xc00),
                    ptr("COMB", "*fp32", 0xd00),
                    f("eps", 1e-20),
                    f("hc_eps", 1e-6),
                ],
                vec![
                    const_i("D", 5120),
                    const_i("NB", 40),
                    const_i("ITERS", 20),
                    const_i("BLOCK", 1024),
                ],
            )
        );
    }

    #[test]
    fn sink_tri_clears_pdl() {
        let t = Tri::default();
        assert!(t.pdl);
        assert!(!sink_tri(&t, &Sink).pdl);
    }
}
