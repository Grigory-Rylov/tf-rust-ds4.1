//! q and window-KV norms with their rotations and RoPE, RoPE on heads, the router's and the indexer's row
//! matmuls (rowmm2, rowmm_wts, rowmm_gate) and the MoE routing, launched as Python wrappers launch them.
//! Mirrors `tri_norm.zig`.

use crate::aot_key::{self, float, int, ptr as p, Const};
use crate::tri::{self, Tri, TritonLaunch};

/// kernels.DECODE_ROWS: windows up to this many rows take the row kernels.
pub const DECODE_ROWS: usize = 16;
/// kernels.ROWMM2_ROWS: rowmm2's own kernel up to this many rows.
pub const ROWMM2_ROWS: usize = 2;
/// kernels.ROWMM_RB: _rowmm2r's rows a program at most.
pub const ROWMM_RB: usize = 16;
/// kernels.ROWMM_PARTS_MIN: rowmm_gate's chunk sums from this many rows.
pub const ROWMM_PARTS_MIN: usize = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TriNormError {
    TooManyRotations,
    RowTooWide,
}

impl std::fmt::Display for TriNormError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TriNormError::TooManyRotations => write!(f, "at most two rotations are supported"),
            TriNormError::RowTooWide => write!(f, "row width exceeds 2048"),
        }
    }
}

impl std::error::Error for TriNormError {}

fn ci(name: &str, v: usize) -> Const {
    aot_key::ci(name, v as i64)
}

fn cb(name: &str, v: bool) -> Const {
    aot_key::ci(name, v as i64)
}

fn as_i32(v: usize) -> i32 {
    v as i32
}

/// A rotation of rmsnorm_rot / q_kv_norm (an EXL3 linear reading the normed rows): its suh [D] and input rows h [R, D], fp16.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rot {
    pub suh: u64,
    pub h: u64,
}

/// S0, H0, S1, H1 as the wrappers pass them: each rotation's (suh, h), then out (bf16) for each missing one.
fn rot_args(rot: &[Rot], out: u64) -> Result<[aot_key::Arg; 4], TriNormError> {
    if rot.len() > 2 {
        return Err(TriNormError::TooManyRotations);
    }
    let names = ["S0", "H0", "S1", "H1"];
    let mut a: [aot_key::Arg; 4] = [
        p("S0", "*bf16", out),
        p("H0", "*bf16", out),
        p("S1", "*bf16", out),
        p("H1", "*bf16", out),
    ];
    for i in 0..2 {
        if i < rot.len() {
            a[2 * i] = p(names[2 * i], "*fp16", rot[i].suh);
            a[2 * i + 1] = p(names[2 * i + 1], "*fp16", rot[i].h);
        }
    }
    Ok(a)
}

/// q_kv_norm: rmsnorm_rot(x, w, eps, rot) into out [R, D] (row stride D) and kv_norm_rope(y, wk, ...) into kout [R, DK], one launch.
#[allow(clippy::too_many_arguments)]
pub fn q_kv_norm(
    t: &Tri,
    x: u64,
    xs: usize,
    w: u64,
    eps: f32,
    rot: &[Rot],
    y: u64,
    wk: u64,
    cos: u64,
    sin: u64,
    pos: u64,
    ring: u64,
    ring_rows: usize,
    slots: u64,
    quant: bool,
    rd: usize,
    out: u64,
    kout: u64,
    rows: usize,
    d: usize,
    dk: usize,
) -> Result<TritonLaunch, TriNormError> {
    if d > 2048 {
        return Err(TriNormError::RowTooWide);
    }
    let st = rot_args(rot, out)?;
    // switch "qkv_split" (on in the served build): each rotation a program of its own beside the norm's
    let split = !rot.is_empty();
    let progs = 2 + if split { rot.len() } else { 0 };
    Ok(t.run(
        "_q_kv_norm",
        [tri::u(rows), tri::u(progs), 1],
        vec![
            p("X", "*bf16", x),
            int("xs", as_i32(xs)),
            p("W", "*bf16", w),
            p("OUT", "*bf16", out),
            int("os_", as_i32(d)),
            float("eps", eps),
            st[0].clone(),
            st[1].clone(),
            st[2].clone(),
            st[3].clone(),
            p("Y", "*bf16", y),
            p("WK", "*bf16", wk),
            p("COS", "*fp32", cos),
            p("SIN", "*fp32", sin),
            p("POS", "*i64", pos),
            p("KOUT", "*bf16", kout),
            p("RING", "*bf16", ring),
            p("SLOT_OF", "*i64", slots),
            int("ring_size", as_i32(ring_rows)),
        ],
        vec![
            cb("QUANT", quant),
            ci("D", d),
            ci("BLOCK", tri::pow2(d)),
            ci("NROT", rot.len()),
            ci("DK", dk),
            ci("RD", rd),
            t.pdl_const(),
            cb("SPLIT", split),
        ],
    ))
}

/// rmsnorm_rot: out [R, D] (row stride os) = RMSNorm(x) bf16 and, from its rows, each rotation's h (rot_many's bits).
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_rot(
    t: &Tri,
    x: u64,
    xs: usize,
    w: u64,
    eps: f32,
    rot: &[Rot],
    out: u64,
    os: usize,
    rows: usize,
    d: usize,
) -> Result<TritonLaunch, TriNormError> {
    let st = rot_args(rot, out)?;
    Ok(t.run(
        "_rmsnorm_rot",
        [tri::u(rows), 1, 1],
        vec![
            p("X", "*bf16", x),
            int("xs", as_i32(xs)),
            p("W", "*bf16", w),
            p("OUT", "*bf16", out),
            int("os_", as_i32(os)),
            float("eps", eps),
            st[0].clone(),
            st[1].clone(),
            st[2].clone(),
            st[3].clone(),
        ],
        vec![
            ci("D", d),
            ci("BLOCK", tri::pow2(d)),
            ci("NROT", rot.len()),
            t.pdl_const(),
        ],
    ))
}

/// kv_norm_rope: the window KV out [R, D] = RMSNorm(y), RoPE on its last rd dims, FP8 quant-dequant, also into ring row slots[r].
#[allow(clippy::too_many_arguments)]
pub fn kv_norm_rope(
    t: &Tri,
    y: u64,
    w: u64,
    cos: u64,
    sin: u64,
    pos: u64,
    ring: u64,
    ring_rows: usize,
    slots: u64,
    eps: f32,
    quant: bool,
    rd: usize,
    out: u64,
    rows: usize,
    d: usize,
) -> TritonLaunch {
    t.run(
        "_kv_norm_rope",
        [tri::u(rows), 1, 1],
        vec![
            p("Y", "*bf16", y),
            p("W", "*bf16", w),
            p("COS", "*fp32", cos),
            p("SIN", "*fp32", sin),
            p("POS", "*i64", pos),
            p("OUT", "*bf16", out),
            p("RING", "*bf16", ring),
            p("SLOT_OF", "*i64", slots),
            int("ring_size", as_i32(ring_rows)),
            float("eps", eps),
        ],
        vec![
            cb("QUANT", quant),
            ci("D", d),
            ci("RD", rd),
            t.pdl_const(),
        ],
    )
}

/// rope_heads: RoPE (inverse: the inverse rotation) on the last rd dims of every head of x [R, H, HD] bf16, in place.
#[allow(clippy::too_many_arguments)]
pub fn rope_heads(
    t: &Tri,
    x: u64,
    cos: u64,
    sin: u64,
    pos: u64,
    rd: usize,
    inverse: bool,
    rows: usize,
    h: usize,
    hd: usize,
) -> TritonLaunch {
    let hb = h.min(16);
    t.run(
        "_rope_heads",
        [tri::u(rows), tri::u(h / hb), 1],
        vec![
            p("X", "*bf16", x),
            p("COS", "*fp32", cos),
            p("SIN", "*fp32", sin),
            p("POS", "*i64", pos),
        ],
        vec![
            ci("H", h),
            ci("HD", hd),
            ci("RD", rd),
            cb("INV", inverse),
            ci("HB", hb),
            t.pdl_const(),
        ],
    )
}

/// rowmm2: x [R, K] bf16 (row stride xs) @ w [N, K]^T fp16 -> out [R, N] fp32, rowmm's bits: _rowmm2, _rowmm2r past 2 rows, or rowmm.
#[allow(clippy::too_many_arguments)]
pub fn rowmm2(
    t: &Tri,
    x: u64,
    xs: usize,
    w: u64,
    out: u64,
    rows: usize,
    k: usize,
    n: usize,
) -> TritonLaunch {
    // a narrow layer: one output (one warp) a program
    let bn: usize = if n > 64 { 4 } else { 1 };
    if rows > ROWMM2_ROWS && ROWMM_RB > 0 && k % 256 == 0 && rows <= DECODE_ROWS {
        let rb = ROWMM_RB.min(rows);
        return t.run(
            "_rowmm2r",
            [tri::cdiv(rows, rb), tri::cdiv(n, bn), 1],
            vec![
                p("X", "*bf16", x),
                int("xs", as_i32(xs)),
                p("W", "*fp16", w),
                p("OUT", "*fp32", out),
                float("scale", 1.0),
                int("rows", as_i32(rows)),
            ],
            vec![
                ci("K", k),
                ci("N", n),
                ci("BN", bn),
                ci("BK", 256),
                ci("RB", rb),
                t.pdl_const(),
                cb("WTS", false),
            ],
        );
    }
    if rows > ROWMM2_ROWS || k % 256 != 0 {
        return rowmm(t, x, xs, w, out, rows, k, n);
    }
    t.run(
        "_rowmm2",
        [tri::u(rows), tri::cdiv(n, bn), 1],
        vec![
            p("X", "*bf16", x),
            int("xs", as_i32(xs)),
            p("W", "*fp16", w),
            p("OUT", "*fp32", out),
            float("scale", 1.0),
        ],
        vec![
            ci("K", k),
            ci("N", n),
            ci("BN", bn),
            ci("BK", 256),
            t.pdl_const(),
            cb("WTS", false),
        ],
    )
}

/// rowmm: x [R, K] bf16 @ w [N, K]^T fp16 -> out [R, N] fp32, a row alone (rowmm2's fallback; no _rowmm launch is recorded).
#[allow(clippy::too_many_arguments)]
pub fn rowmm(
    t: &Tri,
    x: u64,
    xs: usize,
    w: u64,
    out: u64,
    rows: usize,
    k: usize,
    n: usize,
) -> TritonLaunch {
    t.run(
        "_rowmm",
        [tri::u(rows), tri::cdiv(n, 8), 1],
        vec![
            p("X", "*bf16", x),
            int("xs", as_i32(xs)),
            p("W", "*fp16", w),
            p("OUT", "*fp32", out),
        ],
        vec![
            ci("K", k),
            ci("N", n),
            ci("BN", 8),
            ci("BK", 256),
            t.pdl_const(),
        ],
    )
}

/// rowmm_wts: out [R, N] bf16 = (rowmm(x, w).to(bf16) * scale).to(bf16) in one launch (the indexer's weights).
#[allow(clippy::too_many_arguments)]
pub fn rowmm_wts(
    t: &Tri,
    x: u64,
    xs: usize,
    w: u64,
    scale: f32,
    out: u64,
    rows: usize,
    k: usize,
    n: usize,
) -> TritonLaunch {
    let bn: usize = if n > 64 { 4 } else { 1 };
    t.run(
        "_rowmm2",
        [tri::u(rows), tri::cdiv(n, bn), 1],
        vec![
            p("X", "*bf16", x),
            int("xs", as_i32(xs)),
            p("W", "*fp16", w),
            p("OUT", "*bf16", out),
            float("scale", scale),
        ],
        vec![
            ci("K", k),
            ci("N", n),
            ci("BN", bn),
            ci("BK", 256),
            t.pdl_const(),
            cb("WTS", true),
        ],
    )
}

/// rowmm_parts' tile: outputs a program, K chunks a program and warps (the variant's num_warps).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RpTile {
    pub bn: usize,
    pub cpg: usize,
    pub nw: usize,
}

/// _rp_tile: rowmm_parts' tile by rows (TF_DS_ROWMM_PARTS unset in the served lane).
pub fn rp_tile(rows: usize) -> RpTile {
    if rows <= 6 {
        RpTile {
            bn: 16,
            cpg: 1,
            nw: 2,
        }
    } else {
        RpTile {
            bn: 8,
            cpg: 1,
            nw: 2,
        }
    }
}

/// rowmm_gate: the gate's logits as chunk sums out [R, K / 256, N] fp32 (decode windows) or rowmm2's [R, N]; returns route()'s kc (0: plain).
pub fn rowmm_gate(
    t: &Tri,
    x: u64,
    xs: usize,
    w: u64,
    out: u64,
    rows: usize,
    k: usize,
    n: usize,
) -> (TritonLaunch, usize) {
    let tile = rp_tile(rows);
    let kc = k / 256;
    // switch "rowmm_parts" (on in the served build); the wrapper's dtype check (x bf16, w fp16) holds by these pointer types
    if !(ROWMM_PARTS_MIN <= rows
        && rows <= DECODE_ROWS
        && k % 256 == 0
        && kc % tile.cpg == 0
        && n >= 32)
    {
        return (rowmm2(t, x, xs, w, out, rows, k, n), 0);
    }
    let launch = t.run(
        "_rowmm_parts",
        [tri::cdiv(n, tile.bn), tri::u(kc / tile.cpg), 1],
        vec![
            p("X", "*bf16", x),
            int("xs", as_i32(xs)),
            p("W", "*fp16", w),
            p("S", "*fp32", out),
            int("rows", as_i32(rows)),
        ],
        vec![
            ci("K", k),
            ci("N", n),
            ci("BN", tile.bn),
            ci("BK", 256),
            ci("CPG", tile.cpg),
            ci("RB", rows),
            t.pdl_const(),
        ],
    );
    (launch, kc)
}

/// route: picks [R, SLOTS] i32 and weights [R, SLOTS] fp32 (shared expert last) from logits [R, NE] (kc 0) or chunk sums [R, kc, NE].
#[allow(clippy::too_many_arguments)]
pub fn route(
    t: &Tri,
    logits: u64,
    kc: usize,
    bias: u64,
    topk: usize,
    scale: f32,
    shared_id: usize,
    pick: u64,
    wts: u64,
    rows: usize,
    ne: usize,
    slots: usize,
) -> TritonLaunch {
    if kc > 0 {
        return t.run(
            "_route_parts",
            [tri::u(rows), 1, 1],
            vec![
                p("S", "*fp32", logits),
                p("BIAS", "*fp32", bias),
                p("PICK", "*i32", pick),
                p("WTS", "*fp32", wts),
                float("scale", scale),
                int("shared_id", as_i32(shared_id)),
            ],
            vec![
                ci("NE", ne),
                ci("NB", tri::pow2(ne)),
                ci("TOPK", topk),
                ci("SLOTS", slots),
                ci("SP", tri::pow2(slots)),
                ci("KC", kc),
                t.pdl_const(),
            ],
        );
    }
    // one warp a row (switch "rowmm", on in the served build): the variant's num_warps
    t.run(
        "_route",
        [tri::u(rows), 1, 1],
        vec![
            p("L", "*fp32", logits),
            p("BIAS", "*fp32", bias),
            p("PICK", "*i32", pick),
            p("WTS", "*fp32", wts),
            float("scale", scale),
            int("shared_id", as_i32(shared_id)),
        ],
        vec![
            ci("NE", ne),
            ci("NB", tri::pow2(ne)),
            ci("TOPK", topk),
            ci("SLOTS", slots),
            ci("SP", tri::pow2(slots)),
            t.pdl_const(),
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aot_key::{ci as const_i, float as f, int as i, ptr};

    #[test]
    fn q_kv_norm_with_one_rotation() {
        let t = Tri::default();
        let rot = [Rot {
            suh: 0x100,
            h: 0x200,
        }];
        let l = q_kv_norm(
            &t, 0xd00, 1024, 0xc00, 1e-5, &rot, 0x600, 0x700, 0x800, 0x900, 0xa00, 0xb00, 576,
            0x300, true, 64, 0x400, 0x500, 4, 1024, 512,
        )
        .unwrap();
        assert_eq!(l.name, "_q_kv_norm");
        assert_eq!(l.grid, [4, 3, 1]);
        assert_eq!(
            l.args,
            vec![
                ptr("X", "*bf16", 0xd00),
                i("xs", 1024),
                ptr("W", "*bf16", 0xc00),
                ptr("OUT", "*bf16", 0x400),
                i("os_", 1024),
                f("eps", 1e-5),
                ptr("S0", "*fp16", 0x100),
                ptr("H0", "*fp16", 0x200),
                ptr("S1", "*bf16", 0x400),
                ptr("H1", "*bf16", 0x400),
                ptr("Y", "*bf16", 0x600),
                ptr("WK", "*bf16", 0x700),
                ptr("COS", "*fp32", 0x800),
                ptr("SIN", "*fp32", 0x900),
                ptr("POS", "*i64", 0xa00),
                ptr("KOUT", "*bf16", 0x500),
                ptr("RING", "*bf16", 0xb00),
                ptr("SLOT_OF", "*i64", 0x300),
                i("ring_size", 576),
            ]
        );
        assert_eq!(
            l.consts,
            vec![
                const_i("QUANT", 1),
                const_i("D", 1024),
                const_i("BLOCK", 1024),
                const_i("NROT", 1),
                const_i("DK", 512),
                const_i("RD", 64),
                const_i("PDL", 1),
                const_i("SPLIT", 1),
            ]
        );
    }

    #[test]
    fn q_kv_norm_without_rotations_and_errors() {
        let t = Tri::default();
        let l = q_kv_norm(
            &t, 0xd00, 1024, 0xc00, 1e-5, &[], 0x600, 0x700, 0x800, 0x900, 0xa00, 0xb00, 576,
            0x300, false, 64, 0x400, 0x500, 4, 1024, 512,
        )
        .unwrap();
        assert_eq!(l.grid, [4, 2, 1]);
        assert_eq!(l.args[6], ptr("S0", "*bf16", 0x400));
        assert_eq!(l.args[9], ptr("H1", "*bf16", 0x400));
        assert_eq!(l.consts[3], const_i("NROT", 0));
        assert_eq!(l.consts[7], const_i("SPLIT", 0));

        let rot3 = [
            Rot { suh: 1, h: 2 },
            Rot { suh: 3, h: 4 },
            Rot { suh: 5, h: 6 },
        ];
        assert_eq!(
            q_kv_norm(
                &t, 0, 0, 0, 0.0, &rot3, 0, 0, 0, 0, 0, 0, 0, 0, false, 0, 0, 0, 1, 1024, 512
            ),
            Err(TriNormError::TooManyRotations)
        );
        assert_eq!(
            q_kv_norm(
                &t, 0, 0, 0, 0.0, &[], 0, 0, 0, 0, 0, 0, 0, 0, false, 0, 0, 0, 1, 2049, 512
            ),
            Err(TriNormError::RowTooWide)
        );
    }

    #[test]
    fn rmsnorm_rot_with_two_rotations() {
        let t = Tri::default();
        let rot = [
            Rot { suh: 0x100, h: 0x200 },
            Rot { suh: 0x300, h: 0x400 },
        ];
        let l = rmsnorm_rot(&t, 0x500, 2048, 0x600, 1e-5, &rot, 0x700, 2048, 3, 1000).unwrap();
        assert_eq!(l.name, "_rmsnorm_rot");
        assert_eq!(l.grid, [3, 1, 1]);
        assert_eq!(
            l.args,
            vec![
                ptr("X", "*bf16", 0x500),
                i("xs", 2048),
                ptr("W", "*bf16", 0x600),
                ptr("OUT", "*bf16", 0x700),
                i("os_", 2048),
                f("eps", 1e-5),
                ptr("S0", "*fp16", 0x100),
                ptr("H0", "*fp16", 0x200),
                ptr("S1", "*fp16", 0x300),
                ptr("H1", "*fp16", 0x400),
            ]
        );
        assert_eq!(
            l.consts,
            vec![
                const_i("D", 1000),
                const_i("BLOCK", 1024),
                const_i("NROT", 2),
                const_i("PDL", 1),
            ]
        );
    }

    #[test]
    fn kv_norm_rope_launch() {
        let t = Tri::default();
        let l = kv_norm_rope(
            &t, 0x100, 0x200, 0x300, 0x400, 0x500, 0x600, 576, 0x700, 1e-5, true, 64, 0x800, 4,
            1024,
        );
        assert_eq!(l.name, "_kv_norm_rope");
        assert_eq!(l.grid, [4, 1, 1]);
        assert_eq!(
            l.args,
            vec![
                ptr("Y", "*bf16", 0x100),
                ptr("W", "*bf16", 0x200),
                ptr("COS", "*fp32", 0x300),
                ptr("SIN", "*fp32", 0x400),
                ptr("POS", "*i64", 0x500),
                ptr("OUT", "*bf16", 0x800),
                ptr("RING", "*bf16", 0x600),
                ptr("SLOT_OF", "*i64", 0x700),
                i("ring_size", 576),
                f("eps", 1e-5),
            ]
        );
        assert_eq!(
            l.consts,
            vec![
                const_i("QUANT", 1),
                const_i("D", 1024),
                const_i("RD", 64),
                const_i("PDL", 1),
            ]
        );
    }

    #[test]
    fn rope_heads_launch() {
        let t = Tri::default();
        let l = rope_heads(&t, 0x100, 0x200, 0x300, 0x400, 64, true, 4, 32, 512);
        assert_eq!(l.name, "_rope_heads");
        assert_eq!(l.grid, [4, 2, 1]);
        assert_eq!(
            l.args,
            vec![
                ptr("X", "*bf16", 0x100),
                ptr("COS", "*fp32", 0x200),
                ptr("SIN", "*fp32", 0x300),
                ptr("POS", "*i64", 0x400),
            ]
        );
        assert_eq!(
            l.consts,
            vec![
                const_i("H", 32),
                const_i("HD", 512),
                const_i("RD", 64),
                const_i("INV", 1),
                const_i("HB", 16),
                const_i("PDL", 1),
            ]
        );
        // h below 16 is one program per head
        let small = rope_heads(&t, 0x100, 0x200, 0x300, 0x400, 64, false, 4, 8, 128);
        assert_eq!(small.grid, [4, 1, 1]);
        assert_eq!(small.consts[4], const_i("HB", 8));
    }

    #[test]
    fn rowmm2_picks_variant() {
        let t = Tri::default();
        let base_args = vec![
            ptr("X", "*bf16", 0x100),
            i("xs", 512),
            ptr("W", "*fp16", 0x200),
            ptr("OUT", "*fp32", 0x300),
            f("scale", 1.0),
        ];
        // 1-2 rows: _rowmm2
        let l = rowmm2(&t, 0x100, 512, 0x200, 0x300, 2, 512, 64);
        assert_eq!(l.name, "_rowmm2");
        assert_eq!(l.grid, [2, 64, 1]);
        assert_eq!(l.args, base_args);
        assert_eq!(
            l.consts,
            vec![
                const_i("K", 512),
                const_i("N", 64),
                const_i("BN", 1),
                const_i("BK", 256),
                const_i("PDL", 1),
                const_i("WTS", 0),
            ]
        );
        // 3-16 rows: _rowmm2r
        let l = rowmm2(&t, 0x100, 512, 0x200, 0x300, 4, 512, 100);
        assert_eq!(l.name, "_rowmm2r");
        assert_eq!(l.grid, [1, 25, 1]);
        assert_eq!(
            l.args,
            vec![
                ptr("X", "*bf16", 0x100),
                i("xs", 512),
                ptr("W", "*fp16", 0x200),
                ptr("OUT", "*fp32", 0x300),
                f("scale", 1.0),
                i("rows", 4),
            ]
        );
        assert_eq!(
            l.consts,
            vec![
                const_i("K", 512),
                const_i("N", 100),
                const_i("BN", 4),
                const_i("BK", 256),
                const_i("RB", 4),
                const_i("PDL", 1),
                const_i("WTS", 0),
            ]
        );
        // past 16 rows: _rowmm
        let l = rowmm2(&t, 0x100, 512, 0x200, 0x300, 20, 512, 64);
        assert_eq!(l.name, "_rowmm");
        assert_eq!(l.grid, [20, 8, 1]);
        assert_eq!(
            l.args,
            vec![
                ptr("X", "*bf16", 0x100),
                i("xs", 512),
                ptr("W", "*fp16", 0x200),
                ptr("OUT", "*fp32", 0x300),
            ]
        );
        assert_eq!(
            l.consts,
            vec![
                const_i("K", 512),
                const_i("N", 64),
                const_i("BN", 8),
                const_i("BK", 256),
                const_i("PDL", 1),
            ]
        );
        // K not a multiple of 256: _rowmm
        let l = rowmm2(&t, 0x100, 512, 0x200, 0x300, 4, 100, 64);
        assert_eq!(l.name, "_rowmm");
        assert_eq!(l.consts[0], const_i("K", 100));
    }

    #[test]
    fn rowmm_wts_launch() {
        let t = Tri::default();
        let l = rowmm_wts(&t, 0x100, 512, 0x200, 0.5, 0x300, 4, 512, 100);
        assert_eq!(l.name, "_rowmm2");
        assert_eq!(l.grid, [4, 25, 1]);
        assert_eq!(
            l.args,
            vec![
                ptr("X", "*bf16", 0x100),
                i("xs", 512),
                ptr("W", "*fp16", 0x200),
                ptr("OUT", "*bf16", 0x300),
                f("scale", 0.5),
            ]
        );
        assert_eq!(
            l.consts,
            vec![
                const_i("K", 512),
                const_i("N", 100),
                const_i("BN", 4),
                const_i("BK", 256),
                const_i("PDL", 1),
                const_i("WTS", 1),
            ]
        );
    }

    #[test]
    fn rowmm_gate_parts_or_fallback() {
        let t = Tri::default();
        assert_eq!(
            rp_tile(6),
            RpTile { bn: 16, cpg: 1, nw: 2 }
        );
        assert_eq!(
            rp_tile(7),
            RpTile { bn: 8, cpg: 1, nw: 2 }
        );
        // 4 rows, n=64, k=512: chunk sums
        let (l, kc) = rowmm_gate(&t, 0x100, 512, 0x200, 0x300, 4, 512, 64);
        assert_eq!(kc, 2);
        assert_eq!(l.name, "_rowmm_parts");
        assert_eq!(l.grid, [4, 2, 1]);
        assert_eq!(
            l.args,
            vec![
                ptr("X", "*bf16", 0x100),
                i("xs", 512),
                ptr("W", "*fp16", 0x200),
                ptr("S", "*fp32", 0x300),
                i("rows", 4),
            ]
        );
        assert_eq!(
            l.consts,
            vec![
                const_i("K", 512),
                const_i("N", 64),
                const_i("BN", 16),
                const_i("BK", 256),
                const_i("CPG", 1),
                const_i("RB", 4),
                const_i("PDL", 1),
            ]
        );
        // 10 rows uses the 8-wide tile
        let (l, kc) = rowmm_gate(&t, 0x100, 512, 0x200, 0x300, 10, 512, 64);
        assert_eq!(kc, 2);
        assert_eq!(l.grid, [8, 2, 1]);
        assert_eq!(l.consts[2], const_i("BN", 8));
        assert_eq!(l.consts[5], const_i("RB", 10));
        // n < 32 falls back to rowmm2 (2 rows: _rowmm2)
        let (l, kc) = rowmm_gate(&t, 0x100, 512, 0x200, 0x300, 2, 512, 16);
        assert_eq!(kc, 0);
        assert_eq!(l.name, "_rowmm2");
        assert_eq!(l.grid, [2, 16, 1]);
        // rows > 16 falls back to rowmm
        let (l, kc) = rowmm_gate(&t, 0x100, 512, 0x200, 0x300, 17, 512, 64);
        assert_eq!(kc, 0);
        assert_eq!(l.name, "_rowmm");
    }

    #[test]
    fn route_plain_and_parts() {
        let t = Tri::default();
        let l = route(&t, 0x100, 0, 0x200, 8, 0.5, 7, 0x300, 0x400, 4, 64, 8);
        assert_eq!(l.name, "_route");
        assert_eq!(l.grid, [4, 1, 1]);
        assert_eq!(
            l.args,
            vec![
                ptr("L", "*fp32", 0x100),
                ptr("BIAS", "*fp32", 0x200),
                ptr("PICK", "*i32", 0x300),
                ptr("WTS", "*fp32", 0x400),
                f("scale", 0.5),
                i("shared_id", 7),
            ]
        );
        assert_eq!(
            l.consts,
            vec![
                const_i("NE", 64),
                const_i("NB", 64),
                const_i("TOPK", 8),
                const_i("SLOTS", 8),
                const_i("SP", 8),
                const_i("PDL", 1),
            ]
        );
        let l = route(&t, 0x100, 2, 0x200, 8, 0.5, 7, 0x300, 0x400, 4, 64, 8);
        assert_eq!(l.name, "_route_parts");
        assert_eq!(l.args[0], ptr("S", "*fp32", 0x100));
        assert_eq!(
            l.consts,
            vec![
                const_i("NE", 64),
                const_i("NB", 64),
                const_i("TOPK", 8),
                const_i("SLOTS", 8),
                const_i("SP", 8),
                const_i("KC", 2),
                const_i("PDL", 1),
            ]
        );
    }
}
