//! Row kernels around the layers: mHC pre / post of prompt chunks, the embedding, taps, the collapse before the
//! head, Engram's gate and the plain RMSNorm, launched as Python wrappers launch them.
//! Mirrors `tri_basic.zig`.

use crate::aot_key::{self, float, int, ptr as p, Const};
use crate::tri::{self, Tri, TritonLaunch};

/// kernels.HC_BLOCKS: the mHC mixing dots' fixed K split.
pub const HC_BLOCKS: usize = 40;

fn ci(name: &str, v: usize) -> Const {
    aot_key::ci(name, v as i64)
}

/// hc_pre: h [R, 4, D] bf16 -> out [R, D] = RMSNorm(sum_j pre_in[j] h_j); pre_out / post / comb from h's own mixes.
pub fn hc_pre(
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
    rows: usize,
    d: usize,
) -> [TritonLaunch; 2] {
    let partial = t.run(
        "_hc_partial",
        [tri::u(rows), tri::u(HC_BLOCKS), 1],
        vec![
            p("X", "*bf16", h),
            p("FN", "*fp32", fn_w),
            p("PART", "*fp32", part),
        ],
        vec![ci("WIDE", 4 * d), ci("NB", HC_BLOCKS), ci("SUB", 128)],
    );
    let finish = t.run(
        "_hc_finish",
        [tri::u(rows), 1, 1],
        vec![
            p("X", "*bf16", h),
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
        ],
        vec![
            ci("D", d),
            ci("NB", HC_BLOCKS),
            ci("ITERS", iters),
            ci("BLOCK", 1024),
        ],
    );
    [partial, finish]
}

/// hc_post: gathered [world, R, D] fp32 partials, h [R, 4, D] bf16 -> out [R, 4, D] (may alias h).
pub fn hc_post(
    t: &Tri,
    gathered: u64,
    h: u64,
    post: u64,
    comb: u64,
    out: u64,
    world: usize,
    rows: usize,
    d: usize,
) -> TritonLaunch {
    hc_post_rs(t, gathered, rows * d, h, post, comb, out, world, rows, d)
}

/// hc_post with the gather's rank stride `rs` in elements.
pub fn hc_post_rs(
    t: &Tri,
    gathered: u64,
    rs: usize,
    h: u64,
    post: u64,
    comb: u64,
    out: u64,
    world: usize,
    rows: usize,
    d: usize,
) -> TritonLaunch {
    t.run(
        "_hc_post",
        [tri::u(rows), tri::u(d / 1024), 1],
        vec![
            p("G", "*fp32", gathered),
            int("RS", tri::as_i32(rs)),
            p("X", "*bf16", h),
            p("XOUT", "*bf16", out),
            p("POST", "*fp32", post),
            p("COMB", "*fp32", comb),
        ],
        vec![
            ci("D", d),
            ci("WORLD", world),
            ci("BLOCK", 1024),
            t.pdl_const(),
        ],
    )
}

/// rmsnorm: x [R, D] (row stride xs) bf16 -> out [R, D] (row stride os) bf16.
pub fn rmsnorm(
    t: &Tri,
    x: u64,
    xs: usize,
    w: u64,
    out: u64,
    os: usize,
    eps: f32,
    rows: usize,
    d: usize,
) -> TritonLaunch {
    t.run(
        "_rmsnorm",
        [tri::u(rows), 1, 1],
        vec![
            p("X", "*bf16", x),
            int("xs", tri::as_i32(xs)),
            p("W", "*bf16", w),
            p("OUT", "*bf16", out),
            int("os_", tri::as_i32(os)),
            float("eps", eps),
        ],
        vec![ci("D", d), ci("BLOCK", tri::pow2(d)), t.pdl_const()],
    )
}

/// embed_init: the streams h [R, hc, D] (every stream the token's embedding row) and pre [R, hc] = (1, 0, 0, 0).
pub fn embed_init(
    t: &Tri,
    embed: u64,
    ids: u64,
    h: u64,
    pre: u64,
    rows: usize,
    d: usize,
    hc: usize,
) -> TritonLaunch {
    t.run(
        "_embed_init",
        [tri::u(rows), tri::u(d / 1024), 1],
        vec![
            p("EMB", "*bf16", embed),
            p("IDS", "*i64", ids),
            p("H", "*bf16", h),
            p("PRE", "*fp32", pre),
        ],
        vec![
            ci("D", d),
            ci("HC", hc),
            ci("BLOCK", 1024),
            t.pdl_const(),
        ],
    )
}

/// tap: out [R, D] (row stride os, a column block of the taps buffer) = h.to(fp32).mean(1).to(bf16), h [R, 4, D].
pub fn tap(t: &Tri, h: u64, out: u64, os: usize, rows: usize, d: usize) -> TritonLaunch {
    t.run(
        "_tap",
        [tri::u(rows), tri::u(d / 1024), 1],
        vec![
            p("H", "*bf16", h),
            p("OUT", "*bf16", out),
            int("os_", tri::as_i32(os)),
        ],
        vec![ci("D", d), ci("BLOCK", 1024), t.pdl_const()],
    )
}

/// collapse_norm: out [R, D] = RMSNorm(sum_j pre[j] h_j) for the head.
pub fn collapse_norm(
    t: &Tri,
    h: u64,
    pre: u64,
    w: u64,
    out: u64,
    eps: f32,
    rows: usize,
    d: usize,
) -> TritonLaunch {
    t.run(
        "_collapse_norm",
        [tri::u(rows), 1, 1],
        vec![
            p("X", "*bf16", h),
            p("PRE", "*fp32", pre),
            p("NW", "*bf16", w),
            p("OUT", "*bf16", out),
            float("eps", eps),
        ],
        vec![ci("D", d), ci("BLOCK", 1024), t.pdl_const()],
    )
}

/// collapse: out [R, D] = sum_j pre[j] h_j (bf16), no norm.
pub fn collapse(t: &Tri, h: u64, pre: u64, out: u64, rows: usize, d: usize) -> TritonLaunch {
    t.run(
        "_collapse",
        [tri::u(rows), tri::u(d / 1024), 1],
        vec![
            p("X", "*bf16", h),
            p("PRE", "*fp32", pre),
            p("OUT", "*bf16", out),
        ],
        vec![ci("D", d), ci("BLOCK", 1024)],
    )
}

/// engram_gate: h [R, 4, D] bf16, kv [R, 5 D] bf16 (4 keys, the value), qk [4, D] fp32 -> out [R, 4, D].
pub fn engram_gate(
    t: &Tri,
    h: u64,
    kv: u64,
    qk: u64,
    out: u64,
    eps: f32,
    rows: usize,
    d: usize,
) -> TritonLaunch {
    t.run(
        "_engram_gate",
        [tri::u(rows), 4, 1],
        vec![
            p("H", "*bf16", h),
            p("KV", "*bf16", kv),
            p("QK", "*fp32", qk),
            p("OUT", "*bf16", out),
            float("eps", eps),
        ],
        vec![ci("D", d), ci("BLOCK", 1024), t.pdl_const()],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aot_key::{ci as const_i, float as f, int as i, ptr};

    fn expect(name: &str, grid: [u32; 3], args: Vec<aot_key::Arg>, consts: Vec<Const>) -> TritonLaunch {
        TritonLaunch {
            name: name.to_string(),
            grid,
            args,
            consts,
        }
    }

    #[test]
    fn hc_pre_launches_partial_then_finish() {
        let t = Tri::default();
        let [partial, finish] = hc_pre(
            &t,
            0x100,
            0x200,
            0x300,
            0x400,
            0x500,
            0x600,
            1e-5,
            1e-6,
            20,
            0x700,
            0x800,
            0x900,
            0xa00,
            0xb00,
            3,
            2048,
        );
        assert_eq!(
            partial,
            expect(
                "_hc_partial",
                [3, 40, 1],
                vec![
                    ptr("X", "*bf16", 0x100),
                    ptr("FN", "*fp32", 0x200),
                    ptr("PART", "*fp32", 0xb00),
                ],
                vec![const_i("WIDE", 8192), const_i("NB", 40), const_i("SUB", 128)],
            )
        );
        assert_eq!(
            finish,
            expect(
                "_hc_finish",
                [3, 1, 1],
                vec![
                    ptr("X", "*bf16", 0x100),
                    ptr("PART", "*fp32", 0xb00),
                    ptr("BASE", "*fp32", 0x400),
                    ptr("SCALE", "*fp32", 0x300),
                    ptr("PRE_IN", "*fp32", 0x500),
                    ptr("NW", "*bf16", 0x600),
                    ptr("OUT", "*bf16", 0x700),
                    ptr("PRE_OUT", "*fp32", 0x800),
                    ptr("POST", "*fp32", 0x900),
                    ptr("COMB", "*fp32", 0xa00),
                    f("eps", 1e-5),
                    f("hc_eps", 1e-6),
                ],
                vec![
                    const_i("D", 2048),
                    const_i("NB", 40),
                    const_i("ITERS", 20),
                    const_i("BLOCK", 1024),
                ],
            )
        );
    }

    #[test]
    fn hc_post_and_hc_post_rs() {
        let t = Tri::default();
        let a = hc_post(&t, 0x100, 0x200, 0x300, 0x400, 0x500, 2, 3, 2048);
        let expected = expect(
            "_hc_post",
            [3, 2, 1],
            vec![
                ptr("G", "*fp32", 0x100),
                i("RS", 3 * 2048),
                ptr("X", "*bf16", 0x200),
                ptr("XOUT", "*bf16", 0x500),
                ptr("POST", "*fp32", 0x300),
                ptr("COMB", "*fp32", 0x400),
            ],
            vec![
                const_i("D", 2048),
                const_i("WORLD", 2),
                const_i("BLOCK", 1024),
                const_i("PDL", 1),
            ],
        );
        assert_eq!(a, expected);
        let b = hc_post_rs(&t, 0x100, 1234, 0x200, 0x300, 0x400, 0x500, 2, 3, 2048);
        assert_eq!(b.args[1], i("RS", 1234));
        assert_eq!(b.grid, [3, 2, 1]);
    }

    #[test]
    fn rmsnorm_rounds_block_to_power_of_two() {
        let t = Tri::default();
        let l = rmsnorm(&t, 0x100, 2048, 0x200, 0x300, 1024, 1e-5, 5, 1000);
        assert_eq!(
            l,
            expect(
                "_rmsnorm",
                [5, 1, 1],
                vec![
                    ptr("X", "*bf16", 0x100),
                    i("xs", 2048),
                    ptr("W", "*bf16", 0x200),
                    ptr("OUT", "*bf16", 0x300),
                    i("os_", 1024),
                    f("eps", 1e-5),
                ],
                vec![
                    const_i("D", 1000),
                    const_i("BLOCK", 1024),
                    const_i("PDL", 1),
                ],
            )
        );
    }

    #[test]
    fn embed_init_tap_collapse_and_engram_gate() {
        let t = Tri::default();
        assert_eq!(
            embed_init(&t, 0x100, 0x200, 0x300, 0x400, 7, 2048, 4),
            expect(
                "_embed_init",
                [7, 2, 1],
                vec![
                    ptr("EMB", "*bf16", 0x100),
                    ptr("IDS", "*i64", 0x200),
                    ptr("H", "*bf16", 0x300),
                    ptr("PRE", "*fp32", 0x400),
                ],
                vec![
                    const_i("D", 2048),
                    const_i("HC", 4),
                    const_i("BLOCK", 1024),
                    const_i("PDL", 1),
                ],
            )
        );
        assert_eq!(
            tap(&t, 0x100, 0x200, 512, 9, 2048),
            expect(
                "_tap",
                [9, 2, 1],
                vec![
                    ptr("H", "*bf16", 0x100),
                    ptr("OUT", "*bf16", 0x200),
                    i("os_", 512),
                ],
                vec![
                    const_i("D", 2048),
                    const_i("BLOCK", 1024),
                    const_i("PDL", 1),
                ],
            )
        );
        assert_eq!(
            collapse_norm(&t, 0x100, 0x200, 0x300, 0x400, 1e-5, 9, 2048),
            expect(
                "_collapse_norm",
                [9, 1, 1],
                vec![
                    ptr("X", "*bf16", 0x100),
                    ptr("PRE", "*fp32", 0x200),
                    ptr("NW", "*bf16", 0x300),
                    ptr("OUT", "*bf16", 0x400),
                    f("eps", 1e-5),
                ],
                vec![
                    const_i("D", 2048),
                    const_i("BLOCK", 1024),
                    const_i("PDL", 1),
                ],
            )
        );
        assert_eq!(
            collapse(&t, 0x100, 0x200, 0x300, 9, 2048),
            expect(
                "_collapse",
                [9, 2, 1],
                vec![
                    ptr("X", "*bf16", 0x100),
                    ptr("PRE", "*fp32", 0x200),
                    ptr("OUT", "*bf16", 0x300),
                ],
                vec![const_i("D", 2048), const_i("BLOCK", 1024)],
            )
        );
        assert_eq!(
            engram_gate(&t, 0x100, 0x200, 0x300, 0x400, 1e-5, 9, 2048),
            expect(
                "_engram_gate",
                [9, 4, 1],
                vec![
                    ptr("H", "*bf16", 0x100),
                    ptr("KV", "*bf16", 0x200),
                    ptr("QK", "*fp32", 0x300),
                    ptr("OUT", "*bf16", 0x400),
                    f("eps", 1e-5),
                ],
                vec![
                    const_i("D", 2048),
                    const_i("BLOCK", 1024),
                    const_i("PDL", 1),
                ],
            )
        );
    }

    #[test]
    fn pdl_off_is_propagated() {
        let t = Tri { pdl: false };
        let l = collapse_norm(&t, 0x100, 0x200, 0x300, 0x400, 1e-5, 1, 1024);
        assert!(l.consts.iter().any(|c| c == &const_i("PDL", 0)));
        assert!(!l.consts.iter().any(|c| c == &const_i("PDL", 1)));
        // collapse has no PDL constexpr at all
        let c = collapse(&t, 0x100, 0x200, 0x300, 1, 1024);
        assert!(!c.consts.iter().any(|x| x.name == "PDL"));
    }
}
